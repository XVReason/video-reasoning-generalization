"""Drop-in shim for the `google-genai` SDK surface that Gen-ViRe's 24 eval scripts use,
backed by any OpenAI-compatible chat/completions endpoint that serves gemini-2.5-pro
(Google's own: https://generativelanguage.googleapis.com/v1beta/openai).

This is how the paper's Gen-ViRe numbers were judged; use it to reproduce them.

Why: our judge ran behind an OpenAI-compatible gateway, and the official scripts hard-code
`from google import genai; client = genai.Client(api_key=...)`, `client.files.upload(...)`,
`client.models.generate_content(model=..., contents=[str | file, ...])`, `response.text`,
`response.usage_metadata`, `client.files.delete(...)`. Put `bench_genvire/shim` first on
PYTHONPATH and every script runs unmodified.

Deviation from the official protocol (documented for the paper): the endpoint takes images
only, so an uploaded .mp4 is sent as N uniformly-sampled frames (GENAI_SHIM_VIDEO_FRAMES,
default 16) instead of the native video input Gemini would see. Images are sent as-is.

Env: GENAI_SHIM_BASE_URL (default: Google's OpenAI-compatible endpoint), api_key from
GOOGLE_API_KEY / GEMINI_API_KEY / Client(...) in that order, GENAI_SHIM_MODEL to override the
model name the scripts pass.
"""
import base64
import io
import json
import os
import time
import uuid
from types import SimpleNamespace

import requests

_BASE_URL = os.environ.get("GENAI_SHIM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
_VIDEO_FRAMES = int(os.environ.get("GENAI_SHIM_VIDEO_FRAMES", "16"))
_TIMEOUT = int(os.environ.get("GENAI_SHIM_TIMEOUT", "900"))
_RETRIES = int(os.environ.get("GENAI_SHIM_RETRIES", "5"))


class _State:
    def __init__(self, name="ACTIVE"):
        self.name = name


class _File:
    """What client.files.upload returns: keeps the local path; nothing is really uploaded."""

    def __init__(self, path):
        self.path = str(path)
        self.name = f"files/{uuid.uuid4().hex}"
        self.display_name = os.path.basename(self.path)
        self.state = _State("ACTIVE")
        self.uri = self.path
        self.mime_type = _mime(self.path)


def _mime(path):
    ext = os.path.splitext(path)[1].lower()
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
            ".mp4": "video/mp4", ".mov": "video/quicktime", ".txt": "text/plain"}.get(ext, "application/octet-stream")


def _image_part_from_bytes(b, mime):
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(b).decode()}"}}


def _video_frames(path, n):
    import cv2
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = sorted(set(int(round(i * (total - 1) / max(1, n - 1))) for i in range(n))) if total > 0 else []
    parts = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if not ok:
            continue
        ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            parts.append(_image_part_from_bytes(buf.tobytes(), "image/jpeg"))
    cap.release()
    return parts


def _to_parts(item):
    if isinstance(item, str):
        return [{"type": "text", "text": item}]
    if isinstance(item, _File):
        mime = item.mime_type
        if mime.startswith("image/"):
            with open(item.path, "rb") as f:
                return [_image_part_from_bytes(f.read(), mime)]
        if mime.startswith("video/"):
            return ([{"type": "text", "text": f"[video '{item.display_name}' shown as {_VIDEO_FRAMES} uniformly sampled frames, in temporal order]"}]
                    + _video_frames(item.path, _VIDEO_FRAMES))
        with open(item.path, "r", errors="ignore") as f:
            return [{"type": "text", "text": f.read()}]
    # PIL image
    try:
        from PIL import Image
        if isinstance(item, Image.Image):
            buf = io.BytesIO(); item.convert("RGB").save(buf, format="PNG")
            return [_image_part_from_bytes(buf.getvalue(), "image/png")]
    except ImportError:
        pass
    if isinstance(item, (list, tuple)):
        out = []
        for x in item:
            out += _to_parts(x)
        return out
    return [{"type": "text", "text": str(item)}]


class _Response:
    def __init__(self, data):
        self._data = data
        self.text = data["choices"][0]["message"]["content"] or ""
        u = data.get("usage", {}) or {}
        self.usage_metadata = SimpleNamespace(
            prompt_token_count=u.get("prompt_tokens", 0),
            candidates_token_count=u.get("completion_tokens", 0),
            total_token_count=u.get("total_tokens", 0),
        )
        self.candidates = [SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(text=self.text)]))]


class _Files:
    def upload(self, file=None, path=None, config=None, **kw):
        return _File(file or path)

    def get(self, name=None, **kw):
        f = _File("")
        f.name = name
        return f

    def delete(self, name=None, **kw):
        return None

    def download(self, file=None, **kw):
        raise NotImplementedError("shim: files.download is not supported")

    def list(self, **kw):
        return []


class _Models:
    def __init__(self, client):
        self._c = client

    def generate_content(self, model, contents, config=None, **kw):
        model = os.environ.get("GENAI_SHIM_MODEL", model)
        if not isinstance(contents, (list, tuple)):
            contents = [contents]
        parts = []
        for item in contents:
            parts += _to_parts(item)
        payload = {"model": model, "messages": [{"role": "user", "content": parts}]}
        temp = getattr(config, "temperature", None) if config is not None else None
        if isinstance(config, dict):
            temp = config.get("temperature", temp)
        if temp is not None:
            payload["temperature"] = temp
        headers = {"Authorization": f"Bearer {self._c.api_key}", "Content-Type": "application/json"}
        last = None
        for attempt in range(_RETRIES):
            try:
                r = requests.post(f"{_BASE_URL}/chat/completions", headers=headers, data=json.dumps(payload), timeout=_TIMEOUT)
                if r.status_code == 200:
                    return _Response(r.json())
                last = f"HTTP {r.status_code}: {r.text[:300]}"
            except Exception as e:  # noqa: BLE001
                last = repr(e)
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"shim generate_content failed after {_RETRIES} tries: {last}")

    def generate_videos(self, *a, **kw):
        raise NotImplementedError("shim: generate_videos is not supported (judge-only shim)")


class Client:
    def __init__(self, api_key=None, **kw):
        # Prefer the key from the environment: one official script (matching_color)
        # hard-codes a placeholder key, which the endpoint rejects with 401.
        self.api_key = (os.environ.get("GENAI_SHIM_API_KEY")
                        or os.environ.get("GOOGLE_API_KEY")
                        or os.environ.get("GEMINI_API_KEY")
                        or api_key or "")
        if not self.api_key:
            raise ValueError("shim: no api_key (set GOOGLE_API_KEY or GENAI_SHIM_API_KEY)")
        self.files = _Files()
        self.models = _Models(self)
        self.operations = SimpleNamespace(get=lambda *a, **k: (_ for _ in ()).throw(NotImplementedError("shim")))


from . import types  # noqa: E402,F401
