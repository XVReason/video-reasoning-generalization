"""Shared gateway helpers for the VIPE pipeline.

Two backends, chosen by VIPE_BACKEND:

  openai           -- any OpenAI-compatible chat/completions endpoint: VIPE_BASE_URL and
                      OPENAI_API_KEY. The VIPER / Gen-ViRe edits were written through one.
  google (default for Gemini models) -- Google AI Studio's native generativeLanguage endpoint, keys from
                      GEMINI_API_KEYS (comma-separated). Added for the V-ReasonBench /
                      VideoThinkBench round, where the prompt writer and verifier moved from
                      gpt-5.6-luna to gemini-3.8-flash.

Both expose the same three functions, and `chat` returns the same OpenAI-shaped dict either
way, so make_prompts.py / apply_edits.py / verify.py / rescue.py are backend-agnostic. No key
ever appears in argv or in this file.

The google backend round-robins the key pool per call, and on a retry it deliberately moves to
the NEXT key: gemini-3.8-flash answers 503 "experiencing high demand" on some keys while
serving others in the same second, so rotating is the fix, not waiting.
"""
import base64, itertools, json, mimetypes, os, re, threading, time
import requests

# The backend follows the model name: Gemini models go to Google's own API, everything else to
# the OpenAI-compatible endpoint.
_MODEL_HINT = (os.environ.get("VIPE_MODEL") or os.environ.get("VLM_MODEL") or "").lower()
BACKEND = os.environ.get(
    "VIPE_BACKEND",
    "google" if (_MODEL_HINT.startswith(("gemini", "nano-banana")) or not _MODEL_HINT) else "openai",
).lower()
TIMEOUT = int(os.environ.get("VIPE_TIMEOUT", "300"))
RETRIES = int(os.environ.get("VIPE_RETRIES", "10"))

# --- OpenAI-compatible endpoint --------------------------------------------------------
BASE = os.environ.get("VIPE_BASE_URL", "https://api.openai.com/v1")

# --- google native -------------------------------------------------------------------
GBASE = os.environ.get("VIPE_GOOGLE_BASE",
                       "https://generativelanguage.googleapis.com/v1beta")
_GKEYS = [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()]
# A single GOOGLE_API_KEY is enough on its own; the multi-key pool
# only exists so one 429 does not stall the round-robin.
if not _GKEYS and os.environ.get("GOOGLE_API_KEY"):
    _GKEYS = [os.environ["GOOGLE_API_KEY"]]
_gcycle = itertools.cycle(_GKEYS) if _GKEYS else None
_glock = threading.Lock()


def _next_key():
    with _glock:
        return next(_gcycle)


def b64_image(path):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


def _split_data_uri(url):
    """'data:image/png;base64,AAAA' -> ('image/png', 'AAAA')."""
    m = re.match(r"data:([^;]+);base64,(.*)$", url, re.S)
    if not m:
        raise ValueError(f"not a base64 data URI: {url[:60]}")
    return m.group(1), m.group(2)


def _to_gemini(msgs):
    """OpenAI messages -> (systemInstruction, contents) for generateContent."""
    system, contents = None, []
    for m in msgs:
        role = m.get("role", "user")
        content = m.get("content")
        parts = []
        if isinstance(content, str):
            parts = [{"text": content}]
        else:
            for p in content or []:
                if not isinstance(p, dict):
                    parts.append({"text": str(p)})
                elif p.get("type") == "text":
                    parts.append({"text": p["text"]})
                elif p.get("type") == "image_url":
                    mime, data = _split_data_uri(p["image_url"]["url"])
                    parts.append({"inlineData": {"mimeType": mime, "data": data}})
        if role == "system":
            # Gemini takes one systemInstruction; several system turns concatenate.
            txt = " ".join(x.get("text", "") for x in parts)
            system = txt if system is None else system + "\n\n" + txt
            continue
        contents.append({"role": "model" if role == "assistant" else "user", "parts": parts})
    return system, contents


def _from_gemini(data):
    """generateContent response -> OpenAI shape, with images re-encoded as data URIs.

    extract_image() below looks for a data URI in message.content, which is how an OpenAI-compatible
    endpoint hands back edited images; keeping that representation means the image stages need
    no backend-specific branch.
    """
    cands = data.get("candidates") or []
    chunks = []
    if cands:
        for p in (cands[0].get("content") or {}).get("parts") or []:
            if "text" in p:
                chunks.append(p["text"])
            elif "inlineData" in p:
                d = p["inlineData"]
                chunks.append(f"data:{d.get('mimeType', 'image/png')};base64,{d['data']}")
    return {"choices": [{"message": {"content": "\n".join(chunks)}}],
            "usage": data.get("usageMetadata", {}),
            "_finish": (cands[0].get("finishReason") if cands else None)}


def _chat_google(model, msgs, **kw):
    system, contents = _to_gemini(msgs)
    payload = {"contents": contents}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    gen = {}
    if "image" in model or "banana" in model:
        # without this an image model happily answers in prose instead of drawing
        gen["responseModalities"] = ["IMAGE"]
    if "temperature" in kw:
        gen["temperature"] = kw["temperature"]
    if gen:
        payload["generationConfig"] = gen

    last = None
    for a in range(RETRIES):
        key = _next_key()
        try:
            r = requests.post(f"{GBASE}/models/{model}:generateContent",
                              headers={"x-goog-api-key": key,
                                       "Content-Type": "application/json"},
                              data=json.dumps(payload), timeout=TIMEOUT)
            if r.status_code == 200:
                return _from_gemini(r.json())
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            # 503 high-demand / 429 quota: rotating to the next key often clears it outright,
            # but gemini-3.8-flash can stay loaded for minutes at a time, so the backoff has to
            # grow -- a flat 2s just burns the retry budget and drops the item.
            time.sleep(min(45, 2 * (a + 1) ** 2) if r.status_code in (429, 503)
                       else 3 * (a + 1))
            continue
        except Exception as e:
            last = repr(e)
        time.sleep(3 * (a + 1))
    raise RuntimeError(f"gemini chat failed after {RETRIES} tries ({model}): {last}")


def _chat_openai(model, msgs, **kw):
    payload = {"model": model, "messages": msgs}
    payload.update(kw)
    last = None
    for a in range(RETRIES):
        try:
            r = requests.post(f"{BASE}/chat/completions",
                              headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                                       "Content-Type": "application/json"},
                              data=json.dumps(payload), timeout=TIMEOUT)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:400]}"
        except Exception as e:
            last = repr(e)
        time.sleep(3 * (a + 1))
    raise RuntimeError(f"chat failed after {RETRIES} tries: {last}")


def chat(model, content=None, **kw):
    """One chat call.

    Pass `content` (an OpenAI-style content part list) for a single user turn, or
    `messages=[...]` for a full conversation (used to carry the few-shot turns).
    """
    msgs = kw.pop("messages", None) or [{"role": "user", "content": content}]
    if BACKEND == "google":
        return _chat_google(model, msgs, **kw)
    return _chat_openai(model, msgs, **kw)


def extract_image(resp, out_path):
    """Both backends hand back edited images as a base64 data URI inside message.content."""
    c = resp["choices"][0]["message"].get("content") or ""
    if not isinstance(c, str):
        c = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    m = re.search(r"data:image/([a-zA-Z]+);base64,([A-Za-z0-9+/=]+)", c)
    if not m:
        return None
    with open(out_path, "wb") as f:
        f.write(base64.b64decode(m.group(2)))
    return out_path
