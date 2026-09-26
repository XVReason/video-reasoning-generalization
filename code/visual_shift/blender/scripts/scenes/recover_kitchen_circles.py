"""Recover G-174 rigid circles from native video, excluding outline fragments."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]


def detect(im):
    background = im[0, 0].astype(float)
    mask = (np.linalg.norm(im.astype(float) - background, axis=2) > 45).astype('uint8') * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    circles = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 500:
            continue
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if abs(area / (np.pi * radius**2) - 1) > .06:
            continue
        circles.append(dict(center=[x, y], radius=radius,
                            rgb=im[round(y), round(x)].tolist()))
    return circles


def main():
    families = json.loads((ROOT / 'configs/scenes/families.json').read_text())
    native = ROOT / next(f['source']['video'] for f in families if f['id'] == 'G-174')
    run = ROOT / 'work/recovered/g174-kitchen-r1'
    run.mkdir(exist_ok=True)
    for p in sorted((ROOT / 'work/selected-renders/input/G-174').glob('*/input.json')):
        source = native.parent.parent / p.parent.name / native.name
        P = json.loads(p.read_text())
        assert hashlib.sha256(source.read_bytes()).hexdigest() == P['source_sha256']
        backup = run / ('original-input-' + p.parent.name + '.json')
        if not backup.exists():
            backup.write_bytes(p.read_bytes())
        cap = cv2.VideoCapture(str(source))
        frames = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        cap.release()
        assert len(frames) == P['frames']
        starts, ends = detect(frames[0]), detect(frames[-1])
        assert len(starts) == len(ends) == (7 if p.parent.name == '00004' else 6)
        starts.sort(key=lambda q: -q['radius'])
        cost = [[abs(a['radius'] - b['radius']) * 30 +
                 np.linalg.norm(np.array(a['rgb']) - b['rgb']) for b in ends] for a in starts]
        rows, cols = linear_sum_assignment(cost)
        ends = [ends[i] for i in cols]
        for a, b in zip(starts, ends):
            assert abs(a['radius'] - b['radius']) < 1
            assert np.linalg.norm(np.array(a['rgb']) - b['rgb']) < 15
        pairs = sorted(zip(starts, ends), key=lambda pair: pair[1]['center'][0])
        starts, ends = map(list, zip(*pairs))
        assert all(a['radius'] + 1 >= b['radius'] for a, b in zip(starts, starts[1:]))
        progress, observations = [], []
        for f, frame in enumerate(frames):
            candidates = []
            for q in detect(frame):
                for i, (a, b) in enumerate(zip(starts, ends)):
                    if abs(q['radius'] - a['radius']) > 1:
                        continue
                    if np.linalg.norm(np.array(a['rgb']) - q['rgb']) > 20:
                        continue
                    x, y, c = map(np.array, [a['center'], b['center'], q['center']])
                    u = np.dot(c - x, y - x) / np.dot(y - x, y - x)
                    residual = np.linalg.norm(c - (x + u * (y - x)))
                    if -.005 <= u <= 1.005 and residual < 2:
                        candidates.append(float(np.clip(u, 0, 1)))
                        observations.append(dict(frame=f, object=i, center=q['center']))
            progress.append(float(np.median(candidates)) if candidates else float('nan'))
        missing = np.flatnonzero(np.isnan(progress)).tolist()
        observed = np.flatnonzero(~np.isnan(progress))
        assert len(missing) <= 8, ('Too many occluded frames', p.parent.name, missing)
        progress = np.interp(range(len(progress)), observed, np.array(progress)[observed])
        progress = np.maximum.accumulate(progress).tolist()
        progress[0], progress[-1] = 0., 1.
        objects = []
        for i, (a, b) in enumerate(zip(starts, ends)):
            path = [(np.array(a['center']) * (1-u) + np.array(b['center']) * u).tolist()
                    for u in progress]
            diameter = 2 * a['radius']
            objects.append(dict(id=f'circle_{i}', shape='circle', center=a['center'],
                size=[diameter, diameter], rgb=a['rgb'], radius=a['radius'],
                path=path, birth=0, death=P['frames']-1))
        errors = [float(np.linalg.norm(np.array(obs['center']) -
                    objects[obs['object']]['path'][obs['frame']])) for obs in observations]
        assert max(errors) < 3, (p.parent.name, max(errors))
        for endpoints in ('start', 'end'):
            f = 0 if endpoints == 'start' else -1
            gaps = [np.linalg.norm(np.array(a['path'][f]) - b['path'][f]) - a['radius'] - b['radius']
                    for i, a in enumerate(objects) for b in objects[i+1:]]
            assert min(gaps) > 5, (endpoints, min(gaps))
        P['objects'] = objects
        P['circles'] = []
        P['input_audit'] = dict(method='Whole-circle native frame components; identity by fixed radius and RGB; shared progress from intact circles',
            original_fragment_count=len(json.loads(backup.read_text())['objects']),
            circle_count=len(objects), observations=len(observations),
            maximum_observed_center_error_px=max(errors), progress=progress,
            interpolated_fully_occluded_frames=missing)
        P['rendered_prompt'] = 'Ceramic kitchen prep bowls are arranged from largest to smallest on a marked counter.'
        P['quality_notes'] = ['Recovered rigid circles replace fragmented outlines.',
                              'Source XY paths retained; natural pickup timing may be staggered to avoid collisions.']
        p.write_text(json.dumps(P, indent=2) + '\n')
        print(p.parent.name, len(objects), 'circles; max visible-center error', round(max(errors), 3))


if __name__ == '__main__':
    main()
