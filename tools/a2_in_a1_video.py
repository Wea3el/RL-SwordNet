"""Video of bouts played inside the A1 release's 30 s environment (tools/a2_in_a1_env.py).

Frames are the joint positions the adapter recorded after each 20 ms decision (kinematics
only, as tools/a2_match_video.py); the bout itself ran in the A1 release's own environment
with full physics. The picture is drawn with A2's renderer, which is only right because the
release's compiled scene and target regions are the ones A2's scene has: the same scene.mjb
(SHA-256) and the same scoring block in scene_meta.json. Both are checked at start.

Every frame carries who plays which robot, the release, how the continuous player's action
was sent (the adapter's --governor), the running score and the clock; the last scoring event
stays on screen, and the last frame holds the result or the stop and its reason. A bout that
was stopped has no result, and the video says so.

Usage (needs EGL, see tools/a2_in_a1_video.sbatch):
  MUJOCO_GL=egl python -m tools.a2_in_a1_video RUN_DIR OUT_DIR [--tags TAG ...] [--completed] [--longest N] [--speed 1]
  RUN_DIR   bouts.jsonl, meta.json and traces/ of one tools/a2_in_a1_env.py run
  OUT_DIR   TAG.mp4, TAG.gif and manifest.json (one entry per video: the bout's row of bouts.jsonl)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tools.a2_record as rec  # noqa: E402
from tools.a2_record import BAR, FPS, GOLD, GOOD, H, OTHER, PALE, W, WARN, Stage, fit, font, preview, sha256, writer  # noqa: E402

SIDE = {'left': 'a1', 'right': 'a2'}        # the adapter's left robot is slot a1


def geometry(release):
    """Target regions of the release's scene, in the form Stage.image draws."""
    from sim.triangle_task import REGIONS, TriangleGeometry
    scene = Path(release)/'scene'
    if sha256(scene/'scene.mjb') != sha256(rec.SCENE/'scene.mjb'):
        raise SystemExit(f'{scene}/scene.mjb is not the model in {rec.SCENE}: this renderer would draw a different scene')
    scoring = json.loads((scene/'scene_meta.json').read_text())['scoring']
    if scoring != json.loads((rec.SCENE/'scene_meta.json').read_text())['scoring']:
        raise SystemExit('the release scores on other target regions than A2\'s scene')
    geo = TriangleGeometry.from_mapping(scoring)
    return {'regions': list(REGIONS), 'region_radius': float(geo.regions[0].radius),
            'base_distance_m': float(scoring['base_distance']),
            'region_centers': {s: [list(map(float, geo.world_center(r, OTHER[s]))) for r in REGIONS] for s in OTHER},
            'public_goal': None, 'roles': {'a1': 'policy', 'a2': 'policy'}}


def ending(b):
    if b['completed_30s']:
        return 'time up: ' + (f"{b[b['winner']]} wins" if b.get('winner') in SIDE else 'draw'), GOOD
    stop = b.get('stop') or {}
    cls = (stop.get('round_isolation') or {}).get('classification') or {}
    why = cls.get('original_faults') or stop.get('fault') or [b['status']]
    joints = cls.get('range_violation_joints') or []
    return (f"stopped at {b['played_s']:.2f} s, no result: {', '.join(map(str, why)).replace('_', ' ')}"
            + (f" ({', '.join(map(str, joints))})" if joints else '')), WARN


def film(stage, g, b, trace, out, speed, release_id, a1_policy):
    from PIL import Image, ImageDraw
    qpos = trace['qpos']
    score = np.maximum.accumulate(np.asarray(trace['score'], int), axis=0)    # -1 = no score in a stop's last record
    score = np.maximum(score, 0)
    head, note = f'INSIDE THE A1 RELEASE ENVIRONMENT ({release_id}) | 30 s bout | ', 'integration diagnostic, not a formal comparison'
    sent = {'env': 'action sent as it is', 'a2': "A2's own reference limiter"}[b['a2_governor']]
    if b.get('a2_margins_deg'):
        sent += ', ' + ', '.join(f'{j} kept {deg:g} deg inside its limit' for j, deg in b['a2_margins_deg'].items())
    who = lambda name: name if name == a1_policy else f'{name}  [continuous player, frozen, {b["actions"]} actions, {sent}]'

    def said(e):
        to = ' and '.join(b[s] for s in e.get('point_to') or [])
        return f"{e['tick']/1000:.2f} s: {str(e['kind']).replace('_', ' ')}, " + (f'point to {to}' if to else 'no point')
    end, end_colour = ending(b)
    step = max(1, round(speed/(FPS*.02)))               # recorded decisions per video frame
    frames = []
    for i in [*range(0, len(qpos), step), len(qpos)-1]:
        t = (i+1)*.02
        img = Image.fromarray(stage.image(g, qpos[i]))
        dr = ImageDraw.Draw(img)
        dr.rectangle((0, 0, W, 66), fill=BAR)
        f = fit(dr, head+note, 13)
        dr.text((9, 5), head, font=f, fill=GOLD)
        dr.text((9+dr.textlength(head, font=f), 5), note, font=f, fill=WARN)
        for y, side, name in ((26, 'left robot: ', b['left']), (44, 'right robot:', b['right'])):
            line = f'{side} {who(name)}'
            dr.text((9, y), line, font=fit(dr, line, 12), fill='white')
        dr.rectangle((0, H-58, W, H), fill=BAR)
        board = f"{b['left']}  {score[i][0]} : {score[i][1]}  {b['right']}"
        dr.text((9, H-55), board, font=fit(dr, board, 17, W-190), fill='white')
        clock = f"t = {min(t, b['played_s']):5.2f} / 30 s | {step*FPS*.02:g}x"
        dr.text((W-9-dr.textlength(clock, font=font(12)), H-51), clock, font=font(12), fill=PALE)
        last = [e for e in b.get('events') or [] if e.get('tick') is not None and e['tick']/1000 <= t]
        if i == len(qpos)-1:
            dr.text((9, H-28), end, font=fit(dr, end, 14), fill=end_colour)
        elif last:
            dr.text((9, H-28), said(last[-1]), font=fit(dr, said(last[-1]), 12), fill=PALE)
        frames.append(np.asarray(img))
    frames += [frames[-1]]*int(2*FPS)
    with writer(out) as w:
        for f in frames:
            w.append_data(f)
    preview(frames, out.with_suffix('.gif'), 3e6)
    print(out, f'{len(frames)/FPS:.1f} s', b['left'], b['score'], b['right'], end, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run')
    p.add_argument('out')
    p.add_argument('--tags', nargs='*', default=[], help="bouts by their 'tag' in bouts.jsonl")
    p.add_argument('--completed', action='store_true', help='every bout that was played to 30 s')
    p.add_argument('--longest', type=int, default=0, help='the N longest bouts')
    p.add_argument('--speed', type=float, default=1., help='playback speed (1 = real time; .5 is one frame per decision)')
    p.add_argument('--release', help='the A1 release folder (default: the one named in meta.json)')
    a = p.parse_args()
    run, out = Path(a.run), Path(a.out)
    meta = json.loads((run/'meta.json').read_text())
    rows = [json.loads(line) for line in (run/'bouts.jsonl').read_text().splitlines() if line.strip()]
    by_tag = {r['tag']: r for r in rows}
    missing = [t for t in a.tags if t not in by_tag]
    if missing:
        raise SystemExit(f'not in {run}/bouts.jsonl: {missing}')
    chosen = list(a.tags)
    chosen += [r['tag'] for r in rows if a.completed and r['completed_30s']]
    chosen += [r['tag'] for r in sorted(rows, key=lambda r: -r['played_s'])[:a.longest]]
    chosen = list(dict.fromkeys(chosen))
    if not chosen:
        raise SystemExit('no bout chosen (--tags, --completed, --longest)')
    g = geometry(a.release or meta['release'])
    out.mkdir(parents=True, exist_ok=True)
    manifest = out/'manifest.json'
    listed = json.loads(manifest.read_text()) if manifest.exists() else {}
    with Stage() as stage:
        for tag in chosen:
            b = by_tag[tag]
            film(stage, g, b, np.load(run/'traces'/f'{tag}.npz'), out/f'{tag}.mp4', a.speed,
                 meta['release_receipt']['release_id'], meta['a1_policy'])
            listed[tag] = {'run': str(run), 'speed': a.speed, 'purpose': meta['purpose'],
                           'release_receipt': meta['release_receipt'], 'bout': b}
            manifest.write_text(json.dumps(listed, indent=1))


if __name__ == '__main__':
    main()
