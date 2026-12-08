"""Video of one bout of a frozen match (sim.a2_match --states DIR --out MATCH.json).

Every frame carries who plays which robot (the names given to sim.a2_match, e.g.
'A1 release 3' / 'A2 v7 seed 0'), each side's model file and update, the physics, the
running score and the match clock; the last scoring event stays on screen and the final
frame shows the result. Frames are the recorded joint positions after each 20 ms
decision (kinematics only, as tools/a2_record.py); the bout itself ran with full physics.

Usage (needs EGL, see tools/a2_record.sbatch):
  MUJOCO_GL=egl python -m tools.a2_match_video MATCH.json STATES_DIR OUT.mp4 [--bout N] [--speed 1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.a2_record import BAR, FPS, GOLD, GOOD, H, PALE, W, WARN, Stage, fit, font, preview, writer  # noqa: E402


def main():
    from PIL import Image, ImageDraw
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('match')
    p.add_argument('states')
    p.add_argument('out')
    p.add_argument('--bout', type=int, default=0, help='index into the bouts of MATCH.json')
    p.add_argument('--speed', type=float, default=1., help='playback speed (1 = real time)')
    a = p.parse_args()
    m = json.loads(Path(a.match).read_text())
    b = m['bouts'][a.bout]
    st = np.load(Path(a.states)/b['states'])
    qpos, score = st['qpos'], st['score']
    g = {**m['geometry'], 'public_goal': None,
         'roles': {'a1': 'policy' if b['left'] in m['policies'] else 'static',
                   'a2': 'policy' if b['right'] in m['policies'] else 'static'}}

    def who(name):
        pol = m['policies'].get(name)
        return name if not pol else f"{name}  [{Path(pol['checkpoint']).name}, update {pol['update']}, frozen, {m['actions']} action]"
    shared = m['contact'] == 'shared'
    physics = 'physics: shared rules' if shared else f"physics: {m['physics']} (candidate, NOT the shared rules)"
    said = lambda e: (f"{e['time_s']:.2f} s: {' and '.join(e['by'])} hit ({', '.join(e['regions'])})" if e['kind'] == 'hit' else
                      f"{e['time_s']:.2f} s: foul by {' and '.join(e['by'])}"
                      + (f", point to {e['point_to']}" if e['point_to'] else ' (not attributed, no point)'))
    step = max(1, round(a.speed/(FPS*.02)))              # recorded decisions per video frame
    frames = []
    with Stage() as stage:
        for i in [*range(0, len(qpos), step), len(qpos)-1]:
            t = (i+1)*.02
            img = Image.fromarray(stage.image(g, qpos[i]))
            dr = ImageDraw.Draw(img)
            dr.rectangle((0, 0, W, 66), fill=BAR)
            head = f"30 s MATCH ({m['match_rule_version']}) | "
            f = fit(dr, head+physics, 13)
            dr.text((9, 5), head, font=f, fill=GOLD)
            dr.text((9+dr.textlength(head, font=f), 5), physics, font=f, fill=GOLD if shared else WARN)
            for y, side, name in ((26, 'left robot: ', b['left']), (44, 'right robot:', b['right'])):
                line = f'{side} {who(name)}'
                dr.text((9, y), line, font=fit(dr, line, 12), fill='white')
            dr.rectangle((0, H-58, W, H), fill=BAR)
            board = f"{b['left']}  {score[i][0]} : {score[i][1]}  {b['right']}"
            dr.text((9, H-55), board, font=fit(dr, board, 17, W-190), fill='white')
            clock = f"t = {min(t, b['played_s']):5.2f} / {b['bout_s']:.0f} s | {a.speed:g}x"
            dr.text((W-9-dr.textlength(clock, font=font(12)), H-51), clock, font=font(12), fill=PALE)
            last = [e for e in b['events'] if e['time_s'] <= t]
            if i == len(qpos)-1:
                end = ('time up: ' + (f"{b[b['winner']]} wins" if b['winner'] else 'draw')
                       if b['status'] == 'completed' else
                       f"stopped at {b['played_s']:.2f} s, no result: {b['status'].replace('_', ' ')} ({', '.join(b['fault'])})")
                dr.text((9, H-28), end, font=fit(dr, end, 14), fill=GOOD if b['status'] == 'completed' else WARN)
            elif last:
                dr.text((9, H-28), said(last[-1]), font=fit(dr, said(last[-1]), 12), fill=PALE)
            frames.append(np.asarray(img))
    frames += [frames[-1]]*int(2*FPS)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with writer(out) as w:
        for f in frames:
            w.append_data(f)
    preview(frames, out.with_suffix('.gif'), 3e6)
    print(out, f'{len(frames)/FPS:.1f} s', b['left'], b['score'], b['right'], b['status'])


if __name__ == '__main__':
    main()
