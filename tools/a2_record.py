"""Record videos of frozen A2 policies playing real games in the shared environment.

Each clip runs one complete game in ``A2Duel`` (same physics, governor and
referee as training/evaluation), records the actual qpos after every 20 ms
decision, then renders those recorded states (nearest recorded state, no
interpolation) in the A1 video style: same camera, target-sphere colours and
header/footer bars. The active public target is drawn opaque, other regions
faint. Outcome text comes from the referee's own result.

Usage: MUJOCO_GL=egl python -m tools.a2_record OUT_DIR [clip ...]
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from sim.a1_triangle_video import REGION_COLORS
from sim.a2_env import OTHER, SLOTS, A2Config, A2Duel
from sim.a2_train import Policy, outcome
from sim.triangle_task import REGIONS

ROOT = Path(__file__).resolve().parents[1]
CKPT = {
    'v3 seed 0': 'checkpoints/a2_v3/a2_v3_s0_u05290.pt',
    'v3 seed 1': 'checkpoints/a2_v3/a2_v3_s1_u05130.pt',
    'v3 seed 2': 'checkpoints/a2_v3/a2_v3_s2_u05790.pt',
}
# name: (policy on a1 (left robot), policy on a2 or None = static common guard, public goal or None)
CLIPS = {
    's2_strike_left': ('v3 seed 2', None, 'left'),
    's2_strike_upper': ('v3 seed 2', None, 'upper'),
    's2_strike_right': ('v3 seed 2', None, 'right'),
    's0_strike_upper': ('v3 seed 0', None, 'upper'),
    's0_strike_left': ('v3 seed 0', None, 'left'),
    's0_strike_right': ('v3 seed 0', None, 'right'),
    'duel_s2_vs_s1': ('v3 seed 2', 'v3 seed 1', None),
    'duel_s0_vs_s2': ('v3 seed 0', 'v3 seed 2', None),
}
W, H, FPS, SPEED = 640, 480, 25, .5          # 25 fps at half speed = one frame per 20 ms decision
MAX_SHOWN_S, HOLD_S = 6., 1.5
FONT = Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name):
    s = torch.load(ROOT/CKPT[name], weights_only=False)
    return Policy(s['actor'], s['norm'])


def play(env, a1, a2, goal):
    """One deterministic game; returns recorded (time_s, qpos) states and the referee info."""
    pol = {'a1': load(a1), 'a2': load(a2) if a2 else None}
    rng = np.random.default_rng(0)
    obs = env.reset(goal)
    d = env.scene.data
    states = [(0., d.qpos.copy())]
    done = False
    while not done:
        acts = {s: (pol[s].act(obs[s], rng, True)[0] if pol[s] else np.zeros(7, np.float32)) for s in SLOTS}
        obs, _, done, info = env.step(acts)
        states.append((env.tick/1000 if info['status'] != 'invalid' else info['tick']/1000, d.qpos.copy()))
    return states, info


def describe(info, a1, a2, goal):
    t = info['tick']/1000
    if info['status'] == 'invalid':
        why = ', '.join(info.get('fault') or [])
        if 'excessive_proxy_penetration' in why:
            why = 'blade-blade penetration > 5 mm (shared rule)'
        return f'VOID at {t:.2f} s: {why}', (255, 150, 120)
    first = info['entries'][0] if info['entries'] else None
    res = outcome(info, 'a1')
    if res == 'hit_win':
        region = first[2] if first else '?'
        who = 'policy' if a2 is None else a1
        return f'HIT: {who} enters {region.upper()} target at {first[0]/1000:.2f} s', (150, 255, 160)
    if res == 'hit_loss':
        return f'HIT by {a2} ({first[2].upper()}) at {first[0]/1000:.2f} s', (150, 255, 160)
    if res == 'timeout':
        return f'No hit in the {info["tick"]/1000:.0f} s game (first {MAX_SHOWN_S:.0f} s shown)', (255, 215, 130)
    fouls = info.get('fouls') or []
    kind = fouls[0][0] if fouls else res
    return f'{res.upper()} at {t:.2f} s ({kind})', (255, 180, 120)


def render(env, name, states, info, a1, a2, goal, out_dir):
    m = env.scene.model
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    rd = mujoco.MjData(m)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [env.base['a2'][0]/2, 0., .8]
    camera.azimuth, camera.elevation, camera.distance = 110, -18, 3.7
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    option.sitegroup[:] = 0
    font, small = ImageFont.truetype(str(FONT), 15), ImageFont.truetype(str(FONT), 12)
    end_s = info['tick']/1000
    shown = min(end_s, MAX_SHOWN_S)                    # the game's last recorded state ends the clip
    times = np.array([t for t, _ in states])
    n_play = int(np.ceil(shown/SPEED*FPS))+1
    caption, colour = describe(info, a1, a2, goal)
    left = f'{a1} (trained, frozen, mean action)'
    right = 'static common guard (no policy)' if a2 is None else f'{a2} (trained, frozen, mean action)'
    task = f'public target: {goal.upper()}' if goal else 'free play: any region scores'
    frames = []
    with mujoco.Renderer(m, height=H, width=W) as renderer:
        for i in range(n_play):
            t_sim = min(i*SPEED/FPS, shown)
            j = int(np.argmin(np.abs(times-t_sim)))           # nearest recorded actual state
            rd.qpos[:] = states[j][1]
            rd.qvel[:] = 0
            mujoco.mj_forward(m, rd)                           # kinematics only, for drawing
            renderer.update_scene(rd, camera=camera, scene_option=option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            for slot in SLOTS:
                attacker = OTHER[slot]
                # In strike clips only the defender's (a2's) regions matter; in duels show both.
                if a2 is None and slot == 'a1':
                    continue
                for r, centre in zip(REGIONS, env.region_centers[attacker]):
                    rgba = np.array(REGION_COLORS[r], dtype=np.float32)
                    rgba[3] = .5 if goal == r else (.08 if goal else .2)
                    k = renderer.scene.ngeom
                    mujoco.mjv_initGeom(renderer.scene.geoms[k], mujoco.mjtGeom.mjGEOM_SPHERE,
                                        np.array([env.region_radius, 0., 0.]), np.asarray(centre, float),
                                        np.eye(3).reshape(-1), rgba)
                    renderer.scene.ngeom += 1
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            dr.rectangle((0, 0, W, 66), fill=(15, 22, 30))
            dr.text((9, 5), 'A2 POLICY GAME | actual simulated states | shared physics & referee', font=font,
                    fill=(255, 215, 130))
            dr.text((9, 26), f'left robot: {left}', font=small, fill='white')
            dr.text((9, 44), f'right robot: {right}', font=small, fill='white')
            dr.rectangle((0, H-58, W, H), fill=(15, 22, 30))
            dr.text((9, H-53), f'{task} | t = {t_sim:5.2f} s | {SPEED:g}x speed', font=small, fill=(185, 225, 250))
            if t_sim >= shown-1e-9:                         # final state: the referee's result
                dr.text((9, H-34), caption, font=font, fill=colour)
            else:
                dr.text((9, H-34), 'Targets: blue LEFT | green RIGHT | orange UPPER', font=small,
                        fill=(185, 225, 250))
            frames.append(np.asarray(img))
    frames += [frames[-1]]*int(HOLD_S*FPS)
    mp4 = out_dir/f'{name}.mp4'
    with imageio.get_writer(str(mp4), fps=FPS, codec='libx264', quality=8, macro_block_size=1,
                            ffmpeg_params=['-threads', '2', '-movflags', '+faststart', '-pix_fmt', 'yuv420p']) as w:
        for f in frames:
            w.append_data(f)
    gif = out_dir/f'{name}.gif'                       # small inline preview for the README
    small_frames = [Image.fromarray(f).resize((W//2, H//2), Image.LANCZOS) for f in frames[::2]]
    small_frames[0].save(gif, save_all=True, append_images=small_frames[1:], duration=int(2000/FPS), loop=0,
                         optimize=True)
    return {'file': mp4.name, 'preview': gif.name, 'video_sha256': sha256(mp4), 'fps': FPS, 'speed': SPEED,
            'frames': len(frames), 'video_duration_s': len(frames)/FPS, 'shown_sim_s': shown, 'caption': caption}


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:] or list(CLIPS)
    manifest_path = out_dir/'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'schema_version': 1, 'videos': {}}
    meta = ROOT/'outputs/a2_scene/scene_meta.json'
    manifest.update({
        'trained_policy': True, 'deterministic_mean_action': True,
        'sampling': 'nearest recorded actual qpos after each 20 ms decision; no interpolation',
        'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
        'scene_meta_sha256': sha256(meta), 'rules_version': json.loads(meta.read_text())['runtime_config']['rules_version'],
        'checkpoints': {k: {'path': v, 'sha256': sha256(ROOT/v)} for k, v in CKPT.items()},
    })
    for name in names:
        a1, a2, goal = CLIPS[name]
        env = A2Duel(str(ROOT/'outputs/a2_scene'), A2Config(episode_s=10. if a2 is None else 30.))
        states, info = play(env, a1, a2, goal)
        row = render(env, name, states, info, a1, a2, goal, out_dir)
        row.update({'left_robot_a1': a1, 'right_robot_a2': a2 or 'static common guard', 'public_goal': goal,
                    'status': info['status'], 'outcome_for_a1': outcome(info, 'a1') if info['status'] != 'invalid'
                    else 'invalid', 'game_end_s': info['tick']/1000, 'entries': info.get('entries', [])[:3],
                    'fault': info.get('fault'), 'fouls': info.get('fouls')})
        manifest['videos'][name] = row
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str)+'\n')
        print(name, row['caption'], f"{row['video_duration_s']:.1f}s", flush=True)
        del env


if __name__ == '__main__':
    main()
