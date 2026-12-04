"""Record videos of frozen A2 policies playing real games in the shared environment.

Two steps, because the compute nodes have no OpenGL:

  play   (compute node) runs each game in ``A2Duel`` (same physics, governor and
         referee as training/evaluation) with the frozen policies' mean actions
         and saves the actual qpos after every 20 ms decision plus the referee
         result.
  render (any machine with EGL) draws those recorded states (nearest recorded
         state, no interpolation, kinematics only) in the A1 video style: same
         camera, target-sphere colours and header/footer bars. The active public
         target is opaque, other regions faint. Outcome text is the referee's.

Usage: python -m tools.a2_record play   OUT_DIR [clip ...]
       MUJOCO_GL=egl python -m tools.a2_record render OUT_DIR [clip ...]
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT/'outputs/a2_scene'
CKPT = {
    'v3 seed 0': 'checkpoints/a2_v3/a2_v3_s0_u05290.pt',
    'v3 seed 1': 'checkpoints/a2_v3/a2_v3_s1_u05130.pt',
    'v3 seed 2': 'checkpoints/a2_v3/a2_v3_s2_u05790.pt',
}
# name: (policy on a1 = left robot, policy on a2 or None = static common guard, public goal or None)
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


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ play
def play(out_dir, names):
    import torch
    from sim.a2_env import SLOTS, A2Config, A2Duel
    from sim.a2_train import Policy, outcome
    from sim.triangle_task import REGIONS

    def load(name):
        s = torch.load(ROOT/CKPT[name], weights_only=False)
        return Policy(s['actor'], s['norm'])

    envs = {}
    for name in names:
        a1, a2, goal = CLIPS[name]
        episode_s = 10. if a2 is None else 30.
        if episode_s not in envs:
            envs[episode_s] = A2Duel(str(SCENE), A2Config(episode_s=episode_s))
        env = envs[episode_s]
        pol = {'a1': load(a1), 'a2': load(a2) if a2 else None}
        rng = np.random.default_rng(0)
        obs, d = env.reset(goal), env.scene.data
        times, qpos, done = [0.], [d.qpos.copy()], False
        while not done:
            acts = {s: (pol[s].act(obs[s], rng, True)[0] if pol[s] else np.zeros(7, np.float32)) for s in SLOTS}
            obs, _, done, info = env.step(acts)
            times.append(env.tick/1000)              # a void returns at the faulting tick
            qpos.append(d.qpos.copy())
        np.savez_compressed(out_dir/f'{name}.states.npz', time_s=np.array(times), qpos=np.array(qpos))
        game = {'left_robot_a1': a1, 'right_robot_a2': a2 or 'static common guard', 'public_goal': goal,
                'episode_s': episode_s, 'status': info['status'],
                'outcome_for_a1': outcome(info, 'a1') if info['status'] != 'invalid' else 'invalid',
                'game_end_s': info['tick']/1000, 'entries': info.get('entries', [])[:3],
                'fault': info.get('fault'), 'fouls': info.get('fouls'),
                'region_centers': {s: env.region_centers[s].tolist() for s in SLOTS},
                'region_radius': float(env.region_radius), 'regions': list(REGIONS),
                'base_distance_m': float(env.base['a2'][0])}
        (out_dir/f'{name}.game.json').write_text(json.dumps(game, indent=1, default=str))
        print(name, game['status'], game['outcome_for_a1'], game['game_end_s'], game['fault'], flush=True)


# ---------------------------------------------------------------- render
def describe(g):
    t, a1, a2 = g['game_end_s'], g['left_robot_a1'], g['right_robot_a2']
    first = g['entries'][0] if g['entries'] else None
    res = g['outcome_for_a1']
    if g['status'] == 'invalid':
        why = ', '.join(g['fault'] or [])
        if 'excessive_proxy_penetration' in why:
            why = 'blades overlap > 5 mm (shared rule) - game voided'
        return f'VOID at {t:.2f} s: {why}', (255, 150, 120)
    if res == 'hit_win':
        who = 'the policy' if a2 == 'static common guard' else a1
        return f'HIT: {who} enters the {first[2].upper()} target at {first[0]/1000:.2f} s', (150, 255, 160)
    if res == 'hit_loss':
        return f'HIT by {a2} on the {first[2].upper()} target at {first[0]/1000:.2f} s', (150, 255, 160)
    if res == 'timeout':
        return f'NO HIT in the {g["episode_s"]:.0f} s game (first {MAX_SHOWN_S:.0f} s shown)', (255, 215, 130)
    kind = g['fouls'][0][0] if g['fouls'] else ''
    return f'{res.upper().replace("_", " ")} at {t:.2f} s {kind}', (255, 180, 120)


def render(out_dir, names):
    import imageio.v2 as imageio
    import matplotlib
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    from sim.a1_triangle_video import REGION_COLORS

    font_path = Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'
    font, small = ImageFont.truetype(str(font_path), 15), ImageFont.truetype(str(font_path), 12)
    m = mujoco.MjModel.from_binary_path(str(SCENE/'scene.mjb'))
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    rd = mujoco.MjData(m)
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    option.sitegroup[:] = 0
    manifest_path = out_dir/'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'schema_version': 1, 'videos': {}}
    meta = SCENE/'scene_meta.json'
    manifest.update({
        'trained_policy': True, 'deterministic_mean_action': True,
        'sampling': 'nearest recorded actual qpos after each 20 ms decision; no interpolation; drawing uses '
                    'kinematics only (mj_forward), the game itself ran with full physics',
        'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
        'scene_meta_sha256': sha256(meta),
        'rules_version': json.loads(meta.read_text())['runtime_config']['rules_version'],
        'checkpoints': {k: {'path': v, 'sha256': sha256(ROOT/v)} for k, v in CKPT.items()},
    })
    with mujoco.Renderer(m, height=H, width=W) as renderer:
        for name in names:
            g = json.loads((out_dir/f'{name}.game.json').read_text())
            st = np.load(out_dir/f'{name}.states.npz')
            times, qpos = st['time_s'], st['qpos']
            camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(camera)
            camera.lookat[:] = [g['base_distance_m']/2, 0., .8]
            camera.azimuth, camera.elevation, camera.distance = 110, -18, 3.7
            shown = min(g['game_end_s'], MAX_SHOWN_S)
            caption, colour = describe(g)
            goal, strike = g['public_goal'], g['right_robot_a2'] == 'static common guard'
            right = g['right_robot_a2'] if strike else f"{g['right_robot_a2']} (trained, frozen, mean action)"
            task = f'public target: {goal.upper()}' if goal else 'free play: any region scores'
            frames = []
            for i in range(int(np.ceil(shown/SPEED*FPS))+1):
                t_sim = min(i*SPEED/FPS, shown)
                rd.qpos[:] = qpos[int(np.argmin(np.abs(times-t_sim)))]
                rd.qvel[:] = 0
                mujoco.mj_forward(m, rd)
                renderer.update_scene(rd, camera=camera, scene_option=option)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                # Regions are drawn on the robot that owns them; a1 attacks a2's regions.
                for attacker in (('a1',) if strike else ('a1', 'a2')):
                    for r, centre in zip(g['regions'], g['region_centers'][attacker]):
                        rgba = np.array(REGION_COLORS[r], dtype=np.float32)
                        rgba[3] = .5 if goal == r else (.08 if goal else .2)
                        k = renderer.scene.ngeom
                        mujoco.mjv_initGeom(renderer.scene.geoms[k], mujoco.mjtGeom.mjGEOM_SPHERE,
                                            np.array([g['region_radius'], 0., 0.]), np.asarray(centre, float),
                                            np.eye(3).reshape(-1), rgba)
                        renderer.scene.ngeom += 1
                img = Image.fromarray(renderer.render())
                dr = ImageDraw.Draw(img)
                dr.rectangle((0, 0, W, 66), fill=(15, 22, 30))
                dr.text((9, 5), 'A2 POLICY GAME | actual simulated states | shared physics & referee', font=font,
                        fill=(255, 215, 130))
                dr.text((9, 26), f"left robot:  {g['left_robot_a1']} (trained, frozen, mean action)", font=small,
                        fill='white')
                dr.text((9, 44), f'right robot: {right}', font=small, fill='white')
                dr.rectangle((0, H-58, W, H), fill=(15, 22, 30))
                dr.text((9, H-53), f'{task} | t = {t_sim:5.2f} s | {SPEED:g}x speed', font=small,
                        fill=(185, 225, 250))
                if t_sim >= shown-1e-9:                         # final state: the referee's result
                    dr.text((9, H-34), caption, font=font, fill=colour)
                else:
                    dr.text((9, H-34), 'Targets: blue LEFT | green RIGHT | orange UPPER', font=small,
                            fill=(185, 225, 250))
                frames.append(np.asarray(img))
            frames += [frames[-1]]*int(HOLD_S*FPS)
            mp4 = out_dir/f'{name}.mp4'
            with imageio.get_writer(str(mp4), fps=FPS, codec='libx264', quality=7, macro_block_size=1,
                                    ffmpeg_params=['-threads', '2', '-movflags', '+faststart',
                                                   '-pix_fmt', 'yuv420p']) as w:
                for f in frames:
                    w.append_data(f)
            gif = out_dir/f'{name}.gif'                       # small inline preview for the README
            prev = [Image.fromarray(f).resize((W//2, H//2), Image.LANCZOS) for f in frames[::2]]
            prev = [p.convert('P', palette=Image.ADAPTIVE, colors=96) for p in prev]
            prev[0].save(gif, save_all=True, append_images=prev[1:], duration=int(2000/FPS), loop=0, optimize=True)
            g.pop('region_centers')
            manifest['videos'][name] = {**g, 'file': mp4.name, 'preview': gif.name, 'video_sha256': sha256(mp4),
                                        'fps': FPS, 'playback_speed': SPEED, 'frames': len(frames),
                                        'video_duration_s': round(len(frames)/FPS, 3), 'shown_game_s': shown,
                                        'caption': caption,
                                        'states_sha256': sha256(out_dir/f'{name}.states.npz')}
            manifest_path.write_text(json.dumps(manifest, indent=2, default=str)+'\n')
            print(name, caption, f'{len(frames)/FPS:.1f}s', f'{mp4.stat().st_size/1e6:.2f}MB',
                  f'gif {gif.stat().st_size/1e6:.2f}MB', flush=True)


if __name__ == '__main__':
    cmd, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[3:] or list(CLIPS)
    {'play': play, 'render': render}[cmd](out, names)
