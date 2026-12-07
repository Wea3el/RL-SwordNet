"""Record videos of frozen A2 policies playing real games in the shared environment.

Separate steps, because the compute nodes have no system OpenGL:

  play    (compute node) runs each game through the evaluators' own game functions
          (``sim.a2_eval._episode`` for strike/duel games, ``sim.a2_defence.game`` for
          defence drills), so a clip is set up exactly like the games their numbers
          count: same physics option, governor, referee, seeds and action sampling.
          It saves the actual qpos after every 20 ms decision plus the referee result.
  render  (any machine with EGL) draws those recorded states (nearest recorded
          state, no interpolation, kinematics only) in the A1 video style: same
          camera, target-sphere colours and header/footer bars. The header names the
          physics and who plays which robot; the active public target is opaque,
          other regions faint. Outcome text is the referee's.
  summary stitches rendered clips into OUT_DIR/summary.mp4, a title card before each.
  reel    (EGL) cuts recorded games into one short showcase video from a storyboard
          file (see ``reel``): trimmed segments that keep policy, target, physics, the
          referee's outcome and the evaluation rate on screen, plus text cards.

Usage (from the repo root; tools/a2_record.sbatch runs the first three, or the reel):
  python -m tools.a2_record play OUT_DIR [CLIP ...]
  MUJOCO_GL=egl python -m tools.a2_record render OUT_DIR [CLIP ...]
  python -m tools.a2_record summary OUT_DIR [CLIP ...]
  MUJOCO_GL=egl python -m tools.a2_record reel STORYBOARD.json

CLIP is a built-in name (the v3 README clips in ``CLIPS``), ``@FILE`` (one CLIP per
line, '#' comments) or a spec written as one shell word:
  NAME,game=strike|duel|defend,goal=left|right|upper|free,policy=CKPT[,opponent=CKPT]
      [,contact=shared|c2][,slot=a1|a2][,seed=N][,stochastic=1][,seconds=S][,eval=JSON]
  strike   ``policy`` vs the static common guard (10 s, seed 12345: sim.a2_eval defaults)
  duel     ``policy`` vs the ``opponent`` policy (30 s)
  defend   defence drill: ``policy`` defends the public goal against the frozen
           ``opponent`` attacker, which samples its actions and is Blind (8 s, seed
           777: sim.a2_defence defaults); the defender uses its mean action
  contact  shared (default) = the shared rules; c2 = the blade-contact CANDIDATE
           (a2_env.CONTACT_C2, not the shared rules), labelled as such on screen
  slot     the robot ``policy`` plays (a1 = left robot, the default)
  stochastic=1  sample actions (strike/duel: both sides; defend: the defender too)
  eval     that evaluator's output for this policy. The clip's evaluation cell (same
           policy, goal and physics; slots and attackers pooled) is tallied into the
           manifest and shown with the result. Unless the spec fixes them, opponent,
           slot and seed are those of the first evaluation seed whose game ended the
           way most games of the cell did: a typical game, not a hand-picked one.
With no CLIP, play records the built-in clips; render and summary take every clip
recorded in OUT_DIR.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from functools import lru_cache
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
GAMES = {'strike': (10., 12345), 'duel': (30., 12345), 'defend': (8., 777)}    # game: (episode_s, first evaluator seed)
EVAL_SEED = 12345                            # sim.a2_eval rows do not store their seed: game i of a case used EVAL_SEED+i
KEYS = {'game', 'goal', 'policy', 'opponent', 'contact', 'slot', 'seed', 'stochastic', 'seconds', 'eval'}
STATIC = 'static common guard'
OTHER = {'a1': 'a2', 'a2': 'a1'}
PHYSICS = {'shared': 'shared rules', 'c2': 'C2 contact candidate, NOT the shared rules'}
# evaluation outcome classes in words: tools/a2_defence_report.py kinds (drills), referee outcomes (other games)
KIND = {'block': 'no hit, blade contact', 'miss': 'no hit, no contact', 'foulB': 'attacker foul after blade contact',
        'foulA': 'attacker foul without blade contact', 'hit': 'defender hit', 'ambig': 'ambiguous/double foul',
        'void': 'void', 'own': 'defender foul', 'hit_win': 'hit', 'hit_loss': 'hit by the opponent',
        'timeout': 'no hit', 'foul_win': 'opponent foul', 'foul_loss': 'own foul', 'invalid': 'void'}
W, H, FPS, SPEED = 640, 480, 25, .5          # 25 fps at half speed = one frame per 20 ms decision
MAX_SHOWN_S, HOLD_S, CARD_S = 6., 1.5, 5.
GIF_MAX, REEL_GIF_MAX = 1.2e6, 3e6           # previews stay near the v3 README ones (largest 1.09 MB)
DEFENDED = ('block', 'foulB', 'foulA', 'miss')    # drill classes counted as defended (tools/a2_defence_report.py)
BAR, GOLD, PALE, WARN, GREY = (15, 22, 30), (255, 215, 130), (185, 225, 250), (255, 140, 100), (150, 160, 170)
GOOD, BAD, MIXED = (150, 255, 160), (255, 150, 120), (255, 180, 120)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label(path):
    """On-screen name of a checkpoint: its README name, or run/stage/file of outputs/a2_runs/<run>/<stage>/[pool/]<file>.pt."""
    if path is None:
        return STATIC
    if path in CKPT.values():
        return next(k for k, v in CKPT.items() if v == path)
    parts = Path(path).parts
    return '/'.join((*parts[parts.index('a2_runs')+1:][:2], Path(path).stem)) if 'a2_runs' in parts else Path(path).stem


def short(name):
    """'main_v6b_s0/defend/u01590' -> 'v6b seed 0' (run version and seed); other names unchanged."""
    m = re.match(r'main_(\w+)_s(\d+)/', name)
    return f'{m[1]} seed {m[2]}' if m else name


# ------------------------------------------------------------------ clips
def expand(args):
    """'@FILE' -> the CLIPs listed in FILE."""
    out = []
    for a in args:
        lines = Path(a[1:]).read_text().splitlines() if a.startswith('@') else [a]
        out += [x.split('#')[0].strip() for x in lines if x.split('#')[0].strip()]
    return out


def parse(arg):
    """One CLIP argument -> clip dict (keys as in the module docstring)."""
    def need(ok, why):
        if not ok:
            raise SystemExit(f'Bad clip {arg!r}: {why} (see the docstring of tools/a2_record.py)')
    name, *pairs = arg.split(',')
    if pairs:
        need(all('=' in p for p in pairs), 'NAME,key=value,...')
        given = dict(p.split('=', 1) for p in pairs)
    else:
        need(name in CLIPS, f'not a built-in clip ({", ".join(CLIPS)}) and not a NAME,key=value,... spec')
        a1, a2, goal = CLIPS[name]
        given = {'game': 'duel' if a2 else 'strike', 'goal': goal or 'free', 'policy': CKPT[a1],
                 **({'opponent': CKPT[a2]} if a2 else {})}
    game = given.get('game')
    need(game in GAMES, 'game=strike|duel|defend')
    need(set(given) <= KEYS, f'unknown key {sorted(set(given)-KEYS)}')
    c = {'goal': 'free', 'policy': None, 'opponent': None, 'contact': 'shared', 'slot': 'a1', 'stochastic': '0',
         'seconds': GAMES[game][0], 'seed': GAMES[game][1], 'eval': None, **given}
    need(c['policy'], 'policy=CKPT')
    need(c['goal'] in ('left', 'right', 'upper', 'free') and c['contact'] in PHYSICS and c['slot'] in OTHER,
         'goal, contact or slot value')
    need(game != 'strike' or not c['opponent'], 'a strike is against the static guard: no opponent')
    need(game != 'duel' or c['opponent'], 'a duel needs opponent=CKPT')
    need(game != 'defend' or (c['goal'] != 'free' and (c['opponent'] or c['eval'])),
         'a drill needs a public goal and opponent=CKPT (or eval=JSON to take the attacker of a typical game)')
    c.update(name=name, spec=arg, seed=int(c['seed']), seconds=float(c['seconds']),
             stochastic=c['stochastic'] not in ('0', 'false'), fixed=[k for k in ('opponent', 'slot', 'seed') if k in given])
    return c


def recorded(out_dir):
    """Every clip played into ``out_dir``: built-in clips in README order, then the others by name."""
    names = [p.name[:-len('.game.json')] for p in out_dir.glob('*.game.json')]
    return sorted(names, key=lambda n: (list(CLIPS).index(n) if n in CLIPS else len(CLIPS), n))


def same_policy(a, b):
    """Same file, or two snapshots of one frozen actor and normalisation (a run's latest.pt and its pool copy)."""
    if a is None or b is None or os.path.realpath(a) == os.path.realpath(b):
        return (a is None) == (b is None)
    import torch
    x, y = (torch.load(p, weights_only=False) for p in (a, b))
    return (x['actor'].keys() == y['actor'].keys() and all(torch.equal(v, y['actor'][k]) for k, v in x['actor'].items())
            and all(np.array_equal(x['norm'][k], y['norm'][k]) for k in ('mean', 'std')))


def evaluation(c):
    """The evaluation cell of clip ``c``: every game of the same policy, public goal and physics in the
    evaluator output ``c['eval']`` (slots pooled; attackers pooled for drills, classes as in
    tools/a2_defence_report.py). Unless the spec fixes them, the clip's opponent, slot and seed become those of
    the first evaluation seed whose game ended the way most games of the cell did."""
    doc = json.loads(Path(c['eval']).read_text())
    real = lambda p: p and os.path.realpath(p)
    goal = None if c['goal'] == 'free' else c['goal']
    if c['game'] == 'defend':
        from tools.a2_defence_report import kind
        if doc['summary']['episode_s'] != c['seconds']:
            raise SystemExit(f"{c['eval']} used {doc['summary']['episode_s']} s drills, the clip {c['seconds']} s")
        rows = [dict(r, opponent=r['attacker'], kind=kind(r)) for r in doc['games']
                if real(r['defender']) == real(c['policy']) and r['goal'] == goal and r['attacker_mode'] == 'blind'
                and (r['physics'] == 'shared') == (c['contact'] == 'shared')]
        evaluated = c['policy']
    else:
        s, seen, rows = doc['summary'], Counter(), []
        evaluated = s['ckpt']
        if (s.get('physics', 'shared'), s['deterministic']) != (c['contact'], not c['stochastic']) \
                or not same_policy(evaluated, c['policy']):
            raise SystemExit(f"{c['eval']} evaluates another policy, physics or action mode than {c['spec']}")
        for r in doc['episodes']:
            case = (r['slot'], r['goal'], r['opponent'])
            if r['goal'] == goal and real(r['opponent']) == real(c['opponent']):
                rows.append(dict(r, kind=r['outcome'], seed=EVAL_SEED+seen[case]))
            seen[case] += 1
    if not rows:
        raise SystemExit(f"{c['eval']} has no game of the evaluation cell of {c['spec']}")
    tally = Counter(r['kind'] for r in rows)
    usual = tally.most_common(1)[0][0]
    fixed = lambda r: all(k not in c['fixed'] or (real(r[k]) == real(c[k]) if k == 'opponent' else r[k] == c[k])
                          for k in ('opponent', 'slot', 'seed'))
    mine = sorted(filter(fixed, rows), key=lambda r: r['seed'])          # stable: evaluation order within a seed
    row = next((r for r in mine if r['kind'] == usual), mine[0] if mine else None)
    if row:
        c.update(opponent=row['opponent'], slot=row['slot'], seed=row['seed'])
    elif c['game'] == 'defend' and not c['opponent']:
        raise SystemExit(f"{c['eval']} has no game matching {c['spec']}")
    versus = Counter(r['kind'] for r in rows if real(r['opponent']) == real(c['opponent']))
    return {'file': c['eval'], 'evaluated_checkpoint': evaluated,
            'cell': 'same policy, public goal and physics; both slots' + ', all attackers' * (c['game'] == 'defend'),
            'games': len(rows), 'outcomes': dict(tally.most_common()), 'most_common': usual,
            'games_vs_this_opponent': sum(versus.values()), 'outcomes_vs_this_opponent': dict(versus.most_common()),
            'row': row and {k: row[k] for k in ('opponent', 'slot', 'seed', 'kind', 'outcome', 'time_s')}}


# ------------------------------------------------------------------ play
def taped(game_fn, task):
    """Run an evaluator's own game function unchanged and keep the qpos after every 20 ms decision.
    A2Duel.reset/step are wrapped only to read the state; nothing in the game is altered."""
    from sim.a2_env import A2Duel
    tape, reset0, step0 = {}, A2Duel.reset, A2Duel.step

    def reset(env, *args, **kwargs):
        obs = reset0(env, *args, **kwargs)           # the evaluator's last reset starts the recorded game
        tape.update(env=env, time_s=[0.], qpos=[env.scene.data.qpos.copy()], info=None)
        return obs

    def step(env, actions):
        out = step0(env, actions)
        tape['time_s'].append(env.tick/1000)         # a void returns at the faulting tick
        tape['qpos'].append(env.scene.data.qpos.copy())
        tape['info'] = out[3]
        return out

    A2Duel.reset, A2Duel.step = reset, step
    try:
        return game_fn(task), tape
    finally:
        A2Duel.reset, A2Duel.step = reset0, step0


def play(out_dir, clips):
    import mujoco
    from sim.a2_train import outcome
    from sim.duel_scene import classify_contact
    from sim.triangle_task import REGIONS

    for c in clips:
        ev = evaluation(c) if c['eval'] else None
        name, slot, drill = c['name'], c['slot'], c['game'] == 'defend'
        goal = None if c['goal'] == 'free' else c['goal']
        cfg = {'scene': str(SCENE), 'episode_s': c['seconds'], 'contact': c['contact']}
        if drill:
            from sim.a2_defence import game as drill_game
            from tools.a2_defence_report import kind as drill_kind
            cfg.update(stochastic=c['stochastic'], blind=True)
            row, tape = taped(drill_game, (c['policy'], c['opponent'], slot, goal, c['seed'], cfg))
            kind = drill_kind(row)
        else:
            from sim.a2_eval import _episode
            cfg.update(exact=False, deterministic=not c['stochastic'])
            row, tape = taped(_episode, (c['policy'], c['opponent'], slot, goal, c['seed'], cfg))
            kind = row['outcome']
        env, info = tape['env'], tape['info']
        # which geoms touch in the referee's foul, read from the simulation state at the terminal tick
        m, d, fouls = env.scene.model, env.scene.data, {f[0] for f in info.get('fouls') or []}
        foul_contacts = sorted({tuple(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(i)) for i in (k.geom1, k.geom2))
                                for k in d.contact[:d.ncon]
                                if classify_contact(m, k, rules_version=env.rt['rules_version']) in fouls})
        np.savez_compressed(out_dir/f'{name}.states.npz', time_s=np.array(tape['time_s']), qpos=np.array(tape['qpos']))
        who = {slot: c['policy'], OTHER[slot]: c['opponent']}
        sampled = 'sampled' if c['stochastic'] else 'mean'
        game = {'left_robot_a1': label(who['a1']), 'right_robot_a2': label(who['a2']), 'public_goal': goal,
                'episode_s': c['seconds'], 'status': info['status'],
                'outcome_for_a1': outcome(info, 'a1') if info['status'] != 'invalid' else 'invalid',
                'game_end_s': info['tick']/1000, 'entries': info.get('entries', []),
                'fault': info.get('fault'), 'fouls': info.get('fouls'), 'foul_contacts': foul_contacts,
                'region_centers': {s: env.region_centers[s].tolist() for s in OTHER},
                'region_radius': float(env.region_radius), 'regions': list(REGIONS),
                'base_distance_m': float(env.base['a2'][0]),
                # the keys below and foul_contacts came with the clip specs (absent in media/a2_v3: see ``load``)
                'game': c['game'], 'contact': c['contact'], 'physics': env.physics_version, 'policy_slot': slot,
                'roles': {slot: 'defender' if drill else 'policy',
                          OTHER[slot]: 'attacker' if drill else 'policy' if c['opponent'] else 'static'},
                'actions': {slot: sampled, OTHER[slot]: 'sampled' if drill else sampled if c['opponent'] else 'static'},
                'seed': c['seed'], 'outcome': row['outcome'], 'kind': kind, 'winner': info.get('winner'),
                'weapon_contact_ticks': env.weapon_contact_ticks,
                'first_weapon_contact_s': (env.first_weapon_contact_tick or 0)/1000 or None,
                'checkpoints': {label(p): {'path': p, 'sha256': sha256(p)} for p in who.values() if p and Path(p).is_file()},
                'evaluator': 'sim.a2_defence.game' if drill else 'sim.a2_eval._episode', 'evaluator_row': row,
                'evaluation': ev, 'spec': c['spec']}
        if ev:
            ev.update(clip_outcome=kind, rate=f"{ev['outcomes'].get(kind, 0)}/{ev['games']}",
                      rate_vs_this_opponent=f"{ev['outcomes_vs_this_opponent'].get(kind, 0)}/{ev['games_vs_this_opponent']}",
                      typical=kind == ev['most_common'],
                      reproduces_evaluation_game=bool(ev['row']) and (ev['row']['kind'], ev['row']['time_s'])
                      == (kind, game['game_end_s']))
        (out_dir/f'{name}.game.json').write_text(json.dumps(game, indent=1, default=str))
        print(name, game['status'], game['outcome'], game['game_end_s'], game['fault'], *((
            f"| evaluation: {kind} in {ev['rate']} games, typical={ev['typical']},",
            f"same game as the evaluation row={ev['reproduces_evaluation_game']}") if ev else ()), flush=True)


# ---------------------------------------------------------------- render
def load(out_dir, name):
    g = json.loads((out_dir/f'{name}.game.json').read_text())
    return with_defaults(g)


def with_defaults(g):
    """Fill the keys that game.json files written before the clip specs (media/a2_v3) do not have:
    those are shared-physics games with the policy on a1 and mean actions."""
    strike = g['right_robot_a2'] == STATIC
    names = (g['left_robot_a1'], g['right_robot_a2'])
    old = {'game': 'strike' if strike else 'duel', 'contact': 'shared', 'policy_slot': 'a1',
           'roles': {'a1': 'policy', 'a2': 'static' if strike else 'policy'},
           'actions': {'a1': 'mean', 'a2': 'static' if strike else 'mean'}, 'outcome': g['outcome_for_a1'],
           'evaluation': None}
    if 'checkpoints' not in g:
        old['checkpoints'] = {k: {'path': CKPT[k], 'sha256': sha256(ROOT/CKPT[k])} for k in names if k in CKPT}
    return {**g, **{k: v for k, v in old.items() if k not in g}}


def describe(g, cut=None):
    """The referee's result in words, and a colour: good, bad or mixed for the labelled policy.
    ``cut`` replaces the note that a clip shows only the first MAX_SHOWN_S of a longer game."""
    t, res, drill, slot = g['game_end_s'], g['outcome'], g['game'] == 'defend', g['policy_slot']
    names = {'a1': g['left_robot_a1'], 'a2': g['right_robot_a2']}
    if cut is None:
        cut = f' (first {MAX_SHOWN_S:.0f} s shown)' if t > MAX_SHOWN_S else ''
    touch = g.get('first_weapon_contact_s')
    if res == 'invalid':
        why = ', '.join(g['fault'] or [])
        if 'excessive_proxy_penetration' in why:
            why = 'blades overlap > 5 mm (shared rule) - game voided'
        return f'VOID at {t:.2f} s: {why}', BAD
    if res in ('hit_win', 'hit_loss'):
        scorer = slot if res == 'hit_win' else OTHER[slot]
        tick, _, region = next(e for e in g['entries'] if e[1] == scorer and g['public_goal'] in (None, e[2]))
        at = f'the {region.upper()} target at {tick/1000:.2f} s'
        if drill:
            return f'HIT: the attacker enters {at}, blades ' + (f'touched from {touch:.2f} s' if touch
                                                               else 'never touched'), BAD
        if res == 'hit_win':
            return f"HIT: {'the policy' if g['roles'][OTHER[slot]] == 'static' else names[slot]} enters {at}", GOOD
        return f'HIT by {names[OTHER[slot]]} on {at}', BAD
    if res == 'timeout' and drill:
        if touch:
            return f'DEFENDED: no hit in the {g["episode_s"]:.0f} s drill, blades in contact from {touch:.2f} s{cut}', GOOD
        return f'NO HIT in the {g["episode_s"]:.0f} s drill, blades never touched: the attack missed{cut}', GOLD
    if res == 'timeout':
        return f'NO HIT in the {g["episode_s"]:.0f} s game{cut}', GOLD
    foul = g['fouls'][0][0] if g['fouls'] else ''
    if drill and res in ('foul_win', 'foul_loss'):
        def part(geom):                              # 'a2_shinai_blade_collision_77' -> 'attacker blade'
            owner, _, rest = geom.partition('_')
            rest = re.sub(r'(_collision|_proxy)?(_\d+)*$', '', rest).replace('shinai_', '').replace('_', ' ')
            return f"{g['roles'][owner]} {rest}" if owner in OTHER else geom
        pairs = g.get('foul_contacts')
        what = ' on '.join(sorted(map(part, pairs[0]))) if pairs else foul.replace('_', ' ')
        who = 'ATTACKER' if res == 'foul_win' else 'DEFENDER'
        return (f'{who} FOUL at {t:.2f} s: {what}, blades '
                + (f'touched from {touch:.2f} s' if touch else 'never touched')), MIXED
    return f'{res.upper().replace("_", " ")} at {t:.2f} s {foul}', MIXED


def texts(g):
    """Everything written on a clip (and on its title card), from the recorded game only."""
    drill, goal, ev = g['game'] == 'defend', g['public_goal'], g['evaluation']
    how = {'mean': 'trained, frozen, mean action', 'sampled': 'trained, frozen, sampled actions'}

    def robot(s):
        role, name = g['roles'][s], g['left_robot_a1' if s == 'a1' else 'right_robot_a2']
        if role == 'static':
            return name
        if role == 'attacker':
            return f'ATTACKER {name} (frozen, sampled actions, blind to the defender)'
        return f"{'DEFENDER ' if drill else ''}{name} ({how[g['actions'][s]]})"
    caption, colour = describe(g)
    task = f'public target: {goal.upper()}' if goal else 'free play: any region scores'
    me, foe = (g['left_robot_a1'], g['right_robot_a2'])[::1 if g['policy_slot'] == 'a1' else -1]
    headline = (f'{me} defends its {goal.upper()} target' if drill else f'{me} vs {foe}' if foe != STATIC else
                f"{me} strikes {f'the {goal.upper()} target' if goal else 'any target'} of the static guard")
    said = lambda k: KIND.get(k, k.replace('_', ' '))
    vs = ev and drill and f"{ev['rate_vs_this_opponent']} vs this attacker"
    return {'title': 'A2 DEFENCE DRILL' if drill else 'A2 POLICY GAME', 'headline': headline, 'physics': f"physics: {PHYSICS[g['contact']]}",
            'physics_colour': GOLD if g['contact'] == 'shared' else WARN,
            'left': f"left robot:  {robot('a1')}", 'right': f"right robot: {robot('a2')}",
            'task': task + ' (only the attacker can score)' * drill, 'caption': caption, 'colour': colour,
            'rate': ev and f"evaluation: \"{said(ev['clip_outcome'])}\" in {ev['rate']} games of this cell"
                    + (f' ({vs})' if vs else '') + ('' if ev['typical'] else ' - NOT the most common outcome'),
            'cell': ev and f"evaluation cell, {ev['games']} games: "
                    + ', '.join(f'{n} {said(k)}' for k, n in ev['outcomes'].items()),
            'cell_vs': vs and f"against this attacker, {ev['games_vs_this_opponent']} games: "
                       + ', '.join(f'{n} {said(k)}' for k, n in ev['outcomes_vs_this_opponent'].items())}


@lru_cache(None)
def font(size):
    import matplotlib
    from PIL import ImageFont
    return ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'), size)


def fit(dr, text, size, width=W-18):
    """The largest font up to ``size`` that keeps ``text`` inside the frame."""
    while size > 8 and dr.textlength(text, font=font(size)) > width:
        size -= 1
    return font(size)


def writer(path):
    import imageio.v2 as imageio
    return imageio.get_writer(str(path), fps=FPS, codec='libx264', quality=7, macro_block_size=1,
                              ffmpeg_params=['-threads', '2', '-movflags', '+faststart', '-pix_fmt', 'yuv420p'])


class Stage:
    """Draws recorded states in the A1 video style: fixed camera, and the target spheres on the robot that owns
    them for every robot that can score on them (the active public target opaque, other regions faint)."""
    def __init__(self):
        import mujoco
        from sim.a1_triangle_video import REGION_COLORS
        self.mujoco, self.colours = mujoco, REGION_COLORS
        self.m = mujoco.MjModel.from_binary_path(str(SCENE/'scene.mjb'))
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = W, H
        self.d = mujoco.MjData(self.m)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self.option.sitegroup[:] = 0
        self.renderer = mujoco.Renderer(self.m, height=H, width=W)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.renderer.close()

    def image(self, g, qpos):
        """Game ``g`` at the recorded state ``qpos`` as an RGB array (kinematics only)."""
        mujoco, renderer, goal = self.mujoco, self.renderer, g['public_goal']
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = [g['base_distance_m']/2, 0., .8]
        camera.azimuth, camera.elevation, camera.distance = 110, -18, 3.7
        self.d.qpos[:] = qpos
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        renderer.update_scene(self.d, camera=camera, scene_option=self.option)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        for attacker in (s for s in OTHER if g['roles'][s] in ('policy', 'attacker')):
            for r, centre in zip(g['regions'], g['region_centers'][attacker]):
                rgba = np.array(self.colours[r], dtype=np.float32)
                rgba[3] = .5 if goal == r else (.08 if goal else .2)
                k = renderer.scene.ngeom
                mujoco.mjv_initGeom(renderer.scene.geoms[k], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([g['region_radius'], 0., 0.]), np.asarray(centre, float),
                                    np.eye(3).reshape(-1), rgba)
                renderer.scene.ngeom += 1
        return renderer.render()


def preview(frames, gif, limit, tries=((.5, 2), (.5, 3), (.5, 4))):
    """GIF of ``frames``: the first (scale, frame step) of ``tries`` whose file is at most ``limit`` bytes, by
    default half size with every 2nd, 3rd or 4th frame. Returns that pair, or None if the last one is too large."""
    from PIL import Image
    for scale, step in tries:
        prev = [Image.fromarray(f).resize((round(W*scale), round(H*scale)), Image.LANCZOS) for f in frames[::step]]
        prev = [p.convert('P', palette=Image.ADAPTIVE, colors=96) for p in prev]
        prev[0].save(gif, save_all=True, append_images=prev[1:], duration=int(step*1000/FPS), loop=0, optimize=True)
        if gif.stat().st_size <= limit:
            return scale, step


def card(lines, centred=False):
    """A text frame. ``lines`` are (text, font size, colour), wrapped to the frame width."""
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (W, H), BAR)
    dr, rows = ImageDraw.Draw(img), []
    for words, size, colour in lines:
        line = ''
        for word in [*words.split(' '), None]:      # greedy wrap to the frame width
            longer = f'{line} {word}' if line else word
            if word is not None and dr.textlength(longer, font=font(size)) <= W-48:
                line = longer
                continue
            rows.append((line, size, colour))
            line = word
    y = (H-sum(int(size*1.5) for _, size, _ in rows))//2 if centred else 40
    for line, size, colour in rows:
        f = fit(dr, line, size, W-48)
        dr.text(((W-dr.textlength(line, font=f))/2 if centred else 24, y), line, font=f, fill=colour)
        y += int(size*1.5)
    return np.asarray(img)


def render(out_dir, names):
    from PIL import Image, ImageDraw

    manifest_path = out_dir/'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'schema_version': 1, 'videos': {}}
    meta = SCENE/'scene_meta.json'
    git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True, cwd=ROOT).stdout
    manifest.update({
        'trained_policy': True,
        'sampling': 'nearest recorded actual qpos after each 20 ms decision; no interpolation; drawing uses '
                    'kinematics only (mj_forward), the game itself ran with full physics',
        'git_head': git('rev-parse', 'HEAD').strip(),
        'git_uncommitted_sim_and_recorder': git('--no-optional-locks', 'status', '--porcelain', '--', 'sim',
                                                'tools/a2_record.py', 'tools/a2_defence_report.py').split('\n')[:-1],
        'scene_meta_sha256': sha256(meta),
        'rules_version': json.loads(meta.read_text())['runtime_config']['rules_version'],
    })
    manifest.setdefault('checkpoints', {})
    with Stage() as stage:
        for name in names:
            g = load(out_dir, name)
            st = np.load(out_dir/f'{name}.states.npz')
            times, qpos = st['time_s'], st['qpos']
            shown = min(g['game_end_s'], MAX_SHOWN_S)
            text = texts(g)
            frames = []
            for i in range(int(np.ceil(shown/SPEED*FPS))+1):
                t_sim = min(i*SPEED/FPS, shown)
                img = Image.fromarray(stage.image(g, qpos[int(np.argmin(np.abs(times-t_sim)))]))
                dr = ImageDraw.Draw(img)
                dr.rectangle((0, 0, W, 66), fill=BAR)
                head = f"{text['title']} | {text['physics']}"
                f = fit(dr, head, 15)
                dr.text((9, 5), f"{text['title']} | ", font=f, fill=GOLD)
                dr.text((9+dr.textlength(f"{text['title']} | ", font=f), 5), text['physics'], font=f,
                        fill=text['physics_colour'])
                dr.text((9, 26), text['left'], font=fit(dr, text['left'], 12), fill='white')
                dr.text((9, 44), text['right'], font=fit(dr, text['right'], 12), fill='white')
                dr.rectangle((0, H-58, W, H), fill=BAR)
                clock = f"{text['task']} | t = {t_sim:5.2f} s | {SPEED:g}x speed"
                up = 4 if text['rate'] else 0                   # room for the evaluation line under the result
                dr.text((9, H-53-up//2), clock, font=fit(dr, clock, 12), fill=PALE)
                if t_sim >= shown-1e-9:                         # final state: the referee's result
                    dr.text((9, H-34-up), text['caption'], font=fit(dr, text['caption'], 15), fill=text['colour'])
                    if text['rate']:
                        dr.text((9, H-17), text['rate'], font=fit(dr, text['rate'], 11), fill=PALE)
                else:
                    legend = 'Targets: blue LEFT | green RIGHT | orange UPPER | actual simulated states'
                    dr.text((9, H-34), legend, font=font(12), fill=PALE)
                frames.append(np.asarray(img))
            frames += [frames[-1]]*int(HOLD_S*FPS)
            mp4 = out_dir/f'{name}.mp4'
            with writer(mp4) as w:
                for f in frames:
                    w.append_data(f)
            gif = out_dir/f'{name}.gif'                       # small inline preview for the README
            preview(frames, gif, GIF_MAX)
            g.pop('region_centers')
            manifest['checkpoints'].update(g.pop('checkpoints'))
            manifest['videos'][name] = {**g, 'file': mp4.name, 'preview': gif.name, 'video_sha256': sha256(mp4),
                                        'fps': FPS, 'playback_speed': SPEED, 'frames': len(frames),
                                        'video_duration_s': round(len(frames)/FPS, 3), 'shown_game_s': shown,
                                        'caption': text['caption'],
                                        'states_sha256': sha256(out_dir/f'{name}.states.npz')}
            manifest['deterministic_mean_action'] = all(a != 'sampled' for v in manifest['videos'].values()
                                                        for a in v.get('actions', {}).values())
            manifest_path.write_text(json.dumps(manifest, indent=2, default=str)+'\n')
            print(name, text['caption'], f'{len(frames)/FPS:.1f}s', f'{mp4.stat().st_size/1e6:.2f}MB',
                  f'gif {gif.stat().st_size/1e6:.2f}MB', flush=True)


# --------------------------------------------------------------- summary
def summary(out_dir, names):
    """OUT_DIR/summary.mp4: the rendered clips in the given order, each after a title card (no GL needed)."""
    import imageio.v2 as imageio

    manifest_path = out_dir/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    mp4, total = out_dir/'summary.mp4', 0
    with writer(mp4) as w:
        for i, name in enumerate(names):
            g = with_defaults({'checkpoints': {}, **manifest['videos'][name]})
            text = texts(g)
            seed = f" (seed {g['seed']})" if 'seed' in g else ''
            lines = [(f'{i+1} / {len(names)}   {name}', 13, GREY), (text['title'], 15, GOLD),
                     (text['headline'], 20, 'white'), (text['physics'], 15, text['physics_colour']), ('', 8, GREY),
                     (text['left'], 13, 'white'), (text['right'], 13, 'white'), (text['task'], 13, PALE), ('', 8, GREY),
                     (f"this game{seed}: {text['caption']}", 15, text['colour']), ('', 8, GREY),
                     *((text[k], 13, PALE) for k in ('rate', 'cell', 'cell_vs') if text[k]),
                     *([(f"evaluation file: {g['evaluation']['file']}", 10, GREY)] if g['evaluation'] else [])]
            title = card(lines)
            for _ in range(int(CARD_S*FPS)):
                w.append_data(title)
            with imageio.get_reader(str(out_dir/g['file'])) as clip:
                for frame in clip:
                    w.append_data(frame)
                    total += 1
            total += int(CARD_S*FPS)
    manifest['summary'] = {'file': mp4.name, 'clips': list(names), 'title_card_s': CARD_S, 'fps': FPS, 'frames': total,
                           'video_duration_s': round(total/FPS, 3), 'video_sha256': sha256(mp4)}
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str)+'\n')
    print('summary', f'{total/FPS:.1f}s', f'{mp4.stat().st_size/1e6:.2f}MB', *names, flush=True)


# ------------------------------------------------------------------ reel
def numbers(eval_files, shown):
    """Closing-card lines computed from evaluator outputs only: strike hits per target summed over the listed
    sim.a2_eval files (consecutive files of one run version, action mode and physics are pooled over their seeds
    and both slots), then the defended share of the evaluation cell of every drill among the games ``shown`` and of
    all cells of those drill evaluations (every trained defender and target), so the choice of cells is visible."""
    groups, lines, sources = [], [], [str(Path(f).parent) for f in eval_files]
    for path in eval_files:
        s = json.loads(Path(path).read_text())['summary']
        version, _, seed = short(label(s['ckpt'])).partition(' seed ')
        key = (version, s['deterministic'], s.get('physics', 'shared'))
        if not groups or groups[-1][0] != key:
            groups.append((key, [], Counter(), Counter()))
        _, seeds, hits, games = groups[-1]
        seeds.append(seed)
        for case, tally in s['cases'].items():
            kind, _, target = case.split('|')[0].partition('/')
            if kind == 'strike' and target != 'free':
                hits[target] += tally.get('hit_win', 0)
                games[target] += sum(tally.values())
    tint = lambda physics: PALE if physics == 'shared' else WARN
    if groups:
        lines.append(('Targeted strike vs the static guard: hits / games per target', 14, GOLD))
    for (version, mean, physics), seeds, hits, games in groups:
        lines += [(f"{version} seed{'s' * (len(seeds) > 1)} {', '.join(seeds)}, "
                   f"{'mean action' if mean else 'sampled actions'}, {PHYSICS[physics]}", 12, tint(physics)),
                  ('     '.join(f'{t.upper()} {hits[t]}/{games[t]}' for t in hits), 16, 'white')]
    cells, whole = {}, {}
    for g in shown:
        if g['game'] == 'defend' and g['evaluation']:
            ev, me = g['evaluation'], g['left_robot_a1' if g['policy_slot'] == 'a1' else 'right_robot_a2']
            cells[me, g['public_goal'], g['contact']] = [
                (f"{short(me)} defends {g['public_goal'].upper()}, {PHYSICS[g['contact']]}", 12, tint(g['contact'])),
                (f"{sum(ev['outcomes'].get(k, 0) for k in DEFENDED)}/{ev['games']} defended"
                 f" ({ev['outcomes'].get('block', 0)} {KIND['block']})", 16, 'white')]
            sources.append(str(Path(ev['file']).parent))
            whole[ev['file'], g['contact']] = None
    for path, contact in whole:                      # every trained defender and target of that drill evaluation
        from tools.a2_defence_report import kind as drill_kind
        rows = [r for r in json.loads(Path(path).read_text())['games'] if r['defender'].endswith('.pt')
                and r['attacker_mode'] == 'blind' and (r['physics'] == 'shared') == (contact == 'shared')]
        whole[path, contact] = (
            f"all {len({(r['defender'], r['goal']) for r in rows})} cells of that evaluation "
            f"({len({r['defender'] for r in rows})} trained defenders x {len({r['goal'] for r in rows})} targets): "
            f"{sum(drill_kind(r) in DEFENDED for r in rows)}/{len(rows)} defended", 12, tint(contact))
    if cells:
        lines += [('', 8, GREY), ('Defence drills shown: defended / games of the cell', 14, GOLD),
                  *(line for cell in cells.values() for line in cell), *whole.values()]
    return [*lines, ('', 8, GREY), ('evaluation files: ' + ', '.join(dict.fromkeys(sources)), 10, GREY)]


def reel(storyboard):
    """One showcase video cut from recorded games. ``storyboard`` is a JSON file {"segments": [...]} (other keys are
    notes), paths relative to the working directory; the outputs take its name: NAME.mp4, NAME.manifest.json (source
    game, shown part and evaluation rate of every segment) and NAME.gif (three-quarter size, half size if needed) if
    that stays under REEL_GIF_MAX. Each segment has "seconds" of video and is one of
      {"card": [LINE, ...]}          centred text, the first line large
      {"clip": "DIR/CLIP"}           a game recorded by play (DIR/CLIP.game.json and .states.npz), shown from game
                                     time "from" (default 0) at "speed" (default SPEED; 1 = real time) and then
                                     held on its last state; an optional "tag" such as "BEFORE" leads the header
      {"numbers": [EVAL.json, ...]}  closing card computed from evaluator outputs (see ``numbers``)
    A game the referee ended (hit, foul, void) must reach that moment inside its segment; only a timeout may be
    cut short, and the frame then says which part is shown. Policy version and seed, both robots, public target,
    physics, speed, the referee's outcome and the evaluation rate stay on screen for the whole segment."""
    from PIL import Image, ImageDraw

    base = storyboard.with_suffix('')
    frames, record, shown = [], [], []
    with Stage() as stage:
        for seg in json.loads(storyboard.read_text())['segments']:
            n, at = round(seg['seconds']*FPS), len(frames)/FPS
            if 'clip' not in seg:
                if 'card' in seg:
                    lines = [(t, *((28, GOLD), (18, 'white'), (13, PALE))[min(i, 2)]) for i, t in enumerate(seg['card'])]
                else:
                    lines = [(seg.get('title', 'Frozen evaluation'), 24, GOLD), ('', 8, GREY),
                             *numbers(seg['numbers'], shown)]
                frames += [card(lines, centred='card' in seg)]*n
                record.append({'card': [t for t, _, _ in lines if t], 'video_s': [at, at+n/FPS]})
                continue
            g = with_defaults(json.loads(Path(seg['clip']+'.game.json').read_text()))
            st = np.load(seg['clip']+'.states.npz')
            speed, start, end = seg.get('speed', SPEED), seg.get('from', 0.), g['game_end_s']
            stop = min(start+(n-1)*speed/FPS, end)
            if g['status'] != 'timeout' and stop < end:
                raise SystemExit(f"{seg['clip']}: the referee's outcome at {end} s is not reached, "
                                 f"this segment needs {(end-start)/speed+1/FPS:.2f} s or more")
            text, ev, drill, goal = texts(g), g['evaluation'], g['game'] == 'defend', g['public_goal']
            caption, colour = describe(g, cut='')
            me, foe = (short(x) for x in (g['left_robot_a1'], g['right_robot_a2'])[::1 if g['policy_slot'] == 'a1' else -1])
            head = (f'{me} defends its {goal.upper()} target' if drill else f'{me} vs {foe}' if foe != STATIC else
                    f"{me} strikes {f'the {goal.upper()} target' if goal else 'any target'}")
            tag = f"{seg['tag']}: " if seg.get('tag') else ''
            pace = 'real time' if speed == 1 else f'{speed:g}x speed'
            part = '' if stop >= end else f' | game time {start:g}-{stop:g} s of {end:g} s shown'
            rate = text['rate']
            if rate and drill:
                rate = (f"evaluation: defended in {sum(ev['outcomes'].get(k, 0) for k in DEFENDED)}/{ev['games']} games"
                        f" of this cell; {rate.split(': ', 1)[1].replace(' games of this cell', '')}")
            for i in range(n):
                t = min(start+i*speed/FPS, end)
                img = Image.fromarray(stage.image(g, st['qpos'][int(np.argmin(np.abs(st['time_s']-t)))]))
                dr = ImageDraw.Draw(img)
                dr.rectangle((0, 0, W, 74), fill=BAR)
                f = fit(dr, tag+head, 16)
                dr.text((9, 4), tag, font=f, fill=GOLD)
                dr.text((9+dr.textlength(tag, font=f), 4), head, font=f, fill='white')
                dr.text((9, 26), text['physics'], font=fit(dr, text['physics'], 12), fill=text['physics_colour'])
                dr.text((9, 43), text['left'], font=fit(dr, text['left'], 11), fill=PALE)
                dr.text((9, 57), text['right'], font=fit(dr, text['right'], 11), fill=PALE)
                dr.rectangle((0, H-58, W, H), fill=BAR)
                clock = f"{text['task']} | t = {t:5.2f} s | {pace}{part}"
                dr.text((9, H-55), clock, font=fit(dr, clock, 12), fill=PALE)
                reached = g['status'] == 'timeout' or t >= end-1e-9     # dim until the referee's moment is on screen
                dr.text((9, H-38), caption, font=fit(dr, caption, 15), fill=colour if reached else GREY)
                if rate:
                    dr.text((9, H-17), rate, font=fit(dr, rate, 11), fill=PALE)
                frames.append(np.asarray(img))
            shown.append(g)
            record.append({'clip': seg['clip'], 'tag': seg.get('tag'), 'video_s': [at, at+n/FPS], 'speed': speed,
                           'game_time_shown_s': [start, round(stop, 3)], 'game_end_s': end,
                           'hold_on_last_state_s': round(max(0., (n-1)/FPS-(end-start)/speed), 2), 'headline': tag+head,
                           'caption': caption, 'evaluation_on_screen': rate,
                           'states_sha256': sha256(seg['clip']+'.states.npz'),
                           **{k: g.get(k) for k in ('left_robot_a1', 'right_robot_a2', 'policy_slot', 'roles', 'actions',
                                                    'public_goal', 'contact', 'physics', 'seed', 'status', 'outcome',
                                                    'kind', 'checkpoints', 'evaluation')}})
    mp4, gif = Path(f'{base}.mp4'), Path(f'{base}.gif')
    with writer(mp4) as w:
        for f in frames:
            w.append_data(f)
    made = preview(frames, gif, REEL_GIF_MAX, ((.75, 3), (.75, 4), (.5, 2), (.5, 3), (.5, 4)))
    if not made:
        gif.unlink()                                 # no preview rather than one over the size limit
    git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True, cwd=ROOT).stdout
    Path(f'{base}.manifest.json').write_text(json.dumps({
        'file': mp4.name, 'preview': made and {'file': gif.name, 'width': round(W*made[0]), 'fps': FPS/made[1]},
        'storyboard': storyboard.name, 'fps': FPS,
        'frames': len(frames), 'video_duration_s': round(len(frames)/FPS, 3), 'video_sha256': sha256(mp4),
        'sampling': 'nearest recorded actual qpos after each 20 ms decision; kinematics-only drawing of real games',
        'git_head': git('rev-parse', 'HEAD').strip(), 'segments': record}, indent=2, default=str)+'\n')
    print('reel', mp4, f'{len(frames)/FPS:.1f}s', f'{mp4.stat().st_size/1e6:.2f}MB',
          f'gif {gif.stat().st_size/1e6:.2f}MB {made}' if made else f'no gif (over {REEL_GIF_MAX/1e6:g} MB)', flush=True)


def main(argv):
    if argv[0] == 'reel':
        return reel(Path(argv[1]))
    cmd, out = argv[0], Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    args = expand(argv[2:])
    if cmd == 'play':
        play(out, [parse(a) for a in args or CLIPS])
    else:
        {'render': render, 'summary': summary}[cmd](out, [a.split(',')[0] for a in args] or recorded(out))


if __name__ == '__main__':
    main(sys.argv[1:])
