# RL-SwordNet — A1 motion-library baseline

> **Branch `a2` (December 2026):** adds trained A2 continuous-control policies, game videos and evaluation results; see [A2 policies: training results](#a2-policies-training-results) for v3 and **[docs/a2_updates.md](docs/a2_updates.md) for the latest status** (defence training, the restored targeted strike, newer videos). The A1 release notes after that section are unchanged apart from two status lines in "Remaining integration gates".

Two original-size, floor-fixed, seven-joint robot arms with 1.080 m shinai. **A1 will learn to select and time finite continuous skills; A2 will learn continuous joint-target increments.** Each family trains by self-play before frozen cross-play under the same physics, observations and rules.

**Release status — 25 November 2026:** current motion materials, scoped validation evidence, a named-edge development adapter and training strategy. **Not a trained policy and not a new-bank PPO training release.** The retained five-action trainer is incompatible with this bank. Do not start unattended training from its historical commands.

中文完整说明：[A1 首版动作包、评分与训练策略](docs/a1_release_zh.md)。

## A2 policies: training results

**Status, 4 December 2026:** three PPO seeds of A2 were trained under the current shared rules (`whole_blade_first_touch_v2`, unchanged). The frozen final policies are in [`checkpoints/a2_v3/`](checkpoints/a2_v3/).

- **Strikes:** seeds 0 and 2 hit the left target reliably and seed 0 hits the upper target in most games. No seed hits the right target any more.
- **Defence:** none has been shown.
- **Voided games:** the shared 5 mm blade-penetration rule voids **57–74% of games between different trained policies**.

This is a training baseline, not a passed Plan 2 ability gate. A1-vs-A2 cross-play has not been run.

### Setup

- **Action:** a 7-D joint-target increment every 20 ms, applied through a bounded command governor (2 rad/s, a 0.10 rad tracking leash, joint-limit margins of 5° and 1° on J1 and J5). Both families share these: 10 ms position control, MuJoCo physics (RK4, 1 ms), torque caps, the referee, and the 83-value observation. See [`sim/a2_env.py`](sim/a2_env.py).
- **Reward:** the referee's outcome only.
  - A first legal hit or a unilateral foul scores ±1.
  - A double foul scores −1/−1.
  - A timeout or double touch scores 0.

  Two training-only terms do not affect evaluation ([`sim/a2_train.py`](sim/a2_train.py)):
  - during strike practice, a distance term of 0.8 per metre of progress toward the active target, faded out over the first 150 duel updates;
  - −1 for both sides when a numerical fault voids a game (`--void-reward -1`).
- **Stage 1, strike practice:**
  - The opponent is the static common guard.
  - The public target is drawn from left/right/upper/upper; 25% of games are free play.
  - Each seed ran 21–34 M env steps. Seeds 0 and 1 continued the v1 strike policies; seed 2 started from scratch.
  - **At the end of stage 1, all three seeds hit every target 20/20 in both slots** (mean action).
- **Stage 2, duel ("v3"):**
  - It starts from the stage-1 policies, and games last 30 s.
  - Opponents are drawn as follows:

    | Share | Opponent |
    | --- | --- |
    | 30% | the current weights |
    | 20% | the seed's own snapshot pool |
    | 40% | a league of all v2 snapshots (strike and duel stages) |
    | 10% | the static guard |
  - Half the games have a public target.
  - The exploration floor is log σ ≥ −1.9 (σ ≈ 0.15).
  - Each seed ran 41–47 M env steps as eight 5.6 h CPU jobs. Training finished on 2 December 2026 with no crashes or NaN events.
- **Launch error:** the plan also put the other v3 seeds' live pools in the league. A quoting error in the launch command passed those paths as escaped globs that matched nothing, so **the v3 seeds never played each other during training.** In the evaluation below, games between v3 seeds are against unseen opponents.

![A2 v3 duel-stage training curves](media/a2_v3/training_curves.png)

In training games against mixed opponents, 10–40% of games are voided. Every seed's right-target hit rate falls to 0–20% during the duel stage.

### Videos: how the policies strike now

Each video replays the real simulated states of a frozen policy (mean action) at 0.5× speed. The policy controls the left robot, and the footer shows the referee's result. Click a GIF preview to open the MP4. Recorded states, results and SHA-256 hashes are in [`media/a2_v3/manifest.json`](media/a2_v3/manifest.json).

| | |
| --- | --- |
| [![Seed 2, left target](media/a2_v3/s2_strike_left.gif)](media/a2_v3/s2_strike_left.mp4)<br>**Seed 2, LEFT target:** hit at 1.06 s | [![Seed 0, upper target](media/a2_v3/s0_strike_upper.gif)](media/a2_v3/s0_strike_upper.mp4)<br>**Seed 0, UPPER target:** hit at 1.60 s |
| [![Seed 0, left target](media/a2_v3/s0_strike_left.gif)](media/a2_v3/s0_strike_left.mp4)<br>**Seed 0, LEFT target:** hit, but only at 5.19 s | [![Seed 2, upper target](media/a2_v3/s2_strike_upper.gif)](media/a2_v3/s2_strike_upper.mp4)<br>**Seed 2, UPPER target:** no hit in 10 s |
| [![Seed 2, right target](media/a2_v3/s2_strike_right.gif)](media/a2_v3/s2_strike_right.mp4)<br>**Seed 2, RIGHT target:** no hit in 10 s | [![Seed 0, right target](media/a2_v3/s0_strike_right.gif)](media/a2_v3/s0_strike_right.mp4)<br>**Seed 0, RIGHT target:** no hit in 10 s |
| [![Seed 2 vs seed 1](media/a2_v3/duel_s2_vs_s1.gif)](media/a2_v3/duel_s2_vs_s1.mp4)<br>**Duel, seed 2 vs seed 1 (free play):** seed 2 hits LEFT at 0.85 s | [![Seed 0 vs seed 2](media/a2_v3/duel_s0_vs_s2.gif)](media/a2_v3/duel_s0_vs_s2.mp4)<br>**Duel, seed 0 vs seed 2 (free play):** blades clash; game voided at 0.51 s |

In the strike clips the right robot holds the static common guard. Games that time out show their first 6 s.

### Frozen evaluation

Actions are sampled as in training. Each case runs 20 games in each slot, so every cell below counts 40 games. Per-game results are in [`results/a2_v3/`](results/a2_v3/).

**Targeted strikes against the static guard (hits out of 40).** The gate is ≥ 16/20 in each slot.

| Policy | Free play | Left | Upper | Right |
| --- | --- | --- | --- | --- |
| Stage-1 start, each seed (mean action) | 40 | 40 | 40 | 40 |
| v3 seed 0 | 40 | 38 | 29 (mean action: 40) | 0 |
| v3 seed 1 | 38 | 0 | 0 | 0 |
| v3 seed 2 | 40 | 40 | 12 (mean action: 0) | 0 |

**Cross-play in free play: wins–losses–voided games out of 40, from the row policy's view.** Wins and losses include foul decisions. Double fouls and ambiguous fouls are left out, so a cell can sum to less than 40.

| | v3 s0 | v3 s1 | v3 s2 | v2 s0 | v2 s1 | v2 s2 | Voided |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3 seed 0 | — | 2–0–38 | 0–0–40 | 0–0–40 | 0–13–27 | 3–21–3 | 74% |
| v3 seed 1 | 0–2–38 | — | 1–27–12 | 0–30–3 | 8–5–23 | 0–0–39 | 57% |
| v3 seed 2 | 0–0–40 | 27–1–12 | — | 0–0–40 | 12–13–15 | 25–0–15 | 61% |

Each v3 seed beats its own stage-1 starting policy in 33–37 of 40 games.

### What this shows

- **Duel training made the policies stronger in free play but lost targeted strikes.**
  - v2 lost every targeted strike. v3 kept half of its duel games targeted, which preserved the left target and, for seed 0, the upper target.
  - Every seed lost the right target it had after stage 1.
  - Seed 1 collapsed to a single free-play attack.
- **Seed 2 is the strongest.** It beats v3 seed 1 27–1 and v2 seed 2 25–0, but every game against v3 seed 0 or v2 seed 0 is voided.
- **Voids are the main blocker, and they come from the shared physics, not from training.**
  - All contacts use MuJoCo's default soft contact (`solref=(0.02,1)`).
  - When blades meet at more than about 1 m/s, they sink past the 5 mm penetration limit within 2–4 ms, and the whole game is voided.
  - Plan 2 defines blade-on-blade contact as legal and neutral, yet under this physics a fast parry voids the game. Defence therefore earns nothing and cannot be learned.
- **Candidate fix (diagnostic only, rules unchanged):**
  - On a copy of the scene, stiffening only the blade and guard contacts (`solref=(0.003,1)`) cut voids in clash-prone games from 80% to 3%. A1 attack replays were unchanged.
  - Proposal for a team decision: [`docs/a2_blade_contact_proposal_zh.md`](docs/a2_blade_contact_proposal_zh.md). Data: [`results/a2_contact/`](results/a2_contact/).
  - Adopting it means a new rules version and retraining.
- **Not done yet:** frozen A1-vs-A2 cross-play, held-out and defence tests, and a passed right-target gate.

### Files and reproduction

| Path | Contents |
| --- | --- |
| `checkpoints/a2_v3/a2_v3_s{0,1,2}_u*.pt` | Final policies, identical to the evaluated snapshots. SHA-256 values are in the video manifest. |
| `results/a2_v3/eval_{stochastic,deterministic}_s*.json` | Frozen evaluation: summary plus every game. `eval_checkpoints.txt` lists the snapshots used. |
| `results/a2_v3/strike_start_gate_v2_s*.json` | Stage-1 gate evaluations of the v3 starting policies. |
| `results/a2_contact/study_v{1,2}.json` | Contact-stiffness study (diagnostic; rules unchanged). |
| `media/a2_v3/` | MP4 videos, GIF previews, recorded states (`*.states.npz`), referee results (`*.game.json`), `manifest.json`, training curves. |

Requirements: `requirements.txt` plus PyTorch (`torch==2.7.0`, as in `requirements-a1.txt`).

```bash
python -m sim.a2_env compile                     # build the shared scene in outputs/a2_scene
# Training runs as chained 6 h CPU jobs; see the header of tools/a2_chain.sbatch and
# `python -m sim.a2_train --help`. Pass --league globs quoted and unescaped.
python -m sim.a2_eval --ckpt checkpoints/a2_v3/a2_v3_s2_u05790.pt --stochastic \
    --opponents checkpoints/a2_v3/a2_v3_s0_u05290.pt checkpoints/a2_v3/a2_v3_s1_u05130.pt --out eval.json
python -m tools.a2_record play media/a2_v3                    # replay the eight games (CPU only)
MUJOCO_GL=egl python -m tools.a2_record render media/a2_v3    # draw them (needs EGL)
python -m tools.a2_plot_training media/a2_v3/training_curves.png   # needs the local run logs
```

Training logs (`outputs/a2_runs/`, about 7 MB per seed) and the full snapshot pools are not committed.

## Included motion materials

| Family | Materials | Coverage claim |
| --- | --- | --- |
| Attack | Left/right downward cuts, left/right rising cuts, central downward cut, one thrust | Six distinct attack families, not three copies of one poke |
| Defence | Left, right and high guard families; six incoming-attack-specific variants | A matched full-window defence case for each of the six selected attacks |
| Preparation/recovery | Explicit guard nodes, transfers and selected interception/unloading stages | Exact-node command continuity; dynamic scope varies by edge |

The merged catalog has **34 edges, 13 named nodes (12 distinct joint poses)**. It contains **18 transfer candidates**: graph connectivity does not certify all transfers under attack. The named adapter keeps wait and every edge distinct; it does not select using an opponent's action label or silently create a bridge.

The result is **6/6 selected, matched single-attack defence cases**, not a 100% success rate against arbitrary attacks. The package index contains those nominal cases. Additional local evidence covers particular timing offsets, swapped slots, repeated rounds and an observed right-parry sequence; see [the separate scope index](docs/a1_validation_scope.json). Raw extension traces are not bundled.

Known weakness: a fast left downward-cut → immediate reverse rising-cut sequence can beat the current defence. An attempted replacement makes contact earlier but still concedes a hit at about 7.651 s. This failure is retained; the failed replacement is not a usable skill. The first release does not require every combination to be defensible.

Materials and fingerprints: [`assets/a1_pose_bank_v1/`](assets/a1_pose_bank_v1/). Large raw native traces remain local; packaged summaries/hashes are not a substitute for those raw files.

## Inspect the package

Use Python 3.11+; the development machine uses Python 3.13 and MuJoCo 3.4. Package verification needs NumPy and MuJoCo; rendering also needs Pillow and ffmpeg. Dependency ranges are not a reproducibility lockfile.

```bash
git clone --branch A1 --single-branch https://github.com/Wea3el/RL-SwordNet.git
cd RL-SwordNet
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m sim.a1_release inspect
python -m unittest tests.test_a1_release tests.test_a1_variant_bank \
  tests.test_joint_constraints tests.test_blade_geometry tests.test_triangle_task -q
```

On Windows use `.venv\Scripts\activate`. Inspection verifies packaged bytes, reference curves, exact endpoints and the confirmed limits; **it does not run a native duel or prove tactical performance**. New actor checkpoints must bind the catalog/order, controller, physical model, observation and referee identities. Old five-action weights cannot be relabelled or reused as the new actor.

To run one **fixed scheduled physics diagnostic**, rather than a trained policy, use fresh directories:

```bash
python -m sim.a1_release_case --case parry_right_descending \
  --variant baseline --output outputs/a1_repro_right_baseline
python -m sim.a1_release_case --case parry_right_descending \
  --variant defended --output outputs/a1_repro_right_defended
```

Each preserves the full packaged 16-second window and then audits all three target regions. A completed run or a sword contact is not automatic defence admission; compare the matched baseline, actual contact and full-window entries. The CLI refuses existing output directories and mismatched frozen inputs.

Release checks: 974-test full regression passed (2 external-data skips), followed by 36 final package/case-runner checks. A fresh packaged right-down defence ran all 16 s with valid three-region audit and zero entries. Exact scope and file fingerprints are in [the release verification record](docs/a1_release_verification.json); this extra smoke test is not a trained-policy evaluation or a new matched-pair certificate.

## Actual-state video examples

These are replayed native MuJoCo states, **not RL policy demonstrations**. The left example is a complete two-round record; the right example is a labelled excerpt from a complete 16-second trial. The source timestamps and hashes are in [`media/a1_v1/manifest.json`](media/a1_v1/manifest.json).

- [Left defence, recovery and second round (24 s)](media/a1_v1/left_two_rounds.mp4)
- [Right observed interception and staged recovery (10 s excerpt)](media/a1_v1/right_observed_stages.mp4)
- [Known fast-combination failure (6 s excerpt)](media/a1_v1/fast_combo_failure.mp4)

## Training strategy: attack and defend without action rewards

Reward **physical outcomes**, never the choice of an attack/defence label, a blade contact, or a switch. Keep all three target regions worth the same. Do not force an attack-defence alternation: sustained pressure or defence can be correct, and a hard timer creates a predictable artificial tactic.

1. Integrate the new catalog, real-state availability mask and shared online referee. Check complete rounds before any long run.
2. Supply both attack openings and validated defendable threats across directions, legal start states and timing. No hidden opponent labels, mid-round resets or artificially slowed attacks.
3. Train against frozen historical opponents, fixed for each round; alternate physical slots. Use passive, attacking and defensive diagnostic opponents to expose specialization, not as a substitute for self-play.
4. If a policy only defends or only attacks, first check reachability/observation, then rebalance training situations/opponents. Do not pay it for pressing the other button.
5. Admit a final checkpoint only after **separate attack, defence, recovery, legality and held-out tests**. Average reward alone is insufficient. Report timeouts and action repetition rather than silently penalizing them.

This reduces degeneracy risk; it cannot guarantee successful learning before training/evaluation. [`config/a1_training_strategy_v1.json`](config/a1_training_strategy_v1.json) is a documented plan, **not an active runtime configuration**.

## Shared scoring and fairness

Three non-overlapping spherical regions, each radius **0.10 m**, in the defender's base-local frame (+x toward opponent, +y left, +z up):

| Region | Center (m) | Legal first-hit reward |
| --- | --- | --- |
| Left | (0.32, +0.20, 0.93) | +1 / −1 |
| Right | (0.32, −0.20, 0.93) | +1 / −1 |
| Upper | (0.32, 0, 1.22) | +1 / −1 |

The whole finite blade can score. Blade/blade and blade/guard contact is neutral, not block immunity. Illegal handle/arm/base contact is attributed using the approved pre-contact point-motion heuristic: unilateral fault −1/+1, joint/unclear fault −1/−1, self-contact/ground fault belongs to the responsible side. Same-step fouls take priority; simultaneous legal hit and normal timeout are 0/0. Numerical/evidence failures are errors, not draws. Full-window motion audits continue past first contact; matches terminate at their first terminal event.

Both families must use the same physical state information, model, torque caps, target/referee, time budget and slot-swapped evaluation. Opponent action IDs, future trajectories and policy identity must not enter the actor. Simulator truth is available now; real perception and hardware transfer are not validated.

If A2 mainly wins by exploiting a known A1 library-coverage gap, report that interface limitation separately from a failure to select an available counter. Win rate alone would not establish better learned tactics.

Confirmed joint limits include the CAD-to-straight-elbow J3 offset. Shared simulation caps remain `[5, 80, 15, 20, 3, 3, 2] Nm`, particularly **J4 = 3 Nm**. The 2 rad/s reference ceiling is not a guarantee on collision-induced joint velocity. These are simulation assumptions, not a hardware safety certificate.

## Remaining integration gates

- The historical `sim.a1_env` / `sim.a1_train` uses five actions, a common guard and the old target. It is retained for history, not offered as a working entry point for this bank.
- The three-region contract and offline audit are present; the new online referee plus new actor/collector still need integration and testing.
- A2's continuous-command adapter now exists on this branch (`sim/a2_env.py`, 0.10 rad leash). That leash changes some validated A1 commands, so A1 cannot silently adopt it with inherited certificates.
- Not every transfer has native combat validation; rapid cross-side/attack-defence transitions require further scope-specific checks. Do not mark all catalog edges as admitted.
- No trained A1 checkpoint is included (A2 checkpoints: see above). Final A1-vs-A2 conclusions require independent ability gates and frozen cross-play.

See [current training compatibility audit](docs/a1_release_training_audit.json), [Chinese strategy and caveats](docs/a1_release_zh.md), [Plan 2 rationale](docs/plan2_zh.md), and [historical five-action notes](README_A1_HISTORY.md). [Earlier Plan 2 README](README_PLAN2_HISTORY.md) and older experiment docs are history, not current admission evidence.

## Motion-data notice

This package does not include ASE/Reallusion motion binaries or pretrained policies. Historical ASE workflows remain subject to their original terms; a public repository is not a grant of redistribution rights. See [source notice](motion_skills/plan1/SOURCES.md). Current hand-authored motion materials retain their explicit provenance; they are not claimed to be a validated HEMA dataset. Do not operate this simulation as a real sword-fighting safety controller.
