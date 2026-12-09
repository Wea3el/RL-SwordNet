# A2 and the 30 s match: where A2 stands against A1's list of 2026-12-07

The A1 side sent an eight-point list describing its current 30 s training setup and what A2 has to match. This page goes through the list point by point: what the A2 code does now, where it is, and what still has to be agreed with the A1 side. Check results are at the end: first in A2's own environment, then with A2's policies inside A1's released environment.

The first version of this page was written from the wording of the list alone. The A1 side then published its code (`origin/A1` commit 9d8db0b, folder `releases/a1-entry-25869641/`, pushed 2026-12-07 18:42 New York time). [Compared with A1's published code](#compared-with-a1s-published-code) says what was checked against it, what A2 changed to match (rule version `a2_match30_v2_candidate`) and what still differs.

## Short version

- The A2 environment can now play the match: cumulative score for 30 s, play continues after a hit, the 2 mm / 20 ms re-arm rule, one settlement per sustained foul. It is opt-in (`A2Config(match=True)` or `reset(match=True)`); the first-touch game that all earlier results used is unchanged.
- The trainer has a `match` stage with the reward of the list (own new points minus the opponent's new points) and its stop handling (a stopped bout is cut and bootstrapped, never scored).
- **The policies trained before this format cannot play it.** Every policy up to v6c learned "the first touch ends the bout" and has never played on after a hit. In the check below, none of 72 bouts of the v6b finals reached 30 s: each ended in a safety stop, on average after 0.4 to 4.3 s. `tools/a2_launch_m1.sh` starts the training for the new format. It ran from 2026-12-07 22:21 to 2026-12-08 09:35 with A1's contact value (0.01, 1), which is the physics of A1's release bit for bit (runs `main_m1_s0`, `_s1`, `_s2`; result in the m1 point below and in [a2_updates.md](a2_updates.md)).
- **A1's environment is more than the list.** Its release adds layers that A2's environment does not have: a different rule for how deep and how long blades may overlap, a safety cut-off for a blade pressed into an arm, a shared reference filter near joint limits, and its own classification of stops. The scoring of ordinary hits and fouls now matches between the two; these layers do not. The reliable way to remove the difference is to train and test A2 inside A1's released environment, which already has a mode for two continuous players and one for A1 against A2 (see [Compared with A1's published code](#compared-with-a1s-published-code)).
- **A2's policies now run inside A1's released environment, and the physics there is the same.** [`tools/a2_in_a1_env.py`](../tools/a2_in_a1_env.py) hosts an exported A2 policy in the release without editing it. The physics was checked, not assumed: both environments use MuJoCo 3.4.0, RK4 at 1 ms and the same compiled scene file, and A2's environment with `--contact a1c` has a live model identical bit for bit to the one A1's environment builds for A1 against A1, A1 against A2 and A2 against A2. In 48 diagnostic bouts of the v6b finals, 2 reached 30 s, both A1 against A2 seed 0 and both won by A1 (7 : 3 and 3 : 0). The other 46 stopped, 37 of them because the A2 policy pressed a joint of its own robot against its limit. See [A2 policies inside A1's released environment](#a2-policies-inside-a1s-released-environment).
- **First match training (m1, 7 to 8 December, finished): hit trading, and it does not carry over to A1's environment.** After 11 hours the strongest seed scores about 243 hits per side in a 30 s self-play bout by re-entering the target area again and again, with no blade contact; against a static guard it scores nothing. Inside A1's environment the same policy stops within 0.3 to 1.1 s in 32 of 32 bouts with the same random seeds, because the two environments turn a command into a joint reference differently near the joint limits. The other two seeds ended in immediate safety stops and in never attacking. See [What the first match training showed](#what-the-first-match-training-showed).
- **Second match training (m2, started 8 December 17:10) runs inside A1's released environment.** `sim.a2_train --env a1release` plays every training step in the unmodified release with two continuous players, so A2 now trains with the command path, referee and stop rules it is tested with. The release labels this environment as not admitted to training or to formal comparison, so m2 is an A2-side experiment until the A1 side confirms it. It is slow: 0.05 s per decision plus about 7 s of the release's own checks for every bout that stops. Progress in [a2_updates.md](a2_updates.md).
- **Two findings need a team decision before training means much:** the stop handling (the list's and A1's code agree) gives a policy no reason to avoid safety stops (see [Check results](#check-results), finding 2), and in A2's environment A1's contact value (0.01, 1) stops A2 against A2 at the first blade clash (finding 3). Inside A1's environment, with A1's own overlap rule, the hardest clashes still stop the bout and lighter ones are accepted.
- The frozen side-swapped test, the labelled video and the hand-over bundle (weights, normalisation, observation definition, action scaling, code version) exist as tools.

## Point by point

| # | List item | A2 now | Where |
|---|---|---|---|
| 1 | 30 s on the clock once both are ready; a valid hit is 1 point, simultaneous hits 1 each; play continues, no reset; an attributed foul gives the other side 1 point; the higher score wins at the end | Done in match mode. The clock starts at reset, with both robots at rest in the common guard (the A2 environment has no separate preparation phase because both start ready). As in A1's code: a double foul gives one point each way; a contact that cannot be attributed is recorded without a point and play continues; a new attributed foul in the same 1 ms tick as a hit takes precedence, so that hit does not score and the entry is used up | `A2Duel.reset`, `A2Duel._match_tick` in [`sim/a2_env.py`](../sim/a2_env.py) |
| 2 | No point per frame; after a hit the whole blade must be more than 2 mm outside every active region for 20 ms before it scores again; a sustained foul is settled once | Done. Clearance is checked at every 1 ms tick; the blade re-arms 20 ms after its first sample above 2 mm, as in A1's code. Sustained fouls: A2 treats forbidden contact between the same parties (robot-robot, a robot with itself, a robot with the floor) as one foul, settled once; those parties can be charged again only after they have not touched each other for 20 ms. **Differs from A1**, which tracks each robot and each pair of physical parts (see below) | `REARM_CLEAR_M`, `REARM_TICKS`, `_match_tick` |
| 3 | Reward = own new points minus the opponent's new points; nothing for action names, number of attacks, blade contact, survival or winning | Done in stage `match`: that reward per 20 ms step, no shaping, no end bonus. The older stages keep their terminal +1/-1 and their labelled training-only shaping | `STAGES['match']` in [`sim/a2_train.py`](../sim/a2_train.py) |
| 4 | A1's course is 50 % self-play, 35 % threat training, 15 % static-target practice; A2 need not copy it but must train continuous sparring in which both sides can score | Run once (m1, 7 to 8 December; it produced hit trading, see the short version). Default game mix of stage `match`: self-play 50 %, own snapshot pool 20 %, league 15 % (frozen attackers and other seeds, all of whom can score), static-guard attack practice 15 % | `tools/a2_launch_m1.sh` |
| 5 | Same model, targets, joint limits, torque limits and low-level control; 1 ms physics, 10 ms control, 20 ms decisions; one contact setting for both sides | Model, limits, controller and clocks were already the shared ones. The contact setting is a switch: `--contact shared` (scene default, solref 0.02), `a1c` = (0.01, 1) as the A1 side reported, `c2` = (0.003, 1), or any `timeconst,dampratio`. It sets the blade and sword-guard collision geoms of both robots | `contact_solref`, `A2Config.blade_contact_solref` |
| 6 | 89 public values: the 83, both scores, both can-score flags, both re-arm progress values; A2's 85-value interface needs an explicit mapping | The A2 observation now has 91 entries: the 83, A2's two task-mode flags, and the six match values. The public 89 are `obs[PUBLIC_OBS]`, in the same order and units as A1's (`timed_scoring.public_fields`); the mapping is a table in code and is written into every exported bundle. Policies trained in stage `match` read all 91. The older 85-input policies still run, but they do not see score or re-arm state, so they are not what the list asks for | `observation_layout`, `PUBLIC_OBS` |
| 7 | Mechanical safety events still stop the bout; no blame from "which joint hit its limit"; an unattributable stop is not a draw: cut the training segment there and bootstrap; numerical and evidence faults are not fouls | Done in match mode. A stop is reported as `safety_stop` (penetration, joint-limit force, joint outside its range, actuator cap) or `invalid` (numerical or evidence fault). Neither gives a point, a foul or a draw; the score up to the stop is kept as a diagnostic. After a safety stop the trainer keeps the data up to the last completed decision and bootstraps the cut with the critic; after a numerical or evidence fault it discards the bout. Both are what A1's release does. Which faults count as which **differs from A1** (see below). `--void-blame` (v6: blame the robot whose joint limit was named) is refused in stage `match`. `--void-reward X` (v4-v6c: score a stop for both sides) is off by default; if given, the trainer prints that it is a training-only departure from the list and records it in the run's `config.json` | `SAFETY_FAULTS`, `A2Duel._invalid`, `Worker.segment` |
| 8 | Frozen weights; swap sides; record score, hits, fouls, safety stops and actual duration; video labelled with A1/A2, model version, score and time; A2 hands over weights, normalisation, observation definition, action scaling and code/config version | Done as tools: a side-swapped frozen match with a per-bout record, a video with those labels on every frame, and an export that writes the bundle and checks that it reproduces the policy without any A2 code | [`sim/a2_match.py`](../sim/a2_match.py), [`tools/a2_match_video.py`](../tools/a2_match_video.py), [`tools/a2_export_policy.py`](../tools/a2_export_policy.py) |

## Observation mapping

Policy input index on the left; the public 89-value index on the right. Positions and velocities are in the observer's own frame (each robot sees itself at the origin facing the opponent).

| A2 input | Content | Public index |
|---|---|---|
| 0-13 | own joint positions (normalised to the joint range) and velocities (/ 4 rad/s) | 0-13 |
| 14-27 | opponent joint positions and velocities | 14-27 |
| 28-48 | own control state: reference error / 0.10 rad, last action, governed-axis flags | 28-48 |
| 49-72 | grip and tip position (m) and velocity (/ 5 m/s), own then opponent | 49-72 |
| 73-75 | public target region, one-hot (left, right, upper); zeros = any region scores | 73-75 |
| 76 | remaining time, 1 - elapsed / bout length | 76 |
| 77-82 | blade clearance to the three regions (m, capped at 1): own blade to the opponent's regions, then the opponent's blade to own regions | 77-82 |
| 83-84 | A2 task-mode flags (own hits count, opponent hits count): 1, 1 in every match | not public |
| 85-86 | own score, opponent score (points) | 83-84 |
| 87-88 | own can-score, opponent can-score (1 or 0) | 85-86 |
| 89-90 | own re-arm progress, opponent re-arm progress (1 when armed, else the fraction of the 20 ms done; 0 while within 2 mm) | 87-88 |

A1's release builds its environment on a copy of A2's environment from 29 November, and the code that produces the 83 values is unchanged in both, so the 83 are the same values in the same order. The six match values are A1's `own_score, opponent_score, own_hit_armed, opponent_hit_armed, own_rearm_fraction, opponent_rearm_fraction`. Entries 28-48 describe the observer's own reference and last action; A1's skill state is not in the 89: its policy reads 181 features, the 89 plus its private skill state.

## How to run

```bash
# train in the match format (3 seeds, 10 CPUs each, from the v6c end states); CONTACT = c2 | a1c | timeconst,dampratio
# ran 2026-12-07 22:21 to 2026-12-08 09:35 with CONTACT=a1c and the list's stop handling (no cost on a stop; Check results, finding 2)
bash tools/a2_launch_m1.sh CONTACT

# m2: the same training with every step played inside the A1 release (15 CPUs per run, 4 links of 6 h)
# ran 2026-12-08 17:40 to 18:26 (attack practice, full match mix, defence practice); every bout stopped within about a second
# arguments: SEEDS, CPUS per seed, LINKS, SOURCE run, run NAME, extra trainer flags, extra league snapshots
bash tools/a2_launch_m2.sh "2" 15 4 main_v6c m2atk "--opponents static=1"
bash tools/a2_launch_m2.sh "0" 15 4 main_v6c m2 "" "outputs/a2_runs/main_m2atk_s2/match/pool/*.pt"

# m3: m2 with the fix of 2026-12-08 19:15: the A2 player is the policy plus A2's own reference limiter (J5 kept 5 deg
# inside its limit) and a safety stop costs -1 in training for the robot the stop names. Running since 18:32:
# attack practice on seed 2, defence practice on seed 0 against the attack run's frozen snapshots. 32 CPUs per user in total.
FIX="--a2-governor --a2-margins-deg 5=5 --void-reward -1 --void-blame"
bash tools/a2_launch_m2.sh "2" 14 4 main_v6c m3atk "$FIX --opponents static=1"
bash tools/a2_launch_m2.sh "0" 15 4 main_v6c m3def "$FIX --opponents league=1" "outputs/a2_runs/main_m3atk_s2/match/pool/*.pt"

# m4 attack part, running since 2026-12-09 00:22 in place of main_m3atk_s2 (stopped at update 274, kept): the stop also
# costs 1 point per second of the bout not played (--void-reward-per-s 1; with the flat -1 the attack part was paid for
# stopping early), from the m1 seed 0 weights (A2_INIT).
A2_ACCOUNT=torch_pr_1066_tandon_priority A2_INIT=outputs/a2_runs/main_m1_s0/match/latest.pt \
  bash tools/a2_launch_m2.sh "0" 14 4 main_m1 m4atk "$FIX --void-reward-per-s 1 --opponents static=1"

# which parts touch at the fouls charged to A2 in recorded bouts (kinematic replay; one CPU, in a Slurm job)
python tools/a2_in_a1_fouls.py outputs/a2_in_a1/NAME/mixed

# one A2 policy against the frozen A1 policy inside the release (one CPU), with A2's limiter and a J5 margin, and a video of its full bouts
sbatch --account=torch_pr_1066_general tools/a2_vs_a1.sbatch outputs/a2_in_a1/NAME 8 'A2 v6c seed 0 u410=checkpoints/a2_v6c/a2_v6c_s0_u00410.pt' --governor a2 --a2-margins-deg 5=5
sbatch --account=torch_pr_1066_general tools/a2_in_a1_video.sbatch outputs/a2_in_a1/NAME/mixed media/a2_in_a1/NAME --completed

# progress of the match training, per kind of opponent, over the last 50 updates
python tools/a2_match_progress.py 50 outputs/a2_runs/main_m1_s{0,1,2}/match

# frozen side-swapped match with a labelled video of the first bout
sbatch --account=torch_pr_1066_general tools/a2_match.sbatch results/a2_match/NAME CONTACT \
  'A2 v6b seed 0=checkpoints/a2_v6b/a2_v6b_s0_u01800.pt' 'A2 v6b seed 2=checkpoints/a2_v6b/a2_v6b_s2_u01770.pt' --bouts 4

# A2 bundles inside A1's released environment: A2 vs A2 and A1 vs A2, sides swapped, 4 bouts per side, both command paths
mkdir -p outputs/a2_in_a1 && sbatch --account=torch_pr_1066_general tools/a2_in_a1_env.sbatch outputs/a2_in_a1/NAME 4 --governor env a2

# hand-over bundle: policy.npz, manifest.json, a2_policy_standalone.py
python -m tools.a2_export_policy CHECKPOINT OUT_DIR --run TRAINING_RUN_DIR

# tests (need the compiled scene, so run on a compute node)
python -m unittest tests.test_a2_match tests.test_a2_env
```

Bundles of the two v6b finals are in `checkpoints/a2_v6b/bundle_s0_u01800/` and `bundle_s2_u01770/`. The bundle's `a2_policy_standalone.py` runs the policy and its command governor with numpy only, so the A1 environment can host an A2 policy from the bundle: build the observation described in `manifest.json` every 20 ms, call `policy.action`, and pass the governor's joint targets to the shared position controller every 10 ms.

## Compared with A1's published code

Read from `origin/A1` 9d8db0b, `releases/a1-entry-25869641/runtime/sim/` (`timed_scoring.py`, `settled_contact_ledger.py`, `a2_env.py`, `a1_a2_duel.py`, `a2_frozen_policy.py`, `a1_safe_prefix.py`, `round_isolation.py`) and its `config/` files. A1's release uses the profile `shared_timed_score_30s_contact_review_candidate_v3`.

| Topic | A1's release | A2 match mode (v2) | Same? |
|---|---|---|---|
| Hit | each re-armed whole-blade entry is 1 point; both in one tick score 1 each; nothing is reset | same | yes |
| Re-arm | all active regions clear by more than 2 mm for 20 ms from the first clear sample; any entry uses up the arming, scored or not | same (changed in v2: v1 re-armed 1 ms earlier and kept the arming of an entry that did not score) | yes |
| Attributed foul | 1 point to the other robot; in the same tick it precedes a hit | same | yes |
| Double foul | 1 point each way | same (v1 gave none) | yes |
| Foul nobody can be blamed for | recorded, no point, play continues | same; it no longer cancels a hit in the same tick (v1 did) | yes |
| One sustained foul | per robot and per pair of physical parts: a charged robot is not charged again until no forbidden contact has been active anywhere for 20 ms, and the same pair of parts must be apart for 20 ms | per pair of parties (robot-robot, robot-self, robot-floor), released after 20 ms without touching | **no** |
| Reward | score difference of the 20 ms step; no action, contact, survival or end bonus | same | yes |
| The 89 public values | 83 + own score, opponent score (points), own armed, opponent armed, own and opponent re-arm fraction | same order and units (v1 scaled the score by 0.1) | yes |
| Clock | 30 s, starting after a preparation phase in which both hold their start references (0.1 s in every bout of the run below) | 30 s from reset; both start at rest in the common guard | yes: the 89 values at the first decision agree within 3e-15 |
| Contact stiffness | blade segments and guard of both robots at solref (0.01, 1) | same geoms; value chosen with `--contact` | A2 can match it |
| Blade overlap | `sampled_weapon_validity_candidate_v2`: blade-guard overlap may exceed 5 mm for up to 10 ms per encounter (hard limit 6 mm); blade-blade contact is judged by a separate rule on the blade cores | the original check: any contact deeper than 5 mm stops the bout | **no** |
| Blade pressed into an arm or handle | `sword_contact_safety_cutoff_candidate_v2`: deeper than 5 mm is an identified safety cut-off | covered by the same 5 mm check, not identified separately | **no** |
| Contact attribution when the contact patch changes | `contact_manifold_candidate_v1` | A2's own handling of settled contacts in `a2_env.py` | **no** |
| Reference near joint limits | a shared reference filter (`shared_limit_handoff_candidate_v3`) | A2's governor: 2 rad/s, 0.10 rad tracking leash, interior margins of 1 to 5 degrees | **no** |
| A2's control inside A1's mixed environment | `a1_a2_duel.py`: rate limit only (0.02 rad per 10 ms), no leash, no interior margins; the shared reference filter of the row above also acts on the continuous player (measured: its reference departs from the plain rate rule by up to 0.079 rad) | - | differs from what A2 policies are trained with |
| Safety stop | joint-limit force or a confirmed joint-limit excess, and the blade-in-arm cut-off: no result; training keeps the prefix up to the previous observation and bootstraps | same handling; A2's list of safety stops is wider (`SAFETY_FAULTS`: also 5 mm penetration, joint outside its range, actuator cap, command outside bounds) | handling yes, list **no** |
| Numerical or contact-evidence fault | the round is discarded | same (changed in v2) | yes |
| Unknown fault, actuator cap | hard failure | a safety stop | **no** |

What follows from the table:

1. **Ordinary scoring and the observation now agree.** A policy trained in A2's match mode sees the same 89 values and the same points for hits and attributed fouls as in A1's environment.
2. **When a bout stops does not agree.** The differences marked "no" decide whether a clash or a press against a joint limit ends the bout. A2's check results below (every bout of today's policies ends in a safety stop) were measured with A2's stop rules. The same policies have since been run inside A1's environment ([below](#a2-policies-inside-a1s-released-environment)): they stop there too, for the same main reason (a joint pressed against its limit), and A1's overlap rule accepts some blade clashes that A2's 5 mm check stops, but not the hardest ones.
3. **The clean way to agree is one environment.** A1's runtime builds all three combinations on one physics: `kind="graph"` (A1 against A1), `"mixed"` (A1 against a continuous player) and `"a2"` (two continuous players). Training A2 with `kind="a2"` and testing with `kind="mixed"` would use A1's exact referee and stop rules. One thing has to be settled with the A1 side first: which reference governor the continuous player gets (theirs has no leash and no margins). The adapter for A2's policies now exists on the A2 side ([`tools/a2_in_a1_env.py`](../tools/a2_in_a1_env.py)); A1's own loader `a2_frozen_policy.py` accepts only the 83-input v3 snapshots, and A1's README says the 85-input v6 mapping "has not been mapped or validated".
4. **The A1 release runs on this cluster.** Its own `prepare-scene`, `verify` and `smoke` commands pass with A2's Python environment (MuJoCo 3.4.0; PyTorch 2.15 where the release pins 2.7.0). See [Check results](#check-results).

A1's README also asks, for the first mixed test: fixed A2 checkpoint; both policy versions, the seed and the slot assignment recorded; the same cases with slots swapped; safety-stopped rounds reported separately from completed ones; and for a stopped round the full stop diagnostics plus a short trace of both robots' actions, joint positions and velocities and references. A2's runner [`sim/a2_match.py`](../sim/a2_match.py) records all of these: checkpoint hashes, seed and sides per bout, completed and stopped bouts in separate counts with the stop reason, and with `--states` the whole trace of every bout (joint positions and velocities, both actions, both governed references, score, every 20 ms). The run inside A1's environment records the same per bout, plus the release's full terminal information.

## Still to settle with the A1 side

1. **One environment for the formal test and for A2's match training** (point 3 above), including the continuous player's reference governor.
2. **Contact value.** (0.01, 1) or (0.003, 1). Checked inside A1's environment at its own (0.01, 1): the three hardest blade clashes between two A2 policies (8.5 to 8.8 mm overlap) ended the bout, lighter ones (up to 8.2 mm) were accepted, and no blade contact between A1 and A2 ended a bout. (0.003, 1) has not been tried inside A1's environment; the run did not change the release's value.
3. **Sustained fouls**: per robot and pair of parts (A1) or per pair of parties (A2). A2 can adopt A1's bookkeeping once the environments are merged.
4. **Fouls after a blade clash.** The shared contact monitor treats every robot-to-robot non-blade contact as unattributable for the rest of a bout once the blades have touched; in a 30 s bout that leaves most such fouls without a point. A1's own profile lists this as a known risk ("unattributed contact may be exploited as unpenalized interference").
5. **Cost of a safety stop.** Neither side's training puts one on it (Check results, finding 2).
6. **Repeated shallow re-entries.** The 2 mm / 20 ms re-arm limits how fast one blade can score again but does not stop it; the check results give the measured rate.

## Check results

Run on 2026-12-07 with rule version `a2_match30_v2_candidate` (Slurm jobs 25951415 and 25951697). Files: [`results/a2_matchmode/rules_v2/`](../results/a2_matchmode/rules_v2/), video [`media/a2_matchmode/match_v6b_c2_bout0.mp4`](../media/a2_matchmode/match_v6b_c2_bout0.mp4). The same checks under the first rule version (job 25950325, before A1's code was visible) are kept in [`results/a2_matchmode/rules_v1/`](../results/a2_matchmode/rules_v1/); the frozen-match table came out identical, the repeat-hit probe scored 51 points instead of 58.

**Tests.** `python -m unittest tests.test_a2_match tests.test_a2_env`: 19 tests pass. They cover the observation layout, one point per hit until re-armed, same-tick hits by both robots, one settlement per sustained foul, a double foul scoring one point each way, an attributed foul cancelling a same-tick hit, an unattributed foul giving no point, a fault stopping the bout, a real bout continuing after a hit, the fast referee agreeing with the original scorer and contact monitor at every tick in match mode, and old 85-input checkpoints loading into a 91-input learner as the same function.

**Frozen match of the v6b finals.** Seed 0 (`a2_v6b_s0_u01800.pt`), seed 2 (`a2_v6b_s2_u01770.pt`) and a static guard; 4 bouts per side assignment, so 8 per pairing; sampled actions; first seed 12345. Points and hits are written "first-named : second-named", summed over the 8 bouts.

| Contact (solref) | Pairing | Bouts that reached 30 s | Mean time played | Why they stopped | Points | Hits | Attributed fouls | Unattributed fouls |
|---|---|---|---|---|---|---|---|---|
| C2 (0.003, 1) | seed 0 vs seed 2 | 0 of 8 | 4.3 s | 8 joint-limit force on joint 5 | 45 : 6 | 7 : 6 | 0 : 38 | 22 |
| C2 (0.003, 1) | seed 0 vs static | 0 of 8 | 1.3 s | 8 joint-limit force on joint 5 | 8 : 8 | 8 : 0 | 8 : 0 | 0 |
| C2 (0.003, 1) | seed 2 vs static | 0 of 8 | 0.9 s | 8 joint-limit force on joint 5 | 8 : 9 | 8 : 0 | 9 : 0 | 0 |
| A1's (0.01, 1) | seed 0 vs seed 2 | 0 of 8 | 0.42 s | 8 blade penetration at the first clash | 0 : 0 | 0 : 0 | 0 : 0 | 0 |
| A1's (0.01, 1) | seed 0 vs static | 0 of 8 | 1.3 s | 8 joint-limit force | 8 : 8 | 8 : 0 | 8 : 0 | 0 |
| A1's (0.01, 1) | seed 2 vs static | 0 of 8 | 0.9 s | 7 joint-limit force, 1 command outside the joint range | 8 : 9 | 8 : 0 | 9 : 0 | 0 |
| Shared (0.02, 1) | seed 0 vs seed 2 | 0 of 8 | 0.42 s | 8 blade penetration at the first clash | 0 : 0 | 0 : 0 | 0 : 0 | 0 |
| Shared (0.02, 1) | seed 0 vs static | 0 of 8 | 1.3 s | 8 joint-limit force | 8 : 8 | 8 : 0 | 8 : 0 | 0 |
| Shared (0.02, 1) | seed 2 vs static | 0 of 8 | 0.9 s | 5 joint-limit force, 2 blade penetration, 1 command outside the joint range | 8 : 9 | 8 : 0 | 9 : 0 | 0 |

"Joint-limit force" is the referee's `unidentified_joint_limit_assistance`: a joint is pressed against its limit and the limit supplies force the motor could not. "Blade penetration" is `excessive_proxy_penetration`.

The 38 attributed fouls of seed 2 under C2 are all from one 20.4 s bout, the longest of the 72: seed 2's sword handle touched the floor 38 separate times, each more than 20 ms after the last. That bout stood at 1 : 41 when it was stopped.

**Repeat-hit probe.** [`tools/a2_match_farm_probe.py`](../tools/a2_match_farm_probe.py) lets seed 0 hit the static guard, then replays its own accepted joint references backwards and forwards so the blade leaves the target and comes back in along the same path. The bout ran the full 30 s and scored 58 points: the first hit at 1.04 s, then one about every 0.47 s, with no foul. The result is the same under C2 and under (0.01, 1).

**Training smoke run** (first rule version). Stage `match`, C2, started from the v6b seed 0 end state, 2 workers, 3 updates and a resume: the learner widened to 91 inputs and the resume kept them. All 7 bouts it played ended in a safety stop, after about 3.5 s in self-play. This checks the pipeline and nothing else.

**Hand-over bundle.** Exported for v6b seed 0: the numpy-only policy matches the torch policy within 1.3e-06 and the standalone command governor is identical.

**A1's release on this cluster** (job 25951362, files in [`results/a2_matchmode/a1_release_check/`](../results/a2_matchmode/a1_release_check/)). A copy of `releases/a1-entry-25869641/` taken from `origin/A1` 9d8db0b and run with A2's Python environment: `prepare-scene` restored the pinned scene, `verify` passed, `smoke` (two decisions) passed, and `selfplay` (frozen A1 against frozen A1, sampled actions, the release's default seed 25869641) played the full 30 s and ended 3 : 0. The two robots chose an action other than 0 (wait or continue) in 8 and 5 of their 1500 decisions.

### Findings

1. **Today's A2 policies do not play a 30 s bout.** After a hit they keep pushing forward, because in their training the bout was over at that moment. Against the static guard the sequence is the same in every bout: hit at about 0.5 to 1 s, then a foul on the guard's arm, then joint 5 against its limit and a safety stop. This is expected from how they were trained and is the reason for the `match` stage.
2. **The list's stop handling puts no cost on a safety stop.** Under point 7 a stopped bout is cut and bootstrapped. A policy that scores and then drives itself into a stop keeps its points and loses nothing, so the reward alone does not teach it to withdraw. The repeat-hit probe shows that withdrawing is physically possible and worth more than 50 points per bout against a static defender, so the incentive exists through the value of future points, but only if the policy first learns that playing on yields them. Options: (a) follow the list exactly and see whether training gets there; (b) add a training-only cost per stop with `--void-reward` (for example -1 to both sides), labelled as a departure; (c) ask the A1 side how their training avoids the same trap. A1's released code handles a stop the same way (prefix and bootstrap, no cost), and its README reports that its own frozen policy waits for whole rounds in the greedy check. This is a team decision; the default follows the list.
3. **Contact setting.** In A2's environment, with (0.01, 1) two A2 policies stop at the first blade clash (0.42 s, penetration deeper than 5 mm), exactly as under the shared (0.02, 1). With C2 (0.003, 1) the clash is survived and all 8 bouts went on to hits. This was measured with the plain 5 mm check. Inside A1's environment, whose rule for blade against blade is different, the answer is mixed: see [What the stops say](#what-the-stops-say), point 2.
4. **Fouls after a blade clash go unpunished.** 22 robot-to-robot fouls in the C2 bouts gave no point because the shared contact monitor calls every non-blade contact between the robots ambiguous once the blades have touched (item 4 under [Still to settle](#still-to-settle-with-the-a1-side)).
5. **The re-arm rule allows about two points per second** against a defender that does not move (the probe). Against a moving opponent it will be lower, but a policy trained on this reward will look for it.
6. **A sustained floor contact that bounces is charged per bounce** (38 points in one bout). That follows from "one settlement per sustained contact" with a 20 ms release; A1's bookkeeping would charge it the same way, because the same pair of parts is apart for more than 20 ms between bounces.

## A2 policies inside A1's released environment

Run on 2026-12-07 (Slurm jobs 25953593 and 25953765). Runner: [`tools/a2_in_a1_env.py`](../tools/a2_in_a1_env.py). Files: [`results/a2_in_a1/`](../results/a2_in_a1/).

This is an integration check: does an A2 policy load, see the right values, act and get scored inside A1's environment, and what happens when it does. It is not a comparison of A1 with A2, because no A2 policy has been trained for the 30 s game or in this environment. The v6b finals used here were trained with the first-touch game at C2 (0.003, 1); here they meet the 30 s game and (0.01, 1) for the first time.

**What runs.** The environment, the referee, the stop rules and the frozen A1 policy are the release's own code, loaded through its `peer.py` and not edited; the release's `verify` gives the same receipt before and after the run. The runner imports nothing from A2's code base. It builds the release's environment for two continuous players (`kind="a2"`) and for A1 against a continuous player (`kind="mixed"`, A1 on each side in turn) and plays the two v6b hand-over bundles in the continuous slots.

**Adapter.** The release gives a continuous player the 89 public values. A v6b policy has 85 inputs: the first 83 public values and A2's two task flags, both 1 in a free match. These policies do not read the six match values. The seven outputs go to the environment as joint-reference increments. Two command paths were run:

- **A1's governor.** The action goes in unchanged. The release limits the reference to 0.02 rad per 10 ms and clips it at the hard joint limits.
- **A2's governor.** The adapter first reduces the action the way A2's training environment does: the reference stays within 0.10 rad of the measured joint and 1 to 5 degrees inside the joint limits. It uses only the robot's own joint positions and its own reference.

**Checks of the adapter.** At the first decision of a bout, the 89 values the release gives each continuous player equal the start-of-match values of A2's own environment (same contact value) within 3e-15, for both robots. A second job replayed two bouts of the run and reproduced every joint position and reference exactly, for up to 867 decisions.

### Physics of the two environments

Each environment writes a record of what it integrates when it is built ([`tools/a2_physics_fingerprint.py`](../tools/a2_physics_fingerprint.py)): the MuJoCo version, the compiled scene file, every solver option, every model array that differs from the scene file, and a SHA-256 digest over all options and arrays of the live model. Two environments with the same MuJoCo version and the same digest integrate the same equations.

| Environment | MuJoCo | Scene file `scene.mjb` (SHA-256) | Integrator and step | Changes to the scene at run time | Digest of the live model |
|---|---|---|---|---|---|
| A1's release, A1 against A1 | 3.4.0 | `0d15d650...` | RK4, 1 ms | solref (0.01, 1) on 212 geoms | `541c6daa...` |
| A1's release, A1 against A2, A1 left | 3.4.0 | `0d15d650...` | RK4, 1 ms | the same | `541c6daa...` |
| A1's release, A1 against A2, A1 right | 3.4.0 | `0d15d650...` | RK4, 1 ms | the same | `541c6daa...` |
| A1's release, A2 against A2 | 3.4.0 | `0d15d650...` | RK4, 1 ms | the same | `541c6daa...` |
| A2's environment, `--contact a1c` | 3.4.0 | `0d15d650...` | RK4, 1 ms | the same | `541c6daa...` |
| A2's environment, `--contact c2` | 3.4.0 | `0d15d650...` | RK4, 1 ms | solref (0.003, 1) on the same 212 geoms | `4484f38b...` |
| A2's environment, `--contact shared` | 3.4.0 | `0d15d650...` | RK4, 1 ms | none | `25bea05e...` |

The 212 geoms are the 105 blade segments and the sword guard of each robot. The scene file's own value for them is (0.02, 1). No solver option differs from the scene file in any row (Newton solver, pyramidal friction cone). Each environment that played bouts was fingerprinted again after its last bout, and the digest had not changed.

What this establishes:

- A1's release runs one physics for all three pairings, and it is the physics the frozen A1 policy was verified in.
- A2's environment with `--contact a1c` runs exactly that physics. With `c2` or `shared` it runs the same engine, scene, integrator and step with a different blade and guard stiffness. All A2 results up to v6c were produced under `shared` (strikes) or `c2` (defence).
- The two environments differ above the engine: how a command becomes a joint reference, when a bout is stopped, and how blade overlap is judged. Those rows are marked "no" in [the comparison table](#compared-with-a1s-published-code).

### Results

48 bouts: sampled actions, seeds 20261207 to 20261210, 4 bouts per side assignment, so 8 per row. Points, hits and fouls are written "first-named : second-named" and summed over the 8 bouts, stopped ones included.

| Pairing | A2's command path | Reached 30 s | Time played, mean (range) | Points | Hits | Fouls committed | Why the others stopped |
|---|---|---|---|---|---|---|---|
| A2 seed 0 vs A2 seed 2 | A1's governor | 0 of 8 | 0.35 s (0.31 to 0.38) | 0 : 0 | 0 : 0 | 0 : 0 | 5 joint limit (seed 2's robot), 3 blade-on-blade overlap at the first clash |
| A2 seed 0 vs A2 seed 2 | A2's governor | 0 of 8 | 4.0 s (1.2 to 17.3) | 11 : 8 | 2 : 5 | 3 : 9 | 5 joint limit (seed 2's robot), 3 seed 2's sword pressed into the floor |
| A1 vs A2 seed 0 | A1's governor | 1 of 8 | 12.2 s (0.65 to 30) | 15 : 7 | 5 : 2 | 5 : 10 | 6 joint limit (A2's robot), 1 A2's sword handle pressed into the floor |
| A1 vs A2 seed 0 | A2's governor | 1 of 8 | 12.3 s (1.8 to 30) | 28 : 17 | 4 : 6 | 11 : 24 | 5 joint limit (A2's robot), 1 A2's sword handle pressed into the floor, 1 A2's arm pressed against A1's sword handle |
| A1 vs A2 seed 2 | A1's governor | 0 of 8 | 0.61 s (0.53 to 0.70) | 2 : 2 | 0 : 2 | 0 : 2 | 8 joint limit (A2's robot) |
| A1 vs A2 seed 2 | A2's governor | 0 of 8 | 0.92 s (0.86 to 0.97) | 8 : 8 | 0 : 8 | 0 : 8 | 8 joint limit (A2's robot) |

The two bouts that reached 30 s both had A1 on the left and A2 seed 0 on the right, and A1 won both: 7 : 3 with A1's governor (seed 20261208; hits 2 : 1, fouls by A1 2, by A2 5) and 3 : 0 with A2's governor (seed 20261209; hits 1 : 0, two fouls by A2). A1 chose an action other than 0 (wait or continue) in 6 and 8 of its 1500 decisions.

One row per stopped bout, with the robot, joint and contact the release names, is in [`results/a2_in_a1/run1/stops.tsv`](../results/a2_in_a1/run1/stops.tsv). The release classed all 46 stops as finite physical safety stops ("keep the prefix"), none as a numerical fault.

### What the stops say

1. **Every joint-limit stop is the A2 policy's own robot.** All 37 name the robot the A2 policy drives; none names A1's. In 35 the joint at its limit is J5 (range 15 to 145 degrees), in 2 it is J3. With A1's governor the reference itself was on the hard limit at the stop in 18 of 19 cases. With A2's governor the reference was 0.8 to 1.2 degrees inside (A2's margin for J5 is 1 degree) and the measured joint still crossed the limit, by up to 0.04 degrees. This is the failure already seen in A2's own environment (finding 1 above): the policy learned a game that ended at the first touch, and after the touch it keeps pushing. Against A1, seed 2 with A2's governor does the same thing in all 8 bouts: one hit at about 0.8 s, one foul about 0.1 s later, then J5 at its limit before 1 s. The cause is the policy, not a difference between the environments.
2. **Blade clashes at (0.01, 1) under A1's overlap rule: the hardest ones stop the bout.** With A1's governor, all three clashes between two A2 policies ended the bout at once, with 8.5 to 8.8 mm of blade-on-blade overlap (the release's reason: `blade_blade_core_intrusion_or_geometric_unknown`). With A2's governor, 6 of the 8 bouts had one to three weapon encounters that did not end the bout, and in 5 of them the deepest accepted contact was 6.4 to 8.2 mm, which A2's plain 5 mm check would have stopped. The record does not name the parts of that contact; the release refuses blade on guard above 6 mm and any other contact above 5 mm, so it can only have been blade on blade. A1's rule is therefore more permissive than A2's, but it does not make (0.01, 1) safe for A2's hardest clashes. In the 32 bouts against A1 no blade contact ended a bout.
3. **The remaining 6 stops are an A2 robot pressing something too deep:** its sword into the floor in 5, its arm against A1's sword handle in 1, each just over 5 mm.
4. **Most points are fouls.** In the two rows against A2 seed 0, 34 of A1's 43 points are fouls by A2, and 16 of A2's 24 points are fouls by A1.

### What this run does and does not show

- It shows that an A2 policy can be hosted in A1's released environment today, with the same physics and the same observation, scored by A1's referee, with sides swapped, and with the records A1's README asks for.
- It does not rank A1 and A2. The A2 policies were not trained for this game, and 46 of 48 bouts did not reach 30 s.
- It confirms from A1's side what A2's own check found: A2 needs training in the 30 s format before a formal test means anything, and that training has to make the policy stop pressing J5 into its limit after a hit.
- Speed, for planning any A2 training inside A1's environment: the release ran 7 to 9 decisions per second per process here (about one sixth of real time). A2's v6b training collected about 310 policy samples per second with 7 workers at its end (about 45 per worker), so the release's environment as shipped is several times slower per CPU.

Notes on the files. `unattributed_contacts` in the records counts the release's review entries, one per contact and 1 ms tick, not separate contacts. `meta.json` holds the SHA-256 of the runner at the time of the run; the committed runner adds the public values to the trace and the `--stops` table, neither of which changes play (the replay check above was made with the newer runner). `terminal_info.tar.gz` holds the release's full terminal information for every bout.

### What the first match training showed

Training m1 (three seeds, A2's environment at (0.01, 1), the list's reward and stop handling, 11.2 h per seed, finished 8 December 09:35) and the checks of its snapshots are written up with tables and videos in [a2_updates.md](a2_updates.md), entries of 7 December 22:35 to 8 December 10:30. The end states are in [`checkpoints/a2_m1/`](../checkpoints/a2_m1/). What they add to this page:

1. **Same physics is not the same environment for a learner.** The snapshot of seed 2 after 6 hours plays 30 s against itself in 6 of 16 bouts in A2's environment and in 0 of 32 inside A1's, with the same random seeds. The first action is identical in both. The joint references differ from the first decision where A2's interior margin applies (J1 in the common guard), and joint positions differ by 0.0002 rad even when the adapter applies A2's governor, because it can act only once per 20 ms. The policy runs J5 so close to its limit that this decides the bout. Consequence for item 1 under [Still to settle](#still-to-settle-with-the-a1-side): the continuous player's reference rule has to be the same in training and in the test, down to the control period. In A1's release that rule includes its shared reference filter, which runs on both robots every 10 ms and takes over a joint's reference within 0.35 rad of a limit (stateful: joint speed, a 0.2 s prediction, the grip Jacobian). A2's environment cannot reproduce it with a setting. The options are to train A2 inside A1's runtime, to port the filter into A2's environment, or to agree on a simpler rule for the continuous player; each needs the A1 side.
2. **The re-arm rule is farmed.** Item 6 now has a measured rate from a learner: 95 to 114 points per side in 30 s after 6 hours and 230 to 252 after 11 hours, one hit per robot about every 0.11 s, no foul, no blade contact. The two totals cancel under the reward of the list; neither side learned to stop the other's hits.
3. **A stop without cost is not avoided.** After 6 hours joint J5 at its limit is still the most common end of a bout, and at the end of training every self-play bout of seed 0 is a safety stop within a second (item 5).
4. **At the end the gap between the environments is complete.** The final seed 2 policy runs 30 s against itself in 16 of 16 bouts in A2's environment and in 0 of 32 inside A1's with the same seeds. In its own environment it keeps its J5 reference on the governor's inner bound (1 degree inside the joint limit) in 71% of all decisions: it rests the joint on a bound of A2's command path. Paired bouts are identical for three decisions and then part at the joint references.
5. **The strike on a still opponent was lost.** Both active seeds hit the static guard at the start (23 and 35 hits per 30 s) and not at the end (2.7 and 0), although 15% of training bouts were against it.
6. **Against A1** the end states reached 30 s in 3 of 40 bouts (one won by A2 seed 0, 4 : 3; two won by A1); most of A1's points were fouls by A2's robot, and no stop names A1's robot.

`python -I -B tools/a2_in_a1_env.py --compare-trace TRACE.npz A2_STATES.npz` compares one bout played with the same policies and seed in both environments and reports the first decision at which actions, references or joint positions differ.
