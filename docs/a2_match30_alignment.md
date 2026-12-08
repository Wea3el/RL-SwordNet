# A2 and the 30 s match: where A2 stands against A1's list of 2026-12-07

The A1 side sent an eight-point list describing its current 30 s training setup and what A2 has to match. This page goes through the list point by point: what the A2 code does now, where it is, and what still has to be agreed with the A1 side. Check results are at the end.

The first version of this page was written from the wording of the list alone. The A1 side then published its code (`origin/A1` commit 9d8db0b, folder `releases/a1-entry-25869641/`, pushed 2026-12-07 18:42 New York time). [Compared with A1's published code](#compared-with-a1s-published-code) says what was checked against it, what A2 changed to match (rule version `a2_match30_v2_candidate`) and what still differs.

## Short version

- The A2 environment can now play the match: cumulative score for 30 s, play continues after a hit, the 2 mm / 20 ms re-arm rule, one settlement per sustained foul. It is opt-in (`A2Config(match=True)` or `reset(match=True)`); the first-touch game that all earlier results used is unchanged.
- The trainer has a `match` stage with the reward of the list (own new points minus the opponent's new points) and its stop handling (a stopped bout is cut and bootstrapped, never scored).
- **No A2 policy has been trained in this format yet, and today's policies cannot play it.** Every policy up to v6c learned "the first touch ends the bout" and has never played on after a hit. In the check below, none of 72 bouts of the v6b finals reached 30 s: each ended in a safety stop, on average after 0.4 to 4.3 s. `tools/a2_launch_m1.sh` starts the training for the new format; it has not been launched because the contact setting has to be agreed first.
- **A1's environment is more than the list.** Its release adds layers that A2's environment does not have: a different rule for how deep and how long blades may overlap, a safety cut-off for a blade pressed into an arm, a shared reference filter near joint limits, and its own classification of stops. The scoring of ordinary hits and fouls now matches between the two; these layers do not. The reliable way to remove the difference is to train and test A2 inside A1's released environment, which already has a mode for two continuous players and one for A1 against A2 (see [Compared with A1's published code](#compared-with-a1s-published-code)).
- **Two findings need a team decision before training means much:** the stop handling (the list's and A1's code agree) gives a policy no reason to avoid safety stops (see [Check results](#check-results), finding 2), and in A2's environment A1's contact value (0.01, 1) stops A2 against A2 at the first blade clash (finding 3).
- The frozen side-swapped test, the labelled video and the hand-over bundle (weights, normalisation, observation definition, action scaling, code version) exist as tools.

## Point by point

| # | List item | A2 now | Where |
|---|---|---|---|
| 1 | 30 s on the clock once both are ready; a valid hit is 1 point, simultaneous hits 1 each; play continues, no reset; an attributed foul gives the other side 1 point; the higher score wins at the end | Done in match mode. The clock starts at reset, with both robots at rest in the common guard (the A2 environment has no separate preparation phase because both start ready). As in A1's code: a double foul gives one point each way; a contact that cannot be attributed is recorded without a point and play continues; a new attributed foul in the same 1 ms tick as a hit takes precedence, so that hit does not score and the entry is used up | `A2Duel.reset`, `A2Duel._match_tick` in [`sim/a2_env.py`](../sim/a2_env.py) |
| 2 | No point per frame; after a hit the whole blade must be more than 2 mm outside every active region for 20 ms before it scores again; a sustained foul is settled once | Done. Clearance is checked at every 1 ms tick; the blade re-arms 20 ms after its first sample above 2 mm, as in A1's code. Sustained fouls: A2 treats forbidden contact between the same parties (robot-robot, a robot with itself, a robot with the floor) as one foul, settled once; those parties can be charged again only after they have not touched each other for 20 ms. **Differs from A1**, which tracks each robot and each pair of physical parts (see below) | `REARM_CLEAR_M`, `REARM_TICKS`, `_match_tick` |
| 3 | Reward = own new points minus the opponent's new points; nothing for action names, number of attacks, blade contact, survival or winning | Done in stage `match`: that reward per 20 ms step, no shaping, no end bonus. The older stages keep their terminal +1/-1 and their labelled training-only shaping | `STAGES['match']` in [`sim/a2_train.py`](../sim/a2_train.py) |
| 4 | A1's course is 50 % self-play, 35 % threat training, 15 % static-target practice; A2 need not copy it but must train continuous sparring in which both sides can score | Ready, **not run yet**. Default game mix of stage `match`: self-play 50 %, own snapshot pool 20 %, league 15 % (frozen attackers and other seeds, all of whom can score), static-guard attack practice 15 % | `tools/a2_launch_m1.sh` |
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
# NOT launched yet: needs the contact setting and the stop-handling decision (Check results, finding 2)
bash tools/a2_launch_m1.sh CONTACT

# frozen side-swapped match with a labelled video of the first bout
sbatch --account=torch_pr_1066_general tools/a2_match.sbatch results/a2_match/NAME CONTACT \
  'A2 v6b seed 0=checkpoints/a2_v6b/a2_v6b_s0_u01800.pt' 'A2 v6b seed 2=checkpoints/a2_v6b/a2_v6b_s2_u01770.pt' --bouts 4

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
| Clock | 30 s, starting after a preparation phase in which both hold their start references until settled | 30 s from reset; both start at rest in the common guard | to confirm |
| Contact stiffness | blade segments and guard of both robots at solref (0.01, 1) | same geoms; value chosen with `--contact` | A2 can match it |
| Blade overlap | `sampled_weapon_validity_candidate_v2`: blade-guard overlap may exceed 5 mm for up to 10 ms per encounter (hard limit 6 mm); blade-blade contact is judged by a separate rule on the blade cores | the original check: any contact deeper than 5 mm stops the bout | **no** |
| Blade pressed into an arm or handle | `sword_contact_safety_cutoff_candidate_v2`: deeper than 5 mm is an identified safety cut-off | covered by the same 5 mm check, not identified separately | **no** |
| Contact attribution when the contact patch changes | `contact_manifold_candidate_v1` | A2's own handling of settled contacts in `a2_env.py` | **no** |
| Reference near joint limits | a shared reference filter (`shared_limit_handoff_candidate_v3`) | A2's governor: 2 rad/s, 0.10 rad tracking leash, interior margins of 1 to 5 degrees | **no** |
| A2's control inside A1's mixed environment | `a1_a2_duel.py`: rate limit only (0.02 rad per 10 ms), no leash, no interior margins | - | differs from what A2 policies are trained with |
| Safety stop | joint-limit force or a confirmed joint-limit excess, and the blade-in-arm cut-off: no result; training keeps the prefix up to the previous observation and bootstraps | same handling; A2's list of safety stops is wider (`SAFETY_FAULTS`: also 5 mm penetration, joint outside its range, actuator cap, command outside bounds) | handling yes, list **no** |
| Numerical or contact-evidence fault | the round is discarded | same (changed in v2) | yes |
| Unknown fault, actuator cap | hard failure | a safety stop | **no** |

What follows from the table:

1. **Ordinary scoring and the observation now agree.** A policy trained in A2's match mode sees the same 89 values and the same points for hits and attributed fouls as in A1's environment.
2. **When a bout stops does not agree.** The differences marked "no" decide whether a clash or a press against a joint limit ends the bout. A2's check results below (every bout of today's policies ends in a safety stop) were measured with A2's stop rules and say nothing certain about A1's environment. In particular the finding that (0.01, 1) stops A2 at the first blade clash was measured with the plain 5 mm check, which A1 has replaced.
3. **The clean way to agree is one environment.** A1's runtime builds all three combinations on one physics: `kind="graph"` (A1 against A1), `"mixed"` (A1 against a continuous player) and `"a2"` (two continuous players). Training A2 with `kind="a2"` and testing with `kind="mixed"` would use A1's exact referee and stop rules. Two things have to be settled with the A1 side first: which reference governor the continuous player gets (theirs has no leash and no margins), and an adapter for A2's policies (their loader `a2_frozen_policy.py` accepts only the 83-input v3 snapshots; A1's README says the 85-input v6 mapping "has not been mapped or validated").
4. **The A1 release runs on this cluster.** Its own `prepare-scene`, `verify` and `smoke` commands pass with A2's Python environment (MuJoCo 3.4.0; PyTorch 2.15 where the release pins 2.7.0). See [Check results](#check-results).

A1's README also asks, for the first mixed test: fixed A2 checkpoint; both policy versions, the seed and the slot assignment recorded; the same cases with slots swapped; safety-stopped rounds reported separately from completed ones; and for a stopped round the full stop diagnostics plus a short trace of both robots' actions, joint positions and velocities and references. A2's runner [`sim/a2_match.py`](../sim/a2_match.py) records all of these: checkpoint hashes, seed and sides per bout, completed and stopped bouts in separate counts with the stop reason, and with `--states` the whole trace of every bout (joint positions and velocities, both actions, both governed references, score, every 20 ms).

## Still to settle with the A1 side

1. **One environment for the formal test and for A2's match training** (point 3 above), including the continuous player's reference governor.
2. **Contact value.** (0.01, 1) or (0.003, 1). Needs an A2 against A2 and an A1 against A2 check inside A1's environment, because the overlap rule differs.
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
3. **Contact setting.** In A2's environment, with (0.01, 1) two A2 policies stop at the first blade clash (0.42 s, penetration deeper than 5 mm), exactly as under the shared (0.02, 1). With C2 (0.003, 1) the clash is survived and all 8 bouts went on to hits. This was measured with the plain 5 mm check. A1's environment replaces that check for blade and guard contact, so the same clash may be allowed there; an A2 against A2 bout inside A1's environment is the test that would settle it.
4. **Fouls after a blade clash go unpunished.** 22 robot-to-robot fouls in the C2 bouts gave no point because the shared contact monitor calls every non-blade contact between the robots ambiguous once the blades have touched (item 4 under [Still to settle](#still-to-settle-with-the-a1-side)).
5. **The re-arm rule allows about two points per second** against a defender that does not move (the probe). Against a moving opponent it will be lower, but a policy trained on this reward will look for it.
6. **A sustained floor contact that bounces is charged per bounce** (38 points in one bout). That follows from "one settlement per sustained contact" with a 20 ms release; A1's bookkeeping would charge it the same way, because the same pair of parts is apart for more than 20 ms between bounces.
