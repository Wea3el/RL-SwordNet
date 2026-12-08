# A2 and the 30 s match: where A2 stands against A1's list of 2026-12-07

The A1 side sent an eight-point list describing its current 30 s training setup and what A2 has to match. This page goes through the list point by point: what the A2 code does now, where it is, and what still has to be agreed with the A1 side. Check results are at the end.

The A1 code for this setup is not on GitHub yet (`origin/A1` is still the 25 November release), so everything here follows the wording of the list. Each place where the list left a choice open is marked **assumed** and collected under [To settle with the A1 side](#to-settle-with-the-a1-side).

## Short version

- The A2 environment can now play the match: cumulative score for 30 s, play continues after a hit, the 2 mm / 20 ms re-arm rule, one settlement per sustained foul. It is opt-in (`A2Config(match=True)` or `reset(match=True)`); the first-touch game that all earlier results used is unchanged.
- The trainer has a `match` stage with the reward of the list (own new points minus the opponent's new points) and its stop handling (a stopped bout is cut and bootstrapped, never scored).
- **No A2 policy has been trained in this format yet, and today's policies cannot play it.** Every policy up to v6c learned "the first touch ends the bout" and has never played on after a hit. In the check below, none of 72 bouts of the v6b finals reached 30 s: each ended in a safety stop, on average after 0.4 to 4.3 s. `tools/a2_launch_m1.sh` starts the training for the new format; it has not been launched because the contact setting has to be agreed first.
- **Two findings need a team decision before that training means much:** the list's stop handling gives a policy no reason to avoid safety stops (see [Check results](#check-results), finding 2), and A1's contact value (0.01, 1) stops A2 against A2 at the first blade clash, as the shared value does (finding 3).
- The frozen side-swapped test, the labelled video and the hand-over bundle (weights, normalisation, observation definition, action scaling, code version) exist as tools.

## Point by point

| # | List item | A2 now | Where |
|---|---|---|---|
| 1 | 30 s on the clock once both are ready; a valid hit is 1 point, simultaneous hits 1 each; play continues, no reset; an attributed foul gives the other side 1 point; the higher score wins at the end | Done in match mode. The clock starts at reset, with both robots at rest in the common guard (the A2 environment has no separate preparation phase because both start ready). **Assumed:** a double or ambiguous foul gives no point; a new foul in the same 1 ms tick as a hit takes precedence (the shared tick order), so that hit does not score | `A2Duel.reset`, `A2Duel._match_tick` in [`sim/a2_env.py`](../sim/a2_env.py) |
| 2 | No point per frame; after a hit the whole blade must be more than 2 mm outside every active region for 20 ms before it scores again; a sustained foul is settled once | Done. Clearance is checked at every 1 ms tick; 20 consecutive ticks above 2 mm re-arm. **Assumed:** "the same sustained foul" = forbidden contact between the same parties (robot-robot, a robot with itself, a robot with the floor). It is settled once, and those parties can be charged again only after they have not touched each other for 20 ms (legal blade contact does not count as touching) | `REARM_CLEAR_M`, `REARM_TICKS`, `_match_tick` |
| 3 | Reward = own new points minus the opponent's new points; nothing for action names, number of attacks, blade contact, survival or winning | Done in stage `match`: that reward per 20 ms step, no shaping, no end bonus. The older stages keep their terminal +1/-1 and their labelled training-only shaping | `STAGES['match']` in [`sim/a2_train.py`](../sim/a2_train.py) |
| 4 | A1's course is 50 % self-play, 35 % threat training, 15 % static-target practice; A2 need not copy it but must train continuous sparring in which both sides can score | Ready, **not run yet**. Default game mix of stage `match`: self-play 50 %, own snapshot pool 20 %, league 15 % (frozen attackers and other seeds, all of whom can score), static-guard attack practice 15 % | `tools/a2_launch_m1.sh` |
| 5 | Same model, targets, joint limits, torque limits and low-level control; 1 ms physics, 10 ms control, 20 ms decisions; one contact setting for both sides | Model, limits, controller and clocks were already the shared ones. The contact setting is a switch: `--contact shared` (scene default, solref 0.02), `a1c` = (0.01, 1) as the A1 side reported, `c2` = (0.003, 1), or any `timeconst,dampratio`. It sets the blade and sword-guard collision geoms of both robots | `contact_solref`, `A2Config.blade_contact_solref` |
| 6 | 89 public values: the 83, both scores, both can-score flags, both re-arm progress values; A2's 85-value interface needs an explicit mapping | The A2 observation now has 91 entries: the 83, A2's two task-mode flags, and the six match values. The public 89 are `obs[PUBLIC_OBS]`; the mapping is a table in code and is written into every exported bundle. Policies trained in stage `match` read all 91. The older 85-input policies still run, but they do not see score or re-arm state, so they are not what the list asks for | `observation_layout`, `PUBLIC_OBS` |
| 7 | Mechanical safety events still stop the bout; no blame from "which joint hit its limit"; an unattributable stop is not a draw: cut the training segment there and bootstrap; numerical and evidence faults are not fouls | Done in match mode. A stop is reported as `safety_stop` (penetration, joint-limit force, joint outside its range, actuator cap) or `invalid` (numerical or evidence fault). Neither gives a point, a foul or a draw; the score up to the stop is kept. The trainer keeps the data up to the last completed decision and bootstraps the cut with the critic. `--void-blame` (v6: blame the robot whose joint limit was named) is refused in stage `match`. `--void-reward X` (v4-v6c: score a stop for both sides) is off by default; if given, the trainer prints that it is a training-only departure from the list and records it in the run's `config.json` | `SAFETY_FAULTS`, `A2Duel._invalid`, `Worker.segment` |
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
| 85-86 | own score, opponent score (points x 0.1) | 83-84 |
| 87-88 | own can-score, opponent can-score (1 or 0) | 85-86 |
| 89-90 | own re-arm progress, opponent re-arm progress (1 when armed, else the fraction of the 20 ms done) | 87-88 |

Entries 28-48 are A2's own control state. If A1 keeps its skill state in the same positions of "the 83", the two sides agree on 62 physical values plus the 6 match values and each has 21 private ones; that needs confirming once the A1 code is visible.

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

The bundle's `a2_policy_standalone.py` runs the policy and its command governor with numpy only, so the A1 environment can host an A2 policy from the bundle: build the observation described in `manifest.json` every 20 ms, call `policy.action`, and pass the governor's joint targets to the shared position controller every 10 ms.

## To settle with the A1 side

1. **Contact setting.** (0.01, 1) or (0.003, 1), and on which geoms (A2's switch sets blade and sword guard on both robots). The check results below show how each behaves in A2-speed play.
2. **The six match values in the observation.** Their order and scaling (A2: own before opponent; score x 0.1), and whether A1's "83" are the same 83.
3. **Fouls that cannot be pinned on one robot.** A2 gives no point for a double or ambiguous foul. Related: the shared contact monitor treats every robot-to-robot non-blade contact as ambiguous for the rest of a round once the blades have touched. In a 30 s bout that covers almost everything after the first clash, so nearly all such fouls would go unpunished. Does the A1 code reset this?
4. **What counts as one sustained foul**, and the same-tick order of a new foul and a hit (see points 1 and 2 of the table).
5. **Which stops are mechanical safety stops** and which are numerical or evidence faults (A2's split is `SAFETY_FAULTS`).
6. **Repeated shallow re-entries.** The 2 mm / 20 ms re-arm limits how fast one blade can score again but does not stop it; the check results give the measured rate.
7. **Who hosts the test.** The A2 runner puts A2 policies or a static guard on either side. For A1 against A2 either the A1 environment hosts A2 from the bundle, or A1's executor needs a small adapter to this runner's `act` interface.

## Check results

Run on 2026-12-07 (Slurm job 25950325). Files: [`results/a2_matchmode/`](../results/a2_matchmode/), video [`media/a2_matchmode/match_v6b_c2_bout0.mp4`](../media/a2_matchmode/match_v6b_c2_bout0.mp4).

**Tests.** `python -m unittest tests.test_a2_match tests.test_a2_env`: 17 tests pass. They cover the observation layout, one point per hit until re-armed, same-tick hits by both robots, one settlement per sustained foul, an unattributed foul giving no point, a fault stopping the bout, a real bout continuing after a hit, the fast referee agreeing with the original scorer and contact monitor at every tick in match mode, and old 85-input checkpoints loading into a 91-input learner as the same function.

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

**Repeat-hit probe.** [`tools/a2_match_farm_probe.py`](../tools/a2_match_farm_probe.py) lets seed 0 hit the static guard, then replays its own accepted joint references backwards and forwards so the blade leaves the target and comes back in along the same path. The bout ran the full 30 s and scored 51 points: the first hit at 1.04 s, then one about every 0.5 s. The result is the same under C2 and under (0.01, 1) (51 : 3 and 51 : 2; the opponent's points are seed 0's own fouls on the guard's arm).

**Training smoke run.** Stage `match`, C2, started from the v6b seed 0 end state, 2 workers, 3 updates and a resume: the learner widened to 91 inputs and the resume kept them. All 7 bouts it played ended in a safety stop, after about 3.5 s in self-play. This checks the pipeline and nothing else.

**Hand-over bundle.** Exported for v6b seed 0: the numpy-only policy matches the torch policy within 1.3e-06 and the standalone command governor is identical.

### Findings

1. **Today's A2 policies do not play a 30 s bout.** After a hit they keep pushing forward, because in their training the bout was over at that moment. Against the static guard the sequence is the same in every bout: hit at about 0.5 to 1 s, then a foul on the guard's arm, then joint 5 against its limit and a safety stop. This is expected from how they were trained and is the reason for the `match` stage.
2. **The list's stop handling puts no cost on a safety stop.** Under point 7 a stopped bout is cut and bootstrapped. A policy that scores and then drives itself into a stop keeps its points and loses nothing, so the reward alone does not teach it to withdraw. The repeat-hit probe shows that withdrawing is physically possible and worth about 50 points per bout against a static defender, so the incentive exists through the value of future points, but only if the policy first learns that playing on yields them. Options: (a) follow the list exactly and see whether training gets there; (b) add a training-only cost per stop with `--void-reward` (for example -1 to both sides), labelled as a departure; (c) ask the A1 side how their training avoids the same trap. This is a team decision; the default follows the list.
3. **Contact setting.** With (0.01, 1) two A2 policies stop at the first blade clash (0.42 s, penetration), exactly as under the shared (0.02, 1). With C2 (0.003, 1) the clash is survived and all 8 bouts went on to hits. So (0.01, 1) is not stiff enough for blade speeds A2 reaches. A1's skills may be slower and not show this; an A1 against A2 bout at (0.01, 1) is the test that would settle it.
4. **Fouls after a blade clash go unpunished.** 22 robot-to-robot fouls in the C2 bouts gave no point because the shared contact monitor calls every non-blade contact between the robots ambiguous once the blades have touched (item 3 of the list above).
5. **The re-arm rule allows about two points per second** against a defender that does not move (the probe). Against a moving opponent it will be lower, but a policy trained on this reward will look for it.
6. **A sustained floor contact that bounces is charged per bounce** (38 points in one bout). That follows from "one settlement per sustained contact" with a 20 ms release; whether it is intended is item 4 of the list above.
