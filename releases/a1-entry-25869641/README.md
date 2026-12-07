# A1 entry-25869641: frozen peer-test baseline

Current tested A1 baseline and matching source for Wesley's integration tests. This is not a global-best or complete-capability claim; A1-versus-A2 performance remains untested.

## Exact identity

| Item | Value |
|---|---|
| Training job | `25869641`, final complete update boundary |
| This training phase | 48 updates, 138 episodes |
| Checkpoint SHA256 | `ce12b877c0f1a1b90563bc30e6c6f8bc4bc4cca847327d83379346931ae576a9` |
| Policy weights SHA256 | `b03eb40e6e56c2672576fe03c7160eedb068d42524152967d81880258b1aceff` |
| Training source identity SHA256 | `f89134fb4153ec56e54314a572e106727816597f31fb245973ab580f163b5afd` |
| Policy input / output | 89 public values; 181 A1 features including private own-graph state; 36 discrete actions |
| Timing | 1 ms physics, 10 ms control, 20 ms policy decisions; 30 s competitive round |

The counts describe this phase, not lifetime training or training duration. It inherited the 11-update/32-episode entry parent through weights-only migration with new optimizer, random streams and opponent history. This is neither the newer 182-feature response candidate nor the old `parent-v22/checkpoint.pt` development fixture.

`checkpoint.pt` holds the weights; `release.json` binds the files. `runtime/` contains runnable source/model assets; `source_archive/` preserves training source/provenance. Label the policy **A1 entry-25869641** in logs and videos.

The original compiled scene is distributed as seven gzip parts, at most 32 MiB each, totalling 205,625,178 compressed bytes (roughly 200 MB to download). `prepare-scene` restores the original 518,834,912-byte `scene/scene.mjb` and checks SHA256 `0d15d650850306d089d1aac5c16acb3a453d38546dc4a949d9d45c4fe786b51d`. Recompiling the XML did not reproduce those bytes; use the supplied parts rather than substituting a recompiled scene. The restored MJB is local and Git-ignored.

## Rules and compatibility

The environment uses a versioned shared-control/safety research candidate: whole-blade entry scores +1; simultaneous hits score +1 each; scoring does not reset poses, actions or time. A blade must clear all active targets by >2 mm for 20 ms to rearm. Attributed fouls score for the opponent; repeated held component-pair contacts require 20 ms geometric release before another point. Ordinary ambiguous contacts are recorded without points and continue only while native safety checks pass.

Safety stops have no match result; only a validated earlier prefix can train. Untrusted local numerical/contact evidence discards the round; unknown/contradictory faults remain hard failures. Aborted scores are diagnostic. Reward is only the score-difference increment, without action, contact, survival or terminal bonuses.

Blade/guard contact uses `solref=(0.01, 1)`, different from Wesley's C2 `(0.003, 1)`; results do not transfer automatically. Preserve the bundled model, control, scoring, safety and team motion-curve provenance. Raw ASE motion data is not required or redistributed.

A2 v6's 85-value observations, task flags, normalization and control have not been mapped or validated here. Silent padding/truncation is not a fair comparison. Physical slots `a1`/`a2` are not policy families: both self-play slots use A1 graph policies.

## What the frozen evaluation establishes

Fourteen fixed conditions × initial/final policies produced 28 runs: each policy had 12 full 30 s rounds and two safety aborts. All complete pairs had unchanged net scores and target-hit counts, so stronger performance was not demonstrated. Opponents were passive/reference graph policies and a fixed initial A1, never continuous A2. General defence success is unmeasured. See [evaluation_summary.json](evaluation_summary.json).

Release checks also restored the original scene from a clean staged-Git copy and
loaded the policy without the original workspace. A predeclared sampled
self-play check (seed 20261207) stopped at 4.049 s with
`sword_arm_safety_cutoff`, score-at-stop 0:0. This is a retained safety interruption,
not a draw or a full-match pass. A separate deterministic check completed 30 s,
but both policies chose wait at all 1,500 decisions, finishing 0:0; this verifies
the clock and interface, not active combat. The two-step interface check and
24 pure tests passed; see [verification_summary.json](verification_summary.json).

## A2 testing coordination and A1-only improvements

We maintain A1; the A2 tester maintains A2. The released A1 is available for
integration testing, but is not guaranteed to finish every interaction without
a safety stop. The 4.049 s interruption above occurred in **A1 versus A1**, not
in an A2 test. Its compact summary does not identify the underlying contact or
joint fault; `sword_arm_safety_cutoff` is a shared status for several physical
safety stops, not proof of a particular collision or of which agent caused it.

For the first mixed-policy comparison, please:

- Keep A2's checkpoint fixed and record both policy versions, the random seed
  and the physical slot assignment. Use the same cases for the baseline and
  updated A1, including swapped slots.
- Confirm one agreed set of physics, control limits, timing, scoring and safety
  rules, and validate the observation/control adapter before interpreting
  results. Do not silently substitute either team's different environment.
- If a round stops, preserve the full terminal diagnostics (including
  `round_isolation.classification` and original fault details when present),
  plus a short pre-stop trace of both agents' actions, joint positions/velocities
  and nominal/effective control references. The published peer helper currently
  saves a compact summary, not this complete failure trace.
- Report safety-aborted rounds separately from completed rounds. Do not disable
  safety checks to obtain a full match or assign responsibility from the stopped
  robot's identity alone.

Our proposed next step is to improve **A1 only** using reproducible cases against
the frozen A2: first establish whether A1 had a legal way to avoid the state,
then improve its timing, withdrawal and recovery choices. A missing usable exit
is an action-interface gap, not something more training alone can fix. These
are planned changes, not capabilities already demonstrated by this release.

Training and evaluation must use the same declared A1 execution mechanisms;
there will be no hidden automatic recovery or unilateral change to shared
physics, torque limits or scoring. Compare completion and stop reasons alongside
valid hits, hits conceded and active choices: waiting for the whole round is not
an improvement in combat. A1-only changes cannot guarantee no safety stops
against arbitrary A2 behaviour. Environment or A2-side causes require joint
review rather than indefinitely weakening A1 to compensate.

## Start here

Run native tests locally or on an allocated cluster compute node, not by default on a login node. These tools do not submit training jobs. From the repository root, install the release dependencies, restore the scene, then verify and run bounded frozen-policy tests:

```sh
python -m pip install -r releases/a1-entry-25869641/requirements-peer.txt
python -I -B releases/a1-entry-25869641/peer.py prepare-scene
python -I -B releases/a1-entry-25869641/peer.py verify
python -I -B releases/a1-entry-25869641/peer.py smoke --output /tmp/a1-smoke.json
python -I -B releases/a1-entry-25869641/peer.py selfplay --output /tmp/a1-selfplay.json
```

Output files must not already exist; choose new paths for subsequent runs. `selfplay` means **frozen A1 versus frozen A1**, not A1 versus A2. `verify` checks identity, not combat performance. The smoke test is a short interface check; safety-aborted self-play must be reported separately from full matches.

The default samples the frozen policy with the recorded seed. `--deterministic`
uses greedy action selection; in the tested initial condition it waited for the
whole round. Do not substitute that result for evidence of active combat.

For the Python API, load `peer.py` by file path with `importlib`, then use `env = peer.make_graph_env(); obs = env.reset(); policy, proof = peer.load_policy(env)` and `decision = policy.act(obs['a1'], generator=...)` with a seeded PyTorch generator. Pass the complete own-graph observation, not a bare 89-value vector.
Keep this release's `sim` imports isolated from Wesley's existing `sim` namespace, preferably in a separate process. Integrating A2 requires a separate observation/control adapter and validation.

Frozen inference was checked locally with Python 3.13.11, PyTorch 2.7.0+cu128 (CPU inference), NumPy 2.5.4, SciPy 1.16.3, MuJoCo 3.4.0 and Pillow 11.3. A GPU is not required. The exact original cluster versions remain in `release.json` under `original_runtime`; this is cross-environment inference validation, not exact training resumption. Validate the shared A2 interface before interpreting mixed-policy results.
