# A2 v6c final policies (evaluated)

Frozen actor + observation normalisation of the three v6c seeds when training was stopped (7 December 2026, 19:55, after 3 h 43 min of the last 6 h link). v6c continued from the v6b end state ([`../a2_v6b`](../a2_v6b)) with more defence drills (practice .10 / drill .50); its update counter restarts at 0. These files are byte-identical to the snapshots evaluated in [`results/a2_v6c/final`](../../results/a2_v6c/final) and shown in [`media/a2_v6c_final`](../../media/a2_v6c_final); training history is in [`docs/a2_updates.md`](../../docs/a2_updates.md).

| File | Seed | Update (since v6b) | SHA-256 |
|---|---|---|---|
| `a2_v6c_s0_u00410.pt` | 0 | 410 | `619b39a68c9dbd0b440de69a1dad9520457db8a64345561a8bf604760570f5c2` |
| `a2_v6c_s1_u00440.pt` | 1 | 440 | `83f5d8c5b4205c100c1eb4daf0966a6eab7eef6336b2a8d990206c8a7e97fdba` |
| `a2_v6c_s2_u00390.pt` | 2 | 390 | `ed5497bdd77de469c3549553ea3d130bbd5aa4c0244bb3a29505f2965779d516` |

Frozen evaluation (mean action): seed 0 and seed 2 hit the left, right and upper targets 40/40 under both physics settings; seed 1 fails the upper target (own foul, 40/40). With sampled actions seed 2 hits upper in 24/40 (own fouls). Defence, C2 candidate physics, defended out of 42 per region (left / right / upper): seed 0 14 / 31 / 31, seed 1 0 / 9 / 0, seed 2 0 / 21 / 36. Seed 0's right "defence" is mostly the attacker's blade landing on the defender's handle (an attacker foul), not a parry. Defence numbers hold only under C2 (blade and guard contact `solref=(0.003, 1)`, not adopted by the team); under the shared physics the upper blocks void. Against attackers they were not trained on, none of the seeds blocks.

Seed 0 is the most complete single policy. Seed 1 is a failed seed on both tasks and is kept for the record.

Mid-run snapshots, kept because the 30 s match study in [`results/a2_match30`](../../results/a2_match30) was run with them (taken 18:20, never given a frozen strike or defence evaluation; use the finals above for anything new):

| File | Seed | Update (since v6b) | SHA-256 |
|---|---|---|---|
| `a2_v6c_s0_u00240_inprogress.pt` | 0 | 240 | `55e3e7a5c7220a0600228024b2bd7d4e3c817945e500ec0a4feb25fd3e294fa7` |
| `a2_v6c_s1_u00260_inprogress.pt` | 1 | 260 | `3e36b3bf3051be477c57f5b9c89b1a5c62084f27ff737ffa2be0c59160faeb5b` |
| `a2_v6c_s2_u00220_inprogress.pt` | 2 | 220 | `e9662bba34b19254c95975ee059c091c2fcbc2b4693e9d8b7d73da57b1cd85fa` |

Same format and loading as the v6b files (see [`../a2_v6b/README.md`](../a2_v6b/README.md)): 85-input observation, 7-D joint-target increment every 20 ms.
