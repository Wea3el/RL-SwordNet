# A2 m1 final policies (first training in the 30 s match format)

Frozen actor + observation normalisation of the three m1 seeds at the end of training (8 December 2026, 09:35, 11.2 h per seed). m1 is the first A2 training in the 30 s match (`MATCH_RULE_VERSION = a2_match30_v2_candidate`): cumulative score, reward = own new points minus the opponent's, a stopped bout cut and bootstrapped without cost, blade and guard contact at A1's value `solref=(0.01, 1)`. It started from the v6c end states ([`../a2_v6c`](../a2_v6c)); the update counter restarts at 0. Each `config_sN.json` is the trainer's configuration of that seed.

**These are records of a failed approach, not players.** None of them fences, and none of them plays inside A1's released environment. Use them to reproduce the results below, not as a starting point.

| File | Seed | Update | Decisions trained | SHA-256 |
|---|---|---|---|---|
| `a2_m1_s0_u01360.pt` | 0 | 1360 | 11.9 million | `c9870593f049d9cf05d5c2db80b67628244e1b9a448935b47d773636fb88b54d` |
| `a2_m1_s1_u01110.pt` | 1 | 1110 | 9.4 million | `97ab5bd112a4f7a59c67548cfe1e3c57147f15f713abdc35e55c5ebac85fd1af` |
| `a2_m1_s2_u01430.pt` | 2 | 1430 | 12.1 million | `2e56e0d9dbe52a6a4b129d8ff342136922ab771e6d580f022841365aaaa660ba` |

Frozen checks (sampled actions; files in [`results/a2_matchmode/m1_final`](../../results/a2_matchmode/m1_final) and [`results/a2_in_a1/m1_final`](../../results/a2_in_a1/m1_final), write-up in [`docs/a2_updates.md`](../../docs/a2_updates.md), entry of 8 December 10:30):

- **Seed 2** trades hits with itself: in A2's environment 16 of 16 bouts run 30 s with 230 to 252 hits per side, no foul and no blade contact ([video](../../media/a2_matchmode/m1_s2_u1430_selfplay_30s.mp4)). Against a static guard it scores no hit. Inside A1's environment it stops at 0.3 to 1.1 s in 40 of 40 bouts against itself.
- **Seed 0** stops against itself at 0.6 s at the first blade clash and scores 3 hits in 8 bouts against a static guard.
- **Seed 1** never attacks: 0 : 0 against itself and against a static guard in every bout.

Same file format and loading as the v6b files (see [`../a2_v6b/README.md`](../a2_v6b/README.md)), with a 91-input observation: the 85 inputs of v6 plus 6 match values (`sim.a2_env.A2Duel` with `A2Config(match=True)`). Frozen match: `python -m sim.a2_match --policies "s2=checkpoints/a2_m1/a2_m1_s2_u01430.pt" static --self-play --contact a1c --stochastic --out match.json`.
