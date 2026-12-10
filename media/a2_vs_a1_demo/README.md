# A2 against A1: clips for the demo

Five full 30 s bouts, all played inside A1's unedited release environment (`a1-entry-25869641`), A2 as policy plus its reference limiter with J5 kept 5° inside. Each file is here as `.mp4` and `.gif`. The score bar in the video names the left and right robot.

| File | A2 is | Result | Hits, A2 : A1 | Fouls, A2 : A1 | What to say |
|---|---|---|---|---|---|
| `1_A2_wins_5-2_exchange` | right | A2 wins 5 : 2 | 4 : 2 | 0 : 1 | The best exchange. Between 15 s and 21 s the hits alternate: A2, A1, A2, A2, A1. A1's sword touches the floor at 22 s (its foul). |
| `2_A2_wins_4-2_no_fouls` | left | A2 wins 4 : 2 | 4 : 2 | 0 : 0 | No foul by either side. A1 scores at 5 s and 20 s, A2 answers with four hits from 21 s. |
| `3_A1_wins_4-3_A2_loses_on_fouls` | left | A1 wins 4 : 3 | 3 : 2 | 2 : 0 | The usual result. A2 lands more hits and loses on its own two fouls. |
| `4_m5_after_2h_A2_wins_5-2` | left | A2 wins 5 : 2 | 4 : 2 | 0 : 1 | The m5 training run two hours in (update 200). Three of its four hits come from one engagement. |
| `5_m5_after_3h_A1_wins_3-2` | left | A1 wins 3 : 2 | 2 : 2 | 1 : 0 | The same starting position one hour later (update 300). |

Clips 1 to 3 are the starting policy (m1 seed 0, update 1,360), still the best A2 player against A1. Clips 4 and 5 are snapshots of `main_m5_s0`.

These are picked bouts, not typical ones. Over 224 bouts of the starting policy against A1, A2 wins 8 of the 95 that reach 30 s and A1 wins 86; A2 gives away 671 fouls to A1's 177.

| File | Seed | Copied from |
|---|---|---|
| 1 | 20261215 | `media/a2_in_a1/ref_dec9/` |
| 2 | 20262214 | `media/a2_in_a1/wins_dec9/c_4to2_no_fouls/` |
| 3 | 20261210 | `media/a2_in_a1/clean_dec9/` |
| 4 | 20261211 | `media/a2_in_a1/m5_u200_dec9/b_5to2/` |
| 5 | 20261211 | `media/a2_in_a1/m5_dec9/` |

Each source folder has a `manifest.json` with the bout record and the release receipt. Left out on purpose: the 11 : 1, 10 : 5 and 8 : 4 wins, where the score comes from one blade held on the target. See `docs/a2_updates.md`, entry of 2026-12-09 22:45.
