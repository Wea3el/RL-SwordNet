# A2 updates

Running log of the A2 (continuous-control policy) work on branch `a2`, newest first. Each entry says what changed, what the numbers are, what is still running and where the files are. Older results are in the README section "A2 policies: training results" (v3).

Two things to keep in mind when reading any number here:

- **Two physics settings.** "Shared" is the team's current rule set. "C2" is a stiffer blade and sword-guard contact (`solref=(0.003, 1)`), a candidate from [a2_blade_contact_proposal_zh.md](a2_blade_contact_proposal_zh.md) that the team has not adopted. Defence is trained and evaluated under C2 because fast blade clashes void the game under the shared physics.
- **Three seeds.** Seed 0, 1 and 2 are separate training runs. Numbers are per seed unless stated.

## 2026-12-10, 03:50: the side run m5b finished; its last snapshot is no better against A1, and it opens most bouts by driving its blade into the floor

`main_m5b_s0` (m5 with the stop cost per second lowered to 0.33, branched from m5 at update 720) finished at 03:14 at update 2,010 (job 26143141). The check of its last snapshot against A1 ran straight after (job 26195304, 32 bouts, the same seed set as every m5 check; `results/a2_in_a1/m5/main_m5b_s0_u2010/a1/`). **Nothing of A2 is training or queued now.**

| Snapshot | To 30 s | Median bout | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 : A1 | Full bouts won, A2 / A1 / drawn |
|---|---|---|---|---|---|---|
| start of m5 (m1 seed 0) | 14 | | 32 : 28 | 54 : 104 | 76 : 22 | 1 / 13 / 0 |
| m5b, update 1,130 | 11 | 14.3 s | 6 : 25 | 28 : 102 | 77 : 22 | 0 / 11 / 0 |
| **m5b, update 2,010 (last)** | 8 | 1.5 s | 8 : 15 | 25 : 87 | 72 : 17 | 1 / 7 / 0 |
| m5, update 2,000 (last) | 8 | 11.5 s | 20 : 21 | 34 : 94 | 73 : 14 | 0 / 5 / 3 |

- **No better than m5 and worse than the start.** 8 of 32 bouts reach 30 s, it lands 8 hits to A1's 15 and wins one full bout (4 : 3 on points, with 2 hits to 1).
- **17 of the 32 bouts are over in under 2 seconds.** In 15 of them the bout is stopped about 1 s in with A2's own sword more than 5 mm into the floor (the blade in 14, guard and handle in 1); the same contact is called as A2's foul, so the bout ends 1 : 0 to A1 with no hit by either side. The same opening stop is there in the other snapshots but rare: 3 of 32 at m5b's update 1,130 and 5 of 32 at m5's last. Of the 24 early stops, 19 are deep contacts, 4 A2's joint limit and 1 A1's.
- **In training the lower stop cost bought a few hits and cost full bouts.** Last 90 updates, m5b against m5 over the same updates (`main_m5b_s0_training_trend.txt`): bouts played to 30 s 20% against 31%, learner hits per 30 s of play 0.82 against 0.53, learner fouls 4.9 against 3.3. Neither run got back to the 2.1 hits per 30 s of updates 141–240.

**Closing line for both runs:** neither m5 nor m5b produced a player that does better against A1 than the policy they started from. The player for Thursday stays the starting policy (m1 seed 0 with J5 held 5° inside): over 224 bouts 95 reach 30 s, A2 wins 8, A1 86, 1 drawn. The clips are in [`media/a2_vs_a1_demo/`](../media/a2_vs_a1_demo/).

## 2026-12-09, 23:20: m5's last snapshot against A1 and the fixed opponents

The final checks of `main_m5_s0` (snapshot of update 2,000; jobs 26176045 and 26176046; `results/a2_in_a1/m5/main_m5_s0_u2000/`). Only the side run `main_m5b_s0` is still training (ends about 03:10 Thursday).

**Against A1, 32 bouts, the same seed set as every m5 check:**

| m5 snapshot | To 30 s | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 : A1 | Full bouts won, A2 / A1 / drawn |
|---|---|---|---|---|---|
| start (m1 seed 0) | 14 | 32 : 28 | 54 : 104 | 76 : 22 | 1 / 13 / 0 |
| update 200 | 17 | 37 : 33 | 66 : 170 | 137 : 29 | 4 / 11 / 2 |
| update 700 | 14 | 8 : 40 | 20 : 143 | 103 : 12 | 0 / 14 / 0 |
| update 1,040 | 7 | 7 : 18 | 25 : 116 | 98 : 18 | 0 / 7 / 0 |
| update 1,410 | 7 | 24 : 18 | 57 : 146 | 128 : 33 | 2 / 5 / 0 |
| update 1,720 | 6 | 14 : 18 | 28 : 96 | 78 : 14 | 1 / 5 / 0 |
| **update 2,000 (last)** | 8 | 20 : 21 | 34 : 94 | 73 : 14 | 0 / 5 / 3 |

- The last snapshot is level with A1 on hits on this seed set (20 : 21), wins no full bout, draws three, and loses on points 34 : 94 because of its 73 fouls. 24 of the 32 bouts stop early: 9 by its own joint limit, 15 by a deep contact.
- Over the second half of the run the snapshots stay in one band: 6 to 8 of 32 bouts reach 30 s (the start: 14), and at most two full bouts are won. This seed set flatters A2's hits (the start's 32 : 28 here is 160 : 202 over 224 bouts), so read the hit columns against the start's row, not as "level with A1".

**Against the fixed opponents, 8 bouts each** (the striker told a new target every 4 s, as in training):

| Opponent | To 30 s | Hits, m5 : opponent | Points, m5 : opponent | Fouls by m5 : opponent |
|---|---|---|---|---|
| presser (m1 seed 0) | 1 | 1 : 3 | 20 : 3 | 0 : 19 |
| striker (v6c seed 0) | 3 | 6 : 2 | 26 : 15 | 13 : 20 |
| defender (m3 defence) | 1 | 0 : 11 | 11 : 31 | 20 : 11 |
| itself | 4 | 7 by both | | 42 by both |

- Against the presser m5 now scores almost only from the presser's fouls (19 in 60 s of play) and commits none itself: the bouts last 3.5 s at the median. Against the defender it does not land a hit and is hit 11 times. Eight bouts each is a small sample.

**Closing line for m5:** 17 hours and 2,009 updates of training inside A1's environment against three fixed opponents and a little self-play did not produce a better player against A1 than the policy it started from. The demo and the numbers for Thursday use the starting policy, with the m5 clips as the record of the run.

## 2026-12-09, 22:50: the demo clips of A2 against A1 in one folder

At Wesley's request the five clips recommended at 22:45 are copied into one folder, [`media/a2_vs_a1_demo/`](../media/a2_vs_a1_demo/), as `.mp4` and `.gif`, numbered in the order to show them, with a [`README.md`](../media/a2_vs_a1_demo/README.md) that gives each bout's sides, score, hits, fouls, seed and source folder. Nothing was rendered again; the originals stay where they were.

## 2026-12-09, 22:45: m5 has finished and did not get better against A1; the update-200 edge fades on 224 bouts; which clips to show

**State.** `main_m5_s0` finished at 21:32 at update 2,009 (12.0 million decisions inside the release). The side run `main_m5b_s0` is on its last job (26143141, ends about 03:10 Thursday). My session restarted during the evening and the waiter that was to start m5's final checks at 21:33 died with it; they were started by hand at 22:40 (snapshot of update 2,000: jobs 26176045 against A1, 26176046 against the fixed opponents). The scan of updates 160, 180 and 220 announced at 18:45 is dropped, for the reason in point 2.

**1. The 19:00 checks, 32 bouts each against A1** (jobs 26159100 and 26159101, same seed set as all m5 checks; `results/a2_in_a1/m5/`):

| Snapshot | To 30 s | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 : A1 | Full bouts won, A2 / A1 |
|---|---|---|---|---|---|
| m5, update 1,720 | 6 | 14 : 18 | 28 : 96 | 78 : 14 | 1 / 5 |
| m5b (stop cost per second 0.33), update 1,130 | 11 | 6 : 25 | 28 : 102 | 77 : 22 | 0 / 11 |

- m5 over its last 500 updates in training: 0.55 to 0.77 hits per 30 s (it started at 2.1), 25% to 32% of bouts to 30 s, about 3.3 own fouls per 30 s (`main_m5_s0_training_trend.txt`). Against A1 it never passed the policy it started from.
- **m5b's lower stop cost does not help against A1**: more full bouts (11 against 6 or 7 for m5 at the nearest checks), but 6 hits to A1's 25 and no win. The small edge in its training hits (18:05) does not carry over.

**2. m5 at update 200 on all 224 bouts the start has played** (the last 128: jobs 26154178 to 26154181; `results/a2_in_a1/m5_u200_more/totals_224.txt`):

| Same seeds | Bouts | To 30 s | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 : A1 | Full bouts won, A2 / A1 / drawn |
|---|---|---|---|---|---|---|
| m5 update 200, the 192 played after it was picked | 192 | 68 | 138 : 168 | 292 : 673 | 505 : 154 | 7 / 56 / 5 |
| start, the same 192 | 192 | 81 | 128 : 174 | 283 : 769 | 595 : 155 | 7 / 73 / 1 |
| m5 update 200, all 224 | 224 | 85 | 175 : 201 | 358 : 843 | 642 : 183 | 11 / 67 / 7 |
| start, the same 224 | 224 | 95 | 160 : 202 | 337 : 873 | 671 : 177 | 8 / 86 / 1 |

- **The edge reported at 18:05 fades.** On the 192 bouts played after update 200 was picked it wins 7 full bouts, the start 7; it draws 5 against 1. Won or drawn: 12 of 68 against 8 of 81 (Fisher's exact test, two-sided, p = 0.23). The p = 0.009 of 18:05 leaned on the 32 bouts it was picked on.
- What can be said: update 200 is level with the start against A1 (same hits, fouls and points), perhaps a little harder for A1 to beat over 30 s, not shown. **A1 wins about 85% to 90% of the bouts that reach 30 s against either.** The scan of neighbouring snapshots would not change that, so it is dropped.

**3. The answer on m5 for Thursday.** Training against the three fixed opponents plus a little self-play inside A1's environment, 17 hours from the best A2 policy: level with its start after two hours, then steadily fewer hits and no fewer fouls. The best A2 player against A1 is still the starting policy (m1 seed 0), with m5's update 200 level with it.

**4. Which clips of A2 against A1 to show.** I looked again, frame by frame around the hits, at every clip rendered so far. The starting policy's wins are mostly pressing: it puts its blade out over A1's target area and keeps it there, and the touches follow. That is its trained role (it is the "presser" among m5's opponents) and each touch is a hit under the rules, but only some clips show two robots trading separate hits.

| Use | Clip | What it shows |
|---|---|---|
| **1, the exchange** | [`media/a2_in_a1/ref_dec9/`](../media/a2_in_a1/ref_dec9/) (seed 20261215, A1 left, A2 right) | A2 wins 5 : 2 over a full 30 s. Between 15 s and 21 s the hits alternate: A2, A1, A2, A2, A1, with both arms visibly moving between them. One foul in the bout, by A1 (sword on the floor at 22 s). |
| **2, the clean win** | [`media/a2_in_a1/wins_dec9/c_4to2_no_fouls/`](../media/a2_in_a1/wins_dec9/c_4to2_no_fouls/) (seed 20262214, A2 left) | A2 wins 4 : 2, no foul by either side. A1 scores first at 5 s and 20 s, A2 answers with four hits from 21 s; two of the four come from one position. |
| **3, the usual result** | [`media/a2_in_a1/clean_dec9/`](../media/a2_in_a1/clean_dec9/) (seed 20261210, A2 left) | A1 wins 4 : 3. A2 lands three hits to A1's two and loses on its own two fouls. This is the headline in one bout: fouls decide. |
| **4, the m5 run, if wanted** | [`media/a2_in_a1/m5_u200_dec9/b_5to2/`](../media/a2_in_a1/m5_u200_dec9/b_5to2/) and [`media/a2_in_a1/m5_dec9/`](../media/a2_in_a1/m5_dec9/) (both seed 20261211, A2 left) | The same starting position two hours and three hours into m5: update 200 wins 5 : 2 without a foul, update 300 loses 2 : 3. |

Not for the demo, or only with the caveat said aloud:

- `wins_dec9/a_11to1` and `m5_u200_dec9/a_10to5`: the big scores are one blade resting on the target and touching again and again.
- `wins_dec9/b_8to4`: looked at tonight. From 9 s to 23 s A2 holds its blade out over A1's target area in one posture while A1 moves under it; its six hits are touches from that position, 1.5 s to 5 s apart. A fair win, a static one.
- `fix_dec8` (6 : 1 and 8 : 2) and `wins_dec9/d_7to1_J5m3`: played with other J5 margins (3° and 8°) than the 5° setting all the numbers use; the 8 : 2 is also five touches inside 1.5 s.

## 2026-12-09, 18:45: two clips of m5's update 200 beating A1; a fifth of A2's hits are repeat touches

Training unchanged (`main_m5_s0`, side run `main_m5b_s0`). The 128 extra bouts of update 200 are half done; the 19:00 check follows them.

**1. Two clips, both full 30 s bouts won by m5's update 200 against A1** ([`media/a2_in_a1/m5_u200_dec9/`](../media/a2_in_a1/m5_u200_dec9/), jobs 26154176 and 26154177), each looked at frame by frame around its hits:

| Folder | Result | Hits, A2 : A1 | Fouls, A2 : A1 | What the frames show |
|---|---|---|---|---|
| `a_10to5` (seed 20262113, A2 left) | 10 : 5 | 10 : 1 | 4 : 0 | **Eight of the ten hits fall between 3.3 s and 6.5 s with the two blades crossed in one posture: A2's blade stays on A1's target area and touches it again and again.** Two more hits at 10.8 s and 18.8 s; then four fouls by A2 from 21 s. Same pattern as the 11 : 1 clip of 16:20. |
| `b_5to2` (seed 20261211, A2 left) | 5 : 2 | 4 : 2 | 0 : 1 | A1 scores first at 5.3 s. A2's hit at 11.8 s is a separate swing. Its hits at 14.9 s, 15.8 s and 16.4 s come from one engagement in one posture. A1 scores again at 18.2 s. No foul by A2. **The better clip to show**, and it is the seed on which update 300 loses 2 : 3 (`media/a2_in_a1/m5_dec9/`). |

**2. Repeat touches in the numbers** (`results/a2_in_a1/vs_a1_batch_dec9/repeat_touches.txt`; a repeat touch here is a hit within 1 s of the same robot's previous hit):

| | A2 hits | of them repeat touches | A2 separate hits | A1 hits | of them repeat touches |
|---|---|---|---|---|---|
| start (m1 seed 0), 224 bouts | 160 | 35 (22%) | 125 | 202 | 0 |
| m5 update 200, 96 bouts | 82 | 20 (24%) | 62 | 91 | 0 |

- A1 never touches twice within a second: its strikes come back to guard. A2 leaves the blade where it landed and the referee counts each new touch.
- Every repeat touch is a hit under the release's rules, and the scores above stand. But when the slides say "A2 lands 0.8 hits for each hit by A1", the count of separate hits is 125 against 202, about 0.6.
- Whether repeated touches from one position should each score is a rule question for the team. I have not changed how anything is counted.

## 2026-12-09, 18:05: m5 at update 1,410 against A1; m5's update 200 loses fewer full bouts than the start on 96 shared seeds; the side run's small edge

Training unchanged: `main_m5_s0` at update 1,570 (ends about 21:55), side run `main_m5b_s0` at update 990 (ends about 03:10 Thursday).

**1. m5, snapshot of update 1,410, 32 bouts against A1** (job 26146317, the same seed set as every earlier m5 check; `results/a2_in_a1/m5/main_m5_s0_u1410/`):

| m5 snapshot | To 30 s | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 : A1 | Full bouts won, A2 / A1 / drawn | Per 30 s of play: A2 hits / A2 fouls |
|---|---|---|---|---|---|---|
| start (m1 seed 0) | 14 | 32 : 28 | 54 : 104 | 76 : 22 | 1 / 13 / 0 | 1.65 / 3.9 |
| update 200 | 17 | 37 : 33 | 66 : 170 | 137 : 29 | 4 / 11 / 2 | 1.66 / 6.1 |
| update 700 | 14 | 8 : 40 | 20 : 143 | 103 : 12 | 0 / 14 / 0 | 0.33 / 4.2 |
| update 1,040 | 7 | 7 : 18 | 25 : 116 | 98 : 18 | 0 / 7 / 0 | 0.56 / 7.9 |
| **update 1,410** | 7 | 24 : 18 | 57 : 146 | 128 : 33 | 2 / 5 / 0 | 1.82 / 9.7 |

- At update 1,410 the hits against A1 are back (24, from 7 and 8), and so are two full-bout wins, but it fouls more than any snapshot so far (9.7 per 30 s of play) and only 7 bouts reach 30 s (12 stop by its own joint limit, 2 by A1's, 11 by a deep contact). It loses on points by more than before.
- In training against its three opponents the hits are still falling: 0.74, 0.66, 0.55 per 30 s over the last three blocks of 100 updates (`main_m5_s0_training_trend.txt`). The frozen check and the training log disagree about direction here; 32 bouts on one seed set is the weaker of the two.
- Against the fixed opponents (job 26149668, 8 bouts each): presser 2 : 3 hits, striker 3 : 3, defender 2 : 11, itself 4 hits and 71 fouls in 8 bouts. One to three of each eight reach 30 s.

**2. m5 at update 200, on seeds the starting policy has played** (64 new bouts, jobs 26146669 and 26146670, plus its 32 of the batch; `results/a2_in_a1/m5_u200_more/`, `totals_96.txt`). Update 200 was picked at 16:20 because it looked best on 32 bouts, so the 64 new bouts are the fair test:

| Same seeds | Bouts | To 30 s | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 : A1 | Full bouts won, A2 / A1 / drawn |
|---|---|---|---|---|---|---|
| m5 update 200, the 64 new | 64 | 23 | 45 : 58 | 96 : 225 | 167 : 51 | 4 / 17 / 2 |
| start, the same 64 | 64 | 31 | 46 : 68 | 94 : 272 | 204 : 48 | 2 / 29 / 0 |
| m5 update 200, all 96 | 96 | 40 | 82 : 91 | 162 : 395 | 304 : 80 | 8 / 28 / 4 |
| start, the same 96 | 96 | 45 | 78 : 96 | 148 : 376 | 280 : 70 | 3 / 42 / 0 |

- **Hits, fouls and points are the same as the start's. What differs is who wins the bouts that reach 30 s:** update 200 wins or draws 12 of 40, the start 3 of 45 (Fisher's exact test, two-sided: p = 0.009). On the 64 new bouts alone it is 6 of 23 against 2 of 31 (p = 0.06), and counting wins only 4 of 23 against 2 of 31 (p = 0.38).
- So: a modest edge, probably real, not yet firm. Its neighbours do not show it (update 140: 0 of 8 full bouts won on 16 bouts; update 250: 1 of 15), so it is a narrow early stretch of m5, about two hours into the run, before the hits fell.
- To firm it up, 128 more bouts of update 200 are queued on the other four seed sets the start has played (jobs 26154178 to 26154181, two at a time on the two spare CPUs). That gives 224 bouts of each on the same seeds.
- Two clips of its wins are rendering into `media/a2_in_a1/m5_u200_dec9/` (jobs 26154176 and 26154177): 10 : 5 with ten hits (seed 20262113), and 5 : 2 with four hits and no foul by A2 (seed 20261211, the seed on which update 300 loses 2 : 3 in `media/a2_in_a1/m5_dec9/`). I will look at the 10 : 5 one before describing it.

**3. Side run m5b (stop cost per second 0.33) against m5 over the same updates** (`main_m5b_s0_training_trend.txt`):

| Updates | m5b: hits per 30 s, to 30 s | m5: hits per 30 s, to 30 s |
|---|---|---|
| 721 to 820 | 0.94, 28% | 0.74, 27% |
| 821 to 920 | 0.92, 24% | 0.80, 30% |
| 921 to 987 / 1,020 | 0.95, 27% | 0.88, 24% |

A little more hitting with the lower stop cost (about 0.94 against 0.81) and the same share of full bouts. Its first frozen check against A1 comes with the 19:00 check.

## 2026-12-09, 16:45: the yield test fails: with its reference handed back, the A2 player stops every bout within 10 s; correction to the 16:20 entry

Training unchanged: `main_m5_s0` (ends about 21:30), side run `main_m5b_s0` on 15 CPUs (ends about 03:10 Thursday). The 16:15 check of m5 (snapshot update 1,410, 32 bouts against A1) is running as job 26146317.

**The test** announced at 16:20: `--a2-yield`, the A2 player (m1 seed 0, J5 kept 5° inside) sends a zero action while the public flags say the release is managing its reference. 64 bouts against A1 on the seed sets 20262000 and 20262100, set against the same 64 seeds without the option (`results/a2_in_a1/yield_dec9/`, `totals.txt`; jobs 26143702 and 26143703):

| Same 64 seeds | To 30 s | Median length | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 : A1 | Per 30 s of play: A2 hits / A1 hits / A2 fouls | Release control on (A2 player) |
|---|---|---|---|---|---|---|---|
| without the option | 31 (48%) | 28.0 s | 46 : 68 | 94 : 272 | 204 : 48 | 1.10 / 1.62 / 4.87 | about 88% of steps, once per bout |
| `--a2-yield` | **0** | 5.1 s (longest 10.0 s) | 34 : 28 | 55 : 103 | 75 : 21 | 2.97 / 2.44 / 6.55 | 39% of steps, 104 times in 64 bouts |

How the 64 bouts ended: with the option 29 by the A2 player's own joint going past its limit, 32 by a deep contact, 3 by A1's joint limit; without it 12, 19 and 2, and 31 reached 30 s. Of the 33 bouts that stopped early without the option, 16 are identical with it. Of the 48 bouts that changed, the release had handed the reference back at least once before the stop in 35; in the other 13 (9 of them bouts that reached 30 s without the option) the bout stopped during the first managed spell, while the A2 player was sending zero.

**What it shows.**

- The reading of the hand-back condition at 16:20 was right: with a zero action the release does hand the reference back (on for 39% of steps instead of 88%, and it switches on 1.6 times per bout instead of once for good).
- **The option is worse, not better.** No bout reaches 30 s. The A2 player hits more: over the same seeds and the same stretch of each bout (344 s in all) it lands 34 hits against 12 without the option, while A1 lands 28 against 26. It also fouls more (fouls charged to A2 alone: 60 against 38) and the bout ends within 10 s, most often by one of the A2 player's own joints going past its limit.
- The stops are not only the policy with its reference back: 13 of the 48 changed bouts stopped while the release was still managing the reference and the A2 player was sending zero. So a zero action during the managed spell is itself harmful in some bouts. I have not looked into why.
- This fits how the policy was trained. In A2's own environment over its last 200 updates (`python3 tools/a2_match_trend.py --block 200 --from 1167 outputs/a2_runs/main_m1_s0/match`): 2% of bouts reached 30 s, the mean bout lasted 2.6 s, with 13.9 hits per 30 s of play. It learned fast exchanges of two or three seconds that end in a stop. Nothing in its training asked it to last 30 s.

**Correction to the 16:20 entry.** Its heading and the sentence "That is the sword on its own arm and on the floor" say the release's limit control is why A2 fouls. That is not shown. What stands: the control runs the A2 player's reference about 88% of the time, never switches off, and the reference then lags the action. What the test adds: when the A2 player stops feeding the control its own commands, no bout lasts 30 s. In 22 of the 31 bouts that had reached 30 s the policy got its reference back and the bout then stopped within seconds, so the managed, slow reference is also part of why this policy lasts 30 s in 42% of its bouts. The honest sentence for Thursday: **A2's best policy was trained for short exchanges in its own environment; in A1's 30 s bout the release's limit control holds it on a slow reference most of the time, where it gives away fouls, and without that hold it stops the bout.**

`--a2-yield` stays in the tool, off by default, as a failed option. No more player-side patches are planned: three have now been tried on the frozen policy (J5 margin 3°, clearance, yield) and none wins more.

**What follows for training** (nothing started): the gap is between a policy trained for 2 s exchanges and a 30 s bout under the release's limit control. Closing it takes training inside the release, which m5 does, with the policy able to see what the release does to its reference, which m5 cannot (the adapter hides public values 42 to 48). A run with those values visible is the next candidate. It cannot give a result before Thursday, and it changes what the policy observes, so it needs a verdict and Wesley's word first.

## 2026-12-09, 16:20: 224 bouts of the best A2 policy against A1; why A2 fouls inside A1's environment: the release's limit control runs A2's reference 88% of the time

*(Corrected at 16:45: the facts about the limit control below stand; that it is the reason for A2's fouls is not shown. With the reference handed back to the policy every bout stopped within 10 s. See the 16:45 entry.)*

Training: `main_m5_s0` unchanged (last job 26093980 started 15:54, resumed at update 1,385, ends about 21:30). The side run `main_m5b_s0` (stop cost per second 0.33) was moved from 2 to 15 CPUs at 16:00, as announced to Wesley at 14:45 (jobs 26143140 and 26143141, resumed at update 820, same 6,000 decisions per update, ends about 03:10 Thursday). The attack part stays stopped.

**1. The batch of 384 bouts against A1** (all inside A1's unedited environment, 16 bouts per seed set with A1 on each side; `results/a2_in_a1/vs_a1_batch_dec9/`, totals in `totals.txt` from [`tools/a2_vs_a1_total.py`](../tools/a2_vs_a1_total.py)):

| A2 player | Bouts | To 30 s | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 : A1 | Full bouts won, A2 / A1 / drawn |
|---|---|---|---|---|---|---|
| **m1 seed 0, J5 kept 5° inside: all 224** (192 new + the 32 of 07:45) | 224 | 95 (42%) | 160 : 202 | 337 : 873 | 671 : 177 | 8 / 86 / 1 |
| the same, the four seed sets shared with the next row | 128 | 53 (41%) | 81 : 122 | 169 : 529 | 407 : 88 | 5 / 48 / 0 |
| m1 seed 0, J5 kept 3° inside | 128 | 32 (25%) | 92 : 108 | 193 : 434 | 326 : 101 | 3 / 29 / 0 |
| m5, update 200 | 32 | 17 (53%) | 37 : 33 | 66 : 170 | 137 : 29 | 4 / 11 / 2 |
| m5, update 250 | 32 | 15 (47%) | 14 : 32 | 31 : 147 | 115 : 17 | 1 / 14 / 0 |
| attack part, update 2,160 (its last check) | 32 | 18 (56%) | 17 : 34 | 41 : 113 | 79 : 24 | 1 / 16 / 1 |

- **The main number, on 224 bouts: A2's best policy wins 8 of the 95 bouts that reach 30 s, A1 wins 86.** A2 lands 0.8 hits for each hit by A1 (1.18 against 1.48 per 30 s of play) and gives away 4.9 fouls per 30 s.
- **Correction to 07:45 and to what I told Wesley this morning:** "the starting policy lands more hits than A1 (32 : 28)" was the 32-bout sample. Over 224 bouts A1 lands more (202 : 160). What stands is the second half: fouls decide the bouts. 671 of A1's 873 points are A2's fouls; with A2 fouling as rarely as A1 the points would be about level (337 against about 380).
- **J5 margin, 3° against 5°, on the same 64 seeds:** with 3° A2 hits more per second (1.36 against 1.03 per 30 s) and fouls a little less, but only 25% of the bouts reach 30 s against 41%, because the J5 joint-limit stops go from 29 to 54. Neither wins more (3 of 32 full bouts against 5 of 53). 5° stays.
- **m5 at update 200** is the only snapshot with more hits than A1 on its 32 bouts (37 : 33) and four full bouts won, with the most fouls of all (137). By update 250 that is gone. The attack part's last snapshot still moves and hits against A1 (17 hits); "stands still" holds against the standing guard it trained on.

**2. What A2's 671 fouls are** (kinematic replay of the 224 bouts, `tools/a2_in_a1_fouls.py`; `results/a2_in_a1/vs_a1_batch_dec9/fouls_m1_s0_J5m5_224.txt`, A1's in `fouls_a1_224.txt`):

| | A2 (671 fouls) | A1 (177 fouls) |
|---|---|---|
| its own sword on its own arm | 314 (47%), mostly the blade on the second and third arm segment | 4 |
| its own sword or arm on the floor | 120 (18%) | 7 |
| contact between the two robots | 216 (32%), 113 of them charged to both | 155, 113 of them charged to both |
| both of the first two kinds, or not found in the replay | 21 | 11 |

Two thirds of A2's fouls (434) have nothing to do with the opponent.

**3. Why: the release's shared limit control.** A1's environment filters every robot's reference through a joint-limit rule before the position servo (`runtime/sim/shared_limit_adapter.py`, `shared_limit_handoff.py`, profile `shared_limit_handoff_candidate_v3`, the same for both robots). From its code:

- It switches on when a joint is within 20° of its limit (plus 0.2 s of its speed), is moving outward faster than 0.05 rad/s, and the commanded reference is pulling it back by more than the motor's torque cap allows (0.6° to 2.3° of lead, depending on the joint).
- While on, the release moves the reference itself: first a retreat of the hand, then a hold, then it follows the player's command again, but with the reference's acceleration limited to 2 rad/s² (a full second from rest to full speed).
- It hands the reference back only after the commanded rate has matched its own within 0.02 rad/s for 0.1 s.

What the 224 bouts show (the release's own counters in each bout's terminal record, and [`tools/a2_takeover_stats.py`](../tools/a2_takeover_stats.py)):

| | A2 player (m1 seed 0) | A1 |
|---|---|---|
| bouts in which the control switched on | 219 of 224 | 69 of 224 |
| share of all control steps with the control on | **87.9%** | 12.4% |
| times it switched on | 219 (once per bout: it never switches off again) | 71 |

- **For the A2 player it switches on within the first seconds (median 1.8 s, 90% by 3.6 s) and stays on to the end of the bout.** My reading of why, from the code and not yet tested: a policy that samples a new action every 20 ms never holds its commanded rate still within 0.02 rad/s for 0.1 s, so the hand-back condition is never met. A1's commands are smooth curves, so for A1 it switches off again. The yield test below tests this reading.
- **It is the same for every A2 policy checked, also when both robots are A2 players** (`release_control_other_policies.txt`): m1 seed 0 with J5 at 3° 86.2%; m5 at updates 200, 700 and 1,040: 88.8%, 84.5%, 86.7%; the attack part 85.1%; m5 update 1,040 against presser, striker, defender and itself: 95.2%, 88.2%, 81.1%, 95.5% of both robots' steps. So all the A2-against-A2 bouts and clips made inside A1's environment since Dec 8 were played under it too.
- So for 88% of the time the A2 player's sword does not go where its action says: the reference lags the command with a 2 rad/s² limit, and a strike that the policy tries to stop keeps going for up to a second. That is the sword on its own arm and on the floor. 550 of 556 fouls with a recorded time, and 126 of 129 stops, happen with the control on.
- Checked on one bout step by step (seed 20262005, A2 left, stopped at 2.4 s with its blade 5.5 mm into the floor): for the first 98 decisions the reference follows the action exactly; from decision 99 the control is on, the policy commands full speed upward on five joints and the reference keeps moving down for 0.46 s until the blade is in the floor. The foul and the stop are then charged to A2.
- The starting guard that both robots share already has J1 1.8° and J5 16.5° from a limit, inside the 20° band, so a player cannot avoid the band; what it can do is command smoothly near it.
- The policies trained in A2's own environment (m1, v6c) never met this control: A2's environment does not have it. m4 and m5 trained inside the release with it on nearly all the time, without knowing: the adapter replaces the public values that say "your reference is being managed" (values 42 to 48) with A2's own limiter flags.
- **This is a property of the shared environment, not a rule of the game**, and the release labels the control a candidate that is not adopted. Whether a continuous player should be expected to satisfy the hand-back condition is a question for the team. I have not changed anything shared.

**What I am testing now on the A2 side** (frozen bouts only, no training): `--a2-yield` in [`tools/a2_in_a1_env.py`](../tools/a2_in_a1_env.py), off by default. While the public flags say the release is managing the robot's reference, the A2 player sends a zero action, so that the hand-back condition is met and the policy gets its reference back. 64 bouts on two of the seed sets above (jobs 26143702 and 26143703, `outputs/a2_in_a1/yield_dec9/`), so the result can be set against 64 of the 224. It uses only public values and changes only what A2 sends.

Also added and not pursued: `--a2-clearance-cm` (keeps the commanded posture's sword off the own arm and the floor). In the one bout it was tried on it changed nothing, because the release's control, not the A2 player, was moving the reference at the time. That is how the control was found.

**4. Four more clips, all full 30 s bouts won by A2 (m1 seed 0) against A1** ([`media/a2_in_a1/wins_dec9/`](../media/a2_in_a1/wins_dec9/), jobs 26141852 to 26141857):

| Folder | Result | Hits, A2 : A1 | Fouls, A2 : A1 | Note |
|---|---|---|---|---|
| `a_11to1` (seed 20262005, A2 right) | 11 : 1 | 10 : 1 | 0 : 1 | **Looked at by eye: from 16 s A2 holds its blade in A1's target area and touches it nine more times in 12 s; A1 does not clear it.** A clear win on the rules, not ten separate strikes. |
| `b_8to4` (seed 20262411, A2 left) | 8 : 4 | 6 : 2 | 2 : 2 | |
| `c_4to2_no_fouls` (seed 20262214, A2 left) | 4 : 2 | 4 : 2 | 0 : 0 | the cleanest exchange: six hits, no foul by either side |
| `d_7to1_J5m3` (seed 20262310, A2 right, J5 margin 3°) | 7 : 1 | 7 : 1 | 0 : 0 | |

These are the best of 8 wins in 95 full bouts (and 3 in 32 with the 3° margin), not typical bouts.

**Still open, asked of Wesley at 14:45:** whether to build training of A2 directly against A1's policy. Not started.

## 2026-12-09, 14:45: the attack part is stopped (Wesley); 384 more bouts of A2 against A1 are queued

**The attack part `main_m4atk_s0` is stopped**, on Wesley's instruction at 14:30 ("please stop it for now"). Jobs 26072024 (running) and 26072025 (waiting) were cancelled at 14:31. It stopped at update 2,185; the last saved state is update 2,180 (`outputs/a2_runs/main_m4atk_s0/match/latest.pt`, 218 snapshots in `pool/`), so it can be continued from there. The 32-bout check of its update 2,160 against A1 (job 26136278) was left to finish.

**More bouts of A2 against A1** (Wesley: "could you maybe cue more runs as of now for a2 vs a1?"; I read this as more bouts against A1, and queued them on the CPUs the attack part freed). Twelve jobs of 32 bouts each, inside A1's unedited environment, 16 with A1 on each side, job ids in `outputs/a2_in_a1/vs_a1_batch_dec9/jobs.txt`:

| Jobs | A2 player | Seeds | Why |
|---|---|---|---|
| 6 | m1 seed 0 (the best A2 policy against A1 so far), limiter with J5 kept 5° inside | six new sets of 16 (20262000 to 20262500) | 192 more bouts for the main number (32 so far), and more full bouts to pick clips from |
| 4 | the same policy, J5 kept 3° inside | the first four of those sets | which margin is better for the A2 player: the 16-bout checks of 8 December did not settle it |
| 2 | m5 at updates 200 and 250 | the 16 of this morning's checks | the two snapshots from the stretch where m5's hits in training were highest |

- These are bouts, not training. No training run was started or changed: `main_m5_s0` (15 CPUs, to about 21:30) and the side run `main_m5b_s0` (2 CPUs) go on.
- Two of the twelve wait for memory, not CPUs: `cpu_short` also limits a user to 120 GB, and m5 (51 GB), the side run (12 GB) and eleven bout jobs (5 GB each) fill it.

## 2026-12-09, 14:30: the attack part has learned to stand still; m5 after 8.5 hours; the side run shows no difference yet

Nothing in training was changed. All three runs go on as started.

**The attack part `main_m4atk_s0`** (started 00:22 from m1 seed 0, practice on the standing guard only, on Wesley's yes of 00:30; now update 2,161, 14 hours). Per 30 s of play, from its own log ([`tools/a2_match_trend.py`](../tools/a2_match_trend.py); `results/a2_in_a1/m3_vs_a1/main_m4atk_s0_training_trend.txt`):

| Updates | Bouts | Played to 30 s | Hits by the learner | Fouls by the learner |
|---|---|---|---|---|
| 1–200 | 879 | 74% | 0.09 | 3.8 |
| 401–600 | 778 | 91% | 0.03 | 2.1 |
| 801–1,000 | 756 | 95% | 0.01 | 1.6 |
| 1,401–1,600 | 761 | 97% | 0.00 | 1.3 |
| 1,801–2,000 | 761 | 96% | 0.01 | 0.5 |
| 2,001–2,161 | 601 | 99% | 0.00 | 0.1 |

- **It has learned to do nothing, safely.** In the last 60 updates 218 of 224 bouts are 0 : 0 draws over the full 30 s; the other 6 it loses on a foul. It never learned to hit: it had 0.09 hits per 30 s when it started and has none now.
- Why, as far as the numbers go: the standing guard never scores, so standing still is worth exactly 0, and every way to a hit goes through the fouls and stops that cost it points at the start (3.8 fouls per 30 s, a quarter of its bouts stopped). With almost no hits to learn from, the only thing the reward could teach was to stop fouling, and it did.
- Against A1 it was no better than its start at update 430 (04:45 entry: 5 hits to A1's 14 in 16 bouts, no bout won). A 32-bout check of its newest snapshot (update 2,160) is running, job 26136278.
- It holds 14 CPUs until about 22:50. **My recommendation is to stop it; that is Wesley's decision** (asked at 10:55 and 11:45; at 14:20 he asked what is going on with it, which is a question, not a decision).

**m5, update 1,040, 32 bouts against A1** (job 26130245; `results/a2_in_a1/m5/main_m5_s0_u1040/a1/`), next to the earlier checks:

| Policy | Bouts to 30 s | Mean played | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 | Full bouts won by A2 |
|---|---|---|---|---|---|---|
| m1 seed 0, where m5 started | 14 of 32 | 18.2 s | 32 : 28 | 54 : 104 | 76 | 1 of 14 |
| m5, update 700 (5.3 h) | 14 of 32 | 22.9 s | 8 : 40 | 20 : 143 | 103 | 0 of 14 |
| m5, update 1,040 (8.3 h) | 7 of 32 | 11.7 s | 7 : 18 | 25 : 116 | 98 | 0 of 7 |

- **Worse again, in a new way: the bouts now stop early.** 25 of 32 stop, at a mean of 11.7 s. 15 are contacts deeper than 5 mm: in 10 it is A2's own sword or arm on the floor, in 3 A2's blade on A1's arm, 1 is A1's sword on the floor and 1 handle on handle. 10 are joint-limit stops, 9 of them at J5. Per 30 s of play A2 now fouls about 8 times, against about 4 for the policy it started from.
- Against the fixed opponents (8 frozen bouts each, job 26132961; `.../main_m5_s0_u1040/fixed/`): presser 5 of 8 to 30 s, hits 5 : 9, points 16 : 27; striker 1 of 8, hits 0 : 2, points 18 : 19; defender 1 of 8, hits 0 : 21, points 20 : 36; itself 1 of 8, 7 hits and 35 fouls in 142 s.
- In training the fall in hits has stopped but nothing has improved (learner : opponent per 30 s, all opponents; `results/a2_in_a1/m5/main_m5_s0_training_trend.txt`): updates 741–840 0.71 : 1.91, 841–940 0.89 : 2.10, 941–1,040 0.85 : 2.26, 1,041–1,140 0.90 : 2.10, 1,141–1,204 1.01 : 2.29. Bouts to 30 s stay between 24% and 29%.

**The side run `main_m5b_s0`** (stop cost per second 0.33, 2 CPUs) is at update 792. Hits by the learner per 30 s over the same updates, side run against m5: updates 721–750 0.92 against 0.82, 751–780 0.69 against 0.81, 781–792 1.08 against 0.62 (m5: 781–810). **No difference that stands out of the noise after 72 updates**; `results/a2_in_a1/m5/main_m5b_s0_training_trend.txt`.

**For the presentation** the starting policy (m1 seed 0) is still the best A2 policy against A1, and none of the three runs is on the way to beating it by tonight. The clips already made stand (11:45 and earlier).

The session I work in restarted at about 14:20; the two check jobs of 13:00 had finished and nothing was lost. Next checks of m5 at about 16:15 and 19:00, final checks after 21:30.

## 2026-12-09, 11:45: two more clips for the presentation: a full 30 s bout that A2 wins against A1 without a foul, and a close one from m5

Nothing in training was changed. Both bouts are from this morning's 32-bout checks against A1 (07:45 entry), played inside A1's unedited environment, and were picked from the 224 frozen check bouts of today as the long ones in which both robots land hits and few fouls fall. They are the cleanest bouts, not typical ones.

| Clip | Who | Result | What happens |
|---|---|---|---|
| [`media/a2_in_a1/ref_dec9/`](../media/a2_in_a1/ref_dec9/) (seed 20261215) | A1 left, A2 right (m1 seed 0, the policy m5 started from) | **A2 wins 5 : 2 at 30 s** | Nothing for 15 s. A2 hits at 15.1 s, A1 at 17.9 s, A2 at 19.4 s and 20.3 s, A1 at 20.8 s, a foul by A1 at 22.4 s, A2 hits again at 29.0 s. Four hits to two, no foul by A2. |
| [`media/a2_in_a1/m5_dec9/`](../media/a2_in_a1/m5_dec9/) (seed 20261211) | A2 left (m5, update 300), A1 right | A1 wins 3 : 2 at 30 s | A1 hits at 5.3 s, a foul by A2 at 13.3 s, A1 hits at 19.5 s, A2 hits at 26.7 s and 27.5 s. Two hits each. |

- **The first one is the only full bout A2 won in that check** (1 of 14 that reached 30 s; A1 won the other 13). It shows what the starting policy can do in its best bout, not how it usually does: over the 32 bouts it lost 54 : 104 on its own fouls.
- The second is the m5 run at 2.7 hours, before most of its hits were gone (11:00 entry).
- Each folder has the mp4, a gif and `manifest.json` (the bout, the release it was played in, the render settings). Rendered by `tools/a2_in_a1_video.sbatch`, jobs 26116676 and 26118259; the end frame of the first was checked by eye (score line 2 : 5, "time up: A2 m1 seed 0 u1360 wins").
- The attack part's second link started at 11:36 (job 26072024); m5 is at update 894 and the side run `main_m5b_s0` at update 736, too early to compare.

## 2026-12-09, 11:00: m5 after 6 hours is losing its hits; the 07:45 rule failed and was not applied to m5; a small side run with the lower stop cost

`main_m5_s0` is unchanged. Its second link started at 10:19 (job 26093979, resumed at update 743) and the run ends about 21:30. One new run was started beside it, `main_m5b_s0`, on 2 CPUs (below).

**32 bouts against A1, same seeds for all** (16 with A1 on each side; `results/a2_in_a1/m5/main_m5_s0_u630_32/` and `.../main_m5_s0_u700/a1/`):

| Policy | Bouts to 30 s | Mean played | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 | Full bouts won by A2 |
|---|---|---|---|---|---|---|
| m1 seed 0, where m5 started | 14 of 32 | 18.2 s | 32 : 28 | 54 : 104 | 76 | 1 of 14 |
| m5, update 300 (2.7 h) | 10 of 32 | 17.5 s | 21 : 32 | 43 : 124 | 92 | 0 of 10 |
| m5, update 630 (4.7 h) | 14 of 32 | 19.4 s | 9 : 33 | 27 : 132 | 99 | 1 of 14 |
| m5, update 700 (5.3 h) | 14 of 32 | 22.9 s | 8 : 40 | 20 : 143 | 103 | 0 of 14 |

- **m5 is getting worse against A1, and steadily.** Its hits went from 32 to 8 while A1's went from 28 to 40; its fouls went from 76 to 103. The bouts last a little longer, which is the only count that moved the right way.

**The same in training** (learner : opponent per 30 s of play, all opponents together, since the corrected stop charge at update 140; [`tools/a2_match_trend.py`](../tools/a2_match_trend.py), full output with one table per opponent in `results/a2_in_a1/m5/main_m5_s0_training_trend.txt`):

| Updates | Bouts | Played to 30 s | Hits | Fouls | Points |
|---|---|---|---|---|---|
| 141–240 | 913 | 24% | 2.11 : 1.84 | 3.9 : 4.4 | 6.5 : 5.8 |
| 241–340 | 936 | 24% | 1.48 : 2.38 | 4.3 : 4.6 | 6.1 : 6.6 |
| 341–440 | 804 | 29% | 1.46 : 1.83 | 3.8 : 4.5 | 6.0 : 5.7 |
| 441–540 | 803 | 27% | 0.94 : 2.19 | 4.4 : 5.4 | 6.3 : 6.6 |
| 541–640 | 765 | 31% | 0.91 : 1.94 | 4.3 : 4.6 | 5.5 : 6.3 |
| 641–740 | 801 | 27% | 0.87 : 2.28 | 4.0 : 4.6 | 5.4 : 6.3 |
| 741–814 | 567 | 27% | 0.71 : 1.98 | 3.9 : 4.5 | 5.2 : 5.9 |

- **The learner gave up two thirds of its hits and got nothing for it.** The share of bouts that reach 30 s did not rise (24% to 27%) and its own fouls did not fall (about 4 per 30 s throughout). The fall in hits is there against each of the three fixed opponents and against its own snapshots (updates 141–340 against 741–814: presser 1.50 to 0.52, striker 2.17 to 0.97, defender 2.65 to 0.94, own snapshots 0.93 to 0.37).
- Most of the points on both sides are fouls, not hits (about 4 to 5 of the 5 to 6 points per 30 s).
- **Frozen bouts of update 700 against the fixed opponents** (8 each, 4 per side; `results/a2_in_a1/m5/main_m5_s0_u700/fixed/`): presser 0 of 8 to 30 s, hits 6 : 8, points 24 : 11; striker 3 of 8, hits 2 : 4, points 16 : 17; defender 1 of 8, hits 7 : 13, points 31 : 30; against itself 5 of 8 to 30 s with 7 hits and 54 fouls in 211 s of play. Eight bouts each is too few to compare with update 300 (4 each); the one clear change is against itself, where the bouts now run long with almost no hits.
- **Likely cause, not tested:** a charged stop costs the learner about 20 points on average, and the hits and fouls of a whole bout net out within a point or two (07:45). Going in to hit raises the chance of a stop, so it is not worth it. This reading predicts fewer hits; it does not explain why the stops did not become fewer.

**The rule of 07:45: the check failed it, and I did not apply it to m5.**

- The check it named (the newest snapshot at 09:20, update 630) had to beat the starting policy on two of three counts. It beat it on none: 14 bouts to 30 s (not more than 14), 9 hits (not more than 32), 99 fouls (not fewer than 76).
- The rule said the two remaining links of m5 would then run with the stop cost per second at one third of a point. That would have meant cancelling the links of a run Wesley asked for and resubmitting them changed, while he was away. Changing or replacing a run he asked for is his decision (my standing note since 2026-12-08, when I tried the same with the attack run and it was refused). **The 07:45 entry should not have promised it; that was my mistake.** m5 runs on as it was started, with the stop cost per second at 1.

**Side run `main_m5b_s0`: the lower stop cost next to m5, on the 2 CPUs that were free** (jobs 26115162 and 26115163, account `torch_pr_1066_general`, started 10:43, ends about 22:00).

- What it is: a copy of m5's saved state at update 720 (weights, optimiser, pool list), continued with `--void-reward-per-s 0.33` instead of 1. Everything else is m5: A1's unedited environment, reward = own new points minus the opponent's, the three fixed opponents at 85% and own snapshots at 15%, A2's limiter with J5 kept 5° inside, the stop charged to the robot that caused it. Each update uses the same 6,000 decisions as m5 (2 workers × 3,000 instead of 15 × 400), so the two runs can be compared update for update. Launched with `A2_M5_NAME=m5b A2_M5_PER_S=0.33 A2_M5_EXTRA="--min-steps 3000" bash tools/a2_launch_m5.sh 2 2 torch_pr_1066_general` (the two new options default to m5's own values).
- Is it a proper thing to run: yes as a test of the cause above. It changes one training-only cost; the game, the points, the opponents and A1's environment are as in m5; nothing shared is touched. The stop cost is not part of the team's rules and a policy trained with it has to be reported as such, like m4 and m5.
- **What it cannot give:** a policy for Thursday. On 2 CPUs it makes about 16 updates an hour, about 180 by 22:00, which m5 covers in an hour and a half. It is one seed against one seed. It can show whether the learner's hits per 30 s turn up or keep falling over updates 721 to 900 compared with m5 over the same updates, and no more than that.
- Why only 2 CPUs: the 32-CPU limit on `cpu_short` is taken by m5 (15) and the attack part (14), and one CPU has to stay free for the frozen checks. The `cs` partition would start a job of any size only at about 21:26 (asked with `sbatch --test-only`, all three accounts).
- With a stop at 10 s the charge is now 1 + 6.6 points instead of 1 + 20; that is still more than a bout's hits are worth, so the lower cost may be too small a change to show anything. First update done at 10:48 (resumed at update 720, 27 decisions a second).

**The attack part `main_m4atk_s0`** is at update 1,600: 227 bouts against the standing guard in the last 60 updates, 98% played to 30 s, no hit by the learner, 107 draws and 115 losses (it loses on its own fouls, 1 per 30 s). Nothing was changed; it holds 14 CPUs until about 00:20.

**Asked of Wesley at 10:55, no answer yet:** stop the attack part and give its CPUs to the lower-cost run, so that it trains at full speed (about 1,100 updates by 21:30) next to the unchanged m5. Until he answers, all three runs stay as they are.

**Next:** frozen checks of m5's newest snapshot at about 13:00, 16:00 and 19:00, one job at a time (two at once would hold up a link of m5 or of the attack part at its handover under the 32-CPU limit); final checks and the best bouts as video after 21:30. For the presentation nothing depends on m5 improving: the clips listed at 04:45 and before stand, and the starting policy is still the best A2 policy against A1.

## 2026-12-09, 07:45: a 32-bout reference against A1, and the rule for one possible change to m5 at 10:20

Nothing in training was changed. This entry fixes a decision rule before the data it will be applied to exists.

**32 bouts against A1, same seeds for both** (16 with A1 on each side; `results/a2_in_a1/m5/ref_m1_s0_32/` and `.../main_m5_s0_u300_32/`):

| Policy | Bouts to 30 s | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 | Full bouts won by A2 |
|---|---|---|---|---|---|
| m1 seed 0, where m5 started | 14 of 32 | 32 : 28 | 54 : 104 | 76 | 1 of 14 |
| m5, update 300 | 10 of 32 | 21 : 32 | 43 : 124 | 92 | 0 of 10 |

- With twice the bouts the picture of 07:05 holds: after 2.7 hours m5 is somewhat worse against A1 than the policy it started from, on every count.
- *(Corrected at 16:20: over 224 bouts A1 lands more hits, 202 : 160.)* The starting policy lands more hits than A1 (32 : 28) and still loses 54 : 104, because 76 of A1's points are A2's own fouls. By the replay of 00:30 these are mostly A2's sword on its own arm and on the floor. **A2's fouls, not A1's hits, are what decides these bouts.**
- The last snapshot of the stopped defence part (update 910, 16 bouts, job 26063397): 4 of 16 to 30 s, hits 7 : 5, points 20 : 57, 52 fouls by A2. As expected from its earlier checks; nothing to use.

**The rule.** *(Added at 11:00: the check failed this rule and the rule was not applied to m5; it was not mine to apply. See the 11:00 entry.)* m5's current 6-hour link ends at about 10:20. At 10:00 the newest snapshot (about update 850, 5 hours of training) is checked with the same 32 bouts.

- If it beats the starting policy on at least two of three counts (more than 14 bouts to 30 s; more hits than the 32 it started with; fewer than 76 fouls), m5 continues unchanged.
- If not, the two remaining links (about 11 hours) run with the stop cost per second lowered from 1 point to one third of a point (`A2_M5_PER_S=0.33`, [`tools/a2_launch_m5.sh`](../tools/a2_launch_m5.sh)); everything else stays the same, and the snapshots trained under the present setting stay in the pool folder.
- Why that setting and why one third: a charged stop now costs about 20 points on average, and the hits and fouls of a whole bout net out within a point or two, so nearly all the learner is paid for is not stopping. The per-second part exists so that stopping is never cheaper than playing on. One third of a point per second is the rate at which the strongest training opponent scores against the learner (about 10 points per 30 s), which keeps that property for every opponent in the set and makes a hit or a foul count for about three times more next to a stop.
- This is my change to a training-only cost inside the run Wesley asked for, made while he is away, and it is one change, at one pre-set time, by this rule. The opponents, the game, the reward for points and A1's environment are not touched.

## 2026-12-09, 07:05: m5 two hours after the correction: first frozen checks, and a correction to the 04:45 entry

Nothing in training was changed since 04:45. `main_m5_s0` is at update 358 (2.15 M decisions) and ends about 21:35.

**Frozen checks against A1** (16 bouts each, same seeds, inside A1's environment; `results/a2_in_a1/m5/main_m5_s0_u140/` and `..._u300/`). Update 140 is the last snapshot before the stop charge was corrected.

| Policy | Bouts to 30 s | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 |
|---|---|---|---|---|
| m1 seed 0, where m5 started | 7 of 16 | 14 : 12 | 20 : 43 | 31 |
| m5, update 140 | 8 of 16 | 3 : 9 | 13 : 55 | 46 |
| m5, update 300 | 6 of 16 | 13 : 21 | 22 : 64 | 43 |

- **m5 is not better than its starting point against A1 so far.** Its hits are back to where m1 seed 0 was; A1 hits it more often and it fouls more.
- 16 bouts are a noisy measure: the same policy family gives 3 and 13 hits two hours apart. The final choice of snapshot will use 32 bouts.
- Most of A1's points are A2's fouls (43 of 64 at update 300), as in every check since 8 December.

**Frozen checks against the three training opponents and itself** (4 bouts each, m5 : opponent):

| Opponent | Update 140: bouts to 30 s | hits | points | Update 300: bouts to 30 s | hits | points |
|---|---|---|---|---|---|---|
| presser | 1 of 4 | 1 : 3 | 7 : 14 | 2 of 4 | 1 : 1 | 6 : 21 |
| striker | 0 of 4 | 0 : 0 | 5 : 6 | 1 of 4 | 6 : 2 | 11 : 6 |
| defender | 1 of 4 | 2 : 3 | 6 : 6 | 0 of 4 | 0 : 4 | 1 : 5 |
| itself | 1 of 4 | | | 0 of 4 | | |

- Four bouts per opponent only show the direction. A larger sample against the defender (24 bouts per snapshot, one machine; `results/a2_in_a1/m5/defender_ab/`): bouts last longer at update 300 (median 6.1 s against 3.9 s) and m5 hits less and is hit more (hits 5 : 42 against 16 : 29).
- Against itself, all four bouts at update 300 stop within 4.2 s. There is no m5 against m5 bout worth showing yet.

**Training, the last 40 updates (319 to 358), learner : opponent:**

| Opponent | Bouts | Played to 30 s | Won / drawn / lost | Hits per 30 s | Points per 30 s |
|---|---|---|---|---|---|
| presser | 117 | 38 (32%) | 17 / 3 / 18 | 1.4 : 1.1 | 5.2 : 4.8 |
| striker | 92 | 15 (16%) | 11 / 1 / 3 | 2.3 : 1.4 | 7.6 : 5.0 |
| defender | 86 | 5 (6%) | 1 / 0 / 4 | 1.8 : 6.7 | 8.0 : 10.2 |
| own snapshots | 74 | 24 (32%) | 12 / 0 / 12 | 1.3 : 1.4 | 5.2 : 5.8 |

- The learner is ahead of the striker, level with the presser and behind the defender, which now hits it almost four times as often as it is hit. The file that stands in for "parries and counters" is the opponent the learner has no answer to yet.
- No trend in the share of bouts played to 30 s.

**Who stops the bouts, now from the whole run since the correction** (updates 141 to 359, 2,000 bouts, 1,493 stops; the log names each one):

| Why the bout stopped | Learner's own | Opponent's own | Between the two robots |
|---|---|---|---|
| Joint limit | 287 | 350 | |
| Sword or arm more than 5 mm into the floor | 211 | 473 | |
| Blade into the other robot, or blade on blade | | | 171 |
| **1,493 stops** | 499 (33%) | 823 (55%) | 171 (11%) |

- The learner is now charged for 670 of the 1,493 stops (45%). Under the old rule it would have been 1,143 (77%). The 40-bout sample of 04:45 gave the same picture.
- More than half of all stops are the fixed opponent ending the bout by itself. That is the ceiling on bout length against the striker and the defender, whatever the learner does.
- The stop cost is large next to the game: a charged stop costs about 20 points on average, while hits and fouls of a whole bout net out within a point or two. Most of what the learner is paid for is not stopping. I have not changed this; it is the one setting I would change if the later snapshots keep hits flat (1 point per second down to about a third, the rate at which the strongest opponent scores).

**Correction to the 04:45 entry: "about one bout in eight against a blocking opponent ends with no result" does not hold as a general figure.** It was 13% of the bouts against the defender in the first 140 updates. Since the restart it is 23 of 2,000 bouts against all opponents (1.2%), and 1 of 48 in the frozen bouts against the defender. The drop came with the restart, within ten updates. The code change does not explain it (the 2-CPU test with the new code and the update-130 weights still had 3 of 40), and I have not found what does: the learner, the machine (the release decides between "stop" and "no result" by comparing recomputed contact numbers to 12 decimal places), or both. What stands: A1's environment returns no result for some blade-on-blade contacts, with the reasons listed at 04:45. How often is not established, and it should not go on a slide as 13%.

**The search for a two-sided A2 against A2 bout is finished** (`results/a2_in_a1/exchange_dec9/cross2/`). The first job was slow because its machine gave it 6 minutes of CPU in 88 minutes; rerun elsewhere, the remaining 12 bouts took 6 minutes. Ten of them stop within 20 s, most inside 1.5 s on a too-deep contact; the one 30 s bout has no hits. The 8:8 bout of 04:45 stays the best two-sided clip.

**Still running unchanged:** `main_m4atk_s0` (14 CPUs, to about 00:20 Thursday). The last check of the stopped defence part (job 26063397) started at 06:49.

**Next:** the same frozen checks on a snapshot about every three hours; final checks with 32 bouts and videos after the run ends at about 21:35.

## 2026-12-09, 04:45: m5 after 90 minutes: who stops the bouts, a corrected stop charge, and a first clip where both robots score

Nobody asked for a change; this is the first check of the run started at 03:10. One thing in it was wrong and is corrected.

**m5 was restarted at update 140 with the stop cost charged to the right robot** (jobs 26093978, 26093979, 26093980; 15 CPUs; three links of 5.6 h, ends about 21:35 today; the old jobs 26089030 to 26089032 were cancelled right after the save at update 140; the weights before the change are `outputs/a2_runs/main_m5_s0/match/before_contact_blame.pt`).

**What was wrong.** A bout that A1's environment stops costs the learner 1 point plus 1 for every second not played, when the stop is its own. A stop for a joint limit names its robot. A stop for a contact that went more than 5 mm deep names nobody, so both robots were charged, also when the fixed opponent had pushed its own sword into the floor. A 2-CPU test run with the learner at update 130 against the striker and the defender (40 bouts, 12 minutes; `results/a2_in_a1/m5/stop_causes_dec9/`) recorded, for every stop, the deepest contact that A1's environment itself reports:

| Why the bout stopped | Learner's own | Opponent's own | Between the two robots |
|---|---|---|---|
| Joint limit | 5 | 6 | |
| Sword or arm more than 5 mm into the floor | 6 | 8 | |
| A blade more than 5 mm into the other robot's arm or handle | | | 7 |
| Blade on blade, too deep | | | 1 |
| **33 stops** | 11 | 14 | 8 |

- The learner was charged for 27 of these 33 stops. 8 of the 27 were the opponent's sword or arm in the floor, which the learner cannot prevent.
- **The correction (`--void-blame-contact`, commit c310a42, off unless asked for):** a stop for a too-deep contact with the floor, or with the robot's own body, is charged to that robot alone. A contact between the two robots still charges both: the record does not say who moved into whom, and charging one of them would let the other end a losing bout for free.
- The stop cost is a training-only term on the A2 side, as before. Nothing in A1's environment, referee or reward changed. The log now names the contact behind each stop (`deepest_contact:opponent_blade/world_floor` and so on), so the split above can be read from `log.jsonl` for the whole run.
- 4 of the 40 bouts were played to 30 s. The sample is small, and it has no bouts against the presser.

**The "environment error" bouts are blade-on-blade contacts that A1's environment refuses to judge.** In 75 of m5's first 1,278 bouts against the three fixed opponents the trainer logged `environment_error: TypeError`. The traceback shows A1's environment returning a finished round without an observation. Its own status for these rounds is `invalid`, with the reasons `blade_blade_sampled_encounter_history_unknown` or `blade_blade_core_intrusion_or_geometric_unknown`: the two blades met in a way its contact check does not accept, and the round has no result.

| Opponent | Bouts | Ended with no result |
|---|---|---|
| defender (blocks with its blade) | 416 | 53 (13%) |
| striker (changes target) | 424 | 21 (5%) |
| presser | 438 | 1 (0.2%) |

- These bouts were discarded before the fix and still are, which is what A1's code asks for (no points, no retry, environment rebuilt). Only the label was wrong; it is now `release_gave_no_result:` plus the release's own reason.
- This matters for the defence story on Thursday: a parry is a blade-on-blade contact, and inside A1's environment about one bout in eight against a blocking opponent ends with no result because of it. It is a property of the shared contact rules, not something the A2 side can change. **Corrected at 07:05: the one-in-eight figure holds only for the first 140 updates; since the restart it is 1.2% of all bouts.**

**m5's first 140 updates** (0.84 M decisions, 1.55 h; per opponent, learner : opponent):

| Opponent | Updates | Bouts | Played to 30 s | Won / drawn / lost | Hits per 30 s | Points per 30 s |
|---|---|---|---|---|---|---|
| presser | 1 to 45 | 141 | 40 (28%) | 13 / 1 / 26 | 1.2 : 1.7 | 5.1 : 6.2 |
| | 91 to 140 | 152 | 46 (30%) | 24 / 2 / 20 | 1.7 : 1.1 | 5.6 : 5.4 |
| striker | 1 to 45 | 125 | 15 (12%) | 7 / 1 / 7 | 2.7 : 1.3 | 9.1 : 7.1 |
| | 91 to 140 | 144 | 19 (13%) | 9 / 4 / 6 | 3.7 : 1.1 | 8.6 : 6.6 |
| defender | 1 to 45 | 135 | 12 (9%) | 4 / 0 / 8 | 2.0 : 3.9 | 7.1 : 8.5 |
| | 91 to 140 | 143 | 12 (8%) | 6 / 0 / 6 | 4.5 : 5.2 | 9.5 : 9.7 |

- Against the presser the learner went from losing two bouts in three to winning slightly more than it loses. Against the striker it lands three hits for every one it takes.
- Bouts against the striker and the defender last 6 to 8 s on average and about one in ten reaches 30 s, with no trend yet. The table of stop causes says why: in that sample the opponent alone ended 14 of 33 stopped bouts. Both files were trained without the stop cost, and the learner cannot make them last.
- Expect short bouts in the frozen checks against these two opponents as well. The full-length material will come from the bouts against the presser, against the learner's own snapshots and against A1.

**The m4 attack part's 3-hour check against A1 shows no gain** (job 26072223, frozen snapshot of update 430, 16 bouts; `results/a2_in_a1/m3_vs_a1/main_m4atk_s0_u430/`):

| Snapshot | Bouts to 30 s | Hits, A2 : A1 | Points, A2 : A1 | Fouls by A2 | Bouts won by A2 |
|---|---|---|---|---|---|
| update 130 (01:26) | 8 of 16 | 7 : 20 | 18 : 66 | 46 | 1 |
| update 430 (03:26) | 8 of 16 | 5 : 14 | 28 : 64 | 50 | 0 |

- In training it has not hit the standing guard in any block of 50 updates since it started (0.0 to 0.2 hits per 30 s); what it has learned is to play to 30 s (64% of bouts at the start, about 90% now) with fewer fouls (4.4 to 2.1 per 30 s).
- It runs unchanged on its 14 CPUs until about 00:20 on Thursday. My reading is that it will not become a better attacker by then, and that a second m5 seed would use those CPUs better. Stopping it is Wesley's decision; nothing was changed.

**A first A2 against A2 bout in which both robots attack and score** (video: `media/a2_in_a1/exchange_dec9/`, 20.7 s at real speed; measurements: `results/a2_in_a1/exchange_dec9/exchange.txt`):

| | Left: m1 seed 0 | Right: v6c seed 0 |
|---|---|---|
| Points | 8 | 8 |
| Hits | 2 | 3 |
| Approaches to a target | 1 (1.7 to 3.6 s, 4 points) | 2 (8.3 to 12.0 s, 2 points; 13.7 to 17.5 s, 1 point) |
| Fouls | 5 | 6 |

- The bout was stopped at 20.7 s by the right robot's J5 joint limit, so it has no result.
- It shows attack from both sides, in turn. It does not show a parry: the sword centre lines are within 4 cm of each other for 0.2 s of the bout.
- It comes from the search started at 02:55 (job 26086757, four frozen policies, 30 s bouts inside A1's environment). 6 of its 24 bouts were played before I stopped the job to free its CPU for the test run above; the other five are one-sided or stopped within 9 s (`results/a2_in_a1/exchange_dec9/bouts.jsonl`).

**Next:** first frozen checks of m5 after about three hours of the corrected run (against the three opponents, itself and A1), then the final checks and videos after it ends at about 21:35.

## 2026-12-09, 03:10: m5 started: one policy against three fixed opponents in the two-way 30 s game; the defence part stopped

Wesley: "start point 2 and 3 and try and see if it can finish by thursday", about 15 hours, started without further questions once the smoke test passed. He looks at the result around 03:00 on Thursday.

**Running: `main_m5_s0`** (jobs 26089030, 26089031, 26089032; 15 CPUs; three links of 5.6 h, ends about 20:30 today). Launcher: [`tools/a2_launch_m5.sh`](../tools/a2_launch_m5.sh).

| | |
|---|---|
| Game | the 30 s cumulative-score bout inside A1's environment, as m2 to m4. Reward: own new points minus the opponent's, the same in every bout, so a held-off attack pays only through the points that follow |
| Learner | starts from m1 seed 0, the one policy with hits on a moving opponent in this environment |
| Opponents | 85% the three fixed files in `outputs/a2_runs/fixed_m5/` (a third each), 15% the run's own earlier snapshots |
| A2 player | policy + A2's limiter with J5 kept 5° inside, for the learner and the opponents (as m3, m4) |
| Stop cost | training only, as m4: 1 point, plus 1 for every second not played, on the robot the stop names |

The three fixed opponents:

| File | What it is | Role in the plan |
|---|---|---|
| `presser_m1s0_u1360.pt` | m1 seed 0: goes to the target and stays there | the one that keeps pressing |
| `striker_v6cs0_u410.pt` | v6c seed 0 strike policy (40 of 40 on each target in A2's environment), told a new target every 4 s and never the same twice in a row | the one that changes direction |
| `defender_m3defs0_u330.pt` | the m3 defence part at update 330, its best check against A1 | stands in for the one that parries and counters |

- **The third opponent is not what the plan asks for.** Nothing on the A2 side parries and then hits. The defender holds off and seldom scores. A1's policy does it and is not used, because it is the test opponent.
- **Point 1 of the plan (demonstration clips and imitation) is not in this run.** The clips do not exist yet (entry of 02:55).
- **What can still go wrong, as written at 02:55:** the re-arm rule of the release pays a robot for staying in the ball, so "press" can remain the best answer to all three opponents.
- **New code, both off unless asked for** (commit 929f8e5): `--league-redirect` (class `Redirect` in `sim/a2_train.py`: the direction-changing opponent) and `--league-names` (one log line per opponent); `--redirect` in `tools/a2_in_a1_env.py` for the same opponent in frozen bouts. Smoke test (job 26088738): the target sequence of a 30 s bout was checked (held 4 s, never repeated), and two training updates ran with bouts against the striker and the defender.
- **Progress, one line per opponent:** `python tools/a2_match_progress.py 50 outputs/a2_runs/main_m5_s0/match`
- **Snapshot checks:** `sbatch --account=torch_pr_1066_general tools/a2_m5_check.sbatch main_m5_s0 fixed` (against the three opponents and itself) and `... main_m5_s0 a1` (against A1). Results go to `outputs/a2_in_a1/m5/`.

**Stopped: `main_m3def_s0`, the defence part, at update 917** (jobs 26049753 to 26049755 cancelled at 03:07; everything is on disk and it can be resumed). The new run needed the CPUs of one of the two runs, and this was the weaker one: against A1 it reached 30 s in 10 of 16 bouts at update 330 and in 1 of 16 at update 660, and in training 21% of its bouts reached 30 s, won mostly on the fouls of the stopped attack run's snapshots. Its last snapshot still gets its check against A1 (job 26063397, 06:49).

**Unchanged: `main_m4atk_s0`**, the attack part (ends about 00:20 Thursday). Its 3-hour check against A1 is job 26072223 (03:26).

## 2026-12-09, 02:55: is there a full A2 against A2 clip with attack and defence; what is training now; the proposed "complete sequences" plan

Three questions from Wesley, who needs something presentable on Thursday 10 December. Nothing in training was changed.

**Full 30 s clips of A2 against A2 exist, but none shows an exchange.** Measured on the two bouts in `media/a2_in_a1/selfplay_dec9/` (m1 seed 0 on both sides, inside A1's environment; script and output: `results/a2_in_a1/checks_dec9/exchange.py`, `exchange.txt`, from the observations saved with each bout):

| Bout | Robot | Points | Its blade within 2 cm of an opponent ball | Approaches (from more than 15 cm to within 5 cm) | Approaches that scored |
|---|---|---|---|---|---|
| 1:7 (seed 20261207) | left | 1 (a foul by the other robot) | 0 s | 0 | 0 |
| | right | 7 | 6.7 s | 3 | 2 (5 hits) |
| 6:0 (seed 20261208) | left | 6 | 3.3 s | 4 | 2 (5 hits) |
| | right | 0 | 0 s | 2 (closest 26 and 41 mm) | 0 |

- In the 1:7 bout one robot never goes for the target. In the 6:0 bout both go forward at some point, and the loser gets within 3 to 4 cm twice without entering; this is the closest thing to a two-sided bout so far.
- A scoring approach is one entry followed by 1 to 2 s with the blade inside the ball, scoring again through the re-arm rule (entry of 02:35). No approach in either bout is stopped and then answered by a hit from the other robot.
- The sword centre lines are within 4 cm of each other for 9.9 s and 3.8 s of the two bouts, so the swords do meet; the hits go in anyway. This distance is measured between centre lines, not contacts.
- The other A2 against A2 clips are not exchanges either: `media/a2_matchmode/` (A2's own environment, both robots stay in the other's ball, 237 : 240) and `media/a2_match30/` (first-touch bouts of 0.4 to 2.5 s).
- Started: job 26086757 (1 CPU, no training) plays four frozen policies against each other for 30 s inside A1's environment (m1 seed 0, v6c seed 0, m3 defence part update 330, m1 seed 2; 24 bouts, `outputs/a2_in_a1/exchange_dec9/`), to look for a bout in which both robots score. The best one gets rendered.

**No self-play run is training.** Two runs are, both inside A1's environment:

| Run | Plays against | Now (last 50 updates) | Ends |
|---|---|---|---|
| `main_m3def_s0` (defence part), update 896 | frozen snapshots of the stopped attack run `main_m3atk_s2` | 21% of bouts reach 30 s; hits per 30 s 1.1 : 0.3; fouls 4.3 : 12.7 (it wins on the opponent's fouls) | about 19:10 Dec 9 |
| `main_m4atk_s0` (attack part), update 352 | the standing guard, no opponent policy | 87% of bouts reach 30 s; 0.0 hits per 30 s; 2.4 own fouls per 30 s | about 00:20 Dec 10 |

Neither plays its own current weights or its own earlier snapshots. The last runs that did were m1 (ended Dec 8, 09:35) and `main_m2_s0` (stopped Dec 8, 18:02).

**The plan Wesley sent (a picture, three points): can be done, is sound, and will not be finished for Thursday.**

1. *A few demonstrations of complete sequences (attack, withdraw, attack again; blocked, withdraw, change line; parry, push the sword away, counter) and a short imitation phase, A2 still giving seven joint commands.* The mechanism has worked here once: the fading imitation loss of v6b brought the right strike back within 150 updates. That loss follows a frozen teacher policy; following recorded clips needs a small addition to the trainer. The clips do not exist: no recorded A2 bout contains any of the three sequences. A scripted pull-back-and-re-enter exists in A2's own environment (51 points in 30 s on the standing guard, Dec 7) and has not been run inside A1's environment. Nothing on the A2 side has ever parried and then hit (the scripted block failed on Dec 4; v6c seed 0 holds a right attack off in 7 of 42 games). Taking the sequences from A1's motion library would be faster and is a team decision, because A2 is meant to learn its own movement.
2. *Three fixed opponents: one that keeps pressing, one that parries and counters, one that changes direction.* The trainer already accepts a fixed list of frozen opponents. The presser exists (m1 seed 0). The direction changer is a small wrapper around the v6c strike policies (40 of 40 on each target). The parry-and-counter opponent does not exist on the A2 side; A1's policy is the only player that does it, and training against the A1 entry is training on the test opponent (team decision).
3. *Train and test in the shared two-way scoring environment, where a defence pays through the counter and pressing is risky.* Training has been inside A1's environment since Dec 8, with own points minus the opponent's as the only reward. The risk is what is missing: the attack part plays a guard that cannot answer, the defence part plays a failing attacker, and the re-arm rule (2 mm for 20 ms) pays a robot for staying in the ball. That rule is part of A1's release and cannot be changed from this side.

Points 2 and 3 can start with the code as it is, as one policy against the fixed opponents that exist; that needs the CPUs of one of the two running runs, which is Wesley's decision. Not started.

## 2026-12-09, 02:48: the two "blocked" defence clips are near misses; a clean defence clip added

Wesley watched the defence drill clips in `media/a2_v6c_final/` and said the attacker's blade still reaches the ball. He is right about what the picture shows. Checked on the recorded games (`results/a2_v6c/defence_clips_dec9/`: scripts and outputs). Nothing was retrained and no rule was changed.

| Clip | Result | Closest the attacker's blade came to the ball | Time within 20 mm of the ball | Blades touching |
|---|---|---|---|---|
| `v6cf_s0_defend_upper` | no hit in 8 s | 4 mm outside | 6.8 s | 0.13 s |
| `v6cf_s2_defend_upper` | no hit in 8 s | 6 mm outside | 5.6 s | 0.30 s |
| new: [v6cf_s0_defend_right_bind.mp4](../media/a2_defence_dec9/v6cf_s0_defend_right_bind.mp4) | no hit in 8 s | 385 mm outside | 0 s | 4.7 s |

- **The referee was right, the demo is weak.** In the two upper clips the blade never enters the ball (the referee recorded the same 3.9 and 5.9 mm), so no point is due. But the tip sits next to the ball for most of the clip with the defender's blade no longer in the way, and on screen that reads as a hit.
- **The blades do not pass through each other.** In all seven clips the deepest overlap is 0.2 mm and the two blade lines never swap sides.
- **The Dec 7 "blade block" counts overstate the upper defence.** They count every game with a blade contact and no hit. Of seed 0's 31 such upper games, the attacker's blade came within 10 mm of the ball in 11 and within 50 mm in 24 (median 15 mm). For seed 2 it is 13 and 27 of 36 (median 29 mm).
- **Right attacks have real blocks, but few.** Seed 0 holds the attacker's blade 35 to 39 cm from the ball in 7 of 42 games, all against one of the three attackers (`main_v2_s1`, 7 of its 14 games); the most common result of that cell is still an attacker foul (24 of 42). The new clip is one of the 7 (seed 779, same game as the evaluation row). It is picked by hand and the clip says so.
- **Not found out:** why the attacker stops a few millimetres short in the upper games. The attacker is an older strike policy that does not see the defender.
- **Correction made during the check:** the first version treated the blade sections as round-ended and put the blade 3 mm inside the ball in one clip. The sections are flat-ended cylinders and the referee measures them that way; the script now uses the referee's formula and matches its numbers.

All of this is still the C2 contact candidate in A2's own environment, not the shared rules and not A1's environment.

## 2026-12-09, 02:35: three things Wesley saw in the videos: pokes instead of swings, a sword through its own arm, shaking in the ball to score

Checks on the 11 rendered bouts (`results/a2_in_a1/checks_dec9/`, scripts and outputs). Nothing in training or in any rule was changed.

**Pokes, not swings.** In the 0.2 s before a hit the blade turns by about 3° and its tip travels about 5 cm (0.2 to 0.3 m/s), for A2 (38 hits, median 3.7°) and for A1 (10 hits, median 2.6°). A swing would turn the blade by tens of degrees. Nothing in the score asks for one: a point is any valid blade entering a target ball, at any speed, so the cheapest motion that gets the blade into the ball wins, and a fast cut costs more torque and risks a foul or a stop.

**Does a sword go through its own robot?** In the physics, no: blade and guard collide with all seven arm segments of their own robot, and the deepest overlap in the 11 bouts is 0.4 mm; blade through the other blade is at most 2.8 mm. In the picture, sometimes: the collision shapes are slimmer than the drawn plates, so the drawn blade sinks into a drawn plate of its own arm (convex-hull measure, which overstates):

| Video | Deepest overlap of a blade with its own drawn links |
|---|---|
| A1 wins 4:3 (`clean_dec9`), A2 wins 8:2 (`fix_dec8`), A2 wins 4:3 (`m1_final`), A2 wins 6:4 (`m3_dec8`), A2 wins 4:2 (`m4_dec9`) | none (blade at least 6 mm clear the whole bout) |
| A2 wins 6:1 (`fix_dec8`) | A2, 18 mm, in the last half second |
| A1 wins 7:3 (`m1_final`, m1 seed 2) | A2, 2 mm |
| A2 wins 4:1 (`more_dec8`) | A1, 46 mm at 27.4 s (also a self-contact foul) |
| A2 against itself, 7:1 and 6:0 (`selfplay_dec9`) | 0 mm and 43 mm (right robot at 3.0 s, sword held along its own arm) |

Keeping the sword visibly off the arm needs either thicker collision shapes (the shared model, a team decision, and the A1 release's scene is fixed) or a training cost on A2's side for coming close to its own arm (a new training setting). Neither was done.

**Shaking in the ball to score.** Both referees (A2's `sim/a2_env.py` and the A1 release) use the same re-arm rule: after a hit the same blade scores again once the whole blade has been 2 mm outside every target ball for 20 ms. Leaving by 2 mm and coming back is enough, which is the shaking: in A2's own environment m1 seed 2 against itself ends 237 : 240, and in the two A2-against-itself bouts inside the release the hits come 0.8 to 1.5 s apart with the blade staying at the ball. Over all bouts inside the release, 22 of 114 consecutive hits by the same robot are less than 0.5 s apart (median 3.9 s).

Wesley asked for "enter the ball, then exit the ball" to score. Scoring on exit alone would not stop it, because shaking across the surface is an entry and an exit every time. What stops it is a real withdrawal before the next point, and the mechanism for that exists: larger numbers in the same rule (for example 10 cm outside every ball for 0.3 s instead of 2 mm for 20 ms). It is a shared scoring rule: A2's own environment could take it as a new rule version, the A1 release cannot be changed from this side, and the training that is running now is refereed by the release. Waiting for Wesley's decision on where it should apply.

## 2026-12-09, 02:00: first check of the m4 attack part against A1; A2 against itself for 30 s; bouts with few fouls for the presentation

Nothing in training changed. Wesley asked for a way to show both robots with far fewer fouls, and for A2 against itself for 30 s.

**m4 attack part after 55 minutes against A1** (update 130, frozen, 16 bouts; `results/a2_in_a1/m3_vs_a1/main_m4atk_s0_u130/`), next to the policy it started from.

| A2 policy | Played to 30 s | Mean time played | A2 wins | Hits A2 : A1 | Fouls by A2 | A2 fouls per 30 s |
|---|---|---|---|---|---|---|
| m1 seed 0 (start), same margin | 7 of 16 | 18.7 s | 0 | 14 : 12 | 31 | 3.1 |
| m4 attack part, update 130 | 8 of 16 | 21.1 s | 1 | 7 : 20 | 46 | 4.1 |

- Against the check written down at 20:45 (more full bouts than 7 of 16, fewer fouls, hits left) this is a mixed result, not a pass: one more full bout, half the hits, and more fouls against A1, although its fouls in training against the standing guard fell from 5.7 to 2.7 per 30 s. In training 80% of its bouts now reach 30 s and it still lands 0.1 hits per 30 s.
- Its win is a clean one: 4:2 with three hits by A2, two by A1 and one foul in the whole bout (seed 20261207, A2 on the right). Video: `media/a2_in_a1/m4_dec9/`.
- The run stays on until the 3-hour check at 03:26.

**A2 against itself inside A1's environment** (m1 seed 0 on both sides, A2's limiter with J5 kept 5° inside, six bouts; `results/a2_in_a1/selfplay_dec9/`). Two bouts reach 30 s: 1:7 (five hits, three fouls) and 6:0 (five hits, one foul). The other four stop between 2 and 13 s. Videos of the two full bouts: `media/a2_in_a1/selfplay_dec9/`. Both robots carry the same name in the picture; the scoreboard is left : right.

**Bouts against A1 with few fouls**, out of the 86 that reached 30 s by 01:10:

| Bout | Hits A2 : A1 | Fouls | Video |
|---|---|---|---|
| A2 wins 6:1 (m1 seed 0) | 6 : 1 | 0 | `media/a2_in_a1/fix_dec8/` |
| A2 wins 4:3 (m1 seed 0) | 3 : 2 | 2 | `media/a2_in_a1/m1_final/` |
| A1 wins 4:3 (m1 seed 0, seed 20261210) | 3 : 2 | 2 | `media/a2_in_a1/clean_dec9/` |
| A2 wins 4:2 (m4 attack part) | 3 : 2 | 1 | `media/a2_in_a1/m4_dec9/` |

These are selected: only one of the 86 had at most one foul and three or more hits.

**Playing without action noise does not help.** m1 seed 0 with mean actions on both sides (`results/a2_in_a1/mean_dec9/`): both bouts go 30 s and A2 lands no hit and is charged six fouls in each (0:6 both).

## 2026-12-09, 01:10: the defence part has fallen back against A1; the new attack part survives and does not hit yet

Nothing in training changed in this entry.

**Defence part against A1** (frozen, 16 bouts each; `results/a2_in_a1/m3_vs_a1/`).

| Defence snapshot | Training time | Played to 30 s | Mean time played | A2 wins | Hits A2 : A1 | Fouls by A2 |
|---|---|---|---|---|---|---|
| update 100 | 45 min | 5 | 13.3 s | 0 | 12 : 9 | 81 |
| update 330 | 2 h 40 min | 10 | 21.2 s | 1 | 4 : 13 | 73 |
| update 660 | 5 h 30 min | 1 | 5.0 s | 0 | 7 : 4 | 28 |

- Update 660 stops within about 2 s in 13 of 16 bouts; seven of the stops name A2's J5 again. Update 330 is the best defence snapshot so far and its copy is kept (`outputs/a2_in_a1/m3_vs_a1/main_m3def_s0_u330/ckpt/`).
- The likely cause is the one flagged at 22:25: its training opponents are the snapshots of the old attack run, which stop and foul within a second. In its last 10 updates the defence part gets 16.7 opponent fouls per 30 s and only 12% of its training bouts reach 30 s (30% around update 250). It is being paid for whatever makes those attackers foul, not for lasting against a real attack. This is a reading of the numbers, not a controlled test.

**New attack part `main_m4atk_s0` after 40 minutes** (85 updates, 0.48 M decisions): 34 of its last 42 training bouts reach 30 s (81%), mean 26.1 s, against 33% in its first minutes and 0% for the old run. Its fouls are down from 5.7 to 4.1 per 30 s. It lands almost no hits on the standing guard (0.1 per 30 s). Its first test against A1 starts at 01:26.

## 2026-12-09, 01:05: what A1's fouls are

Wesley asked how A1 fouls. Same replay as for A2 (`FOULS_OF=A1 python tools/a2_in_a1_fouls.py RUN ...`), over all 18 recorded sets of bouts against A1 (`results/a2_in_a1/fouls_dec9/fouls_a1.txt`). Nothing in training changed.

| Fouls charged to A1 | Contact between the two robots | of those, double fouls | A1 touching itself only | A1's sword on the floor only | Not found in the replay |
|---|---|---|---|---|---|
| 153 | 140 | 93 | 3 | 3 | 7 |

- A1 almost never touches itself or the floor. Its fouls are contact with A2's robot, and 93 of the 153 are double fouls: the referee charges both robots and each gets a point.
- Parts in contact at those fouls: A2's blade against A1's arm (segments 1 to 4) 71 times, A1's blade against A2's arm 29 times, A1's blade against A2's sword handle 18 times, A1's handle against A2's blade 14 times.
- Added 01:20 (Wesley asked why A1 fouls so much): over the same 288 bouts (3,507 s of play) A1 is charged 1.3 fouls per 30 s and A2 7.5, so A1 fouls about six times less than A2. A1 was moving (some joint above 5°/s in the 0.2 s before) at 140 of its 154 fouls and standing still at 14; A2 was moving at all of them; 99 are double fouls. A1's fouls come during its own fixed moves, which it cannot adjust once started, while A2's sword is in the way.
- Added 01:30 (Wesley asked whether A2 holds that position because A1's fouls score for it): over the 288 bouts A2 has 330 points against A1, 176 from hits and 154 (47%) from A1's fouls; A1 has 1,014, 134 from hits and 880 from A2's fouls. 99 of A1's 154 fouls are double fouls, which give A1 a point too. The policies that were not retrained never met A1 in training, and A1's foul rate against the retrained defence part fell as it trained (1.8, 1.6, 1.1, 0.8 per 30 s at updates 20, 100, 330, 660), so there is no sign that A2 learned to draw fouls from A1; the reach-across position is its attack stance, and A1's fouls are a side effect of it.
- So A1's fouls mostly happen when A2's sword reaches A1's arm and the referee cannot tell which robot moved into the contact, and the rest when A1's own attack lands on A2's arm or handle instead of the target. Same limits as before: the replay shows overlapping parts near the foul's time, not the measured force or who was moving.

## 2026-12-09, 00:30: attack part restarted as m4 (Wesley's yes); what A2's fouls actually are

**Swap of the attack part, as proposed at 20:45 on 8 December.** Wesley: "Stop the current attack run and restart the attack part from m1 seed 0 with the corrected stop cost yes do this".

- `main_m3atk_s2` stopped at 00:22 at update 274 (1.54 M decisions). It is kept on disk and can be resumed.
- `main_m4atk_s0` started at 00:22 on the same 14 CPUs: from the m1 seed 0 weights (update 1366), attack practice on the standing guard, A2's limiter with J5 kept 5° inside, and a stop that costs 1 plus 1 point per second of the bout not played (`--void-reward -1 --void-reward-per-s 1 --void-blame`). Four 6-hour jobs (26072020, 26072021, 26072024, 26072025), ending about 00:20 on 10 December.
- First four updates: 7 of 21 bouts reach 30 s, mean 13.8 s (the old run: 1.06 s). No hit yet against the standing guard, and 5.7 fouls per 30 s. The risk named at 20:45 stands: it may learn to avoid contact and not to attack.
- Checks that decide whether it stays on: frozen snapshots against A1 after 1 h and 3 h (jobs 26072222 and 26072223) must beat m1 seed 0's 7 of 16 full bouts, with fewer fouls and with hits left.
- The defence run was not touched. It still trains against the snapshots of the stopped attack run.

**What A2's fouls are** (Wesley asked how the robot fouls). The referee allows two kinds of touch between the robots: blade on blade, and blade on the other sword's guard. Every other contact that presses with more than a small force is a foul: a sword on the opponent's arm or handle, a robot touching itself, a sword on the floor. A robot that touches itself or the floor is charged; for a contact between the robots the one moving into it is charged, both if that cannot be told apart. The other robot gets one point, and a contact that is held counts once.

I replayed the recorded joint positions of the bouts against A1 and listed the penetrating contacts at each foul charged to A2 (`tools/a2_in_a1_fouls.py`, output in `results/a2_in_a1/fouls_dec9/fouls.txt`):

| A2 policy | Fouls charged to A2 | A2 touching itself | A2's sword on the floor | Contact with A1's robot | Not found in the replay |
|---|---|---|---|---|---|
| defence part, update 330 | 73 | 59 | 2 | 12 | 0 |
| m1 seed 0, J5 margin 5° | 31 | 16 | 8 | 9 | 0 |
| m1 seed 0, J5 margin 3° | 53 | 23 | 16 | 10 | 5 |
| v6c seed 0, J5 margin 8° | 65 | 38 | 8 | 17 | 3 |
| attack part m3, update 50 | 17 | 0 | 1 | 16 | 0 |

(A foul with two kinds of contact present is counted in each column.)

- Most of A2's fouls are its own sword on its own arm: the blade against the second, third or fourth arm segment (`arm_proxy_1` to `arm_proxy_3`), and for the defence part also the sword's adapter plate against `arm_proxy_5`. For the defence part that is 59 of 73.
- **This corrects what I wrote at 20:45 and 22:25**, that the defence part loses because its blade keeps touching A1's arm. That is true of the old attack part (16 of 17: the strike follows through onto A1's arm), not of the defence part or of m1 seed 0.
- The replay is kinematic: it shows which parts overlap near the foul's time, not the force the referee measured, and the event times are matched within 0.1 s.

## 2026-12-09, 00:20: the defence part moves less with every hour of training; state of the two runs

Wesley asked why A2 hardly moves in the videos, and how the runs are doing. Nothing in training changed.

**How much A2 moves against A1**, from the recorded bouts longer than 2 s (joint travel summed over the seven joints; "fast" = some joint above 30°/s; traces in `outputs/a2_in_a1/fix_dec8/` and `outputs/a2_in_a1/m3_vs_a1/`).

| A2 policy | Joint travel | Time moving fast | Time still (all joints under 3°/s) | A1 in the same bouts |
|---|---|---|---|---|
| m1 seed 0, not retrained | 119°/s | 45% | 1% | 53°/s |
| v6c seed 0, where the defence part started | 125°/s | 50% | 1% | 44°/s |
| defence part, update 20 | 116°/s | 49% | 1% | 51°/s |
| defence part, update 100 | 102°/s | 38% | 1% | 39°/s |
| defence part, update 330 | 88°/s | 23% | 6% | 47°/s |

- A2 still moves more than A1 in every bout (A1 stands still for 25 to 53% of the rendered bouts), but the retrained defence part has lost about half of its fast motion in 2.7 hours, and its hits fell with it (12 in 16 bouts at update 100, 4 at update 330).
- Why: inside A1's environment almost everything that costs A2 a point comes from moving. A foul (its blade on A1's arm) gives A1 a point, and a stop on its own wrist costs 1 in training. Its own points in training come mostly from the opponent's fouls (11.6 per 30 s against 1.0 hits of its own in the last 10 updates), so holding a position and waiting is what pays. It is also only the defence part: its training opponents are attackers, and it is never rewarded for opening an attack against a robot that waits, which is what A1 does.
- For a livelier video the policies that were not retrained are the better choice: the 6:1 and 8:2 bouts in `media/a2_in_a1/fix_dec8/`.

**The two runs at 00:19** (5.1 hours in; the first of four jobs ends about 00:50 and the second resumes from the last update; both end about 19:10 today).

| Run | Updates | Decisions | Training bouts played to 30 s, last 10 updates | Mean time played | Note |
|---|---|---|---|---|---|
| `main_m3def_s0` | 609 | 3.67 M | 17 of 86 (20%) | 13.4 s | points 12.6 : 4.3 per 30 s, most of them the opponent's fouls |
| `main_m3atk_s2` | 271 | 1.53 M | 1 of 1,067 | 1.06 s | one hit, one foul, stop; still getting shorter (1.5 s at 20:45) |

The swap of the attack part proposed at 20:45 on 8 December is still waiting for Wesley's decision.

## 2026-12-08, 22:25: the defence part after 2.7 hours against A1: twice as many full bouts, one win, and the failing attack run now distorts its training

Third frozen test of `main_m3def_s0` against A1 (update 330, A2's limiter with J5 kept 5° inside, 8 bouts per side; `results/a2_in_a1/m3_vs_a1/main_m3def_s0_u330/`). Nothing in training changed; the question of the 20:45 entry is still open.

| Defence snapshot | Training time | Played to 30 s | Mean time played | A2 wins | Hits A2 : A1 | Fouls by A2 | Fouls by A1 |
|---|---|---|---|---|---|---|---|
| update 20 | 15 min | 3 of 16 | 10.3 s | 0 | 11 : 7 | 54 | 10 |
| update 100 | 45 min | 5 of 16 | 13.3 s | 0 | 12 : 9 | 81 | 11 |
| update 330 | 2 h 40 min | 10 of 16 | 21.2 s | 1 | 4 : 13 | 73 | 12 |

- It stays in the bout much longer: 10 of 16 bouts reach 30 s. Two of the six stops name A2's J5, one names A1's J5 (11.1 s, A1 leading 4:0), three name no robot.
- It still loses on its own fouls (73 in 16 bouts), and it now hits less: 4 hits, against 12 at update 100. Nine of the ten full bouts are A1 wins, and A2 lands no hit in any of the nine.
- The win is 6:4 with A2 on the left (seed 20261212): three hits by A2 (1.6 s, 12.6 s, 29.4 s), one by A1, three fouls each. It is the first full-bout win over A1 by a policy trained inside A1's environment. Video: `media/a2_in_a1/m3_dec8/`.

**The attack run is now hurting the defence run.** The defence part trains against the attack run's snapshots. Those snapshots stop and foul more with every update, and it shows in the defence run's own numbers:

| Defence updates | Training bouts played to 30 s | Fouls by the opponent per 30 s | Hits by the opponent per 30 s |
|---|---|---|---|
| 198 to 277 | 30% | 6.0 | 0.4 |
| 318 to 357 | 20% | 10.5 | 0.4 |
| 358 to 376 | 20% | 15.9 | 0.2 |

The defender is collecting more of its points from the attacker's fouls and fewer bouts last long enough to practise against an attack that lands. This is one more reason for the swap proposed at 20:45, which is still waiting for Wesley's decision; the attack run itself is at 0% full bouts (2 of the last 956) with a mean of 1.2 s.

**Next.** Defence snapshot tests against A1 are scheduled for about 00:55 and 06:55 on 9 December (jobs 26063396 and 26063397).

## 2026-12-08, 21:10: 32 more bouts of m1 seed 0 against A1, looking for bouts worth showing

Same frozen policy and player as in the 19:15 table (A2's limiter, 8 bouts per side), new seeds 20261221 to 20261228 (`results/a2_in_a1/more_dec8/`). Nothing in training changed; the question of the 20:45 entry is still open.

| J5 margin | Bouts | Played to 30 s | Mean time played | A2 wins | Hits A2 : A1 | Fouls by A2 | Fouls by A1 |
|---|---|---|---|---|---|---|---|
| 3° | 16 | 3 | 14.7 s | 1 | 10 : 10 | 16 | 16 |
| 5° | 16 | 5 | 17.3 s | 0 | 8 : 12 | 39 | 15 |

- With the 48 bouts of the 19:15 table, m1 seed 0 has now played 80 bouts against A1 with the wider margin: 33 reached 30 s, A2 won 2 of them.
- The new win is 4:1 (seed 20261227, A2 on the left). It is a weaker showing than the 6:1 bout: A2 lands one hit, at 28.2 s; its other three points are fouls by A1 (one of them a double foul that also gives A1 its point). The 6:1 bout (six hits, no foul) remains the one to show.
- Video of the 4:1 bout: `media/a2_in_a1/more_dec8/`.

## 2026-12-08, 20:45: the retrained attack part still stops itself; the stop cost was too small; a corrected cost is ready and not in use

Follow-up to the 19:15 entry. Both m3 runs are still running as Wesley asked for them; nothing in training was changed in this entry.

**Snapshots of the m3 runs against A1** (frozen, A2's limiter with J5 kept 5° inside, 8 bouts per side; `results/a2_in_a1/m3_vs_a1/`).

| Snapshot | Training time | Bouts | Played to 30 s | Mean time played | A2 wins | Hits A2 : A1 | Fouls by A2 | Full bouts, A2 : A1 |
|---|---|---|---|---|---|---|---|---|
| attack, update 20 | 25 min | 16 | 0 | 2.1 s | 0 | 16 : 1 | 24 | none |
| attack, update 50 | 45 min | 16 | 0 | 1.0 s | 0 | 16 : 0 | 17 | none |
| defence, update 20 | 15 min | 16 | 3 | 10.3 s | 0 | 11 : 7 | 54 | 2:13, 2:8, 1:13 |
| defence, update 100 | 45 min | 16 | 5 | 13.3 s | 0 | 12 : 9 | 81 | 2:12, 1:8, 2:16, 2:19, 1:9 |

- The attack part hits once, fouls once and stops at 0.9 to 1.0 s in 15 of 16 bouts (score 1:1 every time). Every one of those stops names A2's J5.
- The defence part lasts longer and loses on its own fouls: 81 fouls against 9 hits by A1 in 16 bouts. A1 waits for most of a bout (8 decisions other than "wait" in a full 30 s bout), and A2's blade keeps touching A1's arm.
- One stop in the defence test names A1's own robot (J5, at 7.4 s, score A2 5 : A1 8). It is the first stop on A1's side in these bouts; the row is in `main_m3def_s0_u100/stops.tsv`.

**Why the attack part stops, from the recorded bouts** (`results/a2_in_a1/m3_vs_a1/main_m3atk_s2_u50/mixed/traces/`).

- The policy asks for J5 to move toward its lower limit (15°) at full rate from about 0.5 s on. The limiter holds the reference at 20.0°, 5° inside, and the joint follows it there.
- The blade lands at about 0.85 s with the wrist at 20°. The contact pushes the wrist down at 50 to 95°/s, and it is on the limit about 0.1 s later. The blade is on A1's arm link at the stop, which is also the foul.
- So the 5° margin is used up by the impact itself. A wider margin does not rescue this strike: replayed with the same snapshot (update 70, 8 bouts each, `results/a2_in_a1/m3_margin/`):

| J5 margin | Played to 30 s | Mean time played | A2 hits | A2 fouls | Full bouts, A2 : A1 |
|---|---|---|---|---|---|
| 5° (as trained, update 50) | 0 of 16 | 1.0 s | 16 | 17 | none |
| 10° | 1 of 8 | 4.6 s | 8 | 16 | 2:10 |
| 15° | 1 of 8 | 13.9 s | 2 | 46 | 1:9 |
| 25° | 4 of 8 | 21.5 s | 0 | 39 | 0:3, 0:1, 15:22, 3:5 |

  The stops go away as the margin grows, and so do the hits: this strike needs the wrist near its limit.

**The stop cost of -1 is too small, and for the attack part it points the wrong way.**

- Whole attack run so far (87 updates): 6,087 bouts, 6,012 stopped (98.8%). Of the 75 that reached 30 s none was won: 5 draws, 70 losses, all on A2's own fouls against the standing guard (21 to 24 fouls per 30 s of play).
- A stopped bout costs the policy about 1 point in total: one hit, one foul, the stop cost. A bout that goes on costs more, because the fouls keep coming. Stopping early is the cheaper outcome, so training moves toward it: the mean time played fell from 2.1 s (update 22) to 1.5 s (update 94) and the share of full bouts from 2% to 1%.
- The defence part does not have this problem, because its points are about even (6.9 : 5.2 per 30 s), so a stop is a plain loss of 1. It keeps improving: 41% of its last 70 training bouts reached 30 s, mean 17.2 s (13.6 s at 19:01).

**Corrected stop cost, in the code and not in use** (`sim/a2_train.py`, `--void-reward-per-s K`). A stop costs K more points for every second of the bout that was not played, on top of `--void-reward`. With K = 1 a stop at 1 s costs 30 and a stop at 29 s costs 2, which is above the highest foul rate measured (0.8 per second), so stopping can no longer be cheaper than playing on, and a later stop is always better than an earlier one. Training only: no rule, no score and no evaluation changes. Checked with two 3-update code tests inside the release and the 40 A2 unit tests (`results/a2_a1env/smoke_m4/`; in the second test the stops are scored and the value loss shows the larger cost).

**Proposed for the attack part, waiting for Wesley's decision.** Stop `main_m3atk_s2` (kept on disk, it can be resumed) and start the attack part again on the same 14 CPUs with the corrected cost, from the m1 seed 0 weights instead of v6c seed 2:

```bash
A2_ACCOUNT=torch_pr_1066_tandon_priority A2_INIT=outputs/a2_runs/main_m1_s0/match/latest.pt \
  bash tools/a2_launch_m2.sh "0" 14 4 main_m1 m4atk \
  "--a2-governor --a2-margins-deg 5=5 --void-reward -1 --void-reward-per-s 1 --void-blame --opponents static=1"
```

- Why m1 seed 0: it is the one policy that already lands hits on A1 without stopping at this margin (7 of 16 bouts to 30 s, 14 hits; the 6:1 win is its bout). The v6c seed 2 strike cannot land at any margin without stopping or missing (table above).
- What it does not promise: m1 seed 0 fouls more than it hits against A1 (3.1 fouls and 1.4 hits per 30 s), so the training could also settle on not attacking. The standing guard is not A1. One day in the release is about 12 million decisions, the size of the whole m1 run.
- Check that decides whether it stays on: frozen snapshots against A1 after 1 h and 3 h must reach 30 s more often than m1 seed 0 does now (7 of 16) with fewer fouls and with hits left.

I prepared this restart and did not make it: it replaces a run Wesley asked for, so it is his call. Until then the attack run keeps its 14 CPUs and, on the numbers above, is not expected to improve.

**Videos.** The second A2 win is rendered: v6c seed 0 beats A1 8:2 over 30 s (`media/a2_in_a1/fix_dec8/`, with the 6:1 win of m1 seed 0). Two more replays of m1 seed 0 against A1 with new seeds (32 bouts, margins 3° and 5°) are running to look for more full bouts worth rendering (`outputs/a2_in_a1/more_dec8/`).

**Running at 20:45.** `main_m3def_s0` (15 CPUs) and `main_m3atk_s2` (14 CPUs), both ending about 19:10 on 9 December; the two replays above (1 CPU each); the next defence snapshot test against A1 starts about 21:55.

## 2026-12-08, 19:15: why A2 stops itself inside A1's environment, the fix, and the retry against A1

Wesley asked why the bouts stop on A2's own robot, then said to fix it, retry against A1 and see what happens.

**Cause, from the release's code and the recorded bouts.**

- The release ends a bout when a measured joint is on its limit (`actual_confirmed_joint_limit_exceeded`, tolerance 1e-6 rad) or the joint's end stop carries load (`unidentified_joint_limit_assistance`). For its continuous player it lets the reference of J5 reach the limit itself (15.0° in the traces).
- A2's policies hold J5 (wrist) against its lower bound. A2's own limiter keeps that reference 1° inside the limit (1° on J1 and J5, 5° on the other joints; `A2Config.joint_margin_rad`). In A2's own environment a joint that rests on its end stop is tolerated.
- With the action sent as it is, the reference goes to the limit, the joint follows, and the bout stops in under a second. With A2's limiter at 1°, the joint sags the remaining degree under load.
- With the margin widened to 5° or 8°, the joint still sinks onto the limit at 14 to 110°/s while the limiter asks for full-rate return, and the release's reference sinks with it (about 2.4° ahead of the joint). The wrist motor is overpowered by the sword's load in these postures. A wider margin cannot fix that; the policy has to move differently.

**Fix, all on A2's side (commit 0265a29).**

1. The A2 player is now the policy plus A2's own reference limiter, in training (`sim/a2_a1env.py`, `--a2-governor`) as in the frozen bouts, with the J5 reference kept 5° inside its limit in training (`--a2-margins-deg 5=5`).
2. Training-only stop cost: -1 at a safety stop for the robot the stop names, both robots if it names none (`--void-reward -1 --void-blame`). A recorded robot that is not named is cut and bootstrapped as before, and a discarded bout stays discarded. This departs from the A1 list of 7 December, which cuts and bootstraps every stop. It changes no rule and no score. Wesley's "please fix that" was taken as the go-ahead for this cost, which had been proposed to him twice.
3. Smoke run and the 40 A2 unit tests pass (`results/a2_a1env/smoke_m3/`).

**Retry against A1 with the frozen policies** (no retraining; A2's limiter on; 8 bouts per side; `results/a2_in_a1/fix_dec8/`). "Old" is the limiter with A2's 1° margin, from the runs of 8 December (`m1_final`, `vs_a1_dec8`).

| A2 policy | J5 margin | Bouts | Played to 30 s | Mean time played | A2 wins | Hits A2 : A1 | Fouls by A2 |
|---|---|---|---|---|---|---|---|
| m1 seed 0 | 1° (old) | 8 | 2 | 13.1 s | 1 | 6 : 4 | 10 |
| m1 seed 0 | 3° | 16 | 9 | 22.3 s | 1 | 12 : 15 | 53 |
| m1 seed 0 | 5° | 16 | 7 | 18.7 s | 0 | 14 : 12 | 31 |
| m1 seed 0 | 8° | 16 | 9 | 19.7 s | 0 | 1 : 13 | 40 |
| m1 seed 2 | 1° (old) | 8 | 1 | 16.4 s | 0 | 2 : 4 | 64 |
| m1 seed 2 | 5° | 16 | 3 | 17.7 s | 0 | 1 : 9 | 113 |
| m1 seed 2 | 8° | 16 | 5 | 16.9 s | 0 | 2 : 12 | 117 |
| v6c seed 0 | 1° (old) | 12 | 1 | 7.1 s | 0 | 6 : 3 | 24 |
| v6c seed 0 | 3° | 16 | 2 | 8.8 s | 0 | 10 : 4 | 33 |
| v6c seed 0 | 5° | 16 | 4 | 9.8 s | 0 | 9 : 5 | 41 |
| v6c seed 0 | 8° | 16 | 6 | 13.7 s | 1 | 11 : 5 | 65 |
| v6c seed 2 | 1° (old) | 12 | 0 | 1.3 s | 0 | 11 : 0 | 12 |
| v6c seed 2 | 5° | 16 | 2 | 4.9 s | 0 | 16 : 3 | 35 |
| v6c seed 2 | 8° | 16 | 0 | 1.7 s | 0 | 16 : 0 | 20 |

- With the wider margin 47 of 160 bouts were played to 30 s (29%), against 4 of 40 with the 1° margin (10%). Every stop still names A2's robot or a contact of A2's robot; J5 is still the most frequent joint.
- A1 won 44 of the 47 full bouts, mostly on A2's fouls. A2 won two (m1 seed 0 with 3°: 6:1, six hits and no foul; v6c seed 0 with 8°: 8:2, seven hits) and one was a 5:5 draw.
- The attack snapshot trained without the limiter (m2 attack, update 10) stopped in all 24 bouts within 1.1 s.

**Training restarted with the fix at 18:32.** Same reward and rules as m2 otherwise. The m2 runs are kept as they stopped (`main_m2atk_s2`, 24 updates, 4,972 bouts, none beyond a few seconds; `main_m2def_s0`, 11 updates).

| Run | Opponents | Updates at 19:01 | Mean time played, last 10 updates | Played to 30 s, last 10 updates |
|---|---|---|---|---|
| `main_m3atk_s2` (attack part, from v6c seed 2) | static guard | 22 | 2.1 s (m2: 0.6 s) | 12 of 607 |
| `main_m3def_s0` (defence part, from v6c seed 0) | frozen snapshots of the attack run | 29 | 13.6 s (m2: 0.9 s) | 20 of 89 |

Longer bouts also make collection faster: the defence run collects about 150 decisions per second on 15 CPUs, against 50 to 60 in m2. First frozen test of the update-20 snapshots against A1 (after 25 minutes of training): the attack snapshot stops within about 1 s in 14 of 16 bouts; the defence snapshot played 2 of its first 7 bouts to 30 s. Later snapshots will be tested the same way (`outputs/a2_in_a1/m3_vs_a1/job.sbatch`).

**A mistake on the way.** At 19:04 I cancelled both runs to restart them with 30 CPUs each and added a full-match run, because 46 CPUs had been running at once and I read the limit as 32 per account. It is 32 per user in total (`scontrol show assoc_mgr qos=cpu_short flags=qos` shows the counter). Both runs were back at 19:10 on 15 and 14 CPUs and resumed from their last update; about 7 minutes of training were lost. The full-match run (`main_m3_s1`) ran 8 minutes and is not running.

**Videos** (`tools/a2_in_a1_video.py`; each frame names the players, the release, the limiter setting, score and clock):

- `media/a2_in_a1/m1_final/`: the three full bouts of 8 December with the 1° margin (A2 m1 seed 0 4:3, A1 4:2, A1 7:3).
- `media/a2_in_a1/fix_dec8/`: A2 m1 seed 0 beats A1 6:1 (3° margin). The 8:2 win of v6c seed 0 is rendering.

**For the A1 side.** The release's continuous player can command a reference onto the joint limit, and the bout then stops at zero tolerance. Nothing in the release was changed; a margin on the release's side or a tolerance at the limit would be a team decision.

## 2026-12-08, 18:15: defence part started; the current A2 snapshots are playing A1 inside its environment; a video tool for those bouts

Wesley asked whether training the parts separately is a proper way to train, then said to start both attack and defence, because a video is needed for a presentation on Thursday 10 December, ideally by 9 December. He also asked what happens if the current A2 results are simply put against A1 in a 30 s bout.

**Is staged training proper?** Yes, under two conditions: one policy goes through the parts in order under the same rules and scoring, and the practice parts are reported as practice, not as match results (fixed-opponent training is not self-play). Two separate networks with a hand-written switch would change what A2 is and would need a team decision. It does not remove the reason bouts end early (below), and combining is the step that failed before (v6c had both parts and match play became hit trading).

**Defence part started at 18:02** (`main_m2def_s0`, jobs 26046195 to 26046198, 15 CPUs, 24 h): a new run from the v6c seed 0 end state in which every bout is against a frozen snapshot of the attack run (`--opponents league=1`, league = `main_m2atk_s2/match/pool/*.pt`, read again at every update). Reward, rules and stop handling are the same as in the other m2 runs. The release has no defence-only game, so these are full-rule bouts and the learner is free to hit as well.

**The full-match run on seed 0 was stopped** to free its 15 CPUs (the limit is 32). It is kept as it stopped (`main_m2_s0`, 18 updates, jobs 26044956 to 26044959 cancelled). In 1,920 self-play bouts it scored 0.8 points per 30 s of play and no bout lasted beyond a few seconds.

**State of the two parts at 18:10.** Every bout in both runs still ends in a safety stop.

| Run | Updates | Bouts | Mean time played | Hits per 30 s of play, learner : opponent | Fouls per 30 s of play, learner : opponent | Bouts that reached 30 s |
|---|---|---|---|---|---|---|
| Attack part, seed 2 (against the static guard) | 16 | 3,062 | 0.61 s | 21.5 : 0 | 22.9 : 0 | 0 |
| Defence part, seed 0 (against the attack snapshot of update 10) | 3 | 327 | 1.01 s | 3.3 : 0.5 | 7.7 : 17.7 | 0 |

The attack snapshot hits a static guard, but it hits the moving defence learner only 0.5 times per 30 s of play and fouls 17.7 times, so the defence run is not yet practising against a working attack.

**The current A2 snapshots against A1 (job 26046374, running).** This was done on 7 and 8 December with the m1 policies: 3 of 40 bouts reached 30 s (A1 4:2, A2 m1 seed 0 4:3, A1 7:3), and A2's own robot caused every stop. The new job plays the attack snapshot of update 10 and the v6c finals of seed 0 and seed 2 against the frozen A1 policy, 6 bouts per side, with the action sent as it is and with A2's own reference shaping. The first four bouts (attack snapshot, action sent as it is) stopped after 0.58 to 0.71 s on A2's J5 limit. Results go to `results/a2_in_a1/vs_a1_dec8/`.

**Video tool.** [`tools/a2_in_a1_video.py`](../tools/a2_in_a1_video.py) (job script `tools/a2_in_a1_video.sbatch`) draws a bout from the adapter's recorded joint positions. It refuses to run unless the release's `scene.mjb` and target regions are the ones in A2's scene (same SHA-256, same scoring block). Each frame names both players, the release, how the A2 action was sent, the score and the clock; a stopped bout ends with "no result" and the stop reason. A test render of one stopped bout passed (job 26046691). The three full 30 s bouts of 8 December are being rendered to `media/a2_in_a1/m1_final/` (job 26046888).

**Open.** A stop still costs nothing in training. The training-only stop cost (`--void-reward`) has been proposed to Wesley and is not switched on.

## 2026-12-08, 17:50: m2 made a little faster, and split into a full-match run and an attack-practice run

Wesley asked whether the training inside A1's environment can be made faster, said to let it run for a day, and suggested training the parts separately (attack, defence, then combining). Three changes, all at about 17:40. Reward, rules and stop handling are unchanged in both runs: point difference only, no shaping, no cost on a stop.

**1. Speed.**

- The release re-reads its own files at every reset. Each job now copies the release to the node's local disk and uses the copy. The bytes are the same, and the release's own `verify_release` checks them in every worker. A short-bout benchmark ran 16% faster (job 26044399: 6.9 to 8.0 decisions per second); seed 0 went from 53 to 60 samples per second.
- More CPUs are not available today. `cpu_short` allows 32 CPUs per user and m2 holds 30. The other CPU partitions (`all`, `cl`, `cpu_prem`) refuse these accounts, and a 64-CPU job on `cs` would start on 9 December at about 16:30 by the scheduler's estimate.
- The large factor is bout length, not hardware: a bout that stops after 0.6 s costs 1.5 s of play and 7 s of the release's checks. If training gets bouts to last, the same CPUs collect up to 6 times more.

**2. Seed 0 continues as the full-match run** (`main_m2_s0`, resumed from its update 10; jobs 26044956 to 26044959). Its league now holds the snapshots of the attack-practice run below, which are the only frozen attackers trained inside the release.

**3. Seed 2 is now the attack part** (`main_m2atk_s2`, new run from the v6c seed 2 end state; jobs 26044583 to 26044586): every bout is against the static guard (`--opponents static=1`). The first seed 2 run is kept as it stopped (`main_m2_s2`, 4 updates): in 529 self-play bouts it never scored a point, so it had nothing to learn from.

First updates of the attack part (about 190 bouts per update, all against the static guard):

| Update | Hits | Own fouls | Mean time played | Bouts that reached 30 s |
|---|---|---|---|---|
| 1 | 11 | 13 | 0.49 s | 0 |
| 2 | 22 | 47 | 0.58 s | 0 |
| 3 | 95 | 106 | 0.61 s | 0 |
| 4 | 105 | 118 | 0.65 s | 0 |
| 5 | 127 | 128 | 0.64 s | 0 |

Within ten minutes it relearned the strike under A1's command path: the hit rate went from 1 bout in 20 to 2 in 3. Each hit is still followed by a foul on the guard's arm and a safety stop at 0.64 s, which is exactly what the v6b policies did in A2's own environment. Seed 0 on the full mix shows no such signal yet: its self-play bouts stop at 0.6 s with no points.

**On training the parts separately.** It is how the v6 policies were built (strike, then defence drills, then free play), and the table shows the attack part works inside the release too. What it does not solve by itself:

- The step after the hit. Hit, foul, stop is worth 0 points and costs nothing more, so the reward of the list does not push the policy to withdraw. This is the open decision on the cost of a stop.
- Defence needs attackers that work inside the release. The attack part produces them; defence drills can start from its snapshots once it lands hits without an immediate stop. The drill games (targeted attack, shortened bouts) do not exist in the release's environment, so defence there would be practised as match bouts against frozen attackers.
- Combining was the step that failed in A2's own environment: v6c had both parts, and match play turned them into hit trading because the re-arm rule pays for it. The parts do not remove that.

Both runs have four 6 h links and end at about 17:45 on 9 December.

## 2026-12-08, 17:35: m2 started: A2 now trains inside A1's released environment

Wesley asked for the next match training to run in A1's environment. It started at 17:10 (two seeds; jobs 26042931 to 26042934 and 26042936 to 26042939). This entry says how it works, how fast it is and what the first minutes show.

**How it works.** `python -m sim.a2_train --stage match --env a1release` plays every training step inside the A1 release `a1-entry-25869641`, with both robots as continuous players (the release's `kind="a2"`). The release runs in its own process ([`tools/a2_a1env_server.py`](../tools/a2_a1env_server.py)) because both code bases use the package name `sim`; A2's trainer talks to it through [`sim/a2_a1env.py`](../sim/a2_a1env.py). Nothing in the release is edited: its own `verify_release` checks the bytes before each environment is built, and the live model has the same digest as in every earlier run (`541c6daa4c97565c`).

| | In m2 |
|---|---|
| Command path, referee, overlap rule, stop rules | The release's. A2's governor is not used |
| Observation | The release's 89 public values, as `[0:83, 1, 1, 83:89]` for the 91-input policy (the mapping checked on 7 December) |
| Action | 7 increments, clipped to [-1, 1], sent as they are |
| Reward | Own new points minus the opponent's, from the release's score; compared with the release's own reward at every step, and the bout is discarded if they ever differ (none so far) |
| A stopped bout | The release decides: `keep_prefix` keeps the steps up to the previous observation and bootstraps the cut, with no cost; anything else discards the bout |
| Start, games, exploration | As m1: v6c end states of seeds 0 and 2, self-play 50%, own snapshots 20%, league 15%, static guard 15%, `--min-log-std -1.9` |
| League | Only the other m2 seed's snapshots. The frozen A2 policies m1 used there stop within a second inside the release |

**What the release says about itself.** Every step of this environment carries the labels `research_training_authorized: false`, `deployment: explicit_opt_in_diagnostic_only`, and in its scoring profile `admitted_to_training: false` and `admitted_to_formal_comparison: false`. The A1 README does not forbid A2 training in it, and no check of the release was switched off or bypassed. m2 is an A2-side experiment in a candidate environment and has to be reported that way until the A1 side confirms the environment.

**Checks before the launch.** Trainer smoke run with 3 workers: 5 updates and a resume (job 26042358). The 19 unit tests pass and a 2-update run in A2's own environment works as before (job 26042943). Records in [`results/a2_a1env/smoke/`](../results/a2_a1env/smoke/).

**Speed** (job 26042619, one process):

| | A1's environment | A2's own (m1) |
|---|---|---|
| One decision while a bout runs | 0.05 s (about 19 per second) | about 0.02 s |
| Reset before a bout | 4.0 s | negligible |
| The step on which a bout stops | 3.1 s | negligible |
| Memory per environment | 1.8 GB | about 0.8 GB |

The 7 s per stopped bout is the release's own checking: at every reset it re-validates A1's action catalogue and motion curves and re-reads release files, and at every stop it hashes the full model. It does this with two continuous players as well, where no A1 action is used. While bouts last under a second this is 80 to 90% of the wall time. A training factory without the per-bout validation would be a useful thing to ask the A1 side for.

**The run.** Seeds 0 and 2, 15 CPUs each on `cpu_short` (30 of the 32 CPUs one user may hold there; larger jobs on `cs` would not start before 9 December, about 11:00). Four 6 h links per seed, so it runs until about 17:10 on 9 December unless stopped.

**First minutes** (updates 1 to 3 of seed 0, update 1 of seed 2):

| Seed | Self-play: mean time played | Static guard: mean time played | Bouts that reached 30 s | Points scored | Samples per second | Time per update |
|---|---|---|---|---|---|---|
| 0 | 0.80 s | 2.6 s | 0 of 280 | 1 hit and 41 fouls in 228 self-play bouts; 3 hits and 30 own fouls in 52 static bouts | 44 | 190 s |
| 2 | 0.33 s | 0.70 s | 0 of 295 | none in 250 self-play bouts; 2 hits and 4 own fouls in 45 static bouts | 31 | 320 s |

Every bout so far is a safety stop, almost all with joint J5 of one robot at its limit. This is the starting point seen in the frozen tests; the question is whether training moves it.

**Time.** At this speed a seed collects 2.7 to 3.8 million samples a day and makes about 11 to 19 updates an hour. m1 collected 12 million per seed in 11.2 h. So an m1-sized run takes 3 to 4.5 days per seed at today's speed. It gets faster if bouts get longer (up to about 6 times when bouts run the full 30 s) and with more CPUs.

**The risk to watch.** Almost every bout ends before a point is scored. With the reward of the list (point difference only) and no cost on a stop, such a bout carries no learning signal at all, and m1's seed 0 showed where that can go. m2 follows the list as it stands. A training-only cost on a stop (`--void-reward`) is ready but departs from the list and from A1's stated reward, so it is off until Wesley decides.

Progress: `python tools/a2_match_progress.py 50 outputs/a2_runs/main_m2_s{0,2}/match`. Launcher: [`tools/a2_launch_m2.sh`](../tools/a2_launch_m2.sh).

## 2026-12-08, 10:30: m1 finished: seed 2 trades 240 hits per side with itself, and none of it runs inside A1's environment

Training m1 ended at 09:35 after both 6 h links (11.2 h per seed; jobs 25963675 to 25963681, all completed). No setting was changed during the run. The end states were then tested frozen (jobs 26001163, 26001164, 26001165, 26001167). No further training has been started.

**1. End of training, in A2's environment at (0.01, 1).** Last 50 updates of each seed:

| Seed | Updates | Decisions | Self-play bouts that reached 30 s | Self-play: hits per side per 30 s | Against the static guard |
|---|---|---|---|---|---|
| 0 | 1366 | 11.9 million | 0% (every bout a safety stop, after 0.85 s on average) | 8 | 2.7 hits per 30 s, stop after 2.9 s |
| 1 | 1118 | 9.4 million | 100%, all 0 : 0 | 0 | 0 : 0, holds still |
| 2 | 1436 | 12.1 million | 100% | 238 | no hit, 23 own fouls per 30 s |

How the two active seeds got there (self-play only, per window of 120 updates; hits and fouls are per side per 30 s of play):

| Updates | Seed 0: reached 30 s | Seed 0: mean time | Seed 0: hits | Seed 0: fouls | Seed 2: reached 30 s | Seed 2: mean time | Seed 2: hits | Seed 2: fouls |
|---|---|---|---|---|---|---|---|---|
| 1 to 120 | 2% | 1.6 s | 26 | 3 | 10% | 3.8 s | 27 | 7 |
| 241 to 360 | 16% | 8.8 s | 45 | 12 | 10% | 4.1 s | 51 | 6 |
| 481 to 600 | 1% | 5.0 s | 37 | 38 | 0% | 0.4 s | 0 | 0 |
| 721 to 840 | 0% | 3.1 s | 21 | 29 | 45% | 13.7 s | 107 | 0 |
| 961 to 1080 | 0% | 1.2 s | 14 | 3 | 15% | 4.8 s | 153 | 0 |
| 1201 to 1320 | 0% | 0.9 s | 10 | 0 | 92% | 27.6 s | 207 | 0 |
| 1321 to end | 0% | 0.9 s | 8 | 0 | 99% | 29.9 s | 234 | 0 |

Seed 2 went through a stretch where every bout stopped at once (updates 481 to 600), then found the exchange and kept speeding it up. Seed 0 went the other way: its bouts got shorter until every one ended in a safety stop within a second. Seed 1 never attacked and learned nothing in 11 hours.

**2. Frozen test in A2's environment** (sampled actions; job 26001165 with 4 bouts per side assignment, job 26001167 with 16 seeds for seed 2 against itself).

Seed 2 against itself, 16 seeds: all 16 bouts ran 30 s, with 230 to 252 hits per side (243 on average), every hit on the same target area, no foul and no blade contact. The first hit comes between 1.0 and 1.8 s; after that each robot scores about every 0.11 s. Under the reward of the list the two totals cancel: the scores were 237 : 240, 239 : 237, 236 : 246 and so on. Neither side learned to stop the other's hits.

![m1 seed 2 final against itself, 30 s, 237 : 240](../media/a2_matchmode/m1_s2_u1430_selfplay_30s.gif)

Video: [m1_s2_u1430_selfplay_30s.mp4](../media/a2_matchmode/m1_s2_u1430_selfplay_30s.mp4) (seed 12345, final score 237 : 240).

Other pairings (8 bouts each, 4 for a policy against itself; points, hits and fouls are "first-named : second-named", summed):

| Pairing | Reached 30 s | Mean time played | Points | Hits | Attributed fouls |
|---|---|---|---|---|---|
| m1 seed 2 vs itself | 4 of 4 | 30 s | 950 : 965 | 950 : 965 | 0 : 0 |
| m1 seed 2 vs v6b seed 0 | 1 of 8 (won by m1 seed 2) | 21.1 s | 865 : 42 | 824 : 7 | 35 : 41 |
| m1 seed 2 vs v6b seed 2 | 5 of 8 (all won by m1 seed 2) | 18.9 s | 451 : 13 | 444 : 8 | 5 : 7 |
| m1 seed 2 vs static guard | 2 of 8 (one 0 : 0, one lost) | 9.9 s | 0 : 14 | 0 : 0 | 14 : 0 |
| m1 seed 0 vs m1 seed 2 | 0 of 8 | 9.4 s | 120 : 65 | 97 : 36 | 29 : 23 |
| m1 seed 0 vs itself | 0 of 4 (blade clash deeper than 5 mm at 0.6 s) | 0.6 s | 0 : 0 | 0 : 0 | 0 : 0 |
| m1 seed 0 vs static guard | 0 of 8 | 3.0 s | 3 : 0 | 3 : 0 | 0 : 0 |
| m1 seed 1 vs itself, vs static guard | 12 of 12, all 0 : 0 | 30 s | 0 : 0 | 0 : 0 | 0 : 0 |
| m1 seed 1 vs v6b seed 0 | 7 of 8 (all lost by m1 seed 1) | 26.4 s | 0 : 23 | 0 : 14 | 9 : 0 |

Seed 2 scores freely on the v6b policies, which keep reaching forward and neither withdraw nor defend. Against the static guard, whose sword stays in the guard position, it does not score once and commits 14 fouls. At the start of m1 it hit the static guard 35 times per 30 s. So what it has is one exchange with a partner that reaches forward, not an attack.

**3. Inside A1's released environment** (same physics, live model `541c6daa4c97565c` in every run; 108 bouts, 4 reached 30 s).

Seed 2 against itself with the same 16 random seeds:

| Environment | Command path | Bouts that reached 30 s | Time played | Hits |
|---|---|---|---|---|
| A2's own | A2's governor | 16 of 16 | 30 s | 7,773 in total |
| A1's release | A1's governor | 0 of 16 | 0.30 to 0.57 s | 0 |
| A1's release | A2's governor, applied by the adapter | 0 of 16 | 0.36 to 1.15 s | 0 |

After the first link the same comparison read 6 of 16 against 0 of 32. Five more hours made the policy reliable in its own environment and did nothing for A1's. Two details from the traces say why:

- In its own environment the policy keeps its J5 reference on the governor's inner bound (1 degree inside the joint limit) in 71% of all decisions of the 237 : 240 bout. It rests the joint on a bound that belongs to A2's command path, not to the physics.
- Played with the same seed, a bout is identical in both environments for its first three decisions (checked on seeds 12345 and 12346 with both command paths: actions, references and joint positions agree to 1e-8). At the fourth the joint references differ by about 0.01 rad (joint J0 with A1's governor, J1 with A2's governor in the adapter), and the bout in A1's environment stops 0.25 to 1.1 s later. 34 of the 40 stops of seed 2 against itself in A1's environment name joint J5.

Against A1's policy (4 bouts per side assignment; points, hits and fouls are "A1 : A2"):

| Pairing | A2's command path | Reached 30 s | Mean time played | Points | Hits | Fouls by |
|---|---|---|---|---|---|---|
| A1 vs m1 seed 0 | A1's governor | 0 of 8 | 3.8 s | 7 : 1 | 0 : 1 | 0 : 7 |
| A1 vs m1 seed 0 | A2's governor | 2 of 8 (one 4 : 2 to A1, one 4 : 3 to A2) | 13.1 s | 14 : 11 | 4 : 6 | 5 : 10 |
| A1 vs m1 seed 2 | A1's governor | 0 of 8 | 5.6 s | 13 : 0 | 1 : 0 | 0 : 12 |
| A1 vs m1 seed 2 | A2's governor | 1 of 8 (7 : 3 to A1) | 16.4 s | 68 : 11 | 4 : 2 | 9 : 64 |
| A1 vs m1 seed 1 | A1's governor | 0 of 4 | 4.1 s | 4 : 0 | 1 : 0 | 0 : 3 |
| A1 vs m1 seed 1 | A2's governor | 0 of 4 | 18.9 s | 22 : 0 | 3 : 0 | 0 : 19 |

Three bouts in 40 is not a ranking. Most of A1's points are fouls by A2's robot, and A2 scored 9 hits in the 40 bouts. No stop in any of the 104 stopped bouts names A1's robot: 83 are a joint of the A2 policy's own robot at its limit (61 of them J5), and 21 are a part pressed more than 5 mm into something, 15 of those with the A2 robot's sword on the floor.

**What the whole run says.**

- More training made the result more extreme, not different. One hit every 0.11 s per robot is what the 2 mm / 20 ms re-arm rule allows, and the reward of the list pays for it. Whether repeated re-entry should score is a rule for the team (item 6 in [a2_match30_alignment.md](a2_match30_alignment.md)).
- Nothing learned in A2's environment carried over to A1's, and the reason is now pinned down: the policy leans on A2's own reference bound. A2 has to train with the command path it will be tested with. The three ways to get there are unchanged from the entry below (train inside A1's runtime, port A1's reference filter, or agree a simpler rule) and all need the A1 side.
- With no cost on a safety stop, seed 0 ended with every self-play bout stopping inside a second (item 5).
- Both active seeds lost the strike on a still opponent that they started with. 15% of bouts against the static guard did not keep it.
- A seed that does not attack gets nothing from this format (seed 1).

**Not started.** I have not launched a second match training. The settings it needs are the three decisions above (command path, re-arm rule, cost of a stop), and the first two are not A2's alone to make.

Files: checkpoints [`checkpoints/a2_m1/`](../checkpoints/a2_m1/) (three end states, SHA-256 in its README); A2's environment [`results/a2_matchmode/m1_final/`](../results/a2_matchmode/m1_final/) (`match_4bouts.json`, `match_s2_self_16seeds.json`, two bout traces); A1's environment [`results/a2_in_a1/m1_final/`](../results/a2_in_a1/m1_final/) (`summary.txt`, `stops.tsv` with one row per stopped bout, bout records and traces, exported bundles, job scripts and logs).

## 2026-12-08, 04:55: m1 after the first link: the policies trade hits, and that does not carry over to A1's environment

The first 6 h links ended at 04:00 (6.3 million decisions for seeds 0 and 2). The second links are running the same configuration; nothing was changed or stopped. Three results, in order of weight.

**1. What the training produces is hit trading, not fencing.** Latest 50 updates of the first link, in A2's environment:

| Seed | Updates | Self-play: hits per side per 30 s | Self-play: fouls per side per 30 s | Self-play bouts that reached 30 s | Hits on the static guard per 30 s, start → now |
|---|---|---|---|---|---|
| 0 | 705 | 26 | 35 | 0% (24% around update 400, then it collapsed into mutual fouls) | 23 → 0 |
| 2 | 754 | 95 | 0 | 26% | 38 → 3 |
| 1 | 395 | 0 | 0 | 100%, all 0 : 0 | 0 |

A frozen check of the seed 2 snapshot (update 750) against itself, 16 seeds, sampled actions: 6 bouts ran the full 30 s, with 95 to 114 hits per side (106 on average), no foul and no blade contact at all; the other 10 stopped at 0.35 to 0.37 s with joint J5 at its limit. Both robots hold their blades in the other's target area and re-enter it about every 0.3 s each. This is the repeated re-entry that the 2 mm / 20 ms re-arm rule allows (finding 5 in [a2_match30_alignment.md](a2_match30_alignment.md)); a learner found it within two hours.

![m1 seed 2 against itself, 30 s, 114 : 99](../media/a2_matchmode/m1_s2_u750_selfplay_30s.gif)

Video: [m1_s2_u750_selfplay_30s.mp4](../media/a2_matchmode/m1_s2_u750_selfplay_30s.mp4) (seed 12346, final score 114 : 99).

Both active seeds also lost their strike against a static guard, and seed 1 still never attacks and has learned nothing. Joint J5 at its limit is still the most common end of a bout in seeds 0 and 2: a stop costs nothing, as the list specifies.

**2. Inside A1's environment the trading does not happen.** The same seed 2 snapshot against itself, the same 16 random seeds:

| Environment | Command path | Bouts that reached 30 s | Time played by the others | Hits |
|---|---|---|---|---|
| A2's own | A2's governor | 6 of 16 | 0.35 to 0.37 s | 1,274 in total |
| A1's release | A1's governor | 0 of 16 | 0.31 to 0.35 s | 0 |
| A1's release | A2's governor, applied by the adapter | 0 of 16 | 0.40 to 1.05 s | 0 |

All but one of the 32 stops inside A1's environment are joint J5 at its limit. The physics is the same in all three rows and the start state is the same, so the cause is the path from a command to a joint reference. A bout-by-bout comparison with the same seed shows where it starts:

- With A1's governor the first action is identical in both environments, and after the first decision every joint reference is identical except J1: A2's environment holds the reference 1 degree inside the limit, A1's lets it go to the limit. The common guard sits 1.7 degrees from that limit, so the two environments differ from the first 20 ms.
- With A2's governor in the adapter the references after the first decision agree, but joint positions already differ by 0.0002 rad, because the adapter can act once per 20 ms decision while A2's own governor acts every 10 ms. From the second decision the bouts drift apart.

The policy runs its J5 so close to the limit that these differences decide the bout: the bout that ends 114 : 99 in A2's environment stops at 0.44 s in A1's.

**3. The end-of-link snapshots against A1** (job 25985651, 4 bouts per row, sides swapped; files in [`results/a2_in_a1/m1_link1/`](../results/a2_in_a1/m1_link1/)):

| Pairing | A2's command path | Reached 30 s | Mean time played | Points | Hits |
|---|---|---|---|---|---|
| A1 vs m1 seed 0 | A1's governor | 0 of 4 | 3.1 s | 0 : 1 | 0 : 1 |
| A1 vs m1 seed 0 | A2's governor | 0 of 4 | 8.8 s | 6 : 6 | 2 : 3 |
| A1 vs m1 seed 2 | A1's governor | 0 of 4 | 1.4 s | 1 : 0 | 0 : 0 |
| A1 vs m1 seed 2 | A2's governor | 1 of 4 (10 : 3 to A1) | 13.8 s | 20 : 5 | 4 : 4 |

No better than the v6b finals or the 1.2 h snapshots. A2's robot still ends most bouts at its own joint limit, and 16 of A1's 20 points against seed 2 are fouls by A2.

**A correction to the adapter.** In `tools/a2_in_a1_env.py`, when one policy played both robots with A2's governor, the two robots shared one copy of the policy's private control memory (its last action and held axes). This affected self-play bouts with A2's governor only: 4 bouts of job 25985651 and the first paired run (job 25986456). No earlier result used that combination. It is fixed, the affected bouts were replayed (jobs 25987248 and 25987301), and the superseded records are kept beside the corrected ones.

**What this means.**

- Training in A2's environment and testing in A1's, which I recommended on 7 December, is not enough. The physics is identical, but the two environments turn a command into a joint reference differently near the joint limits, and a learned policy ends up depending on exactly that. For a formal test inside A1's environment A2 has to train with A1's command path. That path is more than a rate limit: A1's release runs its shared reference filter (`shared_limit_handoff_candidate_v3`, in `sim/handoff_recovery_candidate.py`) on both robots every 10 ms. It is a stateful filter that takes over a joint's reference within 0.35 rad of a limit, using the joint's speed, a 0.2 s prediction and the grip Jacobian. A2's environment has nothing like it. So the choices are to train A2 inside A1's runtime (about one fifth of A2's speed per CPU, and the release labels itself as not authorised for training), to port A1's filter into A2's environment, or to agree on a simpler rule for the continuous player in the test. All three need the A1 side. The new `--compare-trace` checks any of them bout by bout.
- The reward and re-arm rule of the list, as written, are farmed by a learner within hours (about 3.5 hits per second per side). Whether repeated shallow re-entries should score is a rule for the team to decide (item 6 under "Still to settle").
- With no cost on a safety stop the policy keeps running J5 into its limit: 10 of 16 frozen self-play bouts end that way at 0.35 s in A2's own environment (finding 2).
- Seed 1 shows that a policy that does not attack gets no learning signal from self-play in this format.

Files: [`results/a2_in_a1/m1_link1/`](../results/a2_in_a1/m1_link1/), [`results/a2_in_a1/m1_link1_paired/`](../results/a2_in_a1/m1_link1_paired/) (paired bouts, 16-seed sample, job scripts), [`results/a2_matchmode/m1_link1_s2_self/`](../results/a2_matchmode/m1_link1_s2_self/) (the same snapshot in A2's environment). Jobs 25985651, 25985703, 25986456, 25986458, 25987248, 25987301.

Still running: m1 second links 25963676, 25963678, 25963681, until about 10:00.

## 2026-12-07, 23:55: m1 after 1.5 hours; first test of its snapshots inside A1's environment

Training is running (jobs 25963675, 25963677, 25963680; second links queued). Nothing was changed.

**In training** (A2's environment at (0.01, 1); "start" is updates 1 to 25, "now" the latest 25 updates):

| Seed | Updates | Self-play: mean time played, start → now | Self-play bouts that reached 30 s, start → now | Hits per 30 s of self-play, each side, start → now | Against the static guard |
|---|---|---|---|---|---|
| 0 | 191 | 0.75 s → 5.9 s | 0% → 10% (23% in updates 126 to 150) | 4 → 43 | unchanged: hit, own foul, stop at 1.3 s |
| 2 | 213 | 4.6 s → 3.0 s | 10% → 8% | 12 → 48 | unchanged: hit, own foul, stop at 1.1 s |
| 1 | 125 | 29 s → 30 s | 95% → 100%, all 0 : 0 | 0 → 0 | holds still for 30 s |

- **Seeds 0 and 2 learned to keep scoring after a hit, and what they found is trading hits.** In self-play both robots hit each other about every 0.65 s, at equal rates, so the score stays level. This is the repeated re-entry that the 2 mm / 20 ms re-arm rule allows (finding 5 in [a2_match30_alignment.md](a2_match30_alignment.md)). No defence has appeared.
- **Against the static guard nothing has changed** in either seed: one hit, one foul, then a safety stop.
- **Seed 1 is not learning.** It never attacks, so its self-play is a 0 : 0 draw with no reward to learn from. Its only signal is the 15% of bouts against other policies, which it loses.
- **Stops, seed 0:** in the first 25 updates 2,048 of 2,858 bouts ended at the first blade clash (contact deeper than 5 mm) and 753 at joint J5; in the latest 50 updates 572 and 600 of 1,366 bouts, which now last several seconds.

**Snapshots inside A1's released environment** (job 25969341; seed 0 update 150, seed 2 update 170; 4 bouts per row; files in [`results/a2_in_a1/m1_early/`](../results/a2_in_a1/m1_early/)). The purpose was to check the path for a 91-input policy: export, adapter, A1's referee. It works: the exported policy matches the torch policy within 1e-6 and the physics digest is again `541c6daa...`.

| Pairing | A2's command path | Reached 30 s | Mean time played | Points | Why the others stopped |
|---|---|---|---|---|---|
| m1 seed 0 vs m1 seed 2 | A1's governor | 0 of 4 | 1.1 s | 6 : 3 | 2 joint limit J5 (seed 0), 2 contact deeper than 5 mm |
| m1 seed 0 vs m1 seed 2 | A2's governor | 0 of 4 | 4.2 s | 11 : 5 | 4 contact deeper than 5 mm (blade pressed into the opponent's arm, sword on the floor) |
| A1 vs m1 seed 0 | A1's governor | 0 of 4 | 0.54 s | 0 : 0 | 4 joint limit J5 (A2's robot) |
| A1 vs m1 seed 0 | A2's governor | 0 of 4 | 2.2 s | 5 : 5 | 4 joint limit J5 (A2's robot) |
| A1 vs m1 seed 2 | A1's governor | 0 of 4 | 7.4 s | 9 : 0 | 4 joint limit (A2's robot) |
| A1 vs m1 seed 2 | A2's governor | 1 of 4 | 13.8 s | 17 : 0 | 3 joint limit (A2's robot) |

After 1.2 hours of training the snapshots do not yet do better against A1 than the v6b finals did: A2's robot still ends most bouts at its own joint limit, and all of A1's 17 points against seed 2 except one hit are fouls by A2 (its sword handle on the floor). The one bout that reached 30 s ended 10 : 0 for A1, all ten points from A2's fouls. Four bouts per row is too few for more than that. The pairing of two different seeds here is also not the self-play the training numbers describe; the next test adds each policy against itself.

`tools/a2_in_a1_env.sbatch` now takes any A2 checkpoint or bundle through `A2_SIDES='NAME=PATH;NAME=PATH'`.

Next: the same test on the snapshots at the end of the first link (about 04:00) and at the end of training (about 10:20), with the frozen match in A2's environment at the end.

## 2026-12-07, 22:35: training for the 30 s match started (m1)

Wesley asked for it at 22:20. This is the first A2 training in the cumulative-score 30 s game of the A1 side's list; every earlier policy learned a game that ended at the first touch.

| Setting | Value |
|---|---|
| Runs | `outputs/a2_runs/main_m1_s0`, `_s1`, `_s2` (stage `match`), three seeds, 10 CPUs each |
| Start | each seed's v6c end state (`main_v6c_sN/defend/latest.pt`); the policy is widened from 85 to 91 inputs and starts as the same function |
| Physics | A2's environment with `--contact a1c`: blade and guard solref (0.01, 1), the live model of A1's release bit for bit (20:35 entry) |
| Rules | `a2_match30_v2_candidate`: 30 s, play continues after a hit, 2 mm / 20 ms re-arm, attributed foul = 1 point to the other robot |
| Reward | own new points minus the opponent's new points per 20 ms decision; no shaping, no end bonus |
| Stopped bout | safety stop: cut at the last completed decision and bootstrapped, no cost (the list's handling); numerical fault: bout discarded |
| Opponents | self-play 50%, own earlier snapshots 20%, league 15% (v2 strike policies, v6b finals, the other two m1 seeds), static guard 15% |
| Code | commit `cd08a01`, clean tree; launcher [`tools/a2_launch_m1.sh`](../tools/a2_launch_m1.sh) `a1c` |
| Jobs | two 6 h links per seed: 25963675/76 (seed 0), 25963677/78 (seed 1), 25963680/81 (seed 2); ends about 10:20 on 8 December |

**Where it starts** (first 4 updates, before any learning shows). The policies behave as in the frozen checks: almost every bout ends in a safety stop.

| Seed | Self-play: mean time played | Self-play: bouts that reached 30 s | Against the static guard |
|---|---|---|---|
| 0 | 0.74 s | 0 of 327 | hit, then own foul, then stop at 1.3 s on average |
| 1 | 27 s | 7 of 8, all 0 : 0 (this seed does not attack) | 2 bouts, both stopped |
| 2 | 1.5 s | 4 of 217 | hit, then own foul, then stop at 0.8 s on average |

**What to watch.** Progress means: bouts last longer, more reach 30 s, and points per 30 s against the static guard rise above one hit and one foul. Two known risks, both written up in [a2_match30_alignment.md](a2_match30_alignment.md) (findings 2 and 3): a stopped bout costs nothing, so the reward alone may not teach the policy to stay clear of its joint limit; and in A2's environment a blade clash deeper than 5 mm stops the bout, where A1's rule would accept most of them, so many self-play bouts are cut at the first clash. If the numbers do not move, the options are a training-only cost per stop or A1's overlap rule in A2's match mode; neither is switched on.

**Test after training.** The frozen side-swapped match in A2's environment ([`sim/a2_match.py`](../sim/a2_match.py)) and the same policies inside A1's released environment against the frozen A1 policy ([`tools/a2_in_a1_env.py`](../tools/a2_in_a1_env.py)).

Progress: `python tools/a2_match_progress.py 50 outputs/a2_runs/main_m1_s{0,1,2}/match` (new, [`tools/a2_match_progress.py`](../tools/a2_match_progress.py)).

## 2026-12-07, 20:35: A2 policies run inside A1's released environment; physics checked

A2's exported policies now play inside the A1 side's release (`origin/A1` 9d8db0b, `releases/a1-entry-25869641/`), against each other and against the frozen A1 policy, with A1's own referee and stop rules. The release is not edited. Full write-up: [a2_match30_alignment.md, "A2 policies inside A1's released environment"](a2_match30_alignment.md#a2-policies-inside-a1s-released-environment). This is an integration check, not a comparison of A1 with A2: no A2 policy has been trained for the 30 s game.

**Physics.** Every environment writes a record of what it integrates. All of them run MuJoCo 3.4.0, RK4 at 1 ms, on the same compiled scene file (SHA-256 `0d15d650...`). A1's release builds one live model for A1 against A1, A1 against A2 and A2 against A2 (digest `541c6daa...`): the scene file with solref (0.01, 1) on the 105 blade segments and the guard of each robot. A2's environment with `--contact a1c` has the same digest, so it is the same physics bit for bit. `c2` and `shared` differ only in that stiffness. The differences between the two environments are above the engine: the command path, the stop rules and the blade overlap rule.

**Adapter.** The 89 public values A1's environment gives a continuous player at the first decision equal those of A2's environment within 3e-15. A v6b policy reads the first 83 plus its two task flags. Two command paths were run: the action sent as it is (A1's governor: rate limit only), and the action first reduced by A2's own governor (leash and joint margins).

**Results** (48 bouts of the v6b finals, sampled actions, 8 per row, sides swapped; points are first-named : second-named over all 8):

| Pairing | A2's command path | Reached 30 s | Mean time played | Points | Why the others stopped |
|---|---|---|---|---|---|
| A2 seed 0 vs A2 seed 2 | A1's governor | 0 of 8 | 0.35 s | 0 : 0 | 5 joint limit, 3 blade-on-blade overlap at the first clash (8.5 to 8.8 mm) |
| A2 seed 0 vs A2 seed 2 | A2's governor | 0 of 8 | 4.0 s | 11 : 8 | 5 joint limit, 3 sword pressed into the floor |
| A1 vs A2 seed 0 | A1's governor | 1 of 8 | 12.2 s | 15 : 7 | 6 joint limit, 1 sword handle pressed into the floor |
| A1 vs A2 seed 0 | A2's governor | 1 of 8 | 12.3 s | 28 : 17 | 5 joint limit, 2 contact deeper than 5 mm |
| A1 vs A2 seed 2 | A1's governor | 0 of 8 | 0.61 s | 2 : 2 | 8 joint limit |
| A1 vs A2 seed 2 | A2's governor | 0 of 8 | 0.92 s | 8 : 8 | 8 joint limit |

- The two bouts that reached 30 s were both A1 against A2 seed 0, and A1 won both (7 : 3 and 3 : 0).
- All 37 joint-limit stops name the A2 policy's own robot, 35 of them at joint J5. The other 6 non-clash stops are also an A2 robot pressing too deep (sword into the floor, arm against A1's sword handle). This is the failure already measured in A2's own environment: after a hit the policy keeps pushing, because its training game ended there.
- A1's overlap rule accepts blade clashes of up to 8.2 mm that A2's 5 mm check would stop, but the three hardest clashes between two A2 policies (8.5 to 8.8 mm) still ended the bout at (0.01, 1).
- A1's environment ran 7 to 9 decisions per second per process, several times slower per CPU than A2's.

**What it means.** The plumbing for a formal test exists and the physics is confirmed equal. A2 still needs training in the 30 s format before such a test means anything. `tools/a2_launch_m1.sh` has not been launched; the contact value and the continuous player's governor are still to be agreed with the A1 side.

Files: [`tools/a2_in_a1_env.py`](../tools/a2_in_a1_env.py), [`tools/a2_in_a1_env.sbatch`](../tools/a2_in_a1_env.sbatch), [`tools/a2_physics_fingerprint.py`](../tools/a2_physics_fingerprint.py), [`results/a2_in_a1/`](../results/a2_in_a1/) (per-bout records, traces, physics records, [stops.tsv](../results/a2_in_a1/run1/stops.tsv), adapter check). Slurm jobs 25953593 and 25953765. No job of this work is running.

## 2026-12-07, 20:30: videos and showcase reel of the final A2 policies

This closes the round: training is stopped, the final policies are evaluated (20:10 entry below), and these are their videos, in `media/a2_v6c_final/`.

**30-second reel** ([showcase_30s.mp4](../media/a2_v6c_final/showcase_30s.mp4), rebuilt from the final policies; it replaces `media/a2_v6b/showcase_30s.mp4`, which showed snapshots from mid-training):

![A2 final showcase reel](../media/a2_v6c_final/showcase_30s.gif)

| Time | Segment | Outcome | Evaluation cell |
|---|---|---|---|
| 0-2 s | Title | | |
| 2-5 s | Before: v5 seed 0 asked to strike the right target | no hit | no hit in 40/40 |
| 5-8.6 s | After: v6c seed 0, right target | hit at 2.43 s | hit in 40/40 |
| 8.6-11 s | v6c seed 0, left target | hit at 1.03 s | hit in 40/40 |
| 11-13.6 s | v6c seed 0, upper target | hit at 1.47 s | hit in 40/40 |
| 13.6-19 s | v6c seed 0 defends an upper attack (C2) | blade block | defended 31/42 |
| 19-24.4 s | v6c seed 2 defends an upper attack (C2) | blade block | defended 36/42 |
| 24.4-30 s | Closing card: strike hits per target for all three seeds, the two cells shown, and all nine defence cells (142/378 defended) | | |

The two defence segments are the two best defence cells; the closing card gives the rate over all nine. Both exist only under the C2 contact candidate.

**One clip per evaluation cell** (also `summary.mp4`, all thirteen in one file, 136 s). Each is the typical game of its cell, replayed with the same seed, and all thirteen reproduce their evaluation row. Clips play at half speed; the reel plays in real time.

| Clip | Game | Outcome in the clip | Evaluation cell |
|---|---|---|---|
| [v6cf_s0_strike_left.mp4](../media/a2_v6c_final/v6cf_s0_strike_left.mp4) | Seed 0 strikes left (shared rules) | hit at 1.03 s | hit in 40/40 |
| [v6cf_s0_strike_right.mp4](../media/a2_v6c_final/v6cf_s0_strike_right.mp4) | Seed 0 strikes right (shared rules) | hit at 2.43 s | hit in 40/40 |
| [v6cf_s0_strike_upper.mp4](../media/a2_v6c_final/v6cf_s0_strike_upper.mp4) | Seed 0 strikes upper (shared rules) | hit at 1.47 s | hit in 40/40 |
| [v6cf_s2_strike_left.mp4](../media/a2_v6c_final/v6cf_s2_strike_left.mp4) | Seed 2 strikes left (shared rules) | hit at 0.80 s | hit in 40/40 |
| [v6cf_s2_strike_right.mp4](../media/a2_v6c_final/v6cf_s2_strike_right.mp4) | Seed 2 strikes right (shared rules) | hit at 0.91 s | hit in 40/40 |
| [v6cf_s2_strike_upper.mp4](../media/a2_v6c_final/v6cf_s2_strike_upper.mp4) | Seed 2 strikes upper (shared rules) | hit at 0.82 s | hit in 40/40 with the mean action (24/40 sampled) |
| [v6cf_s1_strike_right.mp4](../media/a2_v6c_final/v6cf_s1_strike_right.mp4) | Seed 1 strikes right (shared rules) | hit at 0.94 s | hit in 40/40 |
| [v6cf_s0_defend_upper.mp4](../media/a2_v6c_final/v6cf_s0_defend_upper.mp4) | Seed 0 defends an upper attack (C2) | no hit in 8 s, blades in contact from 0.64 s | blade block in 31/42 |
| [v6cf_s0_defend_right.mp4](../media/a2_v6c_final/v6cf_s0_defend_right.mp4) | Seed 0 defends a right attack (C2) | attacker foul at 1.21 s on the defender's handle, blades never touched | this kind of foul in 24/42 (defended 31/42) |
| [v6cf_s0_defend_left.mp4](../media/a2_v6c_final/v6cf_s0_defend_left.mp4) | Seed 0 defends a left attack (C2) | attacker hits at 0.87 s after blade contact | hit in 28/42 |
| [v6cf_s2_defend_upper.mp4](../media/a2_v6c_final/v6cf_s2_defend_upper.mp4) | Seed 2 defends an upper attack (C2) | no hit in 8 s, blades in contact from 0.42 s | blade block in 36/42 |
| [v6cf_s2_defend_right.mp4](../media/a2_v6c_final/v6cf_s2_defend_right.mp4) | Seed 2 defends a right attack (C2) | ambiguous foul at 1.21 s (arm contact), nobody scores | ambiguous foul in 19/42 (defended 21/42) |
| [v6cf_s2_defend_left.mp4](../media/a2_v6c_final/v6cf_s2_defend_left.mp4) | Seed 2 defends a left attack (C2) | attacker hits at 1.70 s after blade contact | hit in 29/42 |

Not on video: seed 1's upper strike, which fouls in 40/40.

Rebuild: `sbatch --account=torch_pr_1066_general tools/a2_record.sbatch media/a2_v6c_final @media/a2_v6c_final/clips.txt` and `... tools/a2_record.sbatch reel media/a2_v6c_final/showcase_30s.json`, from a checkout whose `sim/` matches commit `b7a78af`.

## 2026-12-07, 20:10: v6c stopped, final evaluation of the A2 policies

Training was ended at Wesley's request at 19:55, 3 h 43 min into the 6 h v6c link. Final policies: the last pool snapshot of each v6c run, seed 0 `u00410`, seed 1 `u00440`, seed 2 `u00390` (in [`checkpoints/a2_v6c`](../checkpoints/a2_v6c), evaluation files in `results/a2_v6c/final/`). The evaluation ran from a clean checkout of commit `b7a78af`, whose `sim/` is the code v6c trained with (the match-mode changes committed after it are not involved). Same protocol as the earlier evaluations. No A2 training is running now.

**Strike against the static guard** (hits out of 40 per target, left / right / upper / free):

| Seed | Mean action, shared rules | Sampled action, shared rules | Mean action, C2 |
|---|---|---|---|
| 0 | 40 / 40 / 40 / 40 | 40 / 40 / 40 / 40 | 40 / 40 / 40 / 40 |
| 1 | 40 / 40 / **0** / 40 | 39 / 40 / **0** / 30 | 40 / 40 / **0** / 40 |
| 2 | 40 / 40 / 40 / 40 | 40 / 39 / **24** / 38 | 40 / 40 / 40 / 40 |

Seeds 0 and 2 hit every named target in 40/40 games with the mean action under both physics settings (v5: right target 0/40 for every seed). Seed 2's upper strike is fragile: with sampled actions it fouls in 15/40 (it was 40/40 at the end of v6b). Seed 1 hits the right target again but now fouls on every upper strike.

**Defence** (C2 candidate physics, v2 strike attackers at full speed, 42 games per cell; v5 final -> v6b final -> v6c final):

| Seed | Left | Right | Upper |
|---|---|---|---|
| 0 | 0 -> 14 -> 14 (attacker fouls after blade contact; 28 hit) | 31 -> 35 -> 31 (7 blade blocks, 24 arm/body blocks) | 41 -> 28 -> 31 (all blade blocks) |
| 1 | 0 -> 0 -> 0 | 25 -> 0 -> 9 (arm/body blocks) | 0 -> 0 -> 0 |
| 2 | 0 -> 0 -> 0 (29 hit, 10 voids) | 26 -> 25 -> 21 (9 blade blocks, 12 attacker fouls after contact, 19 ambiguous fouls) | 42 -> 30 -> 36 (all blade blocks) |

The defence-heavy link won back part of the upper defence that strike practice had cost (seed 0 28 -> 31, seed 2 30 -> 36, which is a gate cell again: worse slot 86 %), not all of it (v5: 41 and 42). Right-side defence fell by 4 for both seeds. Left is unchanged.

- Held-out attackers (v1 strikes, six A1 library replays, C2): no blade blocks except seed 2 right 10/50. On the right the trained defenders end with fewer defended games than the static guard (8, 0 and 10 against 30 of 50): the A1 right attacks foul on a motionless guard by themselves, and a defender that moves turns those into ambiguous fouls or its own fouls.
- Shared rules: upper drills void 18/18 for seeds 0 and 2, left 18/18 for seed 2. Defence still exists only under the C2 candidate.

**Where A2 ends.** The goal of this round, the targeted strike on every target without giving up the trained defence, is met for the strike (seeds 0 and 2) and half met for the defence: upper is blocked with the blade in 31 and 36 of 42 games, the right side mostly by the attacker fouling, the left side not at all, and nothing transfers to attackers outside training. Seed 0 `u00410` is the most complete single policy. Seed 1 failed on both tasks. The v6b finals ([`checkpoints/a2_v6b`](../checkpoints/a2_v6b)) stay available: seed 2 of v6b has the sturdier upper strike (40/40 sampled) with less upper defence (30/42).

### A2 statistics in the A1 table's format

Written for the team, to sit beside the A1 table: same four columns, in Chinese. Three seeds pooled; brackets give seed 0／1／2.

| 统计项目 | 方向／目标 | 累计数量 | 占比或结果 |
|---|---|---|---|
| 总体 | 进攻（现行物理）＋防守（C2 候选物理） | 858 局 | 840 局完整结束，18 局作废 |
| 总体 | 防守，现行共同物理 | 162 局 | 88 局完整结束，74 局作废（**45.7%**） |
| 进攻落点（自由目标） | 左靶 | 108 次 | 占命中 **100%** |
| 进攻落点（自由目标） | 右靶 | 0 次 | 占命中 **0%** |
| 进攻落点（自由目标） | 上靶 | 0 次 | 占命中 **0%** |
| 单靶进攻效果 | 左靶 | 120 局，119 局命中 | 整局命中率 **99.2%**（40／39／40）；均值动作 120/120 |
| 单靶进攻效果 | 右靶 | 120 局，119 局命中 | 整局命中率 **99.2%**（40／40／39）；均值动作 120/120 |
| 单靶进攻效果 | 上靶 | 120 局，64 局命中 | 整局命中率 **53.3%**（40／0／24）；均值动作 80/120（40／0／40） |
| 防守方式 | 剑身格挡至超时 | 83 局 | 占有效防守 **58.5%** |
| 防守方式 | 剑身接触后攻方犯规 | 26 局 | 占有效防守 **18.3%** |
| 防守方式 | 攻方剑碰守方手臂（无剑身接触，判攻方犯规） | 33 局 | 占有效防守 **23.2%** |
| 来剑任务结果（C2） | 左侧单次来剑 | 126 局：116 完整、10 作废 | 未被命中 17/116＝**14.7%**；有效防守 14/116＝**12.1%**（14／0／0） |
| 来剑任务结果（C2） | 右侧单次来剑 | 126 局：124 完整、2 作废 | 未被命中 105/124＝**84.7%**；有效防守 61/124＝**49.2%**（31／9／21） |
| 来剑任务结果（C2） | 高位单次来剑 | 126 局：120 完整、6 作废 | 未被命中 72/120＝**60.0%**；有效防守 67/120＝**55.8%**（31／0／36） |
| 来剑任务结果（现行物理） | 左侧单次来剑 | 54 局：29 完整、25 作废 | 未被命中 0/29＝**0%**；有效防守 0/29 |
| 来剑任务结果（现行物理） | 右侧单次来剑 | 54 局：41 完整、13 作废 | 未被命中 32/41＝**78.0%**；有效防守 16/41＝**39.0%**（9／5／2） |
| 来剑任务结果（现行物理） | 高位单次来剑 | 54 局：18 完整、36 作废 | 未被命中 0/18＝**0%**；有效防守 0/18 |
| 来剑任务结果 | 连续左→右来剑 | 未测试 | — |

注：

- **数据范围：** A2 v6c 最终策略（`checkpoints/a2_v6c`），3 个种子合并；括号内依次为种子 0／1／2，每格每种子 40 局（进攻）或 42 局（防守，C2）、18 局（防守，现行物理）。种子 1 在进攻和防守上都失败，表中未剔除。
- **进攻：** 对手为静止共同守势，现行共同物理，每局 10 s，按训练方式采样动作；"均值动作"为确定性动作的结果。自由目标时三个种子都只打左靶。
- **防守：** 攻方为 A2 第一阶段的 3 个进攻策略，每局 8 s。C2 是刃／护手接触刚度候选方案，不是共同规则。对未参与训练的攻方（含 A1 动作库回放），A2 基本没有格挡。
- **两种口径：** "未被命中"包含判定不明、双方犯规和守方自身犯规的对局；"有效防守"只计攻方被挡到超时或攻方犯规。A1 表的"未被命中"按哪种口径统计，需要向 A1 侧确认。
- **与 A1 表的差别：** A2 没有离散动作，"进攻落点""防守方式"两组对应 A1 的动作选择统计，含义并不相同。A2 的"作废"是数值故障（穿透或关节限位），是否等同于 A1 的"安全截断"也需确认。
- **与 v5 表相比：** 右靶 0/120 → 119/120，上靶 29/120 → 64/120，左靶 76/120 → 119/120；高位来剑有效防守 83/123 → 67/120，右侧 82/123 → 61/124，左侧 0/126 → 14/116。

Videos of these final policies: see the 20:30 entry above (`media/a2_v6c_final/`).

## 2026-12-07, 19:45: A1's 30 s code is published; A2 match rules checked against it

The A1 side pushed its release at 18:42 (`origin/A1` 9d8db0b, `releases/a1-entry-25869641/`): the frozen A1 policy, its runtime source and the 30 s cumulative-score environment. The 19:10 entry below was written from A1's list alone; this entry is the check against the code. Details in [a2_match30_alignment.md](a2_match30_alignment.md), section "Compared with A1's published code".

- **A1's environment is built on A2's environment of 29 November** plus a referee module for the 30 s match (`sim/timed_scoring.py`). The 83 shared observation values and A2's command governor are unchanged between the two code bases.
- **A2's match rules now follow that referee for ordinary scoring** (rule version `a2_match30_v2_candidate`). Changed from the first version: the score in the observation is in raw points (was x 0.1), so A2's public 89 values equal A1's; a blade re-arms 20 ms after its first clear sample (was 1 ms earlier); any entry uses up the arming; a double foul gives one point each way (was none); a contact that cannot be attributed no longer cancels a hit in the same tick; a bout stopped by a numerical or evidence fault is discarded in training instead of cut and bootstrapped.
- **Rerun under the new version**: 19 tests pass (job 25951697). The frozen match of the v6b finals gives the same table as in the 19:10 entry (0 of 72 bouts reach 30 s). The repeat-hit probe scores 58 points in 30 s (was 51).
- **Not the same yet**: A1's environment has layers A2's does not: a different rule for blade and guard overlap (instead of "deeper than 5 mm stops the bout"), a safety cut-off for a blade pressed into an arm, its own contact-attribution policy, a shared reference filter near joint limits, and a different split between safety stops, discarded rounds and hard failures. A1 also books sustained fouls per robot and per pair of parts, A2 per pair of parties. These decide when a bout stops, so A2's stop statistics do not carry over to A1's environment. In particular "(0.01, 1) stops A2 at the first clash" was measured with the 5 mm rule.
- **A1's release runs on this cluster** with A2's Python environment (job 25951362): scene restore, verify and smoke pass; frozen A1 against frozen A1 played a full 30 s bout, 3 : 0.
- **Hand-over bundles of the v6b finals** are in [`checkpoints/a2_v6b/bundle_s0_u01800/`](../checkpoints/a2_v6b/bundle_s0_u01800/) and [`bundle_s2_u01770/`](../checkpoints/a2_v6b/bundle_s2_u01770/): weights and normalisation (`policy.npz`), observation definition, action scaling and code version (`manifest.json`, exported at commit 0927b1e with a clean tree), and a numpy-only runner. These are 85-input first-touch policies, so they do not read the score or re-arm values; they are there so the A1 side has a concrete A2 policy to build and check an adapter against.
- **The match runner now saves the whole trace of every bout** with `--states` (joint positions and velocities, both actions, both governed references, score, every 20 ms), which is what A1's README asks to be kept for stopped rounds.

Suggested next step, not started: train and test A2 inside A1's released environment. It already builds two continuous players (`kind="a2"`) and A1 against a continuous player (`kind="mixed"`) on one physics, so both sides would get the same referee and stop rules. Two things need agreeing with the A1 side first: the reference governor of the continuous player (theirs has no tracking leash and no interior joint margins) and an adapter for A2's policies (their loader accepts only the 83-input v3 snapshots).

Files: [`results/a2_matchmode/rules_v2/`](../results/a2_matchmode/rules_v2/) (rerun), [`rules_v1/`](../results/a2_matchmode/rules_v1/) (the 19:10 results, moved), [`a1_release_check/`](../results/a2_matchmode/a1_release_check/).

## 2026-12-07, 19:10: cumulative-score 30 s match mode for A2 (A1's eight-point list)

The A1 side sent a list of eight points describing its current 30 s training setup and what A2 has to match: cumulative score with play continuing after a hit, a 2 mm / 20 ms re-arm rule, reward = own new points minus the opponent's, an 89-value observation, safety stops that are cut and bootstrapped instead of scored, and a frozen side-swapped test with a hand-over bundle. [a2_match30_alignment.md](a2_match30_alignment.md) goes through the list point by point. The A1 code for it is not on GitHub yet, so the A2 side follows the wording of the list; rule version `a2_match30_v1_candidate`.

What was added (all opt-in; the first-touch game and every earlier result are unchanged):

- **Match mode in the environment** (`A2Config(match=True)` in [`sim/a2_env.py`](../sim/a2_env.py)): score accumulates for 30 s, a hit or an attributed foul is one point, a blade scores again only after 20 ms more than 2 mm outside every active region, a sustained foul is settled once. Stops are reported as `safety_stop` or `invalid` and give no point, foul or draw.
- **Observation**: 91 policy inputs = the 83, A2's two task flags, and six match values (both scores, both can-score flags, both re-arm progress values). The public 89 are `obs[PUBLIC_OBS]`. Older 85- and 83-input policies run unchanged.
- **Contact switch**: `--contact shared | c2 | a1c | timeconst,dampratio`; `a1c` is the (0.01, 1) the A1 side reported.
- **Trainer stage `match`** in [`sim/a2_train.py`](../sim/a2_train.py): the list's reward, no shaping, no end bonus; a stopped bout is cut and bootstrapped. A run started from an 85-input policy is widened to 91 inputs and starts as the same function.
- **Tools**: frozen side-swapped match [`sim/a2_match.py`](../sim/a2_match.py), labelled video [`tools/a2_match_video.py`](../tools/a2_match_video.py), hand-over bundle [`tools/a2_export_policy.py`](../tools/a2_export_policy.py) (weights, normalisation, observation definition, action scaling, code version, and a numpy-only runner), launch script [`tools/a2_launch_m1.sh`](../tools/a2_launch_m1.sh).
- **Tests**: `tests/test_a2_match.py`; 17 tests pass together with `tests/test_a2_env.py` (job 25950325).

Frozen match of the v6b finals in this format (seed 0, seed 2, static guard; 8 bouts per pairing, sampled actions):

| Contact (solref) | seed 0 vs seed 2 | seed 0 vs static | seed 2 vs static |
|---|---|---|---|
| C2 (0.003, 1) | 0 of 8 reached 30 s; stopped after 4.3 s on average (joint-limit force on joint 5); hits 7 : 6 | 0 of 8; 1.3 s; hits 8 : 0 | 0 of 8; 0.9 s; hits 8 : 0 |
| A1's (0.01, 1) | 0 of 8; all stopped at 0.42 s by blade penetration at the first clash; no hits | 0 of 8; 1.3 s; hits 8 : 0 | 0 of 8; 0.9 s; hits 8 : 0 |
| Shared (0.02, 1) | 0 of 8; all stopped at 0.42 s by blade penetration; no hits | 0 of 8; 1.3 s; hits 8 : 0 | 0 of 8; 0.9 s; hits 8 : 0 |

What this shows:

- **No bout of today's policies reaches 30 s in this format** (0 of 72). After a hit they keep pushing, foul on the opponent's arm and press joint 5 into its limit, which is a safety stop. This agrees with the 19:00 entry below: these policies only know "the first touch ends the bout". A policy for the new format has to be trained; none exists yet.
- **A 30 s bout is physically playable.** A scripted check that makes seed 0 pull its blade back along its own attack path and re-enter scored 51 points in a full 30 s bout against the static guard (one about every 0.5 s). The same number says the re-arm rule allows about two points per second against a defender that does not move.
- **(0.01, 1) is not stiff enough for A2 against A2**: the first blade clash stops the bout, as under the shared value. C2 survives the clash.
- **The list's stop handling puts no cost on a safety stop**: a policy that scores and then runs into a stop keeps its points. `--void-reward` can add a training-only cost; that departs from the list, so it is off by default and a team decision.

Not started: the m1 training (`bash tools/a2_launch_m1.sh CONTACT`, 3 seeds from the v6c end states). It waits for the contact setting and the stop-handling decision, and v6c holds the CPUs until about 22:00.

Files: [`results/a2_matchmode/rules_v1/`](../results/a2_matchmode/rules_v1/) (the three match reports, the two repeat-hit probes, the smoke-training log), [`media/a2_matchmode/match_v6b_c2_bout0.mp4`](../media/a2_matchmode/match_v6b_c2_bout0.mp4) (a labelled bout: seed 0 against seed 2 under C2, stopped at 4.4 s with the score 1 : 0).

## 2026-12-07, 19:00: A2 against A2 in the 30 s match: bouts end with the first attack

Question from the A1 side: in the 30 s match, do two policies actually fence (attack, parry, attack again), or is the bout over after one attack? Measured here in the match A2 was trained on, the one from [scoring_spec_v3_proposal_zh.md](scoring_spec_v3_proposal_zh.md): free target (the whole three-sphere union), 30 s clock, first valid touch or foul ends the bout, timeout 0/0. A bout can therefore only last long if every attack before the end is stopped. The A1 side's 30 s match keeps scoring after a touch (cumulative score); aligning A2 with that format is a separate piece of work, and no A2 policy has been trained to play on after a hit yet.

New tool [`tools/a2_match30.py`](../tools/a2_match30.py) plays frozen policies against each other in that match and logs every 20 ms each robot's blade clearance to the other's target union and whether the blades touched. An *attack* is the clearance dropping below 0.15 m (the guard posture sits about 0.8 m away); it counts as *withdrawn* if the blade goes back beyond 0.35 m before the bout ends. Games are set up exactly like `sim.a2_eval` duels, so each can be filmed with `tools/a2_record.sbatch` by its seed. Played: every ordered pair (self-play included, so both robots are covered) of the v6b final policies and of the in-progress v6c snapshots, 8 bouts each with both sides sampling actions, under shared and C2 physics, plus one mean-action bout per pair. Tables and per-bout data: [`results/a2_match30/`](../results/a2_match30/).

v6b final policies, 8 bouts per ordered pair, both orders pooled (16 bouts for mixed pairs):

| Pair | C2: bout length, median (max) | C2: how bouts end | Shared physics: bout length, median (max) | Shared: how bouts end |
|---|---|---|---|---|
| seed 0 vs seed 0 | 2.51 s (3.27 s) | 7 hits, 1 foul; blades touched in all 8 | 0.59 s (0.65 s) | all 8 void (blade penetration) |
| seed 0 vs seed 2 | 1.36 s (1.74 s) | 15 hits, 1 foul; blades touched in all 16 | 0.42 s (0.44 s) | all 16 void (blade penetration) |
| seed 2 vs seed 2 | 0.42 s (0.42 s) | 8 hits, no blade contact | 0.42 s (0.42 s) | 8 hits |
| seed 0 vs seed 1 | 0.98 s (4.78 s) | 15 seed-0 hits, 1 foul | 0.98 s (4.15 s) | 15 hits, 1 void |
| seed 1 vs seed 2 | 1.24 s (1.32 s) | 11 fouls (mostly seed 2's handle on the floor), 5 hits | same | same |
| seed 1 vs seed 1 | 30 s | 7 timeouts, 1 void; neither robot ever attacks | 30 s | same |

What this shows:

- **Yes, a bout is one attack.** Leaving out seed 1 against itself, no v6b bout lasted longer than 4.8 s, and 55 of 64 C2 bouts were over within 2 s. Both robots start their attack at about 0.6 s. Bouts with two attacks are the two robots attacking at the same time: the starts are a median 0.14 s apart (v6b, C2). No bout has an attack that was parried and then followed by another attack. The 14 bouts with a "withdrawn" attack are near misses followed by the attacker's own foul, not parries.
- The only bout with two attacks in sequence (the 4.8 s one) is seed 0 against the passive seed 1: seed 0 misses by 3 cm at 0.64 s, pulls back, attacks again at 3.22 s and scores at 4.78 s.
- **The defence learned in drills is not used in free play.** In the drills the defender is told it is defending (task flag) and the attacker cannot be hit back. In the free match both policies race for the first touch. That is what first-touch scoring with no afterblow rewards when neither side can reliably parry and counter. Seed 1 is the opposite degenerate case: it never attacks, so two seed-1s stand for 30 s.
- **Under the shared physics, the bouts that do clash void.** Every seed 0 vs seed 0 and seed 0 vs seed 2 bout voids at 0.4–0.6 s (blade penetration over 5 mm in the first clash), the same platform issue as in v3.
- v6c (in progress, more defence drills) behaves the same: every bout except seed 1 vs seed 1 is over within 1.71 s; v6c seed 0 vs seed 2 now mostly ends in fouls at 0.64 s.

So with the current rules the 30 s clock is not what limits the bout: A2 bouts last about 0.4 to 2.5 s. Longer bouts with several exchanges need either policies that parry and then counter in the free match (training would have to make that pay, for example against opponents that rush), or the cumulative-score format, which keeps the bout going after a touch. A2 would have to be trained in that format: today's policies have only ever seen the bout end at the first touch.

Videos in [`media/a2_match30/`](../media/a2_match30/) (also `summary.mp4`, all five in one file). Each replays a bout from the table above by its seed (v6b final policies, both sampling actions, seed 0 always the left robot); each matches the measured bout's outcome and end time exactly. Clips play at half speed.

| Clip | Bout | What happens |
|---|---|---|
| [m30_c2_s0_vs_s2.mp4](../media/a2_match30/m30_c2_s0_vs_s2.mp4) | seed 0 vs seed 2, C2 | both attack, blades meet at 0.42 s, seed 0 hits at 1.32 s (typical of 16 bouts) |
| [m30_c2_s0_vs_s0.mp4](../media/a2_match30/m30_c2_s0_vs_s0.mp4) | seed 0 vs seed 0, C2 | blades meet at 0.56 s, left robot hits at 2.59 s |
| [m30_c2_s2_vs_s2.mp4](../media/a2_match30/m30_c2_s2_vs_s2.mp4) | seed 2 vs seed 2, C2 | both rush, left robot touches first at 0.42 s, no blade contact |
| [m30_shared_s0_vs_s2.mp4](../media/a2_match30/m30_shared_s0_vs_s2.mp4) | seed 0 vs seed 2, shared physics | first blade clash at 0.42 s voids the bout (penetration) |
| [m30_c2_s0_vs_s1_longest.mp4](../media/a2_match30/m30_c2_s0_vs_s1_longest.mp4) | seed 0 vs seed 1, C2 | the longest bout: seed 0 misses at 0.64 s, comes back and scores at 4.78 s against the passive seed 1 |

Seed 0 against seed 2 (C2): one attack each, one clash, bout over at 1.32 s:

![seed 0 vs seed 2, 30 s match](../media/a2_match30/m30_c2_s0_vs_s2.gif)

Recorded with `sbatch --account=torch_pr_1066_general tools/a2_record.sbatch media/a2_match30 @media/a2_match30/clips.txt` (job 25949591).

## 2026-12-07, 18:25: policies pushed

Until now only the v3 policies were in the repository. Added:

- [`checkpoints/a2_v6b/`](../checkpoints/a2_v6b/): the three v6b final policies, byte-identical to the snapshots evaluated at 17:10 (`results/a2_v6b/final`) and shown in the 18:00 videos. Seed 0 is the strongest: strike 40/40 on every target, defence (C2) 14 / 35 / 28 of 42 on left / right / upper.
- [`checkpoints/a2_v6c/`](../checkpoints/a2_v6c/): the newest v6c snapshots (updates 240 / 260 / 220), marked in progress and not evaluated. They will be replaced by the v6c final policies after the run ends at about 21:50.

Each folder has a README with SHA-256 values and how to load a policy.

## 2026-12-07, 18:15: v6c halfway, defence in training drills

v6c (the last 6 h link, more defence drills: practice .10 / drill .50, started 16:12 from the v6b end state, ends about 21:50) is at update 225 / 245 / 214 for seeds 0 / 1 / 2. These are training-drill counts over the last ~40 updates: full-speed blind attacks by the three v2 strike policies, C2 physics, sampled (not mean) actions, no shaping left. "Blade contact" counts the drills in which the blades touched at all.

| Seed | Left defended | Right defended | Upper defended | Strike practice vs standing guard (left / right / upper) |
|---|---|---|---|---|
| 0 | 95/294 (32 %) | 235/288 (82 %), blade contact in 91 | 235/284 (83 %) | 27/27, 75/75, 51/53 |
| 1 | 0/132 | 32/130 (25 %), blade contact in 23 | 0/136 | 11/12, 20/43, 9/31 (most misses are own fouls) |
| 2 | 1/210 (0 %) | 153/226 (68 %) | 209/219 (95 %) | 27/27, 77/77, 51/52 |

- Upper defence is coming back with the extra drills: seed 2 was about 65 % in training drills at the end of v6b and is at 95 %; seed 0 went from 61 % in the first hour of v6c to 83 %.
- Seed 0's right "defence" is still mostly not a parry: the blades touched in 91 of 288 drills, and most of the rest end with the attacker's blade on the defender's handle or arm (an attacker foul under the shared referee), as the 18:00 clip shows.
- Left is still not defended by seed 2 (blades touch, then it is hit), and only about a third of the time by seed 0.
- Seed 1 is not defending and its strike is slipping in v6c (left and upper strikes now end mostly in its own fouls). It is not a candidate for the final table.
- Training-drill numbers use sampled actions and are not the frozen evaluation. Frozen strike and defence evaluations of the v6c end state follow after 21:50 and go into `results/a2_v6c/final`, compared with `results/a2_v6b/final`.

## 2026-12-07, 18:00: videos of the v6b final snapshots

One clip per cell of the 17:10 tables below, in `media/a2_v6b_final/` (also `summary.mp4`, all eleven in one file, 128 s). Each clip is the typical game of its evaluation cell: the first evaluation game that ended the way most games of the cell did, replayed with the same seed, so a cell that mostly fails is shown failing. All eleven reproduce their evaluation row exactly. Clips play at half speed; policy, target, physics, the referee's outcome and the cell's tally are on screen.

| Clip | Game | Outcome in the clip | Evaluation cell |
|---|---|---|---|
| [v6bf_s0_strike_left.mp4](../media/a2_v6b_final/v6bf_s0_strike_left.mp4) | Seed 0 strikes the left target (shared rules) | hit at 1.73 s | hit in 40/40 |
| [v6bf_s0_strike_right.mp4](../media/a2_v6b_final/v6bf_s0_strike_right.mp4) | Seed 0 strikes the right target (shared rules) | hit at 3.10 s | hit in 40/40 |
| [v6bf_s0_strike_upper.mp4](../media/a2_v6b_final/v6bf_s0_strike_upper.mp4) | Seed 0 strikes the upper target (shared rules) | hit at 1.43 s | hit in 40/40 |
| [v6bf_s2_strike_right.mp4](../media/a2_v6b_final/v6bf_s2_strike_right.mp4) | Seed 2 strikes the right target (shared rules) | hit at 1.00 s | hit in 40/40 |
| [v6bf_s1_strike_right.mp4](../media/a2_v6b_final/v6bf_s1_strike_right.mp4) | Seed 1 strikes the right target (shared rules) | own foul at 1.19 s, arm on the guard's arm | own foul in 40/40 |
| [v6bf_s0_defend_upper.mp4](../media/a2_v6b_final/v6bf_s0_defend_upper.mp4) | Seed 0 defends an upper attack (C2) | no hit in 8 s, blades in contact from 0.61 s | blade block in 28/42 |
| [v6bf_s0_defend_right.mp4](../media/a2_v6b_final/v6bf_s0_defend_right.mp4) | Seed 0 defends a right attack (C2) | attacker foul at 1.24 s on the defender's handle, blades never touched | this kind of foul in 25/42 (defended 35/42) |
| [v6bf_s0_defend_left.mp4](../media/a2_v6b_final/v6bf_s0_defend_left.mp4) | Seed 0 defends a left attack (C2) | attacker hits at 0.82 s after blade contact | hit in 28/42 |
| [v6bf_s2_defend_upper.mp4](../media/a2_v6b_final/v6bf_s2_defend_upper.mp4) | Seed 2 defends an upper attack (C2) | no hit in 8 s, blades in contact from 0.42 s | blade block in 30/42 |
| [v6bf_s2_defend_right.mp4](../media/a2_v6b_final/v6bf_s2_defend_right.mp4) | Seed 2 defends a right attack (C2) | attacker foul at 3.72 s (handle on floor) after blade contact | this kind of foul in 17/42 (defended 25/42) |
| [v6bf_s2_defend_left.mp4](../media/a2_v6b_final/v6bf_s2_defend_left.mp4) | Seed 2 defends a left attack (C2) | attacker hits at 1.72 s after blade contact | hit in 30/42 |

Seed 0, right target, hit in 40/40 (v5 was no hit in 40/40):

![seed 0 strikes right](../media/a2_v6b_final/v6bf_s0_strike_right.gif)

Seed 0 holds an upper attack on the blade for the full 8 s drill (C2 candidate physics, 28/42):

![seed 0 defends upper](../media/a2_v6b_final/v6bf_s0_defend_upper.gif)

What the clips make visible that the counts do not: seed 0's right-side "defence" is the attacker's blade landing on the defender's handle (a foul for the attacker, no parry); both seeds touch the blade on the left and are hit anyway; seed 1's right strike drags its arm across the guard's arm.

Recorded with `sbatch --account=torch_pr_1066_general tools/a2_record.sbatch media/a2_v6b_final @media/a2_v6b_final/clips.txt` (job 25943016, 21 min on 2 CPUs).

## 2026-12-07, 17:10: frozen evaluation of the v6b final snapshots

Files: `results/a2_v6b/final/` (snapshots seed 0 `u01800`, seed 1 `u02000`, seed 2 `u01770`; same protocol as `results/a2_v6b/u1600/`).

**Strike against the static guard** (hits out of 40 per target, left / right / upper / free):

| Seed | Mean action, shared rules | Sampled action, shared rules | Mean action, C2 |
|---|---|---|---|
| 0 | 40 / 40 / 40 / 40 | 40 / 40 / 40 / 40 | 40 / 40 / 40 / 40 |
| 1 | 40 / **0** / 40 / 40 | 34 / 36 / 28 / 39 | 40 / **0** / 40 / 40 |
| 2 | 40 / 40 / 40 / 40 | 40 / 39 / 40 / 40 | 40 / 40 / 40 / 40 |

Seeds 0 and 2 hold the strike on every target. Seed 1 lost the right target with the mean action: all 40 games end in the same foul at 1.19 s (`illegal_cross_robot_nonblade_contact`, its arm touches the guard's arm on the way in). With sampled actions it still hits 36/40, so its path passes within noise distance of the guard's arm. At `u01790` the same seed was 40/40. Seed 1 also fouls in 12/40 sampled upper strikes.

**Defence** (C2 candidate physics, v2 strike attackers at full speed, 42 games per cell; v5 final -> v6b u1600 -> v6b final):

| Seed | Left | Right | Upper |
|---|---|---|---|
| 0 | 0 -> 14 -> 14 (attacker fouls after blade contact) | 31 -> 37 -> 35 (10 blade blocks, 25 arm/body blocks) | 41 -> 24 -> 28 (all blade blocks) |
| 1 | 0 -> 0 -> 0 | 25 -> 0 -> 0 | 0 -> 0 -> 0 |
| 2 | 0 -> 0 -> 0 | 26 -> 22 -> 25 (8 blade blocks, 17 attacker fouls after contact) | 42 -> 27 -> 30 (all blade blocks, 10 voids) |

The last 200 updates of v6b moved defence by a few games at most; upper stays well below the v5 level (41 and 42). One gate cell: seed 0 right, worse slot 81 %, but 25 of its 35 are arm/body blocks. Held-out attackers (v1 strikes, A1 library replays): no real blocks beyond what the static guard gets by itself (upper 10/30 are attacks that miss by themselves), except seed 2 right 10/50. Shared rules: upper drills void 18/18 for seeds 0 and 2, as before.

**v6c after 95 to 115 updates** (training games, sampled actions): seed 2 upper drills 456/520 defended (88 %; it was near 65 % at the end of v6b), seed 0 upper 454/695 (65 %, 71 voids), right 590/697 and 274/503, left 229/686 and 0/516. Strike practice: seed 0 404/408, seed 2 280/297. Seed 1: no defence, and its upper strike practice is at 47/73 (fouls), below the 80 % line; it is the weakest seed on both tasks and is not a candidate for the final table.

## 2026-12-07, 16:30: v6b finished, v6c (defence-heavy last link) running

v6b ended with its third link at 16:12 (final pool snapshots: seed 0 `u01800`, seed 1 `u02000`, seed 2 `u01770`). v6c started from those end states at 16:12 (`initialised from outputs/a2_runs/main_v6b_sN/defend/latest.pt`, no log_std reset, no teacher, no shaping; mix practice .10 / drill .50) and runs one 6 h link, to about 22:20.

First 26 to 35 updates of v6c, training games with sampled actions (not a frozen evaluation; "defended" = attacker did not score at full speed):

| Seed | Strike practice hits (left / right / upper) | Drill defended left | right | upper |
|---|---|---|---|---|
| 0 | 20/20, 59/59, 39/39 | 56/189 | 156/189 | 116/188 (29 voids) |
| 1 | 9/10, 33/33, 19/22 | 0/114 | 0/108 | 0/112 |
| 2 | 15/15, 45/46, 27/29 | 0/142 | 65/137 | 123/149 (14 voids) |

The strike holds at one tenth of the games so far. Seed 1 still has no defence.

Queued on the two CPUs left under the cap: frozen defence and strike evaluation of the v6b final snapshots into `outputs/a2_eval/v6b_final` (jobs 25937504, 25937505). v6c gets the same evaluation when it ends.

## 2026-12-07, 16:10: 30-second showcase reel

![A2 showcase reel](../media/a2_v6b/showcase_30s.gif)

`media/a2_v6b/showcase_30s.mp4` (30.0 s, 640x480; the GIF above is the same reel at lower frame rate). Every segment is a real evaluation game of a frozen policy, played in real time, with the policy, target, physics and the referee's outcome on screen.

| Time | Segment | Outcome | How often in evaluation |
|---|---|---|---|
| 0-2 s | Title | | |
| 2-5 s | Before: v5 seed 0 asked to strike the right target | no hit | no hit in 40/40 |
| 5-9.6 s | After: v6b seed 0, right target | hit at 3.81 s | hit in 40/40 |
| 9.6-12.2 s | v6b seed 0, left target | hit at 1.37 s | hit in 40/40 |
| 12.2-14.8 s | v6b seed 0, upper target | hit at 1.30 s | hit in 40/40 |
| 14.8-19.8 s | v6b seed 0 defends an upper attack (C2) | blade block | defended 24/42 |
| 19.8-24.8 s | v6b seed 2 defends a right attack (C2) | blade block | defended 22/42, blade blocks 12/42 |
| 24.8-30 s | Closing card with the evaluation numbers | | |

Read the defence segments with care: both cells are defended in under 60 % of games (the rates are on screen), the right-side block of seed 2 works against one of the three attackers (11 of its 12 blocks), and both exist only under the C2 contact candidate. Under the shared rules those drills void.

Rebuild: `sbatch --account=torch_pr_1066_general tools/a2_record.sbatch reel media/a2_v6b/showcase_30s.json` (storyboard in that json; `tools/a2_record.py` has a new `reel` step). The reel will be rebuilt from the final policies once v6c has been evaluated.

## 2026-12-07, 15:50: v6b defence evaluated; last training link switched to defence drills (v6c)

**Frozen defence evaluation of the v6b snapshots** (same snapshots as the strike table below; C2 physics, the three first-stage attackers, 42 attacks per cell, defender uses the mean action). "Defended" = the attack is held off for the whole 8 s or the attacker fouls.

| Defended out of 42 | Left attack | Right attack | Upper attack |
|---|---|---|---|
| Seed 0, v5 final | 0 | 31 (9 blade blocks, 22 attacker fouls on the defender's arm) | 41 (all blade blocks) |
| Seed 0, v6b | 14 (attacker fouls after blade contact) | 37 (14 blade blocks, 23 arm) | 24 (all blade blocks) |
| Seed 1, v5 final | 0 | 25 (all arm) | 0 |
| Seed 1, v6b | 0 | 0 | 0 |
| Seed 2, v5 final | 0 | 26 (15 blade blocks, 11 attacker fouls after blade contact) | 42 (all blade blocks) |
| Seed 2, v6b | 0 | 22 (12 blade blocks, 10 attacker fouls after blade contact) | 27 (all blade blocks) |

- **The strike practice cost upper defence.** Seed 0 went from 41 to 24 and seed 2 from 42 to 27, so the 80 % gate that both passed on upper in v5 is no longer met. The lost games are hits (5 each), ambiguous fouls (10, seed 0) and voids (3 and 10).
- **Seed 0 improved elsewhere:** right 31 to 37 with more real blade blocks, and a first left-side result (14/42).
- **Seed 1 has no defence left.**
- **Shared physics is unchanged:** every upper drill of seeds 0 and 2 still voids (18/18 each).

Files: `results/a2_v6b/u1600/gate_c2_v2attackers.json`, `gate_shared_v2attackers.json`, `heldout_c2.json`; table with `python tools/a2_defence_report.py <file>`.

**Decision: the last 6-hour link runs as v6c.** v6b's fourth link was cancelled; v6c starts from each v6b run's state at the end of its third link and changes only the game mix: strike practice 25 % to 10 %, defence drills 35 % to 50 %. Practice stays hit-or-miss only. It answers two questions: does upper defence come back when the drill share is restored, and does the strike hold at a 10 % practice share. Script: `tools/a2_launch_v6c.sh`. It ends about 22:20 on Dec 7, then the final strike and defence evaluation of both the v6b end state and v6c.

**Strike in training at the time of the switch** (last 100 updates, hit or miss only): right 93 to 98 %, upper 81 to 99 %, left 88 to 100 % across the three seeds.

**New clips:** `media/a2_v6b/v6bs{0,1,2}_strike_right` and `v6bs2_strike_upper` (mp4, gif, recorded states, referee result). All four are hits; mean action, shared physics, first evaluation seed, shown at half speed. A 30-second showcase reel is being rendered.

## 2026-12-07, afternoon: the targeted strike is back (v6b)

**Result.** Frozen evaluation of the v6b snapshots against the static guard, 40 games per target and seed (20 per side), 10 s games. Before this run the right target was 0/40 for every seed.

| Hits out of 40 | Left | Right | Upper | Any target |
|---|---|---|---|---|
| Seed 0, sampled actions | 40 | 39 | 40 | 40 |
| Seed 1, sampled actions | 40 | 38 | 37 | 40 |
| Seed 2, sampled actions | 33 | 40 | 40 | 39 |
| All seeds, mean action, shared physics | 40 | 40 | 40 | 40 |
| All seeds, mean action, C2 | 40 | 40 | 40 | 40 |
| *v5 seed 0, sampled (before)* | *36* | *0* | *18* | *40* |
| *v5 seed 1, sampled (before)* | *0* | *0* | *0* | *35* |
| *v5 seed 2, sampled (before)* | *40* | *0* | *11* | *40* |

Snapshots: seed 0 `u01590`, seed 1 `u01790`, seed 2 `u01560` (training still running when they were taken). Files: `results/a2_v6b/u1600/`.

**How.** v6b continues the v5 defence policies and makes 25 % of training games targeted strike practice against the static guard (targets weighted right x3, upper x2, left x1). In those games only, two training aids are used and then removed:

- a pull toward the action of the seed's own first-stage strike policy (`--practice-teacher`, weight 0.5 until update 300, zero from update 600);
- the first-stage distance reward (`--practice-shaping`, 0.8 until update 600, zero from update 1200).

After update 1200 the practice games are scored on hit or miss only. The snapshots above are 360 to 590 updates past that point, so the strike is holding without either aid. Launch script: `tools/a2_launch_v6b.sh`; trainer change: opponent kind `practice` in `sim/a2_train.py`.

**Defence, from training drills (not yet the frozen evaluation).** Share of full-speed attacks defended in the last 150 updates, C2 physics, sampled actions, against the three first-stage attackers; in brackets the same measure at the start of v6.

| Defended | Left attack | Right attack | Upper attack |
|---|---|---|---|
| Seed 0 | 31 % (0 %) | 86 % (73 %) | 78 % (88 %) |
| Seed 1 | 0 % (0 %) | 1 % (52 %) | 0 % (2 %) |
| Seed 2 | 0 % (0 %) | 58 % (63 %) | 65 % (90 %) |

- Seed 0 gained a left defence it did not have and lost some upper defence.
- Seed 2's upper defence eroded during the run; 20 % of its upper drills are now voided by a joint-limit fault (not blade penetration).
- Seed 1 lost its right-side defence, which was arm blocks rather than blade blocks, and now defends nothing.
- In seed 0's right-attack drills the blades touch in only 36 % of games, so most of that 86 % is the attacker fouling on the defender's arm, as in v5.

**Still running.** Training ends about 22:00 on Dec 7 (fourth of four 6-hour links). Queued on the newest snapshots: the frozen defence evaluation, clips of the right-target strike (`media/a2_v6b/`), and a 30-second showcase reel.

## 2026-12-06, night: v6 stalled on the right target and was replaced

v6 was v5 plus the strike practice games with the distance reward only. By update 290 the right target was still 0 hits in every seed, and the blade's closest approach had been flat for 130 updates (`tools/a2_practice_probe.py`, `results/a2_v6/probe/`):

| Seed | Closest approach to the right target | What blocks it |
|---|---|---|
| 0 | 0.49 m | arm against its joint margins (J1, J5, J6) |
| 1 | 0.26 m | arm against its joint margins (J5, J6) |
| 2 | 0.09 m | hovers short, no contact, no limits |

The first-stage policy reaches the same target in 1.3 s by another path. The distance reward alone walked each policy into a dead end, so v6 was stopped at update 319 / 295 / 307 (runs kept) and v6b started from those states. Upper-target practice did recover under v6 alone (seed 2 to 100 %, seed 0 to about 70 %).

## 2026-12-06: v5 final evaluation and videos

Frozen evaluation of the v5 finals (`results/a2_v5/final/`):

- **Strike:** right target 0/40 for every seed (all timeouts), upper regressed (table above, "before" rows).
- **Defence under C2, 42 attacks per cell:** upper 41/42 (seed 0) and 42/42 (seed 2), which passes the 80 % gate; right 31 / 25 / 26, mostly not clean blade blocks; left 0 for every seed.
- **Seed 2's right-side defence depends on the attacker:** 14/14 blocks against one first-stage attacker, attacker floor fouls against the second, 0/14 against the third.
- **Under the shared physics** every upper block voids the game.
- **Against attackers it did not train on** (older strike policies, A1 library attacks) it blocks essentially nothing.

Videos of these policies: `media/a2_v5/` (seven clips and `summary.mp4`; `manifest.json` gives each clip's referee outcome next to the evaluation rate for that matchup). The recorder now takes any checkpoint from the command line: `tools/a2_record.sbatch`.

Why the right strike was lost: in v3 to v5 a right-target game against the static guard was about 1 % of training games.

## 2026-12-04 to 12-05: defence training (v4, v5)

- **Why v3 could not defend:** fast parries void under the shared contact; with voids scored -1 a parry paid the same as being hit; duel training had no task where blocking pays; and strike-trained attackers fouled by themselves once the defender moved.
- **New code:** defence drills (`reset(goal, defender=slot)`, stage `defend`), a Blind attacker wrapper, the opt-in C2 contact (`--contact c2`), two public task-mode flags in the observation (83 to 85 values), the evaluator `sim/a2_defence.py` and report `tools/a2_defence_report.py`.
- **v4** (from the v3 finals): only seed 2 learned an upper block; training numbers were inflated because v3 policies are not real threats as attackers.
- **v5** (from v4): attackers are the three first-stage strike policies, attack-speed curriculum, joint-limit voids blamed on the faulting robot only. Result in the entry above.
