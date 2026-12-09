Stop causes in m5 bouts, 2026-12-09 (job 26093375, 2 workers, 12 minutes, learner = main_m5_s0 update 130,
opponents = the striker and the defender of outputs/a2_runs/fixed_m5, same options as m5 plus --void-blame-contact).

- stops.jsonl: one line per stopped bout, written by sim/a2_a1env.py with A2_ENV_ERROR_LOG set. `stop_contact` is the
  A1 release's own record of the deepest contact at the stop (interaction_validity.deepest_contact): its reasons, its
  category and whose parts touched. a1 and a2 are the two robots' slots, not learner and opponent.
- train_log.jsonl: the trainer's log of the same run; its `faults` counts name the contact relative to the learner
  (deepest_contact:own_... / opponent_...) and the robot a joint-limit stop names (joint_limit_stop_names:own / opponent).
- traceback_before_fix.txt: what the "environment_error: TypeError" bouts were.
- job.sbatch: the job.
