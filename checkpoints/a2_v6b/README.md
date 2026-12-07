# A2 v6b final policies (evaluated)

Frozen actor + observation normalisation of the three v6b seeds at the end of training (7 December 2026, 16:12). These are byte-identical to the snapshots evaluated in [`results/a2_v6b/final`](../../results/a2_v6b/final) and shown in [`media/a2_v6b_final`](../../media/a2_v6b_final); training history is in [`docs/a2_updates.md`](../../docs/a2_updates.md).

| File | Seed | Update | SHA-256 |
|---|---|---|---|
| `a2_v6b_s0_u01800.pt` | 0 | 1800 | `133c021d82020bcfbabf7d24a3634dde58f0a6c506414b6997a914197e91c51f` |
| `a2_v6b_s1_u02000.pt` | 1 | 2000 | `883e2379255c12310aad27d60edf4e476e29fad9ba90114a389781cac931c8aa` |
| `a2_v6b_s2_u01770.pt` | 2 | 1770 | `268e8bcbaaaa90d6ce7751c922cb7dc31434b82a90a30da7434b24c79256f89b` |

Frozen evaluation (mean action): seed 0 and seed 2 hit left, right and upper targets 40/40 under both physics settings; seed 1 misses the right target (own foul, 40/40). Defence, C2 candidate physics, defended out of 42 per region (left / right / upper): seed 0 14 / 35 / 28, seed 1 0 / 0 / 0, seed 2 0 / 25 / 30. Seed 0's right "defence" is mostly the attacker's blade landing on the defender's handle (an attacker foul), not a parry. Defence numbers hold only under C2 (blade and guard contact `solref=(0.003, 1)`, not adopted by the team); under the shared physics the blocks void.

Load and use (85-input observation, 7-D joint-target increment every 20 ms):

```python
import torch
from sim.a2_train import Policy
snap = torch.load('checkpoints/a2_v6b/a2_v6b_s0_u01800.pt', weights_only=False)
policy = Policy(snap['actor'], snap['norm'])
action, _ = policy.act(obs, rng, deterministic=True)   # obs from sim.a2_env.A2Duel
```

Defence test: `python -m sim.a2_defence --contact c2 --defenders checkpoints/a2_v6b/a2_v6b_s0_u01800.pt --attackers <attacker ckpts> --out out.json`.
