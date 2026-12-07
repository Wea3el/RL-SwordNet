"""Dynamic masked A1 chooser for the packaged graph (not the old five skills).

Only current public observations and the owner's graph state are encoded.
The initial departure probability is independent of the number of legal edges;
this is a learnable policy prior, never a reward or forced action alternation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


POLICY_VERSION = "a1_dynamic_graph_masked_policy_v1"
ENCODER_VERSION = "public_plus_own_graph_state_v1"
RECOVERY_OBSERVATION_VERSION = "own_graph_explicit_recovery_v2"
RECOVERY_ENCODER_VERSION = "public_plus_own_graph_state_explicit_recovery_v2"
PHYSICAL_PUBLIC_VERSION = "shared_physical_public_v1"
TIMED_PUBLIC_VERSION = "shared_timed_score_public_v1"
TIMED_ENCODER_VERSION = "public_timed_score_plus_own_graph_state_v1"


@dataclass(frozen=True)
class GraphEncoder:
    public_size: int
    node_count: int
    action_count: int
    observation_version: str = ENCODER_VERSION
    public_observation_version: str = PHYSICAL_PUBLIC_VERSION

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in
               (self.public_size, self.node_count, self.action_count)):
            raise ValueError("Positive integer feature/node/action counts required")
        if self.action_count < 2:
            raise ValueError("The graph needs wait and at least one edge")
        if self.observation_version not in (ENCODER_VERSION, RECOVERY_OBSERVATION_VERSION):
            raise ValueError("Unsupported graph observation version")
        if self.observation_version == RECOVERY_OBSERVATION_VERSION and self.action_count < 3:
            raise ValueError("Explicit recovery needs wait, a graph edge and appended recovery action")
        if self.public_observation_version not in (PHYSICAL_PUBLIC_VERSION, TIMED_PUBLIC_VERSION):
            raise ValueError("Unsupported public observation version")
        if self.public_observation_version == TIMED_PUBLIC_VERSION and self.public_size != 89:
            raise ValueError("Timed public observations require exactly 89 shared features")

    @property
    def explicit_recovery(self):
        return self.observation_version == RECOVERY_OBSERVATION_VERSION

    @property
    def size(self):
        # Extra node/action slots encode unknown/busy (-1) without aliasing node0.
        return (self.public_size + self.node_count + 1 + self.action_count + 1 + 2
                + self.action_count + (3 if self.explicit_recovery else 0))

    def metadata(self):
        value = dict(version=ENCODER_VERSION, public_size=self.public_size,
                    node_count=self.node_count, action_count=self.action_count,
                    feature_size=self.size,
                    order=["public", "own_node_onehot_including_unknown", "own_action_onehot_including_unknown",
                           "own_progress", "own_ready", "own_legal_mask"],
                    absolute_time_or_opponent_skill_read=False)
        if self.explicit_recovery:
            value.update(version=RECOVERY_ENCODER_VERSION,
                         observation_version=self.observation_version,
                         recovery_action_id=self.action_count - 1)
            value["order"] += ["own_reference_finished", "own_recovery_available", "own_recovering"]
        if self.public_observation_version == TIMED_PUBLIC_VERSION:
            value.update(version=TIMED_ENCODER_VERSION,
                         public_observation_version=self.public_observation_version,
                         public_extra_fields=["own_score", "opponent_score", "own_hit_armed",
                             "opponent_hit_armed", "own_rearm_fraction", "opponent_rearm_fraction"])
        return value

    @classmethod
    def from_metadata(cls, metadata):
        if not isinstance(metadata, dict):
            raise ValueError("Explicit encoder metadata required")
        encoder = cls(metadata.get("public_size"), metadata.get("node_count"),
                      metadata.get("action_count"),
                      observation_version=metadata.get("observation_version", ENCODER_VERSION),
                      public_observation_version=metadata.get("public_observation_version", PHYSICAL_PUBLIC_VERSION))
        if encoder.metadata() != metadata:
            raise ValueError("Encoder metadata differs from the exact supported contract")
        return encoder

    def encode(self, observation):
        public = np.asarray(observation["public"], dtype=np.float32)
        mask = np.asarray(observation["mask"])
        if public.shape != (self.public_size,) or not np.isfinite(public).all():
            raise ValueError("Public observation has wrong shape or nonfinite values")
        public_version = observation.get("public_observation_version", PHYSICAL_PUBLIC_VERSION)
        if public_version != self.public_observation_version:
            raise ValueError("Public observation version differs; explicit migration is required")
        if mask.shape != (self.action_count,) or mask.dtype.kind != "b" or not mask[0]:
            raise ValueError("Boolean action mask including wait required")
        ready = observation["ready"]
        if not isinstance(ready, (bool, np.bool_)):
            raise ValueError("Own ready flag must be Boolean")
        node, action = observation["node_idx"], observation["action_idx"]
        if not isinstance(node, (int, np.integer)) or isinstance(node, (bool, np.bool_)) or not -1 <= node < self.node_count:
            raise ValueError("Own node index is outside the current graph")
        if not isinstance(action, (int, np.integer)) or isinstance(action, (bool, np.bool_)) or not -1 <= action < self.action_count:
            raise ValueError("Own action index is outside the current graph")
        progress = observation["progress"]
        if isinstance(progress, (bool, np.bool_)) or not np.isfinite(progress) or not 0. <= progress <= 1.:
            raise ValueError("Finite own progress in [0,1] required")
        node_hot, action_hot = np.zeros(self.node_count + 1), np.zeros(self.action_count + 1)
        node_hot[int(node) + 1] = 1.; action_hot[int(action) + 1] = 1.
        effective = mask.copy()
        extra = []
        if self.explicit_recovery:
            if observation.get("graph_observation_version") != self.observation_version:
                raise ValueError("Explicit recovery observation version required")
            flags = [observation.get(key) for key in
                     ("reference_finished", "recovery_available", "recovering")]
            if any(not isinstance(value, (bool, np.bool_)) for value in flags):
                raise ValueError("Explicit Boolean reference/recovery flags required")
            finished, available, recovering = map(bool, flags)
            if bool(mask[-1]) != available:
                raise ValueError("Recovery availability and appended action mask disagree")
            if available and (ready or not finished or recovering or action <= 0
                              or action == self.action_count - 1 or mask[1:-1].any()):
                raise ValueError("Recovery choice requires a finished, unsettled original reference")
            if recovering and (ready or available or action != self.action_count - 1
                               or mask[1:].any()):
                raise ValueError("An executing recovery cannot be reported as ready or selectable")
            if not ready and mask[1:-1].any():
                raise ValueError("Ordinary graph edges cannot be selected while physically busy")
            choice = bool((ready and effective[1:-1].any()) or available)
            extra = [float(finished), float(available), float(recovering)]
        else:
            if "graph_observation_version" in observation \
                    and observation["graph_observation_version"] == RECOVERY_OBSERVATION_VERSION:
                raise ValueError("A legacy encoder cannot silently consume recovery observations")
            choice = bool(ready and effective[1:].any())
        if not choice:
            effective[:] = False; effective[0] = True
        x = np.concatenate((public, node_hot, action_hot, [float(progress), float(ready)],
                            effective, extra)).astype(np.float32)
        if x.shape != (self.size,) or not np.isfinite(x).all():
            raise ValueError("Invalid encoded graph observation")
        return x, effective, choice


@dataclass(frozen=True)
class GraphDecision:
    action: int
    choice: bool
    log_prob: float | None
    value: float
    features: np.ndarray
    mask: np.ndarray
    probabilities: np.ndarray


class GraphPolicy(nn.Module):
    def __init__(self, encoder: GraphEncoder, *, decision_dt=.02,
                 departure_hazard=.5, hidden_size=64):
        super().__init__()
        if not isinstance(encoder, GraphEncoder):
            raise ValueError("Explicit graph encoder required")
        if not math.isfinite(decision_dt) or decision_dt <= 0 or not math.isfinite(departure_hazard) or departure_hazard <= 0:
            raise ValueError("Positive finite period and departure hazard required")
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError("Positive integer hidden size required")
        self.encoder, self.decision_dt, self.departure_hazard = encoder, float(decision_dt), float(departure_hazard)
        self.hidden_size = hidden_size
        self.body = nn.Sequential(nn.Linear(encoder.size, hidden_size), nn.Tanh(),
                                  nn.Linear(hidden_size, hidden_size), nn.Tanh())
        self.actor, self.critic = nn.Linear(hidden_size, encoder.action_count), nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.actor.weight); nn.init.zeros_(self.actor.bias)
        # Ensure prior does not underflow when constructing log probabilities.
        if not 0 < -math.expm1(-self.departure_hazard * self.decision_dt) < 1:
            raise ValueError("Departure probability must be representable strictly inside (0,1)")

    def metadata(self):
        value = dict(version=POLICY_VERSION, encoder=self.encoder.metadata(), hidden_size=self.hidden_size,
                    decision_dt=self.decision_dt, initial_departure_hazard=self.departure_hazard,
                    prior="wait=exp(-hazard*dt); legal departures share remaining mass before learned logits",
                    busy_or_unavailable="forced wait; no actor sample; no rollout transition")
        if self.encoder.explicit_recovery:
            value.update(version="a1_dynamic_graph_explicit_recovery_policy_v2",
                         busy_or_unavailable="forced wait except an explicit masked recovery decision; no automatic recovery")
        if self.encoder.public_observation_version == TIMED_PUBLIC_VERSION:
            value.update(version="a1_dynamic_graph_timed_score_policy_v1")
        return value

    def forward(self, features):
        if not isinstance(features, torch.Tensor):
            features = np.asarray(features)
        x = torch.as_tensor(features, dtype=self.actor.weight.dtype, device=self.actor.weight.device)
        if x.ndim not in (1, 2) or x.shape[-1] != self.encoder.size or not torch.isfinite(x).all():
            raise ValueError("Invalid graph-policy feature tensor")
        h = self.body(x)
        return self.actor(h), self.critic(h).squeeze(-1)

    def distribution(self, logits, masks):
        mask = torch.as_tensor(masks, device=logits.device)
        if mask.dtype != torch.bool or mask.shape != logits.shape or not mask[..., 0].all():
            raise ValueError("Saved masks must match dynamic action count and allow wait")
        count = mask[..., 1:].sum(-1)
        if not (count > 0).all():
            raise ValueError("Forced continuation cannot enter an actor distribution")
        p = -math.expm1(-self.departure_hazard * self.decision_dt)
        base = torch.full_like(logits, math.log(p))
        base[..., 1:] -= count.to(logits.dtype).log().unsqueeze(-1)
        base[..., 0] = -self.departure_hazard * self.decision_dt
        return Categorical(logits=(logits + base).masked_fill(~mask, -torch.inf))

    @torch.no_grad()
    def act(self, observation, *, generator=None, deterministic=False):
        x, mask, choice = self.encoder.encode(observation)
        logits, value = self(x)
        if not choice:
            probs = np.zeros(self.encoder.action_count, dtype=np.float32); probs[0] = 1.
            return GraphDecision(0, False, None, float(value), x, mask, probs)
        dist = self.distribution(logits, mask)
        action = torch.argmax(dist.probs) if deterministic else torch.multinomial(dist.probs, 1, generator=generator).squeeze(0)
        return GraphDecision(int(action), True, float(dist.log_prob(action)), float(value), x, mask,
                             dist.probs.cpu().numpy().copy())

    def evaluate(self, features, actions, masks):
        logits, values = self(features)
        raw_ids = torch.as_tensor(actions, device=logits.device)
        if raw_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("Integer action IDs required")
        ids = raw_ids.long()
        if not isinstance(masks, torch.Tensor):
            masks = np.asarray(masks)
        mask = torch.as_tensor(masks, device=logits.device)
        if logits.ndim != 2 or ids.shape != (len(logits),) or (ids < 0).any() or (ids >= self.encoder.action_count).any():
            raise ValueError("One valid action ID per actual decision required")
        dist = self.distribution(logits, mask)
        if not mask.gather(1, ids[:, None]).all():
            raise ValueError("Saved action was not available")
        return dist.log_prob(ids), dist.entropy(), values
