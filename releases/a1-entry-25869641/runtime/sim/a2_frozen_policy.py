"""Strict, inference-only loader for published A2 actor/normalizer snapshots.

Loading weights is not evidence of a matching training environment.  Published
v3 files have no physical or training contract, and are legacy transfer probes
under the new common candidate. Never fall back to unrestricted pickle loading.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn


OBS_DIM = 83
ACT_DIM = 7
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
LOADER_VERSION = "a2_frozen_safe_actor_v1"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _network():
    return nn.Sequential(nn.Linear(OBS_DIM, 256), nn.Tanh(),
                         nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, ACT_DIM))


class _Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.mu = _network()
        self.log_std = nn.Parameter(torch.zeros(ACT_DIM))


def _normalizer(value):
    if not isinstance(value, dict) or set(value) != {"mean", "std", "var", "count"}:
        raise ValueError("Exact published A2 normalizer fields required")
    result = {}
    for name in ("mean", "std", "var"):
        array = value[name]
        if not isinstance(array, (np.ndarray, torch.Tensor)):
            raise ValueError("Normalizer must contain numerical arrays")
        if isinstance(array, torch.Tensor):
            array = array.detach().cpu().numpy()
        if array.dtype.kind not in "fi" or array.shape != (OBS_DIM,) or not np.isfinite(array).all():
            raise ValueError("Finite 83-vector normalizer required")
        result[name] = np.asarray(array, dtype=np.float64).copy()
    if np.any(result["std"] <= 0) or np.any(result["var"] < 0):
        raise ValueError("Positive normalization scales required")
    if not np.allclose(result["std"], np.sqrt(result["var"]) + 1e-6, rtol=1e-6, atol=1e-8):
        raise ValueError("Normalizer std and variance disagree")
    count = value["count"]
    if isinstance(count, bool) or not isinstance(count, (int, float, np.number)) \
            or not math.isfinite(float(count)) or float(count) <= 0:
        raise ValueError("Finite positive normalization count required")
    result["count"] = float(count)
    for name in ("mean", "std", "var"):
        result[name].flags.writeable = False
    return result


class FrozenA2Policy:
    """83 physical features -> raw seven-dimensional Gaussian action.

    The environment, not this policy, clips the returned action to [-1, 1].
    This matches legacy A2 inference; adding tanh would silently change it.
    """
    def __init__(self, path):
        self.path = Path(path).resolve()
        if not self.path.is_file() or not 0 < self.path.stat().st_size <= MAX_CHECKPOINT_BYTES:
            raise ValueError("Expected a bounded published A2 checkpoint")
        raw = self.path.read_bytes()
        self.source_sha256 = _sha(raw)
        # The only extra globals in the published snapshots reconstruct plain
        # NumPy arrays. No caller-provided classes or unrestricted pickle.
        allowed = [np._core.multiarray._reconstruct, np.ndarray, np.dtype,
                   np.dtypes.Float64DType]
        with torch.serialization.safe_globals(allowed):
            value = torch.load(self.path, map_location="cpu", weights_only=True)
        if _sha(self.path.read_bytes()) != self.source_sha256:
            raise ValueError("Checkpoint changed while loading")
        if not isinstance(value, dict) or set(value) != {"actor", "norm", "update"}:
            raise ValueError("Only published actor/norm/update snapshots are supported")
        if type(value["update"]) is not int or value["update"] < 0:
            raise ValueError("Nonnegative integer snapshot update required")
        # Loading an evaluation snapshot must not consume the trainer's RNG.
        with torch.random.fork_rng(devices=[]):
            actor = _Actor()
        state = value["actor"]
        expected = actor.state_dict()
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("A2 actor parameter keys do not match the published architecture")
        for name, tensor in state.items():
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 \
                    or tensor.shape != expected[name].shape or not torch.isfinite(tensor).all():
                raise ValueError("Invalid A2 actor tensor: " + name)
        actor.load_state_dict(state, strict=True)
        actor.eval()
        actor.requires_grad_(False)
        self._actor = actor
        self._norm = _normalizer(value["norm"])
        self.update = value["update"]

    def validate_source(self):
        if _sha(self.path.read_bytes()) != self.source_sha256:
            raise ValueError("Frozen A2 checkpoint source changed")

    @property
    def identity(self):
        return copy.deepcopy(dict(loader_version=LOADER_VERSION,
            checkpoint_path=str(self.path), checkpoint_sha256=self.source_sha256,
            update=self.update, observation_dim=OBS_DIM, action_dim=ACT_DIM,
            architecture="83-256-tanh-256-tanh-7 Gaussian",
            normalization="own frozen mean/std then clip[-10,10]",
            output="raw Gaussian; environment clip[-1,1]; never absolute angles or torque",
            source_training_contract_available=False,
            current_candidate_performance_certified=False,
            exact_training_resume_supported=False,
            source_sha256=_sha(Path(__file__).read_bytes())))

    def normalize(self, observation):
        x = np.asarray(observation)
        if x.shape != (OBS_DIM,) or x.dtype.kind not in "fi" or not np.isfinite(x).all():
            raise ValueError("A2 observation must be a finite numerical 83-vector")
        return np.clip((x-self._norm["mean"])/self._norm["std"], -10., 10.).astype(np.float32)

    @torch.no_grad()
    def act(self, observation, rng=None, deterministic=True):
        x = torch.from_numpy(self.normalize(observation))[None]
        mu = self._actor.mu(x)
        std = self._actor.log_std.clamp(-3., .5).exp()
        distribution = torch.distributions.Normal(mu, std)
        result = mu[0].numpy().copy()
        if not deterministic:
            if not isinstance(rng, np.random.Generator):
                raise ValueError("Stochastic inference needs an independent numpy Generator")
            result = result + std.numpy()*rng.standard_normal(ACT_DIM)
        result = np.asarray(result, dtype=np.float32)
        if result.shape != (ACT_DIM,) or not np.isfinite(result).all():
            raise ValueError("Nonfinite frozen A2 action")
        log_prob = float(distribution.log_prob(torch.from_numpy(result)[None]).sum())
        return result, log_prob
