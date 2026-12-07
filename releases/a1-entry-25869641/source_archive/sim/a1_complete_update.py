"""Explicit minibatch PPO candidate for complete, valid A1 decision batches.

Collection owns physical-time returns and complete-round validity. This module
never adds rewards, decisions, or forced continuation rows. Its shuffle stream
is supplied by the trainer and must be saved at complete-update boundaries.
An exception after an optimizer step invalidates the pending update; the caller
must restore its preceding complete checkpoint rather than keep partial work.
"""
from __future__ import annotations

import hashlib
import math
from numbers import Integral, Real

import numpy as np
import torch

from .a1_graph_train import InvalidRound


VERSION = "a1_complete_minibatch_ppo_v1_candidate"
MAX_GRADIENT_NORM = .5


def _finite_scalar(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"Finite real {label} required")
    if not math.isfinite(float(value)):
        raise InvalidRound(f"Nonfinite PPO {label}")
    return float(value)


def _parameters(epochs, minibatch_size, clip, value_coefficient, entropy_coefficient, generator):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Positive integer epochs required")
    if type(minibatch_size) is not int or minibatch_size < 1:
        raise ValueError("Positive integer minibatch_size required")
    clip = _finite_scalar(clip, "clip")
    value_coefficient = _finite_scalar(value_coefficient, "value_coefficient")
    entropy_coefficient = _finite_scalar(entropy_coefficient, "entropy_coefficient")
    if not 0. < clip < 1. or value_coefficient < 0. or entropy_coefficient < 0.:
        raise ValueError("0 < clip < 1 and nonnegative loss coefficients required")
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("A dedicated checkpointed CPU torch.Generator is required")
    return clip, value_coefficient, entropy_coefficient


def _batch(policy, rows):
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("A nonempty completed batch of actual decisions is required")
    features, masks, actions, old_log, returns, old_values = [], [], [], [], [], []
    feature_count, action_count = policy.encoder.size, policy.encoder.action_count
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("Decision rows must be dictionaries")
        try:
            x, mask, action = np.asarray(row["features"]), np.asarray(row["mask"]), row["action"]
            scalars = [_finite_scalar(row[key], f"row {index} {key}")
                       for key in ("old_log_prob", "return", "old_value")]
        except KeyError as exc:
            raise ValueError("Decision row missing required field: " + str(exc)) from exc
        if x.shape != (feature_count,) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise InvalidRound("Malformed or nonfinite PPO features")
        if mask.shape != (action_count,) or mask.dtype.kind != "b" or not mask[0]:
            raise ValueError("Exact Boolean decision mask with WAIT required")
        if not mask[1:].any() or row.get("choice") is False or row.get("forced_continue") is True:
            raise ValueError("Forced continuation cannot enter a PPO decision batch")
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, Integral) \
                or not 0 <= int(action) < action_count or not mask[int(action)]:
            raise ValueError("Recorded integer action must be legal under its saved mask")
        features.append(x); masks.append(mask); actions.append(int(action))
        old_log.append(scalars[0]); returns.append(scalars[1]); old_values.append(scalars[2])
    parameter = next(policy.parameters())
    device, dtype = parameter.device, parameter.dtype
    tensors = (torch.as_tensor(np.stack(features), dtype=dtype, device=device),
               torch.as_tensor(np.stack(masks), dtype=torch.bool, device=device),
               torch.tensor(actions, dtype=torch.long, device=device),
               torch.tensor(old_log, dtype=dtype, device=device),
               torch.tensor(returns, dtype=dtype, device=device),
               torch.tensor(old_values, dtype=dtype, device=device))
    if any(not torch.isfinite(t).all() for t in (tensors[0], *tensors[3:])):
        raise InvalidRound("Nonfinite PPO batch after policy-dtype conversion")
    return tensors


def _check_outputs(log_prob, entropy, values, count):
    if any(x.shape != (count,) or not torch.isfinite(x).all() for x in (log_prob, entropy, values)):
        raise InvalidRound("Malformed or nonfinite PPO evaluation")


def _check_optimizer(optimizer):
    for state in optimizer.state.values():
        if any(isinstance(v, torch.Tensor) and not torch.isfinite(v).all() for v in state.values()):
            raise InvalidRound("Nonfinite PPO optimizer state")


def ppo_minibatch_update(policy, optimizer, rows, *, generator, epochs=2,
                         minibatch_size=256, clip=.2, value_coefficient=.5,
                         entropy_coefficient=.001):
    """Normalize once on all decisions, shuffle each epoch, update every slice.

    The final short slice is never dropped. ``approx_kl`` is the sampled-action
    estimator mean(exp(log-ratio)-1-log-ratio), NOT exact distribution KL.
    Loss/entropy/KL means average measurements made BEFORE each minibatch step;
    they are not final-policy full-batch evaluations or convergence evidence.
    Existing physical-time returns and masks are consumed without modification.
    """
    try:
        clip, value_coefficient, entropy_coefficient = _parameters(
            epochs, minibatch_size, clip, value_coefficient, entropy_coefficient, generator)
        features, masks, actions, old_log, returns, old_values = _batch(policy, rows)
        parameters = list(policy.parameters())
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise ValueError("A torch optimizer bound to the policy is required")
        if any(not torch.isfinite(p).all() for p in parameters):
            raise InvalidRound("Nonfinite PPO parameter before update")
        _check_optimizer(optimizer)
        count = len(rows)
        # Validate every row's forward result before consuming shuffle RNG or
        # changing weights. This is not an optimization pass.
        policy.eval()
        with torch.no_grad():
            _check_outputs(*policy.evaluate(features, actions, masks), count)
        advantage = returns-old_values
        raw_mean = float(advantage.mean())
        raw_std = float(advantage.std(unbiased=False))
        if not torch.isfinite(advantage).all() or not math.isfinite(raw_mean) or not math.isfinite(raw_std):
            raise InvalidRound("Nonfinite full-batch advantage statistics")
        normalized = bool(count > 1 and raw_std > 1e-8)
        if normalized:
            advantage = (advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
        if not torch.isfinite(advantage).all():
            raise InvalidRound("Nonfinite full-batch advantage")
        batches, permutations, visits = [], [], []
        policy.train()
        for epoch in range(epochs):
            permutation = torch.randperm(count, generator=generator, device="cpu")
            permutations.append(hashlib.sha256(permutation.numpy().tobytes()).hexdigest())
            visited = 0
            for start in range(0, count, minibatch_size):
                indices = permutation[start:start+minibatch_size].to(features.device)
                size = len(indices)
                log_prob, entropy, values = policy.evaluate(features[indices], actions[indices], masks[indices])
                _check_outputs(log_prob, entropy, values, size)
                log_ratio = log_prob-old_log[indices]
                ratio = log_ratio.exp()
                if not torch.isfinite(ratio).all():
                    raise InvalidRound("Nonfinite PPO importance ratio")
                objective = torch.minimum(ratio*advantage[indices],
                    ratio.clamp(1-clip, 1+clip)*advantage[indices])
                policy_loss = -objective.mean()
                value_loss = (values-returns[indices]).square().mean()
                entropy_mean = entropy.mean()
                approx_kl = ((ratio-1)-log_ratio).mean()
                clip_fraction = ((ratio-1).abs()>clip).to(features.dtype).mean()
                loss = policy_loss+value_coefficient*value_loss-entropy_coefficient*entropy_mean
                if any(not torch.isfinite(value) for value in (loss, policy_loss, value_loss, entropy_mean, approx_kl)):
                    raise InvalidRound("Nonfinite PPO loss or diagnostic")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                before = torch.nn.utils.clip_grad_norm_(parameters, MAX_GRADIENT_NORM)
                if not torch.isfinite(before):
                    raise InvalidRound("Nonfinite PPO gradient")
                after = torch.linalg.vector_norm(torch.stack([
                    torch.linalg.vector_norm(p.grad.detach()) for p in parameters if p.grad is not None]))
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in parameters):
                    raise InvalidRound("Nonfinite PPO parameter after optimizer step")
                _check_optimizer(optimizer)
                batches.append(dict(epoch=epoch, minibatch=len(batches), decisions=size,
                    loss=float(loss.detach()), policy_loss=float(policy_loss.detach()),
                    value_loss=float(value_loss.detach()), entropy=float(entropy_mean.detach()),
                    approx_kl=float(approx_kl.detach()), clip_fraction=float(clip_fraction.detach()),
                    gradient_norm_before_clip=float(before.detach()),
                    gradient_norm_after_clip=float(after.detach())))
                visited += size
            visits.append(visited)
        names = ("loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
        means = {name: sum(row[name]*row["decisions"] for row in batches)/(epochs*count) for name in names}
        return dict(version=VERSION, decisions=count, nonwait_decisions=int((actions != 0).sum()),
            epochs=epochs, minibatch_size=minibatch_size, optimizer_steps=len(batches),
            minibatches=batches, losses=[row["loss"] for row in batches], **means,
            mean_return=float(returns.mean()), rows_visited_per_epoch=visits,
            epoch_permutation_sha256=permutations,
            advantage_normalized=normalized, advantage_raw_mean=raw_mean, advantage_raw_std=raw_std,
            advantage_normalized_once_over_complete_batch=True,
            gradient_norm_before_clip_mean=sum(row["gradient_norm_before_clip"] for row in batches)/len(batches),
            gradient_norm_before_clip_max=max(row["gradient_norm_before_clip"] for row in batches),
            gradient_norm_after_clip_max=max(row["gradient_norm_after_clip"] for row in batches),
            maximum_gradient_norm=MAX_GRADIENT_NORM,
            metric_scope="sample-weighted pre-step minibatch measurements across epochs, not final-policy full-batch evaluation",
            approx_kl_definition="sampled action mean(exp(log_ratio)-1-log_ratio); not exact distribution KL",
            gradient_scope="total combined-loss L2 parameter-gradient norm per minibatch; mean is per optimizer step",
            reward_source="environment_physical_settlement_only", forced_continue_rows_added=0)
    finally:
        policy.eval()
