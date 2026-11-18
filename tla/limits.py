#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

from __future__ import annotations

import math

import torch

from .result import Result
from .rewards import Rewards, check_same_answers


def default_lambdas() -> torch.Tensor:
    """Default KL penalties: 200 log-spaced values from 0.0001 to 10
    (float64, CPU)."""
    return torch.logspace(-4, 1, 200, dtype=torch.float64)


@torch.no_grad()
def compute_limit(
    rewards: Rewards,
    lambdas: torch.Tensor | list[float] | None = None,
    eval_rewards: Rewards | None = None,
) -> Result:
    """Estimate the best reward gain any aligned model can achieve at
    each KL budget.

    For a query x and KL penalty lambda, the optimally aligned model is
    the base model reweighted by the reward,

        pi_lambda(y|x) proportional to pi_base(y|x) * exp(r / lambda)

    and for each query and lambda this function returns

        gain = E_{y ~ pi_lambda}[r(x, y)] - E_{y ~ pi_base}[r(x, y)]
        kl   = KL(pi_lambda || pi_base)
        jd   = KL(pi_lambda || pi_base) + KL(pi_base || pi_lambda)

    which satisfy lambda * jd == gain. All three are estimated from the
    rewards of the answers sampled from pi_base. Padded entries (mask False) 
    are ignored, so each query uses only its own answers.

    Args:
        rewards: Rewards of the sampled answers, a tla.Rewards (see its
            docstring for the requirements on the answers).
        lambdas:
         KL penalties to evaluate, a 1-D tensor or list of
            positive values. Smaller values allow more KL. Default: 200
            log-spaced values from 0.0001 to 10 (see default_lambdas()).
        eval_rewards: Optional tla.Rewards with a second reward model's
            scores of exactly the same sampled answers: entry [i, j]
            must score the same answer as rewards[i, j], so it has the
            same shape and mask (only shape and mask are checked).
            The model is aligned with rewards and its gain is measured
            with eval_rewards, e.g. aligning to a proxy reward and
            measuring with a gold reward. Default: rewards.

    Returns:
        Result with tensors gain, kl, jd of shape (num_queries,
        num_lambdas), with the dtype and device of rewards.values.
        Row i corresponds to query i, column k to lambdas[k]. When
        eval_rewards is given, gain uses eval_rewards while kl and jd
        depend only on rewards.

    Raises:
        ValueError: if lambdas are not positive, or eval_rewards
            does not have the shape and mask of rewards.
    """
    values = rewards.values
    if eval_rewards is None:
        eval_values = values
    else:
        check_same_answers(rewards, eval_rewards)
        eval_values = eval_rewards.values.to(
            device=values.device,
            dtype=values.dtype,
        )

    if lambdas is None:
        lam = default_lambdas()
    else:
        lam = torch.as_tensor(lambdas, dtype=values.dtype)
    
    lam = lam.flatten().to(device=values.device, dtype=values.dtype)
    if lam.numel() == 0 or not torch.all(torch.isfinite(lam) & (lam > 0)):
        raise ValueError("lambdas must be non-empty, finite, and positive.")

    per_query = [
        _limit_one_query(r[m], r_eval[m], lam)
        for r, r_eval, m in zip(values, eval_values, rewards.mask)
    ]
    return Result(*(torch.stack(t) for t in zip(*per_query)))


def _limit_one_query(
    rewards: torch.Tensor,
    eval_rewards: torch.Tensor,
    lambdas: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reward gain, KL, and Jeffreys divergence for one query.

    Args:
        rewards: Rewards of the query's real answers, shape (n,).
        eval_rewards: Rewards of the same answers used to measure the
            reward gain, shape (n,).
        lambdas: Positive KL penalties, shape (L,).

    Returns:
        Tuple (gain, kl, jd) of tensors of shape (L,), one entry per
        lambda: the reward gain, the KL, and the Jeffreys divergence.
    """
    log_num_answers = math.log(rewards.numel())
    inv_lambdas = lambdas.reciprocal()  # 1 / lambdas

    # Softmax of r / lambda over answers. Subtracting the largest
    # exponent, max(r) / lambda since lambda > 0, keeps exp from
    # overflowing.
    max_tilt_exponent = rewards.max() * inv_lambdas
    tilt = rewards[:, None] * inv_lambdas   # only expoents
    tilt -= max_tilt_exponent
    tilt.exp_()
    tilt_sum = tilt.sum(dim=0)
    tilt /= tilt_sum
    # log sum_i exp(r_i / lambda)
    log_normalizer = max_tilt_exponent + tilt_sum.log()

    tilted_mean = rewards.to(tilt.dtype) @ tilt  # E_aligned[r]
    gain = eval_rewards.to(tilt.dtype) @ tilt - eval_rewards.mean()
    # sum_i w_i log(n w_i), since
    # log w_i = r_i / lambda - log_normalizer
    kl = tilted_mean * inv_lambdas - log_normalizer + log_num_answers
    # lambda * jd equals the gain measured with rewards itself.
    jd = (tilted_mean - rewards.mean()) * inv_lambdas
    return gain, kl, jd
