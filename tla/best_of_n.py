#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

from __future__ import annotations

import math

import torch

from .result import Result
from .rewards import Rewards, check_same_answers


@torch.no_grad()
def best_of_n(
    rewards: Rewards,
    n_generations: torch.Tensor | list[int] | None = None,
    eval_rewards: Rewards | None = None,
) -> Result:
    """Estimate the reward gain and KL of best-of-N sampling for each
    query.

    Best-of-N draws N answers from the base model and returns the one
    with the highest reward. For each query, the expected reward of the
    best of N is estimated from all of the query's n real answers: with
    rewards sorted ascending, r_(1) <= ... <= r_(n),

        reward = sum_i r_(i) * C(i - 1, N - 1) / C(n, N)

    which is the average of the best reward over every subset of N
    answers, an unbiased estimate of the expected best-of-N reward. The
    KL uses the closed form

        kl = KL(best-of-N || base) = log(N) - (N - 1) / N

    Padded entries (mask False) are ignored.

    Args:
        rewards: Rewards of the sampled answers, a tla.Rewards (see its
            docstring for the requirements on the answers).
        n_generations: Numbers of candidates N to evaluate, a 1-D
            tensor or list of positive integers no larger than the
            smallest number of answers per query. Default: powers
            of 2 up to that number, plus the number itself.
        eval_rewards: Optional tla.Rewards with a second reward model's
            scores of exactly the same sampled answers: entry [i, j]
            must score the same answer as rewards[i, j], so it has the
            same shape and mask (only shape and mask are checked).
            The best answer is chosen by rewards and scored by
            eval_rewards, e.g. selecting with a proxy reward and
            scoring with a gold reward. Default: rewards.

    Returns:
        Result with tensors gain and kl of shape (num_queries,
        len(n_generations)), with the dtype and device of
        rewards.values, and jd None. Row i corresponds to query i,
        column k to n_generations[k]. gain is the expected best-of-N
        reward minus the query's mean reward; kl is the same for every
        query.

    Raises:
        ValueError: if n_generations contains values below 1 or above
            the smallest number of real answers per query, or
            eval_rewards does not have the shape and mask of rewards.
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
    num_answers = rewards.num_answers

    min_answers = int(num_answers.min())
    if n_generations is None:
        n_generations = _default_n_generations(min_answers)
    else:
        n_generations = torch.as_tensor(
            n_generations, dtype=torch.int64
        ).flatten()
    n_generations = n_generations.to(values.device)
    if (
        n_generations.numel() == 0
        or n_generations.min() < 1
        or n_generations.max() > min_answers
    ):
        raise ValueError(
            "n_generations must be non-empty integers between 1 and "
            f"{min_answers} (the smallest number of real answers per "
            "query)."
        )

    # Padded entries sort first, so each query's n real answers occupy
    # the last n sorted positions.
    order = torch.sort(
        torch.where(rewards.mask, values, -torch.inf), dim=1, stable=True
    ).indices
    sorted_eval = eval_values.gather(1, order)

    reward = torch.empty(
        values.shape[0],
        n_generations.numel(),
        dtype=values.dtype,
        device=values.device,
    )
    for n in num_answers.unique().tolist():
        rows = num_answers == n
        reward[rows] = (
            sorted_eval[rows, values.shape[1] - n:]
            @ _expected_max_weights(n, n_generations, values.dtype)
        )

    base_mean = (rewards if eval_rewards is None else eval_rewards).mean()
    gain = reward - base_mean.to(device=values.device, dtype=values.dtype)[:, None]

    n_generations_float = n_generations.to(values.dtype)
    kl = (
        torch.log(n_generations_float)
        - ((n_generations_float - 1) / n_generations_float)
    )
    return Result(gain, kl.expand_as(gain))


def _default_n_generations(max_n: int) -> torch.Tensor:
    """Powers of 2 up to max_n, plus max_n itself.

    For 100 answers: 1, 2, 4, 8, 16, 32, 64, 100.
    """
    powers = [2**k for k in range(int(math.log2(max_n)) + 1)]
    return torch.tensor(sorted(set(powers + [max_n])), dtype=torch.int64)


def _expected_max_weights(
    n: int,
    n_generations: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Weights of the sorted answers in the expected best-of-N reward.

    The weight of the i-th smallest of n answers is
    C(i - 1, N - 1) / C(n, N), the fraction of subsets of N answers
    whose best answer is i.

    Args:
        n: Number of answers of the query.
        n_generations: Values of N, a 1-D integer tensor of length K.
        dtype: Floating-point dtype of the weights.

    Returns:
        Tensor of shape (n, K) with the given dtype, on the device of
        n_generations. Each column sums to 1.
    """
    device = n_generations.device
    # [:, None] and [None, :] add a dimension of size 1, making i a
    # column (n, 1) and N a row (1, K).
    i = torch.arange(1, n + 1, dtype=dtype, device=device)[:, None]
    big_n = n_generations.to(dtype)[None, :]
    # Number of subsets of N answers.
    log_num_subsets = _log_comb(
        torch.tensor(n, dtype=dtype, device=device), big_n
    )
    # Number of subsets whose best answer is i, shape (n, K).
    log_num_best_is_i = _log_comb(i - 1, big_n - 1)
    # Weight = fraction of subsets whose best answer is i.
    log_w = log_num_best_is_i - log_num_subsets
    return torch.where(i >= big_n, log_w.exp(), 0.0)


def _log_comb(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Log of the binomial coefficient C(a, b), elementwise."""
    return (
        torch.lgamma(a + 1) - torch.lgamma(b + 1) - torch.lgamma(a - b + 1)
    )
