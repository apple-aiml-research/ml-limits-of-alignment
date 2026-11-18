#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Rewards:
    """Rewards of answers sampled from a base model, grouped by query.

    Row i holds the rewards of the answers sampled for query i, one per
    answer. Queries may have different numbers of answers: pass one
    1-D tensor per query and Rewards pads them and builds the mask, or
    pass a padded 2-D tensor together with its mask.

    Attributes:
        values: Rewards of the answers, either
            - a 2-D torch.Tensor of shape (num_queries, max_answers), or
            - a list of 1-D torch.Tensors, one per query, of any
              lengths; they are padded with 0 to the longest one.
            After construction it is always the 2-D tensor.
        mask: Optional torch.Tensor marking which entries of values are
            real answers, same shape as the 2-D values, bool or integer
            0/1 (e.g. an HF attention mask). If given, it is checked
            and used; for a list of tensors it must not mark padding
            (entries beyond a tensor's length). If None, it is created:
            all True for a 2-D tensor,
            True on the real entries for a list of tensors. After
            construction it is always a bool tensor on the device of
            values.

    Raises:
        TypeError: if values is not a torch.Tensor or a list of
            torch.Tensors, or mask is not a torch.Tensor.
        ValueError: if values is not 2-D (or the list elements are not
            1-D) or has no queries, mask does not have the right shape,
            is not 0/1, or marks padding of a list, a query has
            fewer than 2 real answers, or a real answer is not finite.
    """

    values: torch.Tensor | list[torch.Tensor]
    mask: torch.Tensor | None = None

    def __post_init__(self):
        self.values, auto_mask = to_2d_tensor(self.values)
        if self.mask is None:
            self.mask = auto_mask
        else:
            self.mask = _to_bool_mask(self.mask, self.values.shape).to(
                self.values.device
            )
            if not torch.all(auto_mask | ~self.mask):
                # Only possible for a list of tensors: the mask marks
                # entries that are padding.
                raise ValueError(
                    "mask marks padding: it must be False beyond the "
                    "lengths of the per-query tensors."
                )

        min_answers = int(self.num_answers.min())
        if min_answers < 2:
            raise ValueError(
                "Every query needs at least 2 real answers, got "
                f"{min_answers}."
            )
        if not torch.all(torch.isfinite(self.values) | ~self.mask):
            raise ValueError("Rewards of real answers must be finite.")

    @property
    def num_queries(self) -> int:
        """Number of queries (rows)."""
        return self.values.shape[0]

    @property
    def num_answers(self) -> torch.Tensor:
        """Number of real answers per query, shape (num_queries,)."""
        return self.mask.sum(dim=1)

    def mean(self) -> torch.Tensor:
        """Mean reward of each query's real answers, ignoring padding,
        shape (num_queries,)."""
        return torch.where(self.mask, self.values, 0).sum(dim=1) / self.num_answers


def check_same_answers(rewards: Rewards, eval_rewards: Rewards) -> None:
    """Raise ValueError unless eval_rewards has the shape and mask of
    rewards."""
    if not torch.equal(
        eval_rewards.mask, rewards.mask.to(eval_rewards.mask.device)
    ):
        raise ValueError(
            "eval_rewards must have the same shape and mask as rewards: "
            "both must score exactly the same completions, with entry "
            "[i, j] of each scoring the same completion."
        )


def to_2d_tensor(
    values: torch.Tensor | list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return values as a 2-D tensor, padding a list of 1-D tensors
    with 0, and the mask of its real entries."""
    
    if isinstance(values, torch.Tensor):
        if values.dim() != 2:
            raise ValueError(
                "values must be 2-D (num_queries, max_answers), got "
                f"shape {tuple(values.shape)}. Use values[None] for a "
                "single query, values.view(num_queries, n) for flat "
                "generate() output, or a list of 1-D tensors."
            )
        if values.shape[0] == 0:
            raise ValueError("values has no queries.")
        return values, torch.ones_like(values, dtype=torch.bool)

    if not isinstance(values, (list, tuple)) or not all(
        isinstance(row, torch.Tensor) for row in values
    ):
        raise TypeError(
            "values must be a 2-D torch.Tensor or a list of 1-D "
            f"torch.Tensors, got {type(values).__name__}."
        )
    if len(values) == 0:
        raise ValueError("values has no queries.")
    if any(row.dim() != 1 for row in values):
        raise ValueError("Each query's tensor in values must be 1-D.")

    dtype = values[0].dtype
    for row in values[1:]:
        dtype = torch.promote_types(dtype, row.dtype)
    lengths = torch.tensor(
        [row.numel() for row in values], device=values[0].device
    )
    padded = torch.zeros(
        len(values), int(lengths.max()), dtype=dtype, device=lengths.device
    )
    for i, row in enumerate(values):
        padded[i, :row.numel()] = row
    return padded, (
        torch.arange(padded.shape[1], device=lengths.device)
        < lengths[:, None]
    )


def _to_bool_mask(mask: torch.Tensor, tgt_shape: torch.Size) -> torch.Tensor:
    """Check mask has the target shape and is 0/1; return it as bool."""
    if not isinstance(mask, torch.Tensor):
        raise TypeError(
            f"mask must be a torch.Tensor, got {type(mask).__name__}."
        )
    if mask.shape != tgt_shape:
        raise ValueError(
            f"mask must have shape {tuple(tgt_shape)} but got"
            f"{tuple(mask.shape)}."
        )
    if mask.dtype != torch.bool:
        is_binary = torch.all((mask == 0) | (mask == 1))
        if mask.is_floating_point() or not is_binary:
            raise ValueError("mask must be bool or integer 0/1.")
        mask = mask != 0
    return mask
