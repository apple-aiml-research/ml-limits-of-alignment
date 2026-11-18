#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Result:
    """Reward gain and divergences returned by compute_limit and
    best_of_n.

    Every tensor has shape (num_queries, K) and the dtype and device
    of the input rewards' values, where K is the number of KL
    penalties (compute_limit) or of candidate counts N (best_of_n).
    Row i corresponds to query i and column k to the k-th lambda or N,
    in the order they were passed. Use aggregate() for the reward-KL
    curve averaged over queries.

    Attributes:
        gain: Expected reward of the aligned (or best-of-N) model minus
            that of the base model.
        kl: KL(aligned || base).
        jd: Jeffreys divergence, KL(aligned || base) +
            KL(base || aligned). Set by compute_limit; None for
            best_of_n.
    """

    gain: torch.Tensor  # Expected reward gain
    kl: torch.Tensor  # KL(aligned || base)
    jd: torch.Tensor | None = None  # Jeffreys divergence

    def aggregate(self) -> Result:
        """Average every field over queries.

        Returns:
            Result whose tensors have shape (K,): entry k is the mean
            over queries at the k-th lambda or N, i.e. one point of the
            reward-KL curve. jd stays None if it is None.

        Example:
            >>> curve = tla.compute_limit(r).aggregate()
            >>> plt.plot(curve.kl, curve.gain)
        """
        return Result(
            self.gain.mean(dim=0),
            self.kl.mean(dim=0),
            None if self.jd is None else self.jd.mean(dim=0),
        )

    def gain_at(self, kl: torch.Tensor | float) -> torch.Tensor:
        """Gain of the reward-KL curve at the given KL, linearly
        interpolated.

        For a curve from aggregate(). The curve starts at (KL 0, gain 0),
        the base model itself. Beyond the curve's largest KL, the gain at
        that KL is returned: a lower bound on the alignment limit, which
        only grows with KL.

        Args:
            kl: KL value(s), a float or a tensor of any shape.

        Returns:
            Tensor of gains with the shape of kl and the dtype and device
            of gain.

        Raises:
            ValueError: if the fields are not 1-D; call aggregate() first.

        Example:
            >>> curve = tla.compute_limit(r).aggregate()
            >>> curve.gain_at(2.0)  # best gain of any model at KL 2
        """
        if self.kl.dim() != 1:
            raise ValueError(
                "gain_at needs a curve, with 1-D fields: call aggregate() "
                f"first (kl has shape {tuple(self.kl.shape)})."
            )
        zero = self.kl.new_zeros(1)
        x = torch.cat([zero, self.kl])
        y = torch.cat([zero.to(self.gain.dtype), self.gain])
        order = x.argsort()
        x, y = x[order], y[order]

        kl = torch.as_tensor(kl, dtype=x.dtype, device=x.device)
        points = kl.reshape(-1).clamp(x[0].item(), x[-1].item())
        i = torch.searchsorted(x, points).clamp(1, len(x) - 1)
        # 0 / 0 where two points share a KL: either end gives the gain.
        t = ((points - x[i - 1]) / (x[i] - x[i - 1])).nan_to_num(1.0)
        return (y[i - 1] + t * (y[i] - y[i - 1])).reshape(kl.shape)
