#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Reward-KL figure of a training run against the alignment limit."""

from matplotlib.figure import Figure

from tla import Result


def limit_figure(
    limit: Result,
    policy_kl: list[float],
    policy_gain: list[float],
    title: str = "",
) -> Figure:
    """The alignment limit as a dashed curve, with the region above it
    hatched as infeasible, and the policy's (KL, gain) at successive
    evaluations as a solid line with markers, connected in order of KL,
    as in the paper's Fig. 1.

    Args:
        limit: The limit's reward-KL curve, from compute_limit(...).aggregate().
        policy_kl: The policy's KL at each evaluation, in order.
        policy_gain: The policy's reward gain at each evaluation.
        title: Figure title.

    Returns:
        A matplotlib Figure, not attached to pyplot, so it needs no
        display and is freed once unreferenced.
    """
    order = limit.kl.argsort()
    # Start at the base model itself, (0, 0).
    kl = [0.0] + limit.kl[order].tolist()
    gain = [0.0] + limit.gain[order].tolist()

    top = 1.3 * max(gain + policy_gain)
    right = 1.05 * max(kl + policy_kl)
    # Connect the policy's points in order of KL, as the paper's Fig. 1
    # does: in step order, noise in the KL estimate draws the line back
    # and forth. limit/kl over steps shows the order in time.
    points = sorted(zip(policy_kl, policy_gain))
    policy_kl, policy_gain = [k for k, _ in points], [g for _, g in points]

    figure = Figure(figsize=(6, 4), dpi=120)
    ax = figure.subplots()
    ax.fill_between(kl, gain, top, facecolor="none", hatch="///",
                    edgecolor="silver", linewidth=0.5, label="infeasible region")
    ax.plot(kl, gain, "k--", label="alignment limit")
    ax.plot(policy_kl, policy_gain, "-o", color="tab:blue", markersize=4,
            label="policy")
    ax.set_xlim(0, right)
    ax.set_ylim(min([0.0] + policy_gain), top)
    ax.set_xlabel("KL(policy || base)")
    ax.set_ylabel("reward gain")
    ax.set_title(title)
    ax.legend(loc="lower right")
    figure.tight_layout()
    return figure
