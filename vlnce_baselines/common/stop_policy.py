"""Goal-blind scoring of visited viewpoints at navigation termination.

The caller supplies policy outputs and graph distances only.  Ground-truth
goals, success metrics, and simulator distance-to-goal are deliberately absent
from this API so the same rule can be used at evaluation and deployment.
"""

import math
from typing import Mapping, Optional, Sequence


def stop_score(
    stop_probability: float,
    stop_logit: float,
    best_continue_logit: float,
    mode: str = "probability",
) -> float:
    """Score a visited viewpoint using the current policy prediction.

    ``probability`` exactly reproduces the original stored softmax STOP score.
    ``margin`` compares STOP with the strongest available continuation, making
    scores less sensitive to the number of candidates at different steps.  A
    step without a valid continuation supplies ``-inf`` for
    ``best_continue_logit``; it carries no relative evidence, so its margin is
    ``-inf`` rather than an artificial perfect STOP score.
    """
    if mode == "probability":
        value = float(stop_probability)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("stop_probability must be finite and in [0, 1]")
        return value
    if mode != "margin":
        raise ValueError(f"unsupported stop score mode: {mode}")

    stop = float(stop_logit)
    continuation = float(best_continue_logit)
    if math.isnan(stop) or math.isnan(continuation) or stop == math.inf or continuation == math.inf:
        raise ValueError("stop and continuation logits must not be NaN or +inf")
    if stop == -math.inf or continuation == -math.inf:
        return -math.inf
    return stop - continuation


def choose_stop_node(
    node_scores: Mapping[str, float],
    distances_from_current: Optional[Mapping[str, float]] = None,
    distance_penalty: float = 0.0,
) -> str:
    """Select the best visited node, optionally penalizing return distance.

    ``distances_from_current`` should contain graph shortest-path distances in
    metres.  With the default zero penalty, ties retain the first inserted
    node, matching the original ``numpy.argmax`` behavior.
    """
    penalty = float(distance_penalty)
    if not math.isfinite(penalty) or penalty < 0.0:
        raise ValueError("distance_penalty must be finite and nonnegative")
    if not node_scores:
        raise ValueError("node_scores must contain at least one visited node")
    if penalty and distances_from_current is None:
        raise ValueError("distances_from_current is required for a nonzero penalty")

    best_node = None
    best_adjusted = -math.inf
    for node, raw_score in node_scores.items():
        score = float(raw_score)
        if math.isnan(score) or score == math.inf:
            raise ValueError("node scores must not be NaN or +inf")
        if penalty:
            distance = float(distances_from_current[node])
            if not math.isfinite(distance) or distance < 0.0:
                raise ValueError("graph distances must be finite and nonnegative")
            score -= penalty * distance
        if best_node is None or score > best_adjusted:
            best_node = node
            best_adjusted = score
    return best_node


def should_early_stop(
    stop_margins: Sequence[float],
    *,
    min_steps: int = 0,
    tau_early: Optional[float] = None,
    peak_threshold: Optional[float] = None,
    patience: int = 0,
    drop: float = 0.0,
) -> bool:
    """Decide whether model STOP evidence justifies an additional early stop.

    The original argmax STOP decision remains the caller's responsibility.
    Both optional rules are disabled by default.  The direct rule triggers
    when the current STOP margin reaches ``tau_early``.  The peak rule triggers
    after a historical margin at least ``peak_threshold`` has fallen by
    ``drop`` for each of the latest ``patience`` decisions.  No ground-truth
    position, goal, or outcome is accepted.
    """
    if not isinstance(min_steps, int) or min_steps < 0:
        raise ValueError("min_steps must be a nonnegative integer")
    if not isinstance(patience, int) or patience < 0:
        raise ValueError("patience must be a nonnegative integer")
    if tau_early is not None and not math.isfinite(float(tau_early)):
        raise ValueError("tau_early must be finite")
    if peak_threshold is not None and not math.isfinite(float(peak_threshold)):
        raise ValueError("peak_threshold must be finite")
    drop = float(drop)
    if not math.isfinite(drop) or drop < 0.0:
        raise ValueError("drop must be finite and nonnegative")
    if peak_threshold is not None and patience == 0:
        raise ValueError("patience must be positive when peak detection is enabled")

    margins = [float(value) for value in stop_margins]
    if any(math.isnan(value) or value == math.inf for value in margins):
        raise ValueError("STOP margins must not be NaN or +inf")
    if not margins or len(margins) < min_steps:
        return False
    if tau_early is not None and margins[-1] >= float(tau_early):
        return True
    if peak_threshold is not None and len(margins) > patience:
        peak = max(margins[:-patience])
        if peak >= float(peak_threshold) and all(
            value <= peak - drop for value in margins[-patience:]
        ):
            return True
    return False
