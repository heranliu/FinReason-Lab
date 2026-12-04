"""Learning-retention contingency metrics (n11, n10, n01, n00), paired bootstrap CIs, and McNemar test."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest


@dataclass(frozen=True)
class RetentionMetrics:
    """2x2 learning-retention breakdown comparing baseline (C0) vs trained (C1)."""

    n: int
    n11: int
    n10: int
    n01: int
    n00: int
    baseline_acc: float | None
    trained_acc: float | None
    delta_acc: float | None
    gain_rate_G: float | None
    retention_rate_R: float | None
    degradation_rate_F: float | None

    def to_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


def compute_learning_retention(
    baseline_correct: Sequence[bool | int],
    trained_correct: Sequence[bool | int],
) -> RetentionMetrics:
    """Compute n11/n10/n01/n00, G, R, F, and delta_acc with explicit NA (None) on zero denominators."""
    if len(baseline_correct) != len(trained_correct):
        raise ValueError(f"Length mismatch: {len(baseline_correct)} vs {len(trained_correct)}")
    n = len(baseline_correct)
    if n == 0:
        return RetentionMetrics(0, 0, 0, 0, 0, None, None, None, None, None, None)

    n11 = n10 = n01 = n00 = 0
    for c0_raw, c1_raw in zip(baseline_correct, trained_correct):
        c0 = bool(c0_raw)
        c1 = bool(c1_raw)
        if c0 and c1:
            n11 += 1
        elif c0 and not c1:
            n10 += 1
        elif not c0 and c1:
            n01 += 1
        else:
            n00 += 1

    base_acc = (n11 + n10) / n
    trn_acc = (n11 + n01) / n
    delta_acc = (n01 - n10) / n

    g_denom = n01 + n00
    r_denom = n11 + n10
    gain = (n01 / g_denom) if g_denom > 0 else None
    ret = (n11 / r_denom) if r_denom > 0 else None
    deg = (1.0 - ret) if ret is not None else None

    return RetentionMetrics(
        n=n,
        n11=n11,
        n10=n10,
        n01=n01,
        n00=n00,
        baseline_acc=base_acc,
        trained_acc=trn_acc,
        delta_acc=delta_acc,
        gain_rate_G=gain,
        retention_rate_R=ret,
        degradation_rate_F=deg,
    )


def mcnemar_test(n10: int, n01: int) -> dict[str, float | int]:
    """Exact two-sided McNemar binomial test on discordant pairs."""
    discordant = n10 + n01
    if discordant == 0:
        return {"n10": n10, "n01": n01, "discordant": 0, "p_value": 1.0}
    res = binomtest(k=min(n10, n01), n=discordant, p=0.5, alternative="two-sided")
    return {"n10": n10, "n01": n01, "discordant": discordant, "p_value": float(res.pvalue)}


def paired_bootstrap_ci(
    baseline_correct: Sequence[bool | int],
    trained_correct: Sequence[bool | int],
    cluster_ids: Sequence[str] | None = None,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, dict[str, float | None]]:
    """Compute paired (or cluster-paired) bootstrap CIs for delta_acc, G, and R."""
    if len(baseline_correct) != len(trained_correct):
        raise ValueError("Length mismatch")
    n = len(baseline_correct)
    if n == 0:
        raise ValueError("Cannot bootstrap empty inputs")

    c0 = np.asarray([1 if x else 0 for x in baseline_correct], dtype=np.int64)
    c1 = np.asarray([1 if x else 0 for x in trained_correct], dtype=np.int64)

    rng = np.random.default_rng(seed)

    if cluster_ids is None:
        idx_matrix = rng.integers(0, n, size=(n_resamples, n))
        s0 = c0[idx_matrix]
        s1 = c1[idx_matrix]
        deltas = (s1.mean(axis=1) - s0.mean(axis=1)).astype(np.float64)
        n11_arr = ((s0 == 1) & (s1 == 1)).sum(axis=1)
        n10_arr = ((s0 == 1) & (s1 == 0)).sum(axis=1)
        n01_arr = ((s0 == 0) & (s1 == 1)).sum(axis=1)
        n00_arr = ((s0 == 0) & (s1 == 0)).sum(axis=1)
    else:
        if len(cluster_ids) != n:
            raise ValueError("cluster_ids length mismatch")
        clusters: dict[str, list[int]] = {}
        for i, cid in enumerate(cluster_ids):
            clusters.setdefault(str(cid), []).append(i)
        cluster_arrays = [np.asarray(idxs, dtype=np.int64) for idxs in clusters.values()]
        c0_clusters = [c0[idxs].sum() for idxs in cluster_arrays]
        c1_clusters = [c1[idxs].sum() for idxs in cluster_arrays]
        n11_c = np.asarray([int(((c0[idxs] == 1) & (c1[idxs] == 1)).sum()) for idxs in cluster_arrays])
        n10_c = np.asarray([int(((c0[idxs] == 1) & (c1[idxs] == 0)).sum()) for idxs in cluster_arrays])
        n01_c = np.asarray([int(((c0[idxs] == 0) & (c1[idxs] == 1)).sum()) for idxs in cluster_arrays])
        n00_c = np.asarray([int(((c0[idxs] == 0) & (c1[idxs] == 0)).sum()) for idxs in cluster_arrays])
        tot_c = np.asarray([len(idxs) for idxs in cluster_arrays])

        k = len(cluster_arrays)
        sampled = rng.integers(0, k, size=(n_resamples, k))
        n11_arr = n11_c[sampled].sum(axis=1)
        n10_arr = n10_c[sampled].sum(axis=1)
        n01_arr = n01_c[sampled].sum(axis=1)
        n00_arr = n00_c[sampled].sum(axis=1)
        tot_arr = tot_c[sampled].sum(axis=1)
        c0_sum = np.asarray(c0_clusters)[sampled].sum(axis=1)
        c1_sum = np.asarray(c1_clusters)[sampled].sum(axis=1)
        deltas = (c1_sum - c0_sum) / tot_arr

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    r_denom = n11_arr + n10_arr
    g_denom = n01_arr + n00_arr
    valid_r = n11_arr[r_denom > 0] / r_denom[r_denom > 0]
    valid_g = n01_arr[g_denom > 0] / g_denom[g_denom > 0]

    def _summarize(arr: np.ndarray) -> dict[str, float | None]:
        if arr.size == 0:
            return {"mean": None, "ci_low": None, "ci_high": None}
        return {
            "mean": float(arr.mean()),
            "ci_low": float(np.percentile(arr, lo_q)),
            "ci_high": float(np.percentile(arr, hi_q)),
        }

    return {
        "delta_acc": _summarize(deltas),
        "gain_rate_G": _summarize(valid_g),
        "retention_rate_R": _summarize(valid_r),
    }


def stratified_paired_bootstrap_ci(
    baseline_correct: Sequence[bool | int],
    trained_correct: Sequence[bool | int],
    strata_ids: Sequence[str],
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, dict[str, float | None]]:
    """Stratified paired bootstrap resampling items independently within each stratum.

    Avoids the degenerate CIs produced by cluster-resampling when there are very few strata
    (e.g. FINESSE-30 with 5 subsets x 6 items).
    """
    n = len(baseline_correct)
    if len(trained_correct) != n or len(strata_ids) != n:
        raise ValueError("Input sequence length mismatch")
    if n == 0:
        raise ValueError("Cannot bootstrap empty inputs")

    c0 = np.asarray([1 if x else 0 for x in baseline_correct], dtype=np.int64)
    c1 = np.asarray([1 if x else 0 for x in trained_correct], dtype=np.int64)
    strata: dict[str, list[int]] = {}
    for idx, sid in enumerate(strata_ids):
        strata.setdefault(str(sid), []).append(idx)

    rng = np.random.default_rng(seed)
    sampled_cols = []
    for idxs in strata.values():
        arr = np.asarray(idxs, dtype=np.int64)
        picks = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
        sampled_cols.append(arr[picks])
    idx_matrix = np.concatenate(sampled_cols, axis=1)

    s0 = c0[idx_matrix]
    s1 = c1[idx_matrix]
    deltas = (s1.mean(axis=1) - s0.mean(axis=1)).astype(np.float64)
    n11_arr = ((s0 == 1) & (s1 == 1)).sum(axis=1)
    n10_arr = ((s0 == 1) & (s1 == 0)).sum(axis=1)
    n01_arr = ((s0 == 0) & (s1 == 1)).sum(axis=1)
    n00_arr = ((s0 == 0) & (s1 == 0)).sum(axis=1)

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    r_denom = n11_arr + n10_arr
    g_denom = n01_arr + n00_arr
    valid_r = n11_arr[r_denom > 0] / r_denom[r_denom > 0]
    valid_g = n01_arr[g_denom > 0] / g_denom[g_denom > 0]

    def _summarize(arr: np.ndarray) -> dict[str, float | None]:
        if arr.size == 0:
            return {"mean": None, "ci_low": None, "ci_high": None}
        return {
            "mean": float(arr.mean()),
            "ci_low": float(np.percentile(arr, lo_q)),
            "ci_high": float(np.percentile(arr, hi_q)),
        }

    return {
        "delta_acc": _summarize(deltas),
        "gain_rate_G": _summarize(valid_g),
        "retention_rate_R": _summarize(valid_r),
    }


def non_inferiority_bootstrap_test(
    baseline_correct: Sequence[bool | int],
    trained_correct: Sequence[bool | int],
    margin: float = 0.02,
    cluster_ids: Sequence[str] | None = None,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Test whether trained - baseline >= -margin using the one-sided (1 - alpha) lower bound.

    Also reports the two-sided (1 - alpha) CI so difference vs. non-inferiority are kept explicit.
    """
    if margin < 0:
        raise ValueError("margin must be non-negative")
    ret = compute_learning_retention(baseline_correct, trained_correct)
    if ret.n == 0 or ret.delta_acc is None:
        raise ValueError("Cannot run non-inferiority test on empty inputs")

    c0 = np.asarray([1 if x else 0 for x in baseline_correct], dtype=np.int64)
    c1 = np.asarray([1 if x else 0 for x in trained_correct], dtype=np.int64)
    rng = np.random.default_rng(seed)

    if cluster_ids is None:
        idx_matrix = rng.integers(0, ret.n, size=(n_resamples, ret.n))
        deltas = (c1[idx_matrix].mean(axis=1) - c0[idx_matrix].mean(axis=1)).astype(np.float64)
    else:
        if len(cluster_ids) != ret.n:
            raise ValueError("cluster_ids length mismatch")
        clusters: dict[str, list[int]] = {}
        for i, cid in enumerate(cluster_ids):
            clusters.setdefault(str(cid), []).append(i)
        c0_clusters = np.asarray([int(c0[idxs].sum()) for idxs in clusters.values()], dtype=np.int64)
        c1_clusters = np.asarray([int(c1[idxs].sum()) for idxs in clusters.values()], dtype=np.int64)
        tot_clusters = np.asarray([len(idxs) for idxs in clusters.values()], dtype=np.int64)
        k = len(clusters)
        sampled = rng.integers(0, k, size=(n_resamples, k))
        deltas = (c1_clusters[sampled].sum(axis=1) - c0_clusters[sampled].sum(axis=1)) / tot_clusters[sampled].sum(axis=1)

    two_sided_low = float(np.percentile(deltas, 100.0 * (alpha / 2.0)))
    two_sided_high = float(np.percentile(deltas, 100.0 * (1.0 - alpha / 2.0)))
    one_sided_lower = float(np.percentile(deltas, 100.0 * alpha))
    threshold = -float(margin)
    return {
        "n": ret.n,
        "baseline_acc": float(ret.baseline_acc),
        "trained_acc": float(ret.trained_acc),
        "delta_acc": float(ret.delta_acc),
        "margin": float(margin),
        "non_inferiority_threshold": threshold,
        "alpha": float(alpha),
        "one_sided_lower_bound": one_sided_lower,
        "two_sided_ci_low": two_sided_low,
        "two_sided_ci_high": two_sided_high,
        "non_inferiority_passed": bool(one_sided_lower >= threshold),
        "clustered": cluster_ids is not None,
    }
