"""Hand-calculated tests for 2x2 learning-retention matrix, NA edge cases, McNemar, and bootstrap CIs."""

from __future__ import annotations

import pytest

from finreason_lab.retention import compute_learning_retention, mcnemar_test, paired_bootstrap_ci


def test_learning_retention_hand_calculated_and_zero_denom() -> None:
    # 6 items:
    # C0 = [1, 1, 1, 0, 0, 0]
    # C1 = [1, 1, 0, 1, 0, 0]
    # n11=2, n10=1, n01=1, n00=2 -> base_acc=0.5, trained_acc=0.5, delta=0.0
    # G = 1 / (1+2) = 1/3, R = 2 / (2+1) = 2/3, F = 1/3
    c0 = [True, True, True, False, False, False]
    c1 = [True, True, False, True, False, False]
    m = compute_learning_retention(c0, c1)
    assert (m.n11, m.n10, m.n01, m.n00) == (2, 1, 1, 2)
    assert m.baseline_acc == pytest.approx(0.5)
    assert m.trained_acc == pytest.approx(0.5)
    assert m.delta_acc == pytest.approx(0.0)
    assert m.gain_rate_G == pytest.approx(1.0 / 3.0)
    assert m.retention_rate_R == pytest.approx(2.0 / 3.0)
    assert m.degradation_rate_F == pytest.approx(1.0 / 3.0)

    # Zero denominator for R (all baseline wrong) -> R and F must be None (NA)
    m_no_base = compute_learning_retention([0, 0, 0], [1, 0, 1])
    assert m_no_base.retention_rate_R is None
    assert m_no_base.degradation_rate_F is None
    assert m_no_base.gain_rate_G == pytest.approx(2.0 / 3.0)

    # Zero denominator for G (all baseline right) -> G must be None (NA)
    m_all_base = compute_learning_retention([1, 1], [1, 0])
    assert m_all_base.gain_rate_G is None
    assert m_all_base.retention_rate_R == pytest.approx(0.5)


def test_paired_bootstrap_cluster_and_mcnemar() -> None:
    c0 = [1, 1, 0, 0, 1, 0, 0, 0]
    c1 = [1, 1, 1, 1, 1, 1, 0, 0]
    docs = ["docA", "docA", "docB", "docB", "docC", "docC", "docD", "docD"]

    ci_item = paired_bootstrap_ci(c0, c1, cluster_ids=None, n_resamples=500, seed=42)
    ci_cluster = paired_bootstrap_ci(c0, c1, cluster_ids=docs, n_resamples=500, seed=42)
    assert ci_item["delta_acc"]["ci_low"] <= ci_item["delta_acc"]["mean"] <= ci_item["delta_acc"]["ci_high"]
    assert ci_cluster["retention_rate_R"]["mean"] == pytest.approx(1.0)

    mc = mcnemar_test(n10=0, n01=3)
    assert mc["discordant"] == 3
    assert mc["p_value"] == pytest.approx(0.25)


def test_stratified_paired_bootstrap_avoids_few_cluster_collapse() -> None:
    from finreason_lab.retention import stratified_paired_bootstrap_ci

    # Five strata with mixed outcomes where 5-cluster resampling could collapse when subset deltas are identical
    # Here every subset has delta=0 (Wait: 1 flip each way across strata avoids all-zero cluster mean when stratified)
    c0 = [1, 0, 1, 0] * 5  # 20 items, 5 strata
    c1 = [0, 1, 1, 0] * 5
    strata = [f"s{i // 4}" for i in range(20)]

    # Cluster bootstrap over 5 strata where EVERY cluster has exact delta=0 gives degenerate [0.0, 0.0]!
    ci_cluster = paired_bootstrap_ci(c0, c1, cluster_ids=strata, n_resamples=1000, seed=42)
    assert ci_cluster["delta_acc"]["ci_low"] == pytest.approx(0.0)
    assert ci_cluster["delta_acc"]["ci_high"] == pytest.approx(0.0)

    # Stratified item bootstrap resamples items within each stratum and produces a non-degenerate interval
    ci_strat = stratified_paired_bootstrap_ci(c0, c1, strata_ids=strata, n_resamples=1000, seed=42)
    assert ci_strat["delta_acc"]["ci_low"] < 0.0 < ci_strat["delta_acc"]["ci_high"]
    assert ci_strat["retention_rate_R"]["ci_low"] < ci_strat["retention_rate_R"]["mean"] < ci_strat["retention_rate_R"]["ci_high"]


def test_non_inferiority_bootstrap_margin_and_clustering() -> None:
    from finreason_lab.retention import non_inferiority_bootstrap_test

    # Case 1: Point diff = -0.01 (-1.0pp, within -2.0pp margin), yet high variance -> one-sided 95% lower < -0.02 -> FAILS
    c0_noisy = [1, 0] * 50
    c1_noisy = list(c0_noisy)
    # Turn 10 items off and 9 items on -> delta = -1/100 = -0.01, high discordant noise
    for i in range(0, 20, 2):
        c1_noisy[i] = 0  # -10
    for i in range(1, 19, 2):
        c1_noisy[i] = 1  # +9
    ni_fail = non_inferiority_bootstrap_test(c0_noisy, c1_noisy, margin=0.02, n_resamples=3000, seed=42)
    assert ni_fail["delta_acc"] == pytest.approx(-0.01)
    assert ni_fail["one_sided_lower_bound"] < -0.02
    assert ni_fail["non_inferiority_passed"] is False

    # Case 2: Clear gain (+5.0pp) with clustered documents -> one-sided 95% lower >= -0.02 -> PASSES
    c0_good = [1, 1, 0, 0] * 25
    c1_good = [1, 1, 1, 0] * 25
    docs = [f"doc_{i // 2}" for i in range(100)]
    ni_pass = non_inferiority_bootstrap_test(c0_good, c1_good, margin=0.02, cluster_ids=docs, n_resamples=3000, seed=42)
    assert ni_pass["delta_acc"] == pytest.approx(0.25)
    assert ni_pass["clustered"] is True
    assert ni_pass["one_sided_lower_bound"] >= -0.02
    assert ni_pass["non_inferiority_passed"] is True

