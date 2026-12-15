import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from chp.alignment import align_pair
from chp.config import EstimatorParams
from chp.estimator import fuse, label_from_theta, normalize_theta
from chp.metrics import Ledger, kitagawa, severity_decomposition
from chp.schema import Category, ClaimScore, ResponseScore, Transition
from chp.stats import cluster_robust_proportion, holm, wilson
from chp.validation import delong, misclassification_adjust, project_simplex


def claim(h, halluc=False, verifiable=True, q=None):
    lab = Category.FABRICATION if halluc else (Category.CORRECT if verifiable else Category.UNSUPPORTED)
    return ClaimScore(text="x", s=0.8 if verifiable else 0.3, psi=0.0, b=0.2, theta=(1, 0, 0, 0, 0), q=h if q is None else q,
                      w=0.2, h=h, label=lab, grounded=verifiable, verifiable=verifiable, pi=0, evidence=(0,))


P = EstimatorParams()


def test_fusion_bounds_and_cap():
    rng = np.random.default_rng(0)
    s, x = rng.uniform(0, 1, 500), rng.uniform(0, 1, 500)
    th = rng.dirichlet(np.ones(5), 500)
    f = fuse(s, x, th, P)
    assert (f["h"] >= 0).all() and (f["h"] <= 1).all()
    assert (f["w"] <= P.w_max + 1e-12).all()
    assert np.isclose(fuse(np.array([P.tau]), np.array([0.0]), th[:1], P)["w"][0], P.w_max / 2)
    with pytest.raises(ValueError):
        fuse(s, x, th, P.with_(w_max=0.6))


def test_tie_order():
    assert label_from_theta((0.2, 0.2, 0.2, 0.2, 0.2)) == Category.FABRICATION
    assert label_from_theta((0.4, 0.4, 0.1, 0.05, 0.05)) == Category.UNSUPPORTED
    assert label_from_theta((0.6, 0.1, 0.1, 0.1, 0.1)) == Category.CORRECT
    t = normalize_theta([2, 0, 0, 0, 0])
    assert np.isclose(sum(t), 1) and t[0] == 1
    assert normalize_theta(None, 3)[2] == 1


def _S(n, m, pairs, other=0.1):
    S = np.full((n, m), other)
    for i, j, v in pairs:
        S[i, j] = v
    return S


def test_transition_rules_partition_and_flow():
    src = [claim(0.2), claim(0.8, True), claim(0.9, True), claim(0.3), claim(0.85, True), claim(0.2), claim(0.1), claim(0.5, verifiable=False)]
    tgt = [claim(0.2), claim(0.1), claim(0.6, True), claim(0.9, True), claim(0.4, verifiable=False), claim(0.95, True), claim(0.2)]
    S = _S(len(src), len(tgt), [(0, 0, 0.95), (1, 1, 0.9), (2, 2, 0.9), (3, 3, 0.9), (4, 5, 0.9), (5, 4, 0.9), (6, 0, 0.7)])
    r = align_pair(src, tgt, S, P)
    lab = {f.source: f.label for f in r.fates}
    assert lab[0] == Transition.STABLE
    assert lab[1] == Transition.CORRECTED
    assert lab[2] == Transition.WEAKENED
    assert lab[3] == Transition.OVERCORRECTED
    assert lab[4] == Transition.AMPLIFIED
    assert lab[5] == Transition.UNVERIFIABLE
    assert lab[6] == Transition.MERGED
    assert 7 not in lab
    assert r.partition_ok() and r.flow_balanced()
    assert abs(sum(v for k, v in r.rates().items() if k in {t.value for t in Transition}) - 100) < 1e-9
    assert r.introduced_correct == [6]


def test_deletion_split():
    src = [claim(0.2), claim(0.9, True)]
    tgt = [claim(0.2)]
    r = align_pair(src, tgt, _S(2, 1, [], other=0.1), P)
    assert {f.label for f in r.fates} == {Transition.DELETED_CORRECT, Transition.DELETED_HALLUC}
    led = Ledger.of([r])
    assert led.NFB == pytest.approx(0.0)


def test_proposition_dilution_and_deletion():
    rs = ResponseScore("c", 1, [claim(0.2), claim(0.9, True), claim(0.4)])
    H = rs.H
    rm = ResponseScore("c", 2, [claim(0.2), claim(0.4)])
    add = ResponseScore("c", 2, rs.claims + [claim(0.05)])
    assert rm.H < H and add.H < H
    np.eye(3, 2) * 0.99
    r = align_pair(rs.claims, rm.claims, np.array([[0.99, 0.1], [0.1, 0.1], [0.1, 0.99]]), P)
    assert Transition.CORRECTED not in {f.label for f in r.fates}


def test_kitagawa_exact():
    rng = np.random.default_rng(1)
    for _ in range(100):
        c0, a0, c1, a1 = rng.uniform(0.5, 1, 4)
        k = kitagawa(c0, a0, c1, a1)
        assert abs(k["residual"]) < 1e-12


def test_severity_decomposition_exact():
    p0 = {"pi": 0.093, "h_H": 0.75, "h_C": 0.3884}
    p1 = {"pi": 0.086, "h_H": 0.70, "h_C": 0.2317}
    d = severity_decomposition(p0, p1)
    assert abs(d["residual"]) < 1e-12
    assert d["share_correct_severity"] > 0.9


def test_delong_matches_auc_and_detects_difference():
    rng = np.random.default_rng(2)
    y = rng.random(600) < 0.3
    a = y * 1.2 + rng.normal(0, 1, 600)
    b = y * 0.3 + rng.normal(0, 1, 600)
    d = delong(y, a, b)
    assert np.isclose(d["auc"][0], roc_auc_score(y, a)) and np.isclose(d["auc"][1], roc_auc_score(y, b))
    assert d["p"] < 1e-6
    d2 = delong(y, a, a + rng.normal(0, 1e-3, 600))
    assert d2["p"] > 0.05


def test_simplex_and_misclassification():
    v = project_simplex(np.array([0.5, 0.7, -0.2]))
    assert np.isclose(v.sum(), 1) and (v >= 0).all()
    M = np.array([[0.9, 0.1, 0.0], [0.2, 0.75, 0.05], [0.0, 0.1, 0.9]])
    true = np.array([0.7, 0.2, 0.1])
    obs = M.T @ true
    assert np.allclose(misclassification_adjust(obs, M), true, atol=1e-9)


def test_stats_helpers():
    lo, hi = wilson(18, 100)
    assert (round(100 * lo, 1), round(100 * hi, 1)) == (11.7, 26.7)
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    y = (np.random.default_rng(3).random(100) < 0.18).astype(float)
    r = cluster_robust_proportion(y, np.repeat(np.arange(50), 2))
    assert r["lo"] < y.mean() < r["hi"] and r["G"] == 50
