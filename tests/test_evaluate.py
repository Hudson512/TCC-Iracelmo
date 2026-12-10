import numpy as np

from src.models.evaluate import bootstrap_ci, confusion, risk_bins, threshold_for_recall


def test_limiar_garante_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500); p = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    t = threshold_for_recall(y, p, 0.8)
    rec = ((p >= t) & (y == 1)).sum() / (y == 1).sum()
    assert rec >= 0.8


def test_matriz_confusao():
    cm = confusion(np.array([1, 1, 0, 0]), np.array([0.9, 0.1, 0.8, 0.2]), 0.5)
    assert cm.values.tolist() == [[1, 1], [1, 1]]


def test_bootstrap_ic_contem_valor():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300); p = np.clip(y * 0.5 + rng.random(300) * 0.5, 0, 1)
    ci = bootstrap_ci(y, p, 0.5, n_boot=200)
    assert (ci.ic95_inf <= ci.valor + 1e-9).all() and (ci.valor <= ci.ic95_sup + 1e-9).all()


def test_faixas_risco_somam_total():
    p = np.array([0.05, 0.3, 0.5, 0.7, 0.95, 1.0]); y = np.array([0, 0, 1, 1, 1, 1])
    b = risk_bins(y, p)
    assert b.n_estudantes.sum() == 6
