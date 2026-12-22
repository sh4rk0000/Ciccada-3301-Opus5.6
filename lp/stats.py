"""Statistiques de base (toutes normalisées : 1.0 = texte aléatoire uniforme)."""
import numpy as np

from .gematria import N


def ioc(seq, m=N):
    """Indice de coïncidence normalisé : m * Σ n_k(n_k-1) / (n(n-1)).  Aléatoire ≈ 1, anglais en runes ≈ 1.7-1.8."""
    a = np.asarray(seq)
    n = a.size
    if n < 2:
        return float('nan')
    cnt = np.bincount(a, minlength=m).astype(float)
    return float(m * (cnt * (cnt - 1)).sum() / (n * (n - 1)))


def ioc_rows(mat, m):
    """IoC de chaque ligne d'une matrice d'entiers dans [0, m) (vectorisé)."""
    mat = np.asarray(mat)
    n = mat.shape[1]
    onehot = np.zeros((mat.shape[0], m))
    for k in range(m):
        onehot[:, k] = (mat == k).sum(axis=1)
    return m * (onehot * (onehot - 1)).sum(axis=1) / (n * (n - 1))


def doublets(seq):
    a = np.asarray(seq)
    return int((a[1:] == a[:-1]).sum())


def periodic_ioc(seq, period, m=N):
    a = np.asarray(seq)
    vals = [ioc(a[r::period], m) for r in range(period) if a[r::period].size > 1]
    return float(np.mean(vals))


def binom_z(k, n, p):
    return (k - n * p) / np.sqrt(n * p * (1 - p))
