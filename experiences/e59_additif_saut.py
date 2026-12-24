"""E59 — Clé-livre en modèle ADDITIF avec saut de clé sur collision (« retirage » probabiliste) : détecteur tolérant.

Pourquoi (lacune repérée en lisant deux projets publics de 2026, cités dans RAPPORT §33). Le déficit de doublets
s'explique aussi par un modèle additif c_i = σ(p_i) + τ(k_j) (mod 29) où, si c_i = c_{i−1}, le chiffreur passe à la
lettre de clé suivante avec une probabilité q ≈ 0,81 (sinon il garde le doublet). Sur le seul chiffré, ce modèle est
indiscernable du modèle « en chaîne » (même empreinte : Δc uniforme sur 1..28, doublets ≈ 1/151, sans fuite du clair
puisque c reste uniforme). E10b n'excluait la clé-livre additive QUE par le déficit de doublets, que ce retirage
reproduit. Or tous nos détecteurs tolérants (E43, E52, E53-E57) travaillent sur u = Δc (modèle en chaîne) et ne
tolèrent que ≈ 0,2 % d'insertions/suppressions : avec une clé-livre, le retirage fait SAUTER une lettre de clé environ
une fois sur 36 (≈ 2,8 %), et seulement en avant.

Détecteur. Série c (29 valeurs) ; fenêtres de W runes sur le LP concaténé ; score de fenêtre s_j(o) d'E43
(coïncidences « même lettre de clé et même c », moins l'attendu, IMPORTÉ) ; programmation dynamique sur l'état
o = position dans la clé − t, avec une dérive par fenêtre d ∈ [−2, +6] (saut en avant attendu ≈ W/36 par fenêtre).
Statistique : score du meilleur chemin, standardisé contre le même détecteur appliqué à des chiffrés de bruit de même
structure (ou contre un faux LP chiffré avec un AUTRE livre).
Mode témoin (aucun regard au LP) :
  python3 -m experiences.e59_additif_saut temoin
"""
import sys
import time

import numpy as np

import experiences.e43_cle_livre_tolerante as E
from experiences.e17_cle_livre_regroupee import fetch
from lp import corpus as C
from lp.gematria import N

RNG = np.random.default_rng(59)
E.RNG = RNG
W = 50
DMIN, DMAX = -2, 6
COUT = {d: (0.0 if 0 <= d <= 3 else 1.0 if d > 3 else 1.5) for d in range(DMIN, DMAX + 1)}
Q = 0.81
ORDRE = ['p0-2', 'p3-7', 'p8-14', 'p15-22', 'p23-26', 'p27-32', 'p33-39', 'p40-53', 'p54-55']
SECS = {s.name: np.asarray(s.runes) for s in C.unsolved()}
NTOT = sum(SECS[n].size for n in ORDRE)


def log(*a):
    print(*a, flush=True)


def chiffre_additif(p, key, q=Q, rate=0.002):
    """c_i = σ(p_i) + τ(k_j) ; si c_i = c_{i−1}, avec proba q, j avance d'un cran et on rechiffre (une fois).
    Clé avec erreurs d'édition au taux `rate`. Renvoie (c, nombre de lettres de clé consommées)."""
    sigma, tau = RNG.permutation(N), RNG.permutation(N)
    k = E.indels(key, rate)
    c = np.empty(p.size, dtype=np.int64)
    j = 0
    for i in range(p.size):
        x = (sigma[p[i]] + tau[k[j]]) % N
        if i and x == c[i - 1] and RNG.random() < q:
            j += 1
            x = (sigma[p[i]] + tau[k[j]]) % N
        c[i] = x
        j += 1
    return c, j


def bruit_additif(n):
    """Chiffré de même empreinte sans clé : c uniforme, doublets gardés avec proba 1 − q."""
    c = np.empty(n, dtype=np.int64)
    c[0] = RNG.integers(N)
    for i in range(1, n):
        x = RNG.integers(N)
        if x == c[i - 1] and RNG.random() < Q:
            x = RNG.integers(N)
        c[i] = x
    return c


def scores(c, cle):
    n = c.size
    wins = [(a, min(a + W, n)) for a in range(0, n - W // 2, W)]
    valid = np.ones(n, bool)
    f = np.bincount(c, minlength=N) / n
    p = float((f ** 2).sum())
    L = cle.k.size - n - 8 * n // 36 - 50          # marge pour la dérive en avant (≈ n/36 sauts)
    if L < 100:
        return None
    return E.window_scores(c, valid, cle, wins, L, p)


def dp(S):
    """Meilleur chemin : V_j(o) = S_j(o) + max_d [V_{j−1}(o − d) − coût(d)]. Renvoie max_o V_J et l'état final."""
    J, L = S.shape
    V = S[0].astype(np.float64).copy()
    for j in range(1, J):
        best = np.full(L, -1e18)
        for d, cost in COUT.items():
            sh = np.full(L, -1e18)
            if d >= 0:
                sh[d:] = V[:L - d] if d else V
            else:
                sh[:L + d] = V[-d:]
            np.maximum(best, sh - cost, out=best)
        V = S[j] + best
    o = int(np.argmax(V))
    return float(V[o]), o


def stat(c, cle):
    S = scores(c, cle)
    if S is None:
        return None
    return dp(S)


def temoin():
    em = E.translits(fetch(2944))['LP']       # Emerson, comme E43/E52
    t0 = time.time()
    cle = E.Cle(em)
    log(f'E59 témoin : W={W}, dérive {DMIN}..{DMAX}, q={Q}, clé Emerson ({em.size} lettres), LP de {NTOT} runes')
    nul = []
    for r in range(6):
        v, _ = stat(bruit_additif(NTOT), cle)
        nul.append(v)
        log(f'  bruit {r} : score {v:.1f}  [{time.time() - t0:.0f} s]')
    m, s = np.mean(nul), np.std(nul)
    for r in range(4):
        st = int(RNG.integers(1000, em.size - 2 * NTOT))
        p = E.plaintext(NTOT)
        c, used = chiffre_additif(p, em[st:st + 2 * NTOT])
        dbl = np.mean(c[1:] == c[:-1])
        v, o = stat(c, cle)
        log(f'  vraie clé {r} : doublets {dbl:.4f}, lettres de clé {used}, score {v:.1f}, z {(v - m) / s:.1f}, '
            f'état final {o} (vrai ≈ {st + used - NTOT})  [{time.time() - t0:.0f} s]')
    # rigide (sans dérive) pour comparaison : même score, coût infini hors d = 0
    log(f'nul : moyenne {m:.1f}, écart-type {s:.1f}')


if __name__ == '__main__':
    if sys.argv[1] == 'temoin':
        temoin()
