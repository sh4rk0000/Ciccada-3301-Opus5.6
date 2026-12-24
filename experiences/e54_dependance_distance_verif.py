"""Vérification sceptique d'E54 (dépendance u_i / u_{i+L}, autoclé sur le clair en chaîne).

Réimplémentation INDÉPENDANTE de la statistique (boucle par section, pas de concaténation avec « DUMP »),
graine différente (5454). Protocole de vérification fixé AVANT de recharger le LP :
  * même famille que E54 : χ² 28×28 intra-section, systèmes brut et compressé, L = 1..3000, N_L ≥ 200 ;
  * nul : permutation des u valides à l'intérieur de chaque section ; standardisation échangeable ; max-T ;
  * α = 0,05 ; B = 100 pour les témoins, B = 200 pour le LP ;
  * témoins positifs supplémentaires (trous de puissance d'E54) : autoclé pure L = 60 (meilleur L du LP),
    L = 1000, L = 1500 ; un témoin négatif (clé uniforme) ;
  * critère « détecté » = p_maxT ≤ 0,05 ; « localisé » = argmax au vrai L ;
  * contrôles complémentaires sur le LP : (a) famille restreinte L ≤ 500 (descriptif), (b) z au L = 60 dans les
    deux systèmes, (c) sections une à une au L = 60 (descriptif).
Un seul processus, numpy mono-fil.
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import time  # noqa: E402

import numpy as np  # noqa: E402

from lp import corpus as C  # noqa: E402

RNG = np.random.default_rng(5454)
LMAX, NMIN, ALPHA, M, INV = 3000, 200, 0.05, 28, 28
LONG = [729, 1145, 1729, 1903, 1021, 1433, 1680, 3008, 308]


def u_de_c(secs):
    out = []
    for s in secs:
        c = np.asarray(s, dtype=np.int64)
        d = np.diff(c) % 29
        u = np.concatenate([[INV], np.where(d == 0, INV, d - 1)])
        out.append(u)
    return out


def comptes(us, compresse):
    """Tables 28×28 pour chaque L, cumulées sur les sections (boucle par section)."""
    cnt = np.zeros((LMAX, M * M + 1), dtype=np.int64)
    for u in us:
        v = u[u != INV] if compresse else u
        n = len(v)
        for L in range(1, min(LMAX, n - 1) + 1):
            a, b = v[:-L], v[L:]
            ok = (a != INV) & (b != INV)
            code = np.where(ok, a * M + b, M * M)
            cnt[L - 1] += np.bincount(code, minlength=M * M + 1)
    return cnt[:, :M * M].reshape(LMAX, M, M).astype(float)


def chi2(cnt):
    N = cnt.sum((1, 2))
    r, c = cnt.sum(2), cnt.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        e = r[:, :, None] * c[:, None, :] / N[:, None, None]
        x = np.where(e > 0, (cnt - e) ** 2 / np.where(e > 0, e, 1), 0).sum((1, 2))
    return x, N


def scan(us):
    res = [chi2(comptes(us, s)) for s in (False, True)]
    return np.concatenate([x for x, _ in res]), np.concatenate([N for _, N in res])


def perm(us):
    out = []
    for u in us:
        v = u.copy()
        m = v != INV
        v[m] = RNG.permutation(v[m])
        out.append(v)
    return out


def analyse(us, B, titre, vrai=None, restr=None):
    t0 = time.time()
    T, N = scan(us)
    ok = N >= NMIN
    nul = np.array([scan(perm(us))[0] for _ in range(B)])
    tout = np.vstack([T[None], nul])
    mu, sd = tout.mean(0), tout.std(0, ddof=1)
    sd[sd == 0] = np.inf
    z = np.where(ok, (T - mu) / sd, -np.inf)
    zn = np.where(ok[None], (nul - mu) / sd, -np.inf)
    k = int(np.argmax(z))
    p = (1 + int((zn.max(1) >= z[k]).sum())) / (B + 1)
    seuil = float(np.quantile(zn.max(1), 0.95))
    sysk = ('brut', 'compresse')[k // LMAX]
    Lk = k % LMAX + 1
    print(f'\n--- {titre}\n    {int(ok.sum())} tests, B = {B}, seuil 5 % z > {seuil:.2f} ; '
          f'z max = {z[k]:.2f} à L = {Lk} ({sysk}), p_maxT = {p:.4f}')
    if vrai is not None:
        print(f'    z au vrai L = {vrai} : brut {z[vrai - 1]:.2f}, compressé {z[LMAX + vrai - 1]:.2f} ; '
              f'{"DÉTECTÉ" if p <= ALPHA else "NON DÉTECTÉ"}, {"localisé" if Lk == vrai else "non localisé"}')
    if restr is not None:
        idx = np.r_[0:restr, LMAX:LMAX + restr]
        kr = idx[int(np.argmax(z[idx]))]
        pr = (1 + int((zn[:, idx].max(1) >= z[kr]).sum())) / (B + 1)
        print(f'    famille restreinte L ≤ {restr} : z max = {z[kr]:.2f} à L = {kr % LMAX + 1} '
              f'({("brut", "compresse")[kr // LMAX]}), p_maxT = {pr:.4f}')
    print(f'    [{time.time() - t0:.0f} s]')
    return dict(z=z, p=p, T=T, N=N)


_REF = None


def clair(n):
    global _REF
    if _REF is None:
        _REF = C.reference_english_words()
    s = int(RNG.integers(len(_REF) - n))
    out = []
    for w in _REF[s:]:
        out.extend(w)
        if len(out) >= n:
            break
    return np.array(out[:n])


def faux(L=None):
    n = sum(LONG)
    p = clair(n + 5)
    sig, tau = RNG.permutation(29) % M, RNG.permutation(29) % M
    c = np.zeros(n, dtype=np.int64)
    c[0] = RNG.integers(29)
    for i in range(1, n):
        if RNG.random() < 1 / 151:
            c[i] = c[i - 1]
            continue
        if L is None:
            u = int(RNG.integers(M))
        else:
            u = (sig[p[i]] + (tau[p[i - L]] if i >= L else int(RNG.integers(M)))) % M
        c[i] = (c[i - 1] + 1 + u) % 29
    out, k = [], 0
    for ln in LONG:
        out.append(c[k:k + ln])
        k += ln
    return out


def main():
    t0 = time.time()
    print('Vérification sceptique E54 — réimplémentation indépendante, graine 5454')
    for L in (60, 1000, 1500):
        analyse(u_de_c(faux(L)), 100, f'TÉMOIN POSITIF autoclé pure L = {L}', vrai=L)
    analyse(u_de_c(faux(None)), 100, 'TÉMOIN NÉGATIF clé uniforme', restr=500)
    print(f'[total {time.time() - t0:.0f} s]')

    lp = [s.runes for s in C.unsolved()]
    assert [len(s) for s in lp] == LONG
    us = u_de_c(lp)
    print(f'\nLP : {sum(LONG)} runes, {sum(int((u != INV).sum()) for u in us)} u valides, '
          f'doublets = {sum(int((np.diff(np.asarray(s)) % 29 == 0).sum()) for s in lp)}')
    r = analyse(us, 200, 'LIBER PRIMUS', restr=500)
    print(f'    χ²(L=60) brut = {r["T"][59]:.1f} (N={int(r["N"][59])}, z={r["z"][59]:.2f}) ; '
          f'compressé = {r["T"][LMAX + 59]:.1f} (N={int(r["N"][LMAX + 59])}, z={r["z"][LMAX + 59]:.2f})')
    print('    L = 60 compressé, section par section (χ², N, df indicatif 729) :')
    for k, u in enumerate(us):
        x, N = chi2(comptes([u], True))
        print(f'      section {k}: χ² = {x[59]:7.1f}  N = {int(N[59])}')
    print(f'\nDurée totale : {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
