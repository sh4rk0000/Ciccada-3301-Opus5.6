"""E64 : versions rapides et exactement équivalentes d'E60.analyse et E61.analyse, pour le pipeline E62.

Les anciennes versions repassaient sur toute la clé (longueur N) pour chaque lettre ou événement : indicatrice
booléenne, densité locale (somme cumulée), histogramme de longueur L. Ici on part directement des positions triées
de chaque lettre ou événement :
  - la densité λ(i) n'est évaluée qu'aux indices utiles, par recherche dichotomique dans les positions ;
  - les comptes m(o) sont faits de façon creuse, par tri des différences.
Les valeurs flottantes sont identiques, avec le même ordre de sommation. On le vérifie par `python3 -m
experiences.e64_doublets_rapide verif`, qui compare les sorties aux anciennes versions sur des livres réels.
"""
import sys

import numpy as np
from scipy.stats import poisson

import experiences.e60_doublets_lettre_rare as E60

HW, NTOT, LONGUES, STARTS, SECS = E60.HW, E60.NTOT, E60.LONGUES, E60.STARTS, E60.SECS
SEC_D = None


def _lam(kpos, N, plancher, idx):
    a = np.maximum(0, idx - HW)
    b = np.minimum(N, idx + HW + 1)
    cnt = (np.searchsorted(kpos, b) - np.searchsorted(kpos, a)).astype(np.float64)
    return np.maximum(cnt / (b - a), plancher)


def meilleur(dpos, dsize, kpos, N, plancher):
    L = N - dsize + 1
    if dpos.size == 0 or L <= 0:
        return 0, 0, 0.0
    diff = (kpos[None, :] - dpos[:, None]).ravel()
    diff = diff[(diff >= 0) & (diff < L)]
    if diff.size == 0:
        return 0, 0, 0.0
    diff.sort()
    debut = np.flatnonzero(np.r_[True, diff[1:] != diff[:-1]])
    vals = diff[debut]
    cnts = np.diff(np.r_[debut, diff.size])
    sel = cnts >= 2
    if not sel.any():
        return 1, int(vals[0]), 0.0
    cand, mc = vals[sel], cnts[sel]
    e = np.maximum(_lam(kpos, N, plancher, cand[:, None] + dpos[None, :]).sum(axis=1), 1e-6)
    lp = poisson.logsf(mc - 1, e) / np.log(10)
    j = int(np.argmin(lp))
    return int(mc[j]), int(cand[j]), float(min(0.0, lp[j] + np.log10(L)))


def _sections(D):
    out = [(np.flatnonzero(D), D.size, 0)]
    for i in LONGUES:
        d = D[STARTS[i]:STARTS[i] + SECS[i].size]
        out.append((np.flatnonzero(d), d.size, int(STARTS[i])))
    return out


def _evalue(D, kpos, N):
    plancher = (kpos.size / N) / 4
    s = _sections(D)
    cont = meilleur(s[0][0], s[0][1], kpos, N, plancher)
    secs = []
    for dpos, dsize, st in s[1:]:
        m, o, p = meilleur(dpos, dsize, kpos, N, plancher)
        secs.append((m, o - st, p))
    return cont, secs


def _groupes(codes, nb):
    """Positions triées de chaque valeur de codes (codes < 0 ignorés)."""
    ordre = np.argsort(codes, kind='stable')
    tri = codes[ordre]
    bornes = np.searchsorted(tri, np.arange(nb + 1))
    return [ordre[bornes[v]:bornes[v + 1]] for v in range(nb)]


def analyse_e60(D, k):
    out = []
    N = k.size
    f_all = np.bincount(k, minlength=29) / N
    if N < NTOT + 10:
        return out
    pos = _groupes(k, 29)
    for l in range(29):
        f = f_all[l]
        if not (E60.FMIN <= f <= E60.FMAX):
            continue
        cont, secs = _evalue(D, pos[l], N)
        out.append((l, f, cont, secs))
    return out


def analyse_e61(D, k):
    import experiences.e61_doublets_evenement_cle as E61
    from lp.gematria import RUNES
    N = k.size
    prev = np.r_[-1, k[:-1]]
    big = prev * 29 + k
    big[0] = -1
    cnt = np.bincount(big[1:], minlength=29 * 29) / (N - 1)
    pos = _groupes(big, 29 * 29)
    ev = []
    for b in np.where((cnt >= E61.FMIN) & (cnt <= E61.FMAX))[0]:
        a, c = divmod(int(b), 29)
        ev.append((f'bigramme {RUNES[a]}{RUNES[c]}', pos[b]))
    dbl = (k == prev)
    dpos_all = np.flatnonzero(dbl)
    if E61.FMIN <= dbl.mean() <= 0.2:
        ev.append(('lettre doublée (toutes)', dpos_all))
    kd = k[dpos_all]
    for l in range(29):
        p = dpos_all[kd == l]
        if p.size / N >= E61.FMIN:
            ev.append((f'lettre doublée {RUNES[l]}', p))
    res = []
    for nom, p in ev:
        cont, secs = _evalue(D, p, N)
        res.append((nom, float(p.size / N), cont, secs))
    return res


if __name__ == '__main__' and sys.argv[1:2] == ['verif']:
    import time, glob
    import experiences.e61_doublets_evenement_cle as E61
    from experiences.e43_cle_livre_tolerante import translits
    fichiers = sys.argv[2:]
    t_old = t_new = 0.0
    for f in fichiers:
        tr = translits(open(f, encoding='utf-8', errors='ignore').read())
        for t in ('LP', 'LATIN26', 'TH_NG'):
            k = tr[t].astype(np.int64)
            t0 = time.time(); a60 = E60.analyse(E60.D_LP, k); a61 = E61.analyse(E60.D_LP, k); t_old += time.time() - t0
            t0 = time.time(); b60 = analyse_e60(E60.D_LP, k); b61 = analyse_e61(E60.D_LP, k); t_new += time.time() - t0
            ok = (a60 == b60) and (a61 == b61)
            print(f.split('/')[-1][:30], t, k.size, 'IDENTIQUE' if ok else 'DIFFÉRENT', flush=True)
            if not ok:
                for x, y in zip(a60 + a61, b60 + b61):
                    if x != y:
                        print('  ancien', x, '\n  nouveau', y); break
    print(f'ancien {t_old:.1f} s, nouveau {t_new:.1f} s, gain ×{t_old / max(t_new, 1e-9):.1f}')
