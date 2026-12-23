"""E32 — Rétroaction du chiffré à distance L : c_i = σ_{c_{i-L}}(p_i).

Hypothèse : la substitution appliquée à la rune i est choisie par UNE rune chiffrée lointaine (lag L), ou par un
couple de runes chiffrées (lags L1 < L2). E7 n'avait testé que le contexte des m ≤ 3 runes immédiatement
précédentes. Variante « chaîne » : l'incrément Δc_i = c_i − c_{i−1} (donc u = Δc − 1) est la substitution du clair,
choisie par la rune (ou l'incrément) à distance L.

Statistique, indépendante de la table σ (quelconque, secrète) : à contexte fixé, la cible (c_i ou Δc_i) est une
substitution monoalphabétique de l'anglais ; deux positions de même contexte coïncident avec probabilité ≈ 0,066
au lieu de ≈ 0,035. On compte T = Σ_groupes Σ_x C(N_gx, 2) et on le compare à son espérance sous l'indépendance,
avec la variance multinomiale exacte : Var = C(n,2) q2 (1 − q2) + 6 C(n,3) (q3 − q2²).
Correction des doublets (comme E7) : quand le contexte contient c_{i−1} et la cible est c_i, la loi de la ligne
a est h_a(x) = d si x = a, (1 − d) f_x / (1 − f_a) sinon (d = taux de doublets observé).

Familles de tests (corrigées par Bonferroni, chacune à 5 %) :
  A. lag unique L = 1..3000, 4 variantes (cible c ou Δc) × (contexte c ou Δc), 2 modes : intra-section
     (i et i − L dans la même section) et flux continu (le livre comme un seul flux) ; 24 000 tests ;
  B. couples (L1, L2), 1 ≤ L1 < L2 ≤ 200, 3 variantes (c|c,c), (Δc|c,c), (Δc|Δc,Δc), intra-section ; 59 700 tests.
Témoins positifs : faux chiffrés construits sur de l'anglais (Guerre et Paix en runes), même découpage en sections
que le LP, tables σ aléatoires, pour plusieurs L et couples. Témoins négatifs : runes aléatoires et chaîne aléatoire
à doublets rares (1/151).
Vérification : les meilleurs candidats du LP sont recalculés séparément sur la première et la seconde moitié de
chaque section (données disjointes).
"""
import time

import numpy as np
from scipy.stats import norm

from lp import corpus as C
from lp.gematria import N

RNG = np.random.default_rng(3301)
LMAX = 3000
L2MAX = 200
VARIANTES_A = [('c', 'c'), ('d', 'c'), ('c', 'd'), ('d', 'd')]   # (cible, contexte) ; d = Δc
VARIANTES_B = [('c', 'c'), ('d', 'c'), ('d', 'd')]


# ---------------------------------------------------------------- préparation des flux
class Flux:
    """Le chiffré concaténé, l'incrément Δc (intra-section) et l'identifiant de section."""

    def __init__(self, sections):
        self.c = np.concatenate([np.asarray(s, dtype=np.int64) for s in sections])
        self.sec = np.concatenate([np.full(len(s), k) for k, s in enumerate(sections)])
        self.d = np.zeros_like(self.c)
        self.d[1:] = (self.c[1:] - self.c[:-1]) % N
        # Δc n'est défini qu'à l'intérieur d'une section (en mode flux continu, on le prolonge quand même)
        self.d_ok = np.ones(len(self.c), bool)
        self.d_ok[0] = False
        self.d_ok_intra = self.d_ok.copy()
        self.d_ok_intra[1:] &= self.sec[1:] == self.sec[:-1]
        self.f = np.bincount(self.c, minlength=N) / len(self.c)
        same = self.sec[1:] == self.sec[:-1]
        self.dbl = float(((self.c[1:] == self.c[:-1]) & same).sum() / same.sum())
        # lois de ligne corrigées des doublets (cible c, contexte contenant c_{i-1} = a)
        h = np.empty((N, N))
        for a in range(N):
            h[a] = (1 - self.dbl) * self.f / (1 - self.f[a])
            h[a, a] = self.dbl
        self.h = h
        self.hq2 = (h ** 2).sum(1)
        self.hq3 = (h ** 3).sum(1)

    def arr(self, nom):
        return self.c if nom == 'c' else self.d


def stat_groupes(ctx, tgt, ngroupes, q2g=None, q3g=None):
    """T observé, espérance et variance (somme sur les groupes indépendants)."""
    cnt = np.bincount(ctx * N + tgt, minlength=ngroupes * N).reshape(ngroupes, N)
    n = cnt.sum(1).astype(float)
    T = float((cnt * (cnt - 1) // 2).sum())
    if q2g is None:
        # loi commune de la cible sur les positions retenues, marges FIXÉES (tirage sans remise) :
        # P(deux positions distinctes ont la même cible) = Σ m_x (m_x − 1) / (n (n − 1)).
        # (Avec Σ g², l'attendu est légèrement trop haut et les z sont biaisés d'environ −0,6.)
        m = np.bincount(tgt, minlength=N).astype(float)
        nt = m.sum()
        q2 = (m * (m - 1)).sum() / (nt * (nt - 1))
        q3 = (m * (m - 1) * (m - 2)).sum() / (nt * (nt - 1) * (nt - 2))
        q2g = np.full(ngroupes, q2)
        q3g = np.full(ngroupes, q3)
    c2 = n * (n - 1) / 2
    c3 = n * (n - 1) * (n - 2) / 6
    E = float((c2 * q2g).sum())
    V = float((c2 * q2g * (1 - q2g) + 6 * c3 * (q3g - q2g ** 2)).sum())
    return T, E, V


def z_lag(F, L, cible, contexte, intra=True, masque=None):
    """z du test « même rune (ou incrément) à la distance L ⇒ même cible »."""
    n = len(F.c)
    i = np.arange(L, n)
    ok = np.ones(len(i), bool)
    if intra:
        ok &= F.sec[i] == F.sec[i - L]
    dok = F.d_ok_intra if intra else F.d_ok
    if cible == 'd':
        ok &= dok[i]
    if contexte == 'd':
        ok &= dok[i - L]
    if masque is not None:
        ok &= masque[i] & masque[i - L]
    i = i[ok]
    if len(i) < 60:
        return np.nan
    ctx = F.arr(contexte)[i - L]
    tgt = F.arr(cible)[i]
    if L == 1 and cible == 'c' and contexte == 'c':
        T, E, V = stat_groupes(ctx, tgt, N, F.hq2, F.hq3)
    else:
        T, E, V = stat_groupes(ctx, tgt, N)
    return (T - E) / np.sqrt(V)


def z_couple(F, L1, L2, cible, contexte, masque=None):
    """z du test à deux lags (contexte = couple (x_{i-L1}, x_{i-L2})), intra-section."""
    n = len(F.c)
    i = np.arange(L2, n)
    ok = (F.sec[i] == F.sec[i - L2])
    if cible == 'd':
        ok &= F.d_ok_intra[i]
    if contexte == 'd':
        ok &= F.d_ok_intra[i - L2] & F.d_ok_intra[i - L1]
    if masque is not None:
        ok &= masque[i] & masque[i - L1] & masque[i - L2]
    i = i[ok]
    if len(i) < 60:
        return np.nan
    x = F.arr(contexte)
    a, b = x[i - L1], x[i - L2]
    tgt = F.arr(cible)[i]
    if L1 == 1 and cible == 'c' and contexte == 'c':
        # on ordonne les groupes par (a, b) : la loi de ligne dépend de a = c_{i-1}
        ctx = a * N + b
        q2 = np.repeat(F.hq2, N)
        q3 = np.repeat(F.hq3, N)
        T, E, V = stat_groupes(ctx, tgt, N * N, q2, q3)
    else:
        T, E, V = stat_groupes(a * N + b, tgt, N * N)
    return (T - E) / np.sqrt(V)


# ---------------------------------------------------------------- balayages
def balayage_A(F, lags=None):
    lags = np.arange(1, LMAX + 1) if lags is None else np.asarray(lags)
    res = {}
    for intra in (True, False):
        for (cb, cx) in VARIANTES_A:
            res[(intra, cb, cx)] = np.array([z_lag(F, L, cb, cx, intra) for L in lags])
    return lags, res


def couples():
    return [(l1, l2) for l2 in range(2, L2MAX + 1) for l1 in range(1, l2)]


def balayage_B(F, liste=None):
    liste = couples() if liste is None else liste
    res = {}
    for (cb, cx) in VARIANTES_B:
        res[(cb, cx)] = np.array([z_couple(F, l1, l2, cb, cx) for (l1, l2) in liste])
    return liste, res


# ---------------------------------------------------------------- faux chiffrés
LONGUEURS = None


def clair_anglais(n):
    ref = C.reference_english_words()
    start = int(RNG.integers(len(ref) - n))
    out = []
    for w in ref[start:]:
        out.extend(w)
        if len(out) >= n:
            break
    return np.array(out[:n], dtype=np.int64)


def decoupe(flux):
    out, k = [], 0
    for L in LONGUEURS:
        out.append(list(flux[k:k + L]))
        k += L
    return out


def faux_lag(L, chaine=False, L2=None):
    """c_i = σ_{c_{i-L}}(p_i) (ou σ_{c_{i-L1}, c_{i-L2}}), ou en chaîne : c_i = c_{i-1} + 1 + τ(p_i) mod 28.

    La clé court sur tout le livre (flux continu) : le test intra-section ne perd que les paires à cheval."""
    n = sum(LONGUEURS)
    p = clair_anglais(n)
    nctx = N * N if L2 else N
    tables = np.array([RNG.permutation(N) for _ in range(nctx)])
    lmax = L2 if L2 else L
    c = np.zeros(n, dtype=np.int64)
    c[:lmax] = RNG.integers(0, N, lmax)
    for i in range(lmax, n):
        k = c[i - L] * N + c[i - L2] if L2 else c[i - L]
        s = tables[k][p[i]]
        if chaine:
            c[i] = (c[i - 1] + 1 + s % 28) % N
        else:
            c[i] = s
    return decoupe(c)


def faux_aleatoire(chaine=False):
    n = sum(LONGUEURS)
    if not chaine:
        return decoupe(RNG.integers(0, N, n))
    c = np.zeros(n, dtype=np.int64)
    c[0] = RNG.integers(N)
    for i in range(1, n):
        c[i] = c[i - 1] if RNG.random() < 1 / 151 else (c[i - 1] + RNG.integers(1, N)) % N
    return decoupe(c)


# ---------------------------------------------------------------- rapports
def seuil(ntests, alpha=0.05):
    return norm.isf(alpha / ntests)  # unilatéral (seul l'excès de coïncidences est attendu)


def resume_A(lags, res, titre, top=3):
    print(f'\n--- {titre}')
    ntest = sum(np.isfinite(v).sum() for v in res.values())
    s = seuil(ntest)
    print(f'    {ntest} tests, seuil de Bonferroni (5 %, unilatéral) z > {s:.2f}')
    print(f"    {'mode':7s} {'cible|ctx':9s} {'z max':>7s} {'à L':>6s} {'z min':>7s} {'moy':>6s} {'é.-t.':>6s} {'> seuil':>7s}")
    meilleurs = []
    for (intra, cb, cx), z in res.items():
        zz = np.where(np.isfinite(z), z, -np.inf)
        k = int(np.argmax(zz))
        fin = z[np.isfinite(z)]
        print(f"    {'intra' if intra else 'continu':7s} {cb + '|' + cx:9s} {z[k]:7.2f} {lags[k]:6d} {fin.min():7.2f} "
              f"{fin.mean():6.2f} {fin.std():6.2f} {int((fin > s).sum()):7d}")
        for kk in np.argsort(-zz)[:top]:
            meilleurs.append((float(z[kk]), int(lags[kk]), intra, cb, cx))
    return sorted(meilleurs, reverse=True), s


def resume_B(liste, res, titre, top=3):
    print(f'\n--- {titre}')
    ntest = sum(np.isfinite(v).sum() for v in res.values())
    s = seuil(ntest)
    print(f'    {ntest} tests, seuil de Bonferroni (5 %, unilatéral) z > {s:.2f}')
    print(f"    {'cible|ctx':10s} {'z max':>7s} {'à (L1,L2)':>11s} {'moy':>6s} {'é.-t.':>6s} {'> seuil':>7s}")
    meilleurs = []
    for (cb, cx), z in res.items():
        zz = np.where(np.isfinite(z), z, -np.inf)
        k = int(np.argmax(zz))
        fin = z[np.isfinite(z)]
        print(f"    {cb + '|' + cx + ',' + cx:10s} {z[k]:7.2f} {str(liste[k]):>11s} {fin.mean():6.2f} {fin.std():6.2f} "
              f"{int((fin > s).sum()):7d}")
        for kk in np.argsort(-zz)[:top]:
            meilleurs.append((float(z[kk]), liste[kk], cb, cx))
    return sorted(meilleurs, reverse=True), s


def moities(F):
    """Masques des premières et secondes moitiés de chaque section (données disjointes)."""
    m1 = np.zeros(len(F.c), bool)
    for k in np.unique(F.sec):
        idx = np.where(F.sec == k)[0]
        m1[idx[:len(idx) // 2]] = True
    return m1, ~m1


def main():
    global LONGUEURS
    t0 = time.time()
    lp = [s.runes for s in C.unsolved()]
    LONGUEURS = [len(s) for s in lp]
    F_lp = Flux(lp)
    print('E32 — rétroaction du chiffré à distance L : c_i = σ_{c_{i-L}}(p_i)')
    print(f'LP : {len(F_lp.c)} runes, {len(lp)} sections {LONGUEURS}, taux de doublets intra = {F_lp.dbl:.4f}')

    # ---------- témoins positifs, famille A (balayage complet : le témoin doit sortir premier, au-dessus du seuil)
    print('\n================ FAMILLE A : lag unique L = 1..3000')
    temoins_A = [(5, False), (97, False), (1201, False), (2500, False), (311, True)]
    for L, ch in temoins_A:
        F = Flux(faux_lag(L, chaine=ch))
        lags, res = balayage_A(F)
        m, s = resume_A(lags, res, f'TÉMOIN POSITIF : {"chaîne " if ch else ""}c_i = '
                        f'{"c_(i-1) + 1 + τ(" if ch else ""}σ_(c_(i-{L}))(p_i){")" if ch else ""}', top=1)
        z, Lb, intra, cb, cx = m[0]
        print(f'    => meilleur : z = {z:.1f} à L = {Lb} ({"intra" if intra else "continu"}, {cb}|{cx}) ; '
              f'{"RETROUVÉ" if (Lb == L and z > s) else "MANQUÉ"}')
        print(f'    [{time.time() - t0:.0f} s]')
    for titre, ch in [('TÉMOIN NÉGATIF : runes aléatoires', False),
                      ('TÉMOIN NÉGATIF : chaîne aléatoire à doublets rares (1/151)', True)]:
        lags, res = balayage_A(Flux(faux_aleatoire(ch)))
        resume_A(lags, res, titre)
        print(f'    [{time.time() - t0:.0f} s]')
    lags, res = balayage_A(F_lp)
    mA, sA = resume_A(lags, res, 'LIBER PRIMUS (9 sections non résolues)', top=3)
    print(f'    [{time.time() - t0:.0f} s]')
    print('\n    Dix meilleurs (z, L, mode, cible|contexte) et vérification sur moitiés disjointes :')
    m1, m2 = moities(F_lp)
    for z, L, intra, cb, cx in mA[:10]:
        z1 = z_lag(F_lp, L, cb, cx, intra, masque=m1)
        z2 = z_lag(F_lp, L, cb, cx, intra, masque=m2)
        print(f'    z = {z:5.2f}  L = {L:5d}  {"intra" if intra else "continu":7s} {cb}|{cx}   '
              f'moitié 1 : {z1:5.2f}   moitié 2 : {z2:5.2f}')

    # ---------- famille B : couples (L1, L2)
    print('\n================ FAMILLE B : couples (L1, L2), L1 < L2 ≤ 200 (intra-section)')
    for (l1, l2), ch in [((13, 170), False), ((1, 57), False), ((40, 41), True)]:
        F = Flux(faux_lag(l1, chaine=ch, L2=l2))
        liste, res = balayage_B(F)
        m, s = resume_B(liste, res, f'TÉMOIN POSITIF : {"chaîne, " if ch else ""}σ indexée par (c_(i-{l1}), c_(i-{l2}))',
                        top=1)
        z, cpl, cb, cx = m[0]
        print(f'    => meilleur : z = {z:.1f} à {cpl} ({cb}|{cx}) ; '
              f'{"RETROUVÉ" if (cpl == (l1, l2) and z > s) else "MANQUÉ"}')
        print(f'    [{time.time() - t0:.0f} s]')
    liste, res = balayage_B(Flux(faux_aleatoire(True)))
    resume_B(liste, res, 'TÉMOIN NÉGATIF : chaîne aléatoire à doublets rares')
    print(f'    [{time.time() - t0:.0f} s]')
    liste, res = balayage_B(F_lp)
    mB, sB = resume_B(liste, res, 'LIBER PRIMUS (9 sections non résolues)', top=4)
    print('\n    Dix meilleurs et vérification sur moitiés disjointes :')
    for z, (l1, l2), cb, cx in mB[:10]:
        z1 = z_couple(F_lp, l1, l2, cb, cx, masque=m1)
        z2 = z_couple(F_lp, l1, l2, cb, cx, masque=m2)
        print(f'    z = {z:5.2f}  (L1, L2) = ({l1:3d}, {l2:3d})  {cb}|{cx},{cx}   moitié 1 : {z1:5.2f}   moitié 2 : {z2:5.2f}')

    print(f'\nDurée totale : {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
