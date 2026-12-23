"""E54 — Autoclé sur le CLAIR dans le modèle en chaîne ; dépendance à distance fixe entre incréments.

Modèle en chaîne : c_i = c_{i-1} + s_i (mod 29), u_i = Δc_i − 1 (mod 28), doublet (Δc = 0) = position invalide.
Hypothèse testée : u_i = σ(p_i) + τ(p_{i-L}) (mod 28), σ et τ quelconques (secrètes), éventuellement + k_i (flux
faiblement structuré), ou à deux lags. Alors u_i et u_{i+L} sont deux fonctions de la même lettre p_i : leur
information mutuelle est > 0 quelles que soient σ, τ. E32 a testé la rétroaction par le CHIFFRÉ, pas par le clair.

PROTOCOLE FIXÉ AVANT DE CHARGER LE LIBER PRIMUS (le LP n'est chargé qu'après tous les témoins, dans main()) :
  * statistique : χ² de Pearson de la table 28×28 des paires (u_i, u_{i+L}), i et i+L valides et dans la même
    section (équivalent asymptotique de 2N·IM ; choisi parmi {G = 2N·IM, χ², collisions} sur des témoins simulés
    seulement — les trois donnent des puissances quasi identiques) ;
  * deux systèmes de coordonnées : « brut » (doublets = trous, la position compte) et « compressé » (on retire les
    positions invalides puis on compte la distance dans la suite des u valides : doublets = nulles insérées) ;
  * L = 1..3000 dans chaque système ; un L n'est testé que si N_L ≥ 200 paires (fixé d'avance) ;
  * nul par permutation : les valeurs de u valides sont permutées À L'INTÉRIEUR de chaque section ; les positions
    des doublets et la loi marginale de u (par section) sont conservées exactement ;
  * standardisation par L : z_L = (χ²_L − moyenne_perm) / écart-type_perm ;
  * correction pour tests multiples : max-T (Westfall-Young) sur TOUS les (système, L) ; p_maxT =
    (1 + #{b : max_L z_L^(b) ≥ max_L z_L^obs}) / (B + 1) ; seuil α = 0,05 (famille), unilatéral (excès de dépendance) ;
  * B = 200 permutations pour le LP, B = 100 pour chaque témoin ;
  * un témoin positif est « retrouvé » si p_maxT ≤ 0,05 ET l'argmax est au vrai L (dans l'un des deux systèmes) ;
  * vérification supplémentaire (descriptive, sans effet sur le verdict) : les 10 meilleurs L du LP recalculés sur
    les premières et secondes moitiés de chaque section.
Témoins positifs : autoclé sur le clair en chaîne (clair = Guerre et Paix en runes, C.reference_english_words()),
σ, τ aléatoires (permutation de 29 réduite mod 28), doublets « trous » au taux 1/151, même découpage en sections
que le LP, L = 1, 2, 7, 50, 500, 2000 ; témoins durs : autoclé mélangée à un flux uniforme avec probabilité 50 %
(L = 7 et 50) ; deux lags (7, 50) ; doublets insérés comme nulles (L = 500, pour le système compressé).
Témoins négatifs : chaîne à clé uniforme, doublets 1/151 (deux réplicats).
Contraintes : un seul processus, numpy mono-fil.
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import time  # noqa: E402

import numpy as np  # noqa: E402

from lp import corpus as C  # noqa: E402

RNG = np.random.default_rng(54)
LMAX = 3000
NMIN = 200
ALPHA = 0.05
B_LP = 200
B_TEMOIN = 100
M = 28            # alphabet de u
INV = M           # code des positions invalides
LONGUEURS = [729, 1145, 1729, 1903, 1021, 1433, 1680, 3008, 308]   # longueurs des 9 sections (RAPPORT §1, E32)


# ---------------------------------------------------------------- u à partir du chiffré
def u_depuis_c(sections):
    """Liste (par section) de tableaux u ∈ {0..27} ou INV (première rune de section, doublet)."""
    out = []
    for s in sections:
        c = np.asarray(s, dtype=np.int64)
        u = np.full(len(c), INV, dtype=np.int64)
        d = (c[1:] - c[:-1]) % 29
        u[1:] = np.where(d == 0, INV, (d - 1) % M)
        out.append(u)
    return out


def tableau_padde(us, compresse):
    """Concatène les sections ; renvoie (codes, identifiant de section). Les paires qui traversent une frontière
    de section sont écartées dans chi2_tous_L."""
    morceaux, secs = [], []
    for k, u in enumerate(us):
        v = u[u != INV] if compresse else u
        morceaux.append(v)
        secs.append(np.full(len(v), k))
    return np.concatenate(morceaux).astype(np.int32), np.concatenate(secs).astype(np.int32)


# ---------------------------------------------------------------- statistique
def chi2_tous_L(arg):
    """χ² de Pearson et N_L pour L = 1..LMAX ; arg = (codes 0..28, identifiant de section)."""
    a, sec = arg
    K = M + 1
    DUMP = K * K
    cnt = np.zeros((LMAX, M, M), dtype=np.float64)
    for L in range(1, min(LMAX, len(a) - 1) + 1):
        code = np.where(sec[:-L] == sec[L:], a[:-L] * K + a[L:], DUMP)
        t = np.bincount(code, minlength=DUMP + 1)[:DUMP].reshape(K, K)
        cnt[L - 1] = t[:M, :M]
    N = cnt.sum((1, 2))
    r = cnt.sum(2)
    c = cnt.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        e = r[:, :, None] * c[:, None, :] / N[:, None, None]
        chi = np.where(e > 0, (cnt - e) ** 2 / np.where(e > 0, e, 1), 0).sum((1, 2))
    return chi, N


def permute(us):
    out = []
    for u in us:
        v = u.copy()
        m = v != INV
        v[m] = RNG.permutation(v[m])
        out.append(v)
    return out


def analyse(us, B, titre, vrai=None):
    """Carte z_L dans les deux systèmes, nul par permutation, max-T. Renvoie un dict de résultats."""
    t0 = time.time()
    systemes = ('brut', 'compresse')

    def scan(uu):
        res = []
        for s in systemes:
            chi, N = chi2_tous_L(tableau_padde(uu, s == 'compresse'))
            res.append((chi, N))
        return res

    obs = scan(us)
    ok = np.concatenate([N >= NMIN for _, N in obs])
    T_obs = np.concatenate([chi for chi, _ in obs])
    nul = np.empty((B, len(T_obs)))
    for b in range(B):
        nul[b] = np.concatenate([chi for chi, _ in scan(permute(us))])
    # Standardisation ÉCHANGEABLE : moyenne et écart-type sur les B + 1 valeurs (observée comprise). La version 1
    # (perms seules) était anticonservatrice : chaque permutation entrait dans son propre écart-type, pas l'observé ;
    # aux petits N_L (queue lourde) un témoin négatif obtenait p_maxT = 0,0099.
    tout = np.vstack([T_obs[None, :], nul])
    mu = tout.mean(0)
    sd = tout.std(0, ddof=1)
    sd[sd == 0] = np.inf
    z_obs = np.where(ok, (T_obs - mu) / sd, -np.inf)
    z_nul = np.where(ok[None, :], (nul - mu) / sd, -np.inf)
    max_nul = z_nul.max(1)
    k = int(np.argmax(z_obs))
    zmax = float(z_obs[k])
    p = (1 + int((max_nul >= zmax).sum())) / (B + 1)
    seuil = float(np.quantile(max_nul, 1 - ALPHA))
    sysk, Lk = systemes[k // LMAX], k % LMAX + 1
    ntests = int(ok.sum())
    print(f'\n--- {titre}')
    print(f'    {ntests} tests (brut + compressé, N_L ≥ {NMIN}), B = {B} permutations, '
          f'seuil max-T 5 % : z > {seuil:.2f}')
    for j, s in enumerate(systemes):
        zz = z_obs[j * LMAX:(j + 1) * LMAX]
        fin = zz[np.isfinite(zz)]
        kk = int(np.argmax(zz))
        print(f'    {s:9s} : L testés = {len(fin):4d} (L ≤ {int(np.where(np.isfinite(zz))[0].max()) + 1}), '
              f'z max = {zz[kk]:6.2f} à L = {kk + 1:4d} ; moyenne {fin.mean():5.2f}, é.-t. {fin.std():4.2f}, '
              f'> seuil : {int((fin > seuil).sum())}')
    print(f'    => max-T : z = {zmax:.2f} à L = {Lk} ({sysk}), p_maxT = {p:.4f}')
    if vrai is not None:
        zv = [z_obs[j * LMAX + vrai - 1] for j in range(2)]
        trouve = (p <= ALPHA) and (Lk == vrai)
        print(f'    z au vrai L = {vrai} : brut {zv[0]:.2f}, compressé {zv[1]:.2f} ; '
              f'{"RETROUVÉ" if trouve else "MANQUÉ"}')
    print(f'    [{time.time() - t0:.0f} s]')
    return dict(z=z_obs, p=p, zmax=zmax, L=Lk, sys=sysk, seuil=seuil, ok=ok, N=[N for _, N in obs])


# ---------------------------------------------------------------- faux chiffrés
_REF = None


def clair_anglais(n):
    global _REF
    if _REF is None:
        _REF = C.reference_english_words()
    start = int(RNG.integers(len(_REF) - n))
    out = []
    for w in _REF[start:]:
        out.extend(w)
        if len(out) >= n:
            break
    return np.array(out[:n], dtype=np.int64)


def decoupe(c):
    out, k = [], 0
    for L in LONGUEURS:
        out.append(c[k:k + L])
        k += L
    return out


def faux_autocle(lags, mix=0.0, insertion=False, uniforme=False):
    """Chaîne c_i = c_{i-1} + 1 + u_i (mod 29), u_i = σ(p_j) + Σ τ_l(p_{j-L_l}) (mod 28) ;
    avec probabilité mix, la clé est remplacée par un tirage uniforme ; doublets au taux 1/151 :
      insertion=False : le doublet est un « trou » (la lettre p_j est perdue, l'indice j avance) ;
      insertion=True  : le doublet est une nulle insérée (le clair n'avance pas).
    La clé court sur tout le livre ; on découpe ensuite en sections."""
    n = sum(LONGUEURS)
    p = clair_anglais(n + 10)
    sig = RNG.permutation(29) % M
    taus = [RNG.permutation(29) % M for _ in lags]
    c = np.zeros(n, dtype=np.int64)
    c[0] = RNG.integers(29)
    j = 0
    for i in range(1, n):
        if RNG.random() < 1 / 151:
            c[i] = c[i - 1]
            if not insertion:
                j += 1
            continue
        if uniforme:
            u = int(RNG.integers(M))
        else:
            u = sig[p[j]]
            for L, tau in zip(lags, taus):
                if j >= L and RNG.random() >= mix:
                    u += tau[p[j - L]]
                else:
                    u += int(RNG.integers(M))
            u %= M
        c[i] = (c[i - 1] + 1 + u) % 29
        j += 1
    return decoupe(c)


def moities(us):
    a, b = [], []
    for u in us:
        h = len(u) // 2
        u1 = u.copy()
        u1[h:] = INV
        u2 = u.copy()
        u2[:h] = INV
        a.append(u1)
        b.append(u2)
    return a, b


def main():
    import sys
    partiel = '--partiel' in sys.argv   # sous-ensemble de témoins (budget de calcul) ; voir resultats/
    t0 = time.time()
    print('E54 — autoclé sur le clair en chaîne : dépendance entre u_i et u_{i+L}, L = 1..3000')
    print(f'Protocole fixé d\'avance : χ² 28×28, nul par permutation intra-section (doublets et marge conservés), '
          f'max-T sur (brut|compressé) × L, α = {ALPHA}, N_L ≥ {NMIN}, B = {B_TEMOIN} (témoins) / {B_LP} (LP).')

    print('\n================ TÉMOINS POSITIFS (Guerre et Paix en runes, σ, τ aléatoires, doublets 1/151)')
    bilan = []
    for L in ((50, 2000) if partiel else (1, 2, 7, 50, 500, 2000)):
        r = analyse(u_depuis_c(faux_autocle([L])), B_TEMOIN, f'TÉMOIN : u_i = σ(p_i) + τ(p_(i-{L}))', vrai=L)
        bilan.append((f'autoclé L={L}', r, L))
        print(f'    [total {time.time() - t0:.0f} s]')
    for L in ((7,) if partiel else (7, 50)):
        r = analyse(u_depuis_c(faux_autocle([L], mix=0.5)), B_TEMOIN,
                    f'TÉMOIN DUR : autoclé L = {L} mélangée à 50 % avec un flux uniforme', vrai=L)
        bilan.append((f'mix50 L={L}', r, L))
    r = analyse(u_depuis_c(faux_autocle([7, 50])), B_TEMOIN, 'TÉMOIN : deux lags u_i = σ(p_i) + τ1(p_(i-7)) + τ2(p_(i-50))')
    bilan.append(('deux lags (7,50)', r, None))
    if not partiel:
        r = analyse(u_depuis_c(faux_autocle([500], insertion=True)), B_TEMOIN,
                    'TÉMOIN : autoclé L = 500, doublets = nulles insérées (système compressé attendu)', vrai=500)
        bilan.append(('insertion L=500', r, 500))
    print(f'    [total {time.time() - t0:.0f} s]')

    print('\n================ TÉMOINS NÉGATIFS (chaîne à clé uniforme, doublets 1/151)')
    for k in range(2):
        r = analyse(u_depuis_c(faux_autocle([], uniforme=True)), B_TEMOIN, f'TÉMOIN NÉGATIF n° {k + 1}')
        bilan.append((f'négatif {k + 1}', r, None))
    print(f'    [total {time.time() - t0:.0f} s]')

    print('\n================ BILAN DES TÉMOINS')
    for nom, r, L in bilan:
        extra = ''
        if nom.startswith('deux'):
            extra = f" ; z brut à L=7 : {r['z'][6]:.2f}, à L=50 : {r['z'][49]:.2f}, à L=43 : {r['z'][42]:.2f}"
        print(f"    {nom:18s} z_max = {r['zmax']:7.2f} à L = {r['L']:4d} ({r['sys']}), p_maxT = {r['p']:.4f}{extra}")

    # ------------------------------------------------ Liber Primus (chargé seulement maintenant)
    print('\n================ LIBER PRIMUS (9 sections non résolues)')
    lp = [s.runes for s in C.unsolved()]
    assert [len(s) for s in lp] == LONGUEURS, [len(s) for s in lp]
    us = u_depuis_c(lp)
    nval = sum(int((u != INV).sum()) for u in us)
    print(f'    {sum(LONGUEURS)} runes, {nval} incréments u valides')
    r = analyse(us, B_LP, 'LIBER PRIMUS')
    z = r['z']
    ordre = np.argsort(-np.where(np.isfinite(z), z, -np.inf))[:10]
    u1, u2 = moities(us)
    a1 = {s: chi2_tous_L(tableau_padde(u1, s == 'compresse')) for s in ('brut', 'compresse')}
    a2 = {s: chi2_tous_L(tableau_padde(u2, s == 'compresse')) for s in ('brut', 'compresse')}
    print('\n    Dix meilleurs (z, système, L, N_L) ; χ² des moitiés disjointes (attendu sans dépendance ≈ 729) :')
    for k in ordre:
        s = ('brut', 'compresse')[k // LMAX]
        L = k % LMAX + 1
        NL = r['N'][k // LMAX][L - 1]
        print(f'    z = {z[k]:5.2f}  {s:9s} L = {L:4d}  N = {int(NL):5d}   '
              f'χ² moitié 1 = {a1[s][0][L - 1]:6.1f} (N={int(a1[s][1][L - 1])})   '
              f'χ² moitié 2 = {a2[s][0][L - 1]:6.1f} (N={int(a2[s][1][L - 1])})')
    verdict = 'SIGNAL' if r['p'] <= ALPHA else 'aucun signal'
    print(f'\n    VERDICT LP : {verdict} (p_maxT = {r["p"]:.4f}, seuil α = {ALPHA})')
    print(f'\nDurée totale : {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
