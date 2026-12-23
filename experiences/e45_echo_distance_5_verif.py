"""E45 — Vérification sceptique de l'écho intra-mot à distance 5 (experiences/e45_echo_distance_5.py).

Objectifs :
  V1. Recompter E_in(d) par un code indépendant (boucle simple sur les mots) et comparer à E45.
  V2. Reproduire exactement le nul Metropolis de E45 (même code, même graine 4501, B = 10 000) : attendu, z, p_adj.
  V3. Nul plus strict : permutation des runes À L'INTÉRIEUR de chaque mot (composition de chaque mot fixée, doublets
      par section fixés). Si l'écho est un effet de distance 5 et non un simple excès de répétitions dans certains
      mots (mots longs, mots répétés, composition), il doit survivre à ce nul.
  V4. Mots répétés : les 104 échos viennent-ils de mots identiques recopiés plusieurs fois (non-indépendance) ?
      Recalcul en ne gardant que la première occurrence de chaque mot.
  V5. Témoins : relance réduite de T0 (négatif) et T30 (positif à la taille d'effet du LP) avec le code de E45.
  V6. Tests multiples « réels » : nombre de regards portés sur ces données avant le pré-enregistrement.
Seuils fixés avant de lancer : V3 et V4 sont des tests de robustesse ; l'écho est jugé « robuste » seulement si
p unilatéral < 0,01 dans V3 ET dans V4. Un seul processus, graines fixes.
Usage : PYTHONIOENCODING=utf-8 python3 experiences/e45_echo_distance_5_verif.py > resultats/e45_echo_distance_5_verif.txt
"""
import os
import sys
import time
from collections import Counter

import numpy as np

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ICI)
T0 = time.time()

# --- on charge les définitions de E45 (classe Jeu, Metropolis, max-T) sans exécuter ses calculs :
# on exécute le source jusqu'au marqueur « J5_IN = » (avant toute impression / calcul).
src = open(os.path.join(ICI, 'experiences', 'e45_echo_distance_5.py'), encoding='utf-8').read()
coupe = src.index('J5_IN = DS.index(5)')
G = {'__file__': os.path.join(ICI, 'experiences', 'e45_echo_distance_5.py'), '__name__': 'e45_defs'}
exec(compile(src[:coupe], 'e45_defs', 'exec'), G)
Jeu, echantillons_nuls, max_t, DS = G['Jeu'], G['echantillons_nuls'], G['max_t'], G['DS']
C, N = G['C'], G['N']
ND = len(DS)
J5 = DS.index(5)


def temps():
    return f'[{time.time() - T0:.0f} s]'


def titre(t):
    print('\n' + '=' * 90 + '\n' + t + '\n' + '=' * 90, flush=True)


SECS = C.unsolved()
MOTS = [s.words for s in SECS]

# ------------------------------------------------------------------ V1 : recomptage indépendant
titre('V1. Recomptage indépendant de E_in(d) (boucle sur les mots)')
ein = Counter()
for sec in MOTS:
    for m in sec:
        for d in DS:
            for i in range(d, len(m)):
                ein[d] += m[i] == m[i - d]
print('E_in(d) : ' + ' '.join(f'{d}:{ein[d]}' for d in DS))
nr = sum(len(m) for sec in MOTS for m in sec)
print(f'runes : {nr}, mots : {sum(len(s) for s in MOTS)}')
# attendu analytique simple (uniforme 1/29, sans doublets) et nul de Markov E39
npair5 = sum(max(0, len(m) - 5) for sec in MOTS for m in sec)
r = 86 / nr
lam = r - (1 - r) / 28
print(f'paires intra d=5 : {npair5} ; attendu uniforme {npair5 / 29:.1f} ; attendu Markov '
      f'{npair5 * (1 / 29 + 28 / 29 * lam ** 5):.1f}')

# ------------------------------------------------------------------ V2 : reproduction exacte
titre('V2. Reproduction du nul Metropolis de E45 (graine 4501, B = 10 000)')
LP = Jeu(MOTS)
obs = LP.stats(LP.c)
t1 = time.time()
S_lp, _, acc = echantillons_nuls(LP, LP.c, 10000, np.random.default_rng(4501))
z, mu, sd, p1, p2 = max_t(obs, S_lp)
print(f'E_in(5) = {obs[J5]} ; attendu {mu[J5]:.2f} ; z = {z[J5]:+.2f} ; p_adj max-T = {p1[J5]:.4f} ; '
      f'bilatéral {p2[J5]:.4f} ; p brut = {(S_lp[:, J5] >= obs[J5]).mean():.4f}  ({time.time() - t1:.0f} s)')
print('NB : E45 calculait aussi des « extras » dans la même boucle ; la suite de nombres aléatoires du Metropolis')
print('     n\'en dépend pas (les extras ne tirent pas de hasard), donc la reproduction doit être exacte.')
# max-T restreint aux statistiques d'attendu >= 5 (proposition de l'agent) : à titre d'information
ok = mu >= 5
zz = (S_lp[:, ok] - mu[ok]) / sd[ok]
print(f'max-T restreint aux {ok.sum()} statistiques d\'attendu ≥ 5 (non pré-enregistré) : p_adj = '
      f'{(zz.max(1) >= z[J5] - 1e-12).mean():.4f}')
# max-T sur les 11 seules statistiques intra-mot d'attendu >= 5 (d = 2..8)
ok2 = ok.copy(); ok2[ND:] = False
zz2 = (S_lp[:, ok2] - mu[ok2]) / sd[ok2]
print(f'max-T sur E_in(2..8) seulement : p_adj = {(zz2.max(1) >= z[J5] - 1e-12).mean():.4f}')
print(temps(), flush=True)

# ------------------------------------------------------------------ V3 : nul « permutation dans le mot »
titre('V3. Nul strict : runes permutées dans chaque mot (composition des mots fixée, doublets par section fixés)')


def perm_dans_mots(J, c0, B, rng, chauffe=200, pas=5):
    """Metropolis : échanges de deux positions d'un MÊME mot, acceptés ssi le nombre de doublets de la section
    ne change pas. Lots : on choisit une paire par mot (mots de longueur ≥ 2) ; deux mots distincts peuvent être
    voisins (dernière rune d'un mot / première du suivant), donc on traite les mots pairs puis impairs séparément
    pour éviter les interactions (positions de deux mots non adjacents : voisinages disjoints)."""
    c = c0.copy()
    w = J.w
    debut = np.r_[0, np.flatnonzero(np.diff(w)) + 1]
    lon = np.diff(np.r_[debut, J.n])
    longs = np.flatnonzero(lon >= 2)
    groupes = [longs[longs % 2 == 0], longs[longs % 2 == 1]]
    cpad_sent = -1
    K0 = J.doublets_par_section(c)

    def loc(cp, x, v):
        g = (x > 0) & J.lien[x - 1] & (cp[x - 1] == v)
        dr = J.lien[x] & (cp[x + 1] == v)
        return g.astype(np.int64) + dr

    def une(rng):
        for g in groupes:
            L = lon[g]
            i = rng.integers(0, L)
            j = (i + 1 + rng.integers(0, L - 1)) % L
            a, b = debut[g] + i, debut[g] + j
            cp = np.concatenate([c, [cpad_sent]])
            ca, cb = c[a], c[b]
            # échange dans un même mot : si a et b sont voisins, le calcul local doit tenir compte de l'échange
            av = loc(cp, a, ca) + loc(cp, b, cb)
            cp2 = cp.copy(); cp2[a], cp2[b] = cb, ca
            ap = loc(cp2, a, cb) + loc(cp2, b, ca)
            # pour des voisins, la paire (a,b) est comptée deux fois de part et d'autre : cohérent dans av et ap
            accm = (av == ap) & (ca != cb)
            c[a[accm]], c[b[accm]] = cb[accm], ca[accm]

    for _ in range(chauffe):
        une(rng)
    S = np.empty((B, 2 * ND), dtype=np.int64)
    for t in range(B):
        for _ in range(pas):
            une(rng)
        S[t] = J.stats(c)
    assert np.array_equal(J.doublets_par_section(c), K0), 'doublets modifiés'
    return S


t1 = time.time()
S3 = perm_dans_mots(LP, LP.c, 4000, np.random.default_rng(4511))
m3, s3 = S3.mean(0), S3.std(0, ddof=1)
z3 = (obs - m3) / np.where(s3 > 0, s3, 1)
ok3 = np.arange(2 * ND) < ND      # seules les stats intra-mot ont un sens ici (l'inter-mot est quasi fixé)
Z3 = (S3[:, ok3] - m3[ok3]) / np.where(s3[ok3] > 0, s3[ok3], 1)
p3_brut = (S3[:, J5] >= obs[J5]).mean()
p3_maxT = (Z3.max(1) >= z3[J5] - 1e-12).mean()
print('E_in(d) obs / attendu (z) : ' + ' '.join(f'{d}:{obs[i]}/{m3[i]:.1f}({z3[i]:+.1f})' for i, d in enumerate(DS)))
print(f'E_in(5) : p brut = {p3_brut:.4f} ; max-T sur E_in(2..12) = {p3_maxT:.4f}   ({time.time() - t1:.0f} s)')
tot_obs = obs[:ND].sum(); tot_m = S_lp[:, :ND].sum(1)
print(f'Total intra-mot (toutes d) : {tot_obs} contre {tot_m.mean():.1f} sous le nul de E45 '
      f'(z = {(tot_obs - tot_m.mean()) / tot_m.std():+.2f}) — sous V3 ce total est presque invariant.')
print(temps(), flush=True)

# ------------------------------------------------------------------ V4 : mots répétés, liste des sites
titre('V4. Les sites d\'écho : mots répétés et concentration')
LAT = G['LATIN']
sites = []
for k, sec in enumerate(MOTS):
    for wi, m in enumerate(sec):
        e = [i for i in range(5, len(m)) if m[i] == m[i - 5]]
        if e:
            sites.append((k, wi, tuple(m), e))
nb = sum(len(e) for *_, e in sites)
types = Counter(t[2] for t in sites)
print(f'{nb} échos dans {len(sites)} mots ; {len(types)} mots distincts')
rep = [(w, n) for w, n in types.items() if n > 1]
for w, n in rep:
    print(f'   mot répété ×{n} : {"-".join(LAT[x] for x in w)}  ({sum(1 for i in range(5, len(w)) if w[i] == w[i-5])} écho(s) chacun)')
# version dédoublonnée : première occurrence de chaque mot (tous les mots, pas seulement ceux à écho)
vus, mots_dd = set(), []
for sec in MOTS:
    ss = []
    for m in sec:
        t = tuple(m)
        if t in vus and len(m) >= 6:
            continue
        vus.add(t); ss.append(m)
    mots_dd.append(ss)
Jd = Jeu(mots_dd)
od = Jd.stats(Jd.c)
Sd, _, _ = echantillons_nuls(Jd, Jd.c, 3000, np.random.default_rng(4512))
zd, mud, _, p1d, _ = max_t(od, Sd)
p4_brut = (Sd[:, J5] >= od[J5]).mean()
print(f'mots longs (≥ 6) dédoublonnés : {Jd.n} runes ; E_in(5) = {od[J5]} / {mud[J5]:.1f}, z = {zd[J5]:+.2f}, '
      f'p brut = {p4_brut:.4f}, p_adj max-T = {p1d[J5]:.4f}')
# distribution par longueur de mot
print('échos par longueur de mot (obs) : ' + str(sorted(Counter(len(t[2]) for t in sites for _ in t[3]).items())))
# contribution des 3 motifs a posteriori : rune S en écho, bigrammes répétés
iS = LAT.index('S')
nS = sum(1 for *_, m, e in sites for i in e if m[i] == iS)
nbig = sum(1 for *_, m, e in sites for i in e if i >= 6 and m[i - 1] == m[i - 6])
print(f'échos portant ᛋ : {nS} ; échos inclus dans un bigramme répété à d = 5 : {nbig}')
print(temps(), flush=True)

# ------------------------------------------------------------------ V5 : témoins réduits
titre('V5. Témoins relancés (code de E45, 15 répliques, B = 500, graine 4520)')
# fonctions des témoins : extraites du source de E45 (définitions seulement)
i0 = src.index('REF = C.reference_english_words()')
i1 = src.index('CONDS = [')
G['SECS'] = SECS
G['LP'] = LP
exec(compile(src[i0:i1], 'e45_temoins', 'exec'), G)
extrait, chiffre_chaine = G['extrait'], G['chiffre_chaine']
rng_t = np.random.default_rng(4520)
for nom, frac in [('T0 ', 0.0), ('T30', 0.30), ('T40', 0.40)]:
    det, det_brut, zs, exc = 0, 0, [], []
    for _ in range(15):
        cs = chiffre_chaine(extrait(rng_t), rng_t, frac, False)
        Jt = Jeu(cs)
        ot = Jt.stats(Jt.c)
        St, _, _ = echantillons_nuls(Jt, Jt.c, 500, rng_t)
        zt, mut, _, p1t, _ = max_t(ot, St)
        det += p1t[J5] < 0.01
        det_brut += (St[:, J5] >= ot[J5]).mean() < 0.01
        zs.append(zt[J5]); exc.append(ot[J5] - mut[J5])
    print(f'{nom} : détection max-T {det}/15, p brut < 0,01 : {det_brut}/15, z médian {np.median(zs):+.2f}, '
          f'excès médian {np.median(exc):+.1f}  {temps()}', flush=True)

print(f'\nDurée totale : {time.time() - T0:.0f} s')
