"""E45 — Test pré-enregistré de l'écho intra-mot à distance 5 (c_i = c_{i-5} à l'intérieur d'un mot).

Le protocole (statistiques, nul, correction, seuils, témoins, contrôles) a été écrit AVANT ce script dans
resultats/e45_echo_distance_5.txt ; il est recopié tel quel dans PROTOCOLE ci-dessous et réimprimé en tête de la
sortie. Rien n'a été modifié après avoir vu les résultats.

Usage : PYTHONIOENCODING=utf-8 python3 -m experiences.e45_echo_distance_5 > resultats/e45_echo_distance_5.txt
Un seul processus, numpy seul, graines fixes.
"""
import os
import sys
import time
import urllib.request

import numpy as np

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ICI)

from lp import corpus as C  # noqa: E402
from lp.gematria import N, RUNES, LATIN  # noqa: E402

T0 = time.time()
DS = list(range(2, 13))          # distances testées
ND = len(DS)
ALPHA = 0.01                     # seuil pré-enregistré (critère principal)
B_LP = 10000                     # échantillons nuls pour le LP
B_TEM = 500                      # échantillons nuls par faux chiffré (témoins)
B_RES = 2000                     # échantillons nuls pour les pages résolues
N_REP = 40                       # répliques par condition de témoin
CHAUFFE, PAS = 300, 10           # itérations de chauffe et entre deux échantillons
RNG = np.random.default_rng(45)

# Le protocole est réimprimé depuis la constante ci-dessous (le fichier de sortie est écrasé à l'exécution).
PROTOCOLE = r"""E45 — Test pré-enregistré de l'écho intra-mot à distance 5 (c_i = c_{i-5} dans un même mot)
================================================================================================
PROTOCOLE PRÉ-ENREGISTRÉ — écrit le 23/12/2026 AVANT l'écriture et l'exécution de experiences/e45_echo_distance_5.py.
(Le script réimprime ce protocole tel quel en tête de sa sortie, puis les résultats.)

Avertissement préalable (honnêteté) : ce protocole n'est PAS aveugle. L'écho a été trouvé par la communauté sur le
texte entier, puis recompté dans E39 et sa vérification (z = +3,7 ; p famille 11 distances = 0,006 ; z par section
déjà vus). Un nouveau calcul sur les MÊMES 12 956 runes ne peut donc ni confirmer ni découvrir : il ne peut que
(a) refaire le compte avec un nul plus strict fixé d'avance, (b) mesurer la puissance réelle du test, (c) vérifier
que le procédé ne fabrique pas l'effet (témoins négatifs, pages résolues), (d) interpréter. Une VALIDATION exige
des données indépendantes (transcription indépendante des images) : voir point 6.

1. Données : lp.corpus.unsolved() (transcription relikd), 9 sections, 12 956 runes, 2 896 mots. Mots = séparateurs
   imprimés (les fins de ligne ne coupent pas les mots). Rien d'autre n'est utilisé.

2. Statistiques (22, fixées) : pour d = 2..12,
   E_in(d)  = nombre de paires (i-d, i) dans un même mot avec c_i = c_{i-d} ;
   E_out(d) = nombre de paires (i-d, i) d'une même section, dans deux mots différents, avec c_i = c_{i-d}.
   z_j = (E_j − moyenne nulle) / écart-type nul, pour chacune des 22 statistiques.

3. Modèle nul : permutation des runes À L'INTÉRIEUR de chaque section (multiplicités par section conservées), à
   structure en mots et en sections fixée, et à nombre de doublets adjacents c_i = c_{i-1} FIXÉ par section
   (total K = 86). Échantillonnage par Metropolis (échanges de deux positions d'une même section, acceptés si et
   seulement si le nombre de doublets de la section ne change pas ; lots d'échanges à voisinages disjoints),
   départ sur les données, chauffe de 300 itérations, 10 itérations entre deux échantillons, B = 10 000 échantillons
   pour le LP. Contrôle de mélange : autocorrélation de rang 1 de E_in(5) dans la chaîne, et comparaison avec le nul
   de Markov d'E39 (« reste avec r = 86/12 956, sinon uniforme »).

4. Correction et seuil (fixés) : max-T unilatéral (excès) sur les 22 statistiques : p_adj(j) = P_nul(max_k z_k ≥ z_j).
   CRITÈRE PRINCIPAL : l'écho « tient sur le LP » si et seulement si p_adj(E_in(5)) < 0,01 (seuil plus strict que
   0,05 parce que la distance a été choisie a posteriori). Rapporté aussi (non décisionnel) : le même max-T en
   bilatéral (|z|), z_out(5) (attendu ≈ 0 si l'effet est propre aux mots), z par section et par moitié de section.

5. Témoins (même chaîne de calcul, même critère p_adj < 0,01, nul Metropolis recalibré sur CHAQUE faux chiffré avec
   B = 500) — 9 « sections » de mêmes tailles que le LP, remplies de mots anglais consécutifs (Guerre et Paix en runes,
   lp.corpus.reference_english_words(), extrait différent à chaque réplique) :
   T0  (négatif) : chaîne c_i = c_{i-1} + Δ_i, Δ_i uniforme sur 1..28, doublets (Δ = 0) au taux 86/12 956 ;
   T25 (positif) : T0 + règle « E56w » plantée dans 25 % des mots : si p_i = p_{i-5} dans le mot, écrire c_i = c_{i-5}
                   (la chaîne repart de là) ;
   T50 (positif) : idem dans 50 % des mots (excès attendu du même ordre que celui du LP, ≈ 30 paires) ;
   TL  (négatif réaliste) : chaîne à clé-livre Δ_i = σ(p_i) + τ(k_i) mod 29 (σ, τ permutations aléatoires, k = autre
                   extrait anglais), doublets non retouchés — vérifie que la structure du clair dans les mots ne crée pas
                   d'écho intra-mot à elle seule.
   40 répliques par condition. Exigences pour que le test soit jugé informatif : puissance(T50) ≥ 0,8 et taux de
   faux positifs (T0, TL) ≤ 0,05. Si puissance(T50) < 0,8, un négatif sur le LP sera déclaré « non concluant ».

6. Contrôles sur d'autres données :
   (a) pages RÉSOLUES chiffrées (C.load des 9 sections résolues), même statistique, nul Metropolis B = 2 000, en deux
       groupes : clair ou monoalphabétique (warning, wisdom, koan_1, loss_of_divinity, jpg229, p57 : les égalités du
       chiffré y sont celles de l'anglais, donc un profil anglais lisse en d est attendu, sans pic propre à d = 5) et
       polyalphabétique (welcome, jpg107-167, p56 : aucun excès attendu, z ≈ 0). Taille faible (≈ 2 000 et ≈ 900 runes) :
       contrôles descriptifs, pas de décision.
   (b) clair anglais des pages résolues (C.load_plain) : profil de référence de l'égalité intra-mot de l'anglais selon d.
   (c) transcription indépendante : à télécharger si accessible ; sinon le point est déclaré NON FAIT et l'écho, même
       s'il passe le critère 4, reste « non validé » (règle du dépôt : données indépendantes obligatoires).

7. Analyses secondaires (exploratoires ; interprétées seulement si le critère principal passe ; Holm α = 0,05 sur 4) :
   S1 distribution de (c_i − c_{i−5}) mod 29 dans les mots, HORS valeur 0 (χ² contre le nul) : y a-t-il une structure
      additive au-delà de l'égalité ?
   S2 position dans le mot du début de la paire écho (χ² contre le nul) ;
   S3 bigrammes répétés à distance 5 dans le mot (c_i = c_{i−5} et c_{i−1} = c_{i−6}) ;
   S4 écho emboîté (c_i = c_{i−5} et c_{i−1} = c_{i−4}).
   Interprétation dans le modèle en chaîne : c_i = c_{i−5} ⇔ Δc_{i−4} + … + Δc_i ≡ 0 (mod 29) ; on décrira les
   incréments (u = Δc − 1 mod 28) aux sites d'écho : doublets inclus, sommes partielles, répartition.

8. Budget : un seul processus, numpy, objectif < 10 minutes au total ; graines fixes.
"""


def titre(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100, flush=True)


def temps():
    return f'[{time.time() - T0:.0f} s]'


# ============================================================================ structure des données
class Jeu:
    """Un jeu de données : runes concaténées + identifiants de mot et de section, et les paires à comparer."""

    def __init__(self, sections_mots):
        # sections_mots : liste de sections, chaque section = liste de mots (listes d'indices 0..28)
        c, w, s, p = [], [], [], []
        wid = 0
        for k, mots in enumerate(sections_mots):
            for m in mots:
                for j, x in enumerate(m):
                    c.append(x); w.append(wid); s.append(k); p.append(j)
                wid += 1
        self.c = np.array(c, dtype=np.int64)
        self.w = np.array(w, dtype=np.int64)
        self.s = np.array(s, dtype=np.int64)
        self.pos = np.array(p, dtype=np.int64)
        self.n = len(c)
        self.nsec = len(sections_mots)
        # paires (a, b = a + d) : intra-mot puis inter-mots, pour chaque d ; concaténées pour un calcul en bloc
        A, Bb, seg = [], [], [0]
        self.paires = {}
        for typ in ('in', 'out'):
            for d in DS:
                a = np.arange(self.n - d)
                b = a + d
                if typ == 'in':
                    m = self.w[a] == self.w[b]
                else:
                    m = (self.s[a] == self.s[b]) & (self.w[a] != self.w[b])
                a, b = a[m], b[m]
                self.paires[(typ, d)] = (a, b)
                A.append(a); Bb.append(b); seg.append(seg[-1] + a.size)
        self.A = np.concatenate(A)
        self.B = np.concatenate(Bb)
        self.seg = np.array(seg[:-1])
        self.npaires = np.diff(np.array(seg))
        # liens entre positions voisines d'une même section (pour les doublets)
        self.lien = np.zeros(self.n + 1, dtype=bool)       # lien[i] : i et i+1 dans la même section
        self.lien[:self.n - 1] = self.s[:-1] == self.s[1:]
        # positions de chaque classe mod 3 (voisinages disjoints dans un lot d'échanges)
        self.classes = [np.arange(r, self.n, 3) for r in range(3)]

    def doublets_par_section(self, c):
        m = self.lien[:self.n - 1] & (c[:-1] == c[1:])
        return np.bincount(self.s[:-1][m], minlength=self.nsec)

    def stats(self, c):
        """Les 22 comptes E_in(2..12), E_out(2..12)."""
        eq = (c[self.A] == c[self.B]).astype(np.int64)
        return np.add.reduceat(eq, self.seg)


def iteration_metropolis(J, c, rng):
    """Un lot d'échanges à voisinages disjoints, chacun accepté ssi le nombre de doublets ne change pas.
    Les positions d'une même classe mod 3 sont à distance ≥ 3 : les voisinages {x-1, x, x+1} sont disjoints,
    les échanges du lot n'interagissent pas (équivalent à les appliquer l'un après l'autre)."""
    P = J.classes[rng.integers(3)]
    cle = J.s[P] * 4.0 + rng.random(P.size)          # mélange à l'intérieur de chaque section
    P = P[np.argsort(cle)]
    m = P.size // 2 * 2
    a, b = P[0:m:2], P[1:m:2]
    ok = J.s[a] == J.s[b]
    a, b = a[ok], b[ok]
    ca, cb = c[a], c[b]
    cpad = np.concatenate([c, [-1]])                 # sentinelle pour i+1 = n

    def loc(x, v):
        g = (x > 0) & J.lien[x - 1] & (cpad[x - 1] == v)
        dr = J.lien[x] & (cpad[x + 1] == v)
        return g.astype(np.int64) + dr

    avant = loc(a, ca) + loc(b, cb)
    apres = loc(a, cb) + loc(b, ca)
    acc = (avant == apres) & (ca != cb)
    c[a[acc]], c[b[acc]] = cb[acc], ca[acc]
    return acc.mean() if acc.size else 0.0


def echantillons_nuls(J, c0, B, rng, extra=None):
    """B échantillons du nul (doublets par section fixés). Renvoie (stats B×22, extras B×k ou None, taux d'acceptation)."""
    c = c0.copy()
    K0 = J.doublets_par_section(c)
    for _ in range(CHAUFFE):
        iteration_metropolis(J, c, rng)
    S = np.empty((B, 2 * ND), dtype=np.int64)
    X = None
    accs = []
    for t in range(B):
        for _ in range(PAS):
            accs.append(iteration_metropolis(J, c, rng))
        S[t] = J.stats(c)
        if extra is not None:
            e = extra(J, c)
            if X is None:
                X = np.empty((B, e.size))
            X[t] = e
    assert np.array_equal(J.doublets_par_section(c), K0), 'le nombre de doublets a changé !'
    return S, X, float(np.mean(accs))


def max_t(obs, S):
    """z observés, p ajustés max-T unilatéral et bilatéral (22 statistiques)."""
    mu, sd = S.mean(0), S.std(0, ddof=1)
    sd[sd == 0] = 1
    z = (obs - mu) / sd
    Z = (S - mu) / sd
    mx = Z.max(1)
    mxa = np.abs(Z).max(1)
    p1 = np.array([(mx >= zj - 1e-12).mean() for zj in z])
    p2 = np.array([(mxa >= abs(zj) - 1e-12).mean() for zj in z])
    return z, mu, sd, p1, p2


def lab(j):
    return ('in ' if j < ND else 'out') + f'{DS[j % ND]:>3}'


def tableau(obs, mu, z, p1, p2):
    print('   stat      obs    attendu      z     p_adj(1)  p_adj(2)')
    for j in range(2 * ND):
        print(f'   {lab(j)}  {obs[j]:6d}  {mu[j]:9.1f}  {z[j]:+6.2f}   {p1[j]:7.4f}   {p2[j]:7.4f}')


J5_IN = DS.index(5)               # indice de E_in(5)
J5_OUT = ND + DS.index(5)

# ============================================================================ LP : données réelles
print(PROTOCOLE)
print('\n' + '#' * 100 + '\nRÉSULTATS (exécution du script, après pré-enregistrement)\n' + '#' * 100)

SECS = C.unsolved()
LP = Jeu([s.words for s in SECS])
print(f'\nLP : {LP.n} runes, {LP.w.max() + 1} mots, doublets par section {LP.doublets_par_section(LP.c).tolist()} '
      f'(total {LP.doublets_par_section(LP.c).sum()})')
print(f'paires intra-mot d=5 : {LP.npaires[J5_IN]} ; inter-mots d=5 : {LP.npaires[J5_OUT]}')

# extras pour le LP : S1..S4, E_in(5) par section et par moitié, runes des échos
a5, b5 = LP.paires[('in', 5)]
# moitiés : première / seconde moitié des mots de chaque section
moit = np.zeros(LP.n, dtype=np.int64)
for k in range(LP.nsec):
    ws = np.unique(LP.w[LP.s == k])
    moit[np.isin(LP.w, ws[len(ws) // 2:])] = 1
POSMAX = 6                                          # positions de départ 0..5, puis « ≥ 6 » regroupées
pos_a5 = np.minimum(LP.pos[a5], POSMAX)
# pour S3 (bigramme répété) et S4 (emboîté) : paires (a, b) d=5 avec a+1 <= b-1 dans le même mot (toujours vrai)
# S3 : c[b]=c[a] et c[b-1]=c[a-1] avec a-1 dans le même mot
s3m = (LP.pos[a5] >= 1)
a3, b3 = a5[s3m], b5[s3m]


def extras_lp(J, c):
    e = (c[a5] == c[b5])
    diff = (c[b5] - c[a5]) % N
    h1 = np.bincount(diff, minlength=N)                    # S1 : histogramme des différences (0 inclus)
    h2 = np.bincount(pos_a5[e], minlength=POSMAX + 1)       # S2 : position de départ des échos
    s3 = np.sum((c[b3] == c[a3]) & (c[b3 - 1] == c[a3 - 1]))
    s4 = np.sum(e & (c[b5 - 1] == c[a5 + 1]))
    sec = np.bincount(J.s[a5][e], minlength=J.nsec)
    mo = np.bincount(J.s[a5][e] * 2 + moit[a5][e], minlength=2 * J.nsec)
    rn = np.bincount(c[a5][e], minlength=N)
    return np.concatenate([h1, h2, [s3, s4], sec, mo, rn]).astype(float)


obs = LP.stats(LP.c)
obs_x = extras_lp(LP, LP.c)
t1 = time.time()
S_lp, X_lp, acc = echantillons_nuls(LP, LP.c, B_LP, np.random.default_rng(4501), extras_lp)
print(f'nul Metropolis : B = {B_LP}, taux d\'acceptation des échanges {acc:.3f}, durée {time.time() - t1:.0f} s')
z, mu, sd, p1, p2 = max_t(obs, S_lp)

titre('1. LP — 22 statistiques, nul Metropolis à doublets fixés, max-T')
tableau(obs, mu, z, p1, p2)
# mélange : autocorrélation de rang 1 de E_in(5)
x = S_lp[:, J5_IN].astype(float)
ac1 = np.corrcoef(x[:-1], x[1:])[0, 1]
print(f'\nmélange : autocorrélation de rang 1 de E_in(5) dans la chaîne = {ac1:+.3f}')
# nul de Markov d'E39 (analytique) : P(c_i = c_{i-d}) = 1/29 + 28/29 λ^d, λ = r − (1−r)/28
r = 86 / LP.n
lam = r - (1 - r) / 28
pm = 1 / 29 + 28 / 29 * lam ** 5
print(f'nul de Markov E39 : attendu E_in(5) = {LP.npaires[J5_IN] * pm:.1f} (Metropolis : {mu[J5_IN]:.1f}, '
      f'sd Metropolis {sd[J5_IN]:.2f}, sd binomiale {np.sqrt(LP.npaires[J5_IN] * pm * (1 - pm)):.2f})')
p_un = (S_lp[:, J5_IN] >= obs[J5_IN]).mean()
print(f'p non corrigé (unilatéral) de E_in(5) seul : {p_un:.4f}')
CRIT = p1[J5_IN] < ALPHA
print(f'\nCRITÈRE PRINCIPAL : p_adj(E_in(5)) = {p1[J5_IN]:.4f}  (seuil {ALPHA}) → '
      f'{"TIENT sur le LP" if CRIT else "NE TIENT PAS"}')
print(f'z_out(5) = {z[J5_OUT]:+.2f} (attendu ≈ 0 si l\'effet est propre aux mots)')
print(f'max-T bilatéral : p_adj(E_in(5)) = {p2[J5_IN]:.4f}')

# --- SENSIBILITÉ AJOUTÉE APRÈS AVOIR VU LE RÉSULTAT (non décisionnelle, ne change pas le verdict) ---
# Le max-T sur des z est pénalisé par les statistiques à très petit compte (E_in(10..12) : attendus 0,3 à 3), dont
# la loi discrète et asymétrique produit de grands z sous le nul. Le « min-p » (Westfall-Young, p empiriques par
# statistique) n'a pas ce défaut ; on le rapporte, ainsi que Bonferroni sur les 11 distances intra-mot seules.
def p_emp_colonnes(S):
    # p empirique unilatéral de chaque échantillon nul dans sa colonne : P(X >= x)
    P = np.empty(S.shape)
    for j in range(S.shape[1]):
        v = np.sort(S[:, j])
        P[:, j] = (S.shape[0] - np.searchsorted(v, S[:, j], side='left')) / S.shape[0]
    return P


Pn = p_emp_colonnes(S_lp)
p_obs = np.array([(S_lp[:, j] >= obs[j]).mean() for j in range(2 * ND)])
minp = Pn.min(1)
p_minp = (minp <= p_obs[J5_IN] + 1e-12).mean()
print(f'SENSIBILITÉ post hoc (non décisionnelle) : min-p sur 22 statistiques p_adj(E_in(5)) = {p_minp:.4f} ; '
      f'Bonferroni sur les 11 distances intra-mot = {min(1, 11 * p_obs[J5_IN]):.4f}')

# par section et par moitié
off = N + POSMAX + 1 + 2
sec_obs, sec_nul = obs_x[off:off + 9], X_lp[:, off:off + 9]
zs = (sec_obs - sec_nul.mean(0)) / sec_nul.std(0, ddof=1)
print('\nE_in(5) par section (obs / attendu, z) :')
for k, s in enumerate(SECS):
    print(f'   {s.name:8s} {int(sec_obs[k]):3d} / {sec_nul[:, k].mean():5.1f}   z = {zs[k]:+.2f}')
mo_obs, mo_nul = obs_x[off + 9:off + 27], X_lp[:, off + 9:off + 27]
h_obs = np.array([mo_obs[0::2].sum(), mo_obs[1::2].sum()])
h_nul = np.stack([mo_nul[:, 0::2].sum(1), mo_nul[:, 1::2].sum(1)], 1)
zh = (h_obs - h_nul.mean(0)) / h_nul.std(0, ddof=1)
print(f'moitiés (1re / 2e moitié des mots de chaque section) : {int(h_obs[0])} / {h_nul[:, 0].mean():.1f} '
      f'(z = {zh[0]:+.2f}) ; {int(h_obs[1])} / {h_nul[:, 1].mean():.1f} (z = {zh[1]:+.2f})')
print('NB : ces sous-ensembles ne sont PAS des données indépendantes de celles qui ont servi à repérer l\'écho.')
print(temps(), flush=True)

# ============================================================================ témoins sur de l'anglais
titre('2. Témoins : faux chiffrés en chaîne sur de l\'anglais (même structure en sections), nul recalibré B = 500')
REF = C.reference_english_words()
TAILLES = [len(s) for s in SECS]
RD = 86 / LP.n


def extrait(rng):
    """Mots anglais consécutifs remplissant 9 sections de tailles ≈ celles du LP."""
    i = int(rng.integers(0, len(REF) - 20000))
    secs = []
    for t in TAILLES:
        mots, tot = [], 0
        while tot < t:
            mots.append(REF[i]); tot += len(REF[i]); i += 1
        secs.append(mots)
    return secs


def chiffre_chaine(secs, rng, frac=0.0, cle_livre=False):
    """Chaîne c_i = c_{i-1} + Δ_i. Règle E56w dans une fraction `frac` des mots."""
    sig, tau = rng.permutation(N), rng.permutation(N)
    if cle_livre:
        k_secs = extrait(rng)
        kflat = [x for mots in k_secs for m in mots for x in m]
    out, ik = [], 0
    for mots in secs:
        cprev = int(rng.integers(N))
        cs = []
        for m in mots:
            regle = rng.random() < frac
            cm = []
            for j, p in enumerate(m):
                if rng.random() < RD:
                    dlt = 0
                elif cle_livre:
                    dlt = 1 + (sig[p] + tau[kflat[ik % len(kflat)]]) % 28
                else:
                    dlt = int(rng.integers(1, N))
                ik += 1
                ci = (cprev + dlt) % N
                if regle and j >= 5 and m[j] == m[j - 5]:
                    ci = cm[j - 5]
                cm.append(ci)
                cprev = ci
            cs.append(cm)
        out.append(cs)
    return out


CONDS = [('T0  (négatif, chaîne uniforme)', 0.0, False), ('T25 (E56w dans 25 % des mots)', 0.25, False),
         ('T50 (E56w dans 50 % des mots)', 0.50, False), ('TL  (négatif, chaîne à clé-livre)', 0.0, True),
         # AJOUT NON PRÉ-ENREGISTRÉ (décidé après un essai rapide, B réduit) : sur cet anglais, T50 donne un excès
         # ≈ 55 paires, bien plus que celui du LP (≈ 31) ; T30 vise un excès du même ordre que le LP pour mesurer
         # la puissance À LA TAILLE D'EFFET OBSERVÉE. Ne change aucun critère.
         ('T30 (AJOUT post hoc, excès ≈ LP)', 0.30, False)]
rng_t = np.random.default_rng(4502)
PUISS = {}
for nom, frac, cl in CONDS:
    det, zl, exc, arg = 0, [], [], []
    for rep in range(N_REP):
        secs = extrait(rng_t)
        cs = chiffre_chaine(secs, rng_t, frac, cl)
        Jt = Jeu(cs)
        ot = Jt.stats(Jt.c)
        St, _, _ = echantillons_nuls(Jt, Jt.c, B_TEM, rng_t)
        zt, mut, _, p1t, _ = max_t(ot, St)
        det += p1t[J5_IN] < ALPHA
        zl.append(zt[J5_IN]); exc.append(ot[J5_IN] - mut[J5_IN]); arg.append(lab(int(np.argmax(zt))))
    PUISS[nom[:3].strip()] = det / N_REP
    vals, cnt = np.unique(arg, return_counts=True)
    top = ', '.join(f'{v.strip()}:{c}' for v, c in sorted(zip(vals, cnt), key=lambda t: -t[1])[:3])
    print(f'{nom:38s} détection {det:2d}/{N_REP}  z_in(5) médian {np.median(zl):+.2f}  '
          f'excès médian {np.median(exc):+.1f}  argmax z : {top}   {temps()}', flush=True)
info = PUISS['T50'] >= 0.8 and PUISS['T0'] <= 0.05 and PUISS['TL'] <= 0.05
print(f'\nTest informatif (puissance T50 ≥ 0,8 et faux positifs T0, TL ≤ 0,05) : {"OUI" if info else "NON"}')

# ============================================================================ pages résolues
titre('3. Contrôles : pages RÉSOLUES (chiffré) et leur clair anglais')
MONO = ['0_warning', '0_wisdom', '0_koan_1', '0_loss_of_divinity', 'jpg229', 'p57_parable']
POLY = ['0_welcome', 'jpg107-167', 'p56_an_end']
rng_r = np.random.default_rng(4503)
for nom, liste, plain in [('chiffré, clair/monoalphabétique', MONO, False), ('chiffré, polyalphabétique', POLY, False),
                          ('CLAIR anglais des 9 pages résolues', MONO + POLY, True)]:
    secs = [(C.load_plain(n) if plain else C.load(n)).words for n in liste]
    Jr = Jeu(secs)
    orr = Jr.stats(Jr.c)
    Sr, _, accr = echantillons_nuls(Jr, Jr.c, B_RES, rng_r)
    zr, mur, _, p1r, _ = max_t(orr, Sr)
    print(f'\n{nom} : {Jr.n} runes, doublets {Jr.doublets_par_section(Jr.c).sum()}, '
          f'paires intra d=5 : {Jr.npaires[J5_IN]}')
    print('   z intra  : ' + ' '.join(f'{d}:{zr[i]:+.1f}' for i, d in enumerate(DS)))
    print('   z inter  : ' + ' '.join(f'{d}:{zr[ND + i]:+.1f}' for i, d in enumerate(DS)))
    print(f'   E_in(5) = {orr[J5_IN]} / {mur[J5_IN]:.1f} ; p_adj(1) = {p1r[J5_IN]:.3f} ; '
          f'statistique max : {lab(int(np.argmax(zr))).strip()} (p_adj {p1r.min():.3f})')
print(temps(), flush=True)

# ============================================================================ transcription indépendante
titre('4. Transcription indépendante')
URLS = ['https://raw.githubusercontent.com/rtkd/iddqd/master/liber-primus__transcription--master.txt']
txt_ind = None
for u in URLS:
    try:
        with urllib.request.urlopen(u, timeout=20) as f:
            t = f.read().decode('utf-8', 'replace')
        if sum(ch in RUNES for ch in t) > 10000:
            txt_ind = t
    except Exception as ex:  # noqa: BLE001
        print(f'   {u} : inaccessible ({type(ex).__name__}: {ex})')
if txt_ind is None:
    print('   NON FAIT : aucune transcription indépendante accessible depuis cette session (accès GitHub à d\'autres\n'
          '   dépôts refusé par la session ; URL brute → 404). Le dépôt ne contient que la transcription relikd.\n'
          '   Conséquence (protocole 6c) : quel que soit le résultat du critère principal, l\'écho reste NON VALIDÉ.')

# ============================================================================ secondaires + interprétation
titre('5. Analyses secondaires (exploratoires) et interprétation dans le modèle en chaîne')
from scipy import stats as st  # noqa: E402


def chi2_vs_nul(o, X):
    """χ² de o contre la moyenne nulle, p empirique par le nul (même χ² calculé sur chaque échantillon)."""
    m = X.mean(0)
    m[m == 0] = 1e-9
    c_obs = ((o - m) ** 2 / m).sum()
    c_nul = ((X - m) ** 2 / m).sum(1)
    return c_obs, (c_nul >= c_obs).mean()


def chi2_forme(o, X):
    """Même chose, mais sur la FORME seule (proportions) : l'attendu est remis à l'échelle du total de chaque
    vecteur. Précision ajoutée après l'essai rapide : le χ² « brut » de S2 mélange forme et excès global."""
    prop = (X / np.maximum(X.sum(1, keepdims=True), 1)).mean(0)
    prop[prop == 0] = 1e-9
    def chi(v):
        e = prop * v.sum(-1, keepdims=True)
        return ((v - e) ** 2 / e).sum(-1)
    c_obs = chi(o[None, :])[0]
    return c_obs, (chi(X) >= c_obs).mean()


h1o, h1n = obs_x[1:N], X_lp[:, 1:N]                     # S1 : différences hors 0
c1, ps1 = chi2_vs_nul(h1o, h1n)
h2o, h2n = obs_x[N:N + POSMAX + 1], X_lp[:, N:N + POSMAX + 1]
c2, ps2 = chi2_vs_nul(h2o, h2n)
s3o, s3n = obs_x[N + POSMAX + 1], X_lp[:, N + POSMAX + 1]
s4o, s4n = obs_x[N + POSMAX + 2], X_lp[:, N + POSMAX + 2]
ps3 = (s3n >= s3o).mean()
ps4 = (s4n >= s4o).mean()
ps = np.array([ps1, ps2, ps3, ps4])
ordre = np.argsort(ps)
holm = np.empty(4)
cum = 0
for k, j in enumerate(ordre):
    cum = max(cum, min(1, (4 - k) * ps[j]))
    holm[j] = cum
print(f'S1 différences (c_i − c_(i−5)) mod 29 ≠ 0 dans les mots : χ² = {c1:.1f}, p = {ps1:.4f}, Holm {holm[0]:.4f}')
print(f'S2 position de départ des échos (0..5, ≥6) : obs {h2o.astype(int).tolist()} ; '
      f'att {np.round(h2n.mean(0), 1).tolist()} ; χ² = {c2:.1f}, p = {ps2:.4f}, Holm {holm[1]:.4f}')
print(f'S3 bigrammes répétés à d = 5 : {int(s3o)} / {s3n.mean():.2f}, p = {ps3:.4f}, Holm {holm[2]:.4f}')
print(f'S4 échos emboîtés (d = 5 et d = 3 au centre) : {int(s4o)} / {s4n.mean():.2f}, p = {ps4:.4f}, Holm {holm[3]:.4f}')
c1f, ps1f = chi2_forme(h1o, h1n)
c2f, ps2f = chi2_forme(h2o, h2n)
print(f'   précision (forme seule, attendu remis au total observé ; ajout post hoc) : S1 χ² = {c1f:.1f}, p = {ps1f:.4f} ; '
      f'S2 χ² = {c2f:.1f}, p = {ps2f:.4f}')
print(f'(Interprétées seulement si le critère principal passe : {"oui" if CRIT else "NON — à titre descriptif"})')

# runes portant l'écho
rno = obs_x[-N:]
rnn = X_lp[:, -N:]
zr_ = (rno - rnn.mean(0)) / np.maximum(rnn.std(0, ddof=1), 1e-9)
top = np.argsort(-zr_)[:4]
mxn = ((rnn - rnn.mean(0)) / np.maximum(rnn.std(0, ddof=1), 1e-9)).max(1)
print('runes des échos (les 4 plus en excès) : ' +
      ', '.join(f'{RUNES[t]}({LATIN[t]}) {int(rno[t])}/{rnn[:, t].mean():.1f} z={zr_[t]:+.1f}' for t in top) +
      f' ; p(max z sur 29 runes) = {(mxn >= zr_.max()).mean():.3f}')

# incréments aux sites d'écho : Δc_(a+1..b), u = Δc − 1 mod 28
e5 = LP.c[a5] == LP.c[b5]
dc = np.stack([(LP.c[a5 + k] - LP.c[a5 + k - 1]) % N for k in range(1, 6)], 1)   # 5 incréments
n0_ech = (dc[e5] == 0).sum(1)
n0_aut = (dc[~e5] == 0).sum(1)
print(f'\nModèle en chaîne : c_i = c_(i−5) ⇔ Δc_(i−4)+…+Δc_i ≡ 0 (mod 29). Sites d\'écho intra-mot : {e5.sum()}.')
print(f'   doublets (Δc = 0) parmi les 5 incréments : {n0_ech.sum()} aux échos ({n0_ech.mean():.3f}/site) contre '
      f'{n0_aut.mean():.3f}/site ailleurs')
u = (dc - 1) % 28
print('   moyenne des u par rang (1..5) aux échos : ' + ' '.join(f'{v:.1f}' for v in u[e5].mean(0)) +
      ' ; ailleurs : ' + ' '.join(f'{v:.1f}' for v in u[~e5].mean(0)) + ' (uniforme : 13,5)')
# sommes partielles : Δc_(i−4)+Δc_(i−3) etc. ; symétrie Δc_k + Δc_(6−k) ?
sym = ((dc[:, 0] + dc[:, 4]) % N == 0) & ((dc[:, 1] + dc[:, 3]) % N == 0)
print(f'   motif « miroir » (Δ1+Δ5 ≡ 0 et Δ2+Δ4 ≡ 0, d\'où Δ3 ≡ 0) : {sym[e5].sum()} sites sur {e5.sum()}')
for k in range(5):
    tab = np.bincount(dc[e5, k], minlength=N)[1:]
    pch = st.chisquare(tab).pvalue
    print(f'   Δc au rang {k + 1} aux échos : χ² uniformité 1..28 p = {pch:.3f}')
print(temps())

# ============================================================================ verdict
titre('6. VERDICT')
print(f'Critère principal (p_adj(E_in(5)) < {ALPHA}) : p_adj = {p1[J5_IN]:.4f}, z = {z[J5_IN]:+.2f} → '
      f'{"tient" if CRIT else "ne tient pas"} sur le LP.')
print(f'Puissance du test : T25 {PUISS["T25"]:.2f}, T30 (post hoc) {PUISS["T30"]:.2f}, T50 {PUISS["T50"]:.2f} ; faux positifs : T0 {PUISS["T0"]:.2f}, '
      f'TL {PUISS["TL"]:.2f} → test {"informatif" if info else "NON informatif"}.')
print('Données indépendantes : NON DISPONIBLES (transcription indépendante inaccessible) → aucun signal validé.')
print(f'Durée totale : {time.time() - T0:.0f} s')
