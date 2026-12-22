"""E23 — Quels générateurs de clé « naturels pour Cicada » donnent un incrément s_i nul avec P ≈ 1/151 ?

Fait établi (E1, E3) : le chiffré se comporte comme une chaîne c_i = c_{i−1} + s_i (mod 29), avec
s_i uniforme sur 1..28 et s_i = 0 (doublet) avec une probabilité ≈ 0,66 % (86 / 12 947), indépendante
du clair, de la position dans le mot et de la section.

On passe en revue des générateurs de s plausibles pour Cicada (nombres premiers, indicatrice d'Euler,
produits de valeurs gématriques, réductions modulaires, chiffres, octets…) et l'on chiffre pour chacun :
  1. P(s = 0) : exacte quand c'est possible, sinon simulée ou mesurée le long de la suite ;
     écart à l'observation en unités σ_obs = √(p(1−p)/n) et p-valeur binomiale de « 86 sur 12 947 » ;
  2. uniformité du reste : loi exacte (ou asymptotique) q sur 1..28 → paramètre de non-centralité
     λ = n · 28 · Σ (q_k − 1/28)² pour n = 12 861 tirages non nuls ; probabilité, sous ce générateur,
     d'obtenir un χ² ≤ 41,2 (valeur observée, 27 ddl) ; plus le χ² d'un échantillon de 12 947 tirages ;
  3. indépendance de s_i et s_{i−1} : χ² de contingence 28 × 28 (paires non nulles) sur un échantillon
     de la longueur du livre, et nombre de doublets consécutifs « 0 puis 0 » ;
  4. pour les générateurs où le clair intervient : le doublet dépend-il du clair ? (contredit par E2).

Le clair anglais des simulations est Guerre et Paix translittéré en runes (corpus de référence du dépôt).
Remarque : on ne modélise ici que la LOI de s. Qu'un tel s puisse porter un clair déchiffrable est une
contrainte distincte (voir RAPPORT §3 et §5 : 29 lettres ne tiennent pas dans 28 incréments non nuls).
"""
import math

import numpy as np
from scipy import stats as st

from lp import corpus as C
from lp.gematria import N, PRIMES, RUNES, LATIN, INDEX

rng = np.random.default_rng(3301)
NZ = N - 1  # 28 valeurs non nulles
IDX_N = INDEX['ᚾ']  # la rune qui vaut 29

# ---------------------------------------------------------------------------------------------
# 0. Observation
# ---------------------------------------------------------------------------------------------
secs = C.unsolved()
s_obs_parts = [np.diff(np.array(s.runes)) % N for s in secs]
s_obs = np.concatenate(s_obs_parts)
N_PAIRS = s_obs.size
K0 = int((s_obs == 0).sum())
P_OBS = K0 / N_PAIRS
SIG = math.sqrt(P_OBS * (1 - P_OBS) / N_PAIRS)
N_NZ = N_PAIRS - K0
CHI2_OBS = st.chisquare(np.bincount(s_obs, minlength=N)[1:]).statistic


def contingence(s_parts):
    """χ² de contingence 28×28 sur les paires (s_{i−1}, s_i) toutes deux non nulles, et nb de « 0,0 »."""
    tab = np.zeros((NZ, NZ))
    zz = 0
    for s in s_parts:
        a, b = s[:-1], s[1:]
        zz += int(((a == 0) & (b == 0)).sum())
        m = (a != 0) & (b != 0)
        np.add.at(tab, (a[m] - 1, b[m] - 1), 1)
    r, c = tab.sum(1), tab.sum(0)
    keep_r, keep_c = r > 0, c > 0
    t = tab[keep_r][:, keep_c]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return float('nan'), 0.0, zz
    exp = np.outer(t.sum(1), t.sum(0)) / t.sum()
    chi = float(((t - exp) ** 2 / exp).sum())
    ddl = (t.shape[0] - 1) * (t.shape[1] - 1)
    return chi, float(st.chi2.sf(chi, ddl)), zz


CHI_IND_OBS, P_IND_OBS, ZZ_OBS = contingence(s_obs_parts)

print('== 0. Observation (12 956 runes non résolues, paires internes aux 9 sections)')
print(f'paires : {N_PAIRS} ; s = 0 : {K0} → P = {P_OBS:.5f} ± {SIG:.5f}  (≈ 1/{1/P_OBS:.0f})')
print(f'χ² d\'uniformité de s sur 1..28 : {CHI2_OBS:.1f} (27 ddl, p = {st.chi2.sf(CHI2_OBS, 27):.3f})')
print(f'indépendance s_i / s_{{i−1}} : χ² 28×28 = {CHI_IND_OBS:.0f} (729 ddl), p = {P_IND_OBS:.3f} ; '
      f'« 0 puis 0 » : {ZZ_OBS} (attendu {N_PAIRS * P_OBS**2:.2f})')

# ---------------------------------------------------------------------------------------------
# Outils : nombres premiers, fonctions arithmétiques, clair anglais
# ---------------------------------------------------------------------------------------------
LIM = 2_000_000
crible = np.ones(LIM + 1, bool)
crible[:2] = False
for k in range(2, int(LIM ** 0.5) + 1):
    if crible[k]:
        crible[k * k::k] = False
PR = np.nonzero(crible)[0].astype(np.int64)  # 2, 3, 5, …
PI = np.cumsum(crible)  # π(n)

NA = 1_000_000  # pour les fonctions arithmétiques (densité asymptotique)
phi = np.arange(NA + 1, dtype=np.int64)
for p in PR[PR <= NA]:
    phi[p::p] -= phi[p::p] // p
sigma = np.zeros(NA + 1, dtype=np.int64)
tau = np.zeros(NA + 1, dtype=np.int64)
for d in range(1, NA + 1):
    sigma[d::d] += d
    tau[d::d] += 1

eng = np.array([r for w in C.reference_english_words() for r in w], dtype=np.int64)
F_ENG = np.bincount(eng, minlength=N) / eng.size
GP = np.array(PRIMES, dtype=np.int64)  # valeur gématrique de chaque rune
GPm = GP % N  # ᚾ → 0

# ---------------------------------------------------------------------------------------------
# Générateurs : chacun fournit p0, la loi q sur 1..28 (asymptotique/exacte), un échantillon en
# morceaux (pour χ² et contingence), un drapeau « dépend du clair » et un caractère naturel/ad hoc.
# ---------------------------------------------------------------------------------------------
resultats = []


def loi(dist29):
    d = np.asarray(dist29, float)
    d = d / d.sum()
    return d[0], d[1:] / d[1:].sum() if d[1:].sum() > 0 else np.full(NZ, 1 / NZ)


def ajoute(nom, famille, p0, q, echant, mode, clair=None, nature='naturel', note=''):
    resultats.append(dict(nom=nom, famille=famille, p0=float(p0), q=np.asarray(q, float),
                          echant=echant, mode=mode, clair=clair, nature=nature, note=note))


def echant_iid(dist29, n=N_PAIRS):
    return [rng.choice(N, size=n, p=np.asarray(dist29) / np.sum(dist29))]


def morceaux_anglais():
    """Un texte anglais continu découpé comme les 9 sections (longueurs réelles)."""
    out = []
    for s in secs:
        o = int(rng.integers(0, eng.size - len(s)))
        out.append(eng[o:o + len(s) - 1])
    return out


# --- A. Référence -----------------------------------------------------------------------------
ref = np.full(N, (1 - P_OBS) / NZ)
ref[0] = P_OBS
ajoute('mélange ε = 1/151, sinon uniforme 1..28', 'référence', P_OBS, np.full(NZ, 1 / NZ),
       echant_iid(ref), 'exact', nature='ad hoc', note='modèle descriptif, pas un générateur')
ajoute('Vigenère : s uniforme sur 0..28', 'référence', 1 / N, np.full(NZ, 1 / NZ),
       echant_iid(np.ones(N)), 'exact')

# --- B. Produits de valeurs gématriques (0 ⇔ un facteur vaut 29 = ᚾ) ----------------------------
# clé uniforme sur les 29 runes ; produit de m facteurs gématriques mod 29
for m in (1, 2, 3):
    d = np.zeros(N)
    np.add.at(d, GPm, 1)  # un facteur (np.add.at : GPm contient des doublons)
    dist = d.copy()
    for _ in range(m - 1):
        nd = np.zeros(N)
        for a in range(N):
            for b in range(N):
                nd[(a * b) % N] += dist[a] * d[b]
        dist = nd
    p0, q = loi(dist)
    ajoute(f'produit de {m} premier(s) gématrique(s) de clé uniforme', 'produits gématriques', p0, q,
           echant_iid(dist), 'exact', note='0 ⇔ une rune ᚾ dans la clé')

# a = premier du CLAIR (anglais), b = premier de la clé (uniforme ou anglais)
for cle in ('uniforme', 'anglaise'):
    fk = np.full(N, 1 / N) if cle == 'uniforme' else F_ENG
    dist = np.zeros(N)
    for a in range(N):
        for b in range(N):
            dist[(GPm[a] * GPm[b]) % N] += F_ENG[a] * fk[b]
    p0, q = loi(dist)
    parts = []
    for pt in morceaux_anglais():
        k = rng.choice(N, size=pt.size, p=fk) if cle == 'uniforme' else \
            eng[(o := int(rng.integers(0, eng.size - pt.size))):o + pt.size]
        parts.append((GPm[pt] * GPm[k]) % N)
    # dépendance au clair : P(0 | clair = ᚾ) contre P(0 | clair ≠ ᚾ)
    ajoute(f'premier(clair) × premier(clé {cle}) mod 29', 'produits gématriques', p0, q, parts, 'exact',
           clair=f'P(0 | clair=ᚾ) = 1, P(0 | clair≠ᚾ) = {fk[IDX_N]:.3f}', note=f'f(ᚾ) anglais = {F_ENG[IDX_N]:.3f}')

# --- C. Suites arithmétiques le long de n -------------------------------------------------------
def suite(nom, famille, f_long, f_livre, note='', nature='naturel'):
    """f_long : valeurs asymptotiques (grand échantillon) ; f_livre(n0) : valeurs pour n = n0, n0+1, …"""
    long = np.asarray(f_long) % N
    p0, q = loi(np.bincount(long, minlength=N))
    for n0, tag in ((1, 'n=1'), (3301, 'n=3301')):
        seq = np.asarray(f_livre(n0, N_PAIRS + 9)) % N
        parts, o = [], 0
        for sp in s_obs_parts:  # même découpage que le livre (la suite continue d'une section à l'autre)
            parts.append(seq[o:o + sp.size])
            o += sp.size + 1
        p0_livre = float(np.mean(np.concatenate(parts) == 0))
        ajoute(f'{nom} [{tag}]', famille, p0_livre, q, parts, f'suite (asympt. {p0:.4f})', note=note, nature=nature)


NN = np.arange(NA + 1)
suite('φ(n) mod 29', 'Euler / premiers', phi[1:], lambda a, L: phi[a:a + L],
      note='0 ⇔ n a un facteur premier ≡ 1 (mod 29) ou 29² | n')
suite('σ(n) mod 29', 'Euler / premiers', sigma[1:], lambda a, L: sigma[a:a + L])
suite('τ(n) mod 29 (nb de diviseurs)', 'Euler / premiers', tau[1:], lambda a, L: tau[a:a + L])
suite('q_n mod 29 (n-ième premier)', 'Euler / premiers', PR, lambda a, L: PR[a - 1:a - 1 + L],
      note='0 seulement pour q = 29')
suite('(q_n − 1) mod 29 = φ(q_n) (page 56)', 'Euler / premiers', PR - 1, lambda a, L: PR[a - 1:a - 1 + L] - 1,
      note='0 ⇔ q ≡ 1 (mod 29) : densité 1/28')
for k in (2, 3, 5):
    cs = np.concatenate([[0], np.cumsum(PR)])
    sk = cs[k:] - cs[:-k]
    suite(f'somme de {k} premiers consécutifs mod 29', 'Euler / premiers', sk, lambda a, L, sk=sk: sk[a - 1:a - 1 + L])
cs = np.cumsum(PR)
suite('somme cumulée des premiers mod 29', 'Euler / premiers', cs, lambda a, L: cs[a - 1:a - 1 + L])
suite('π(n) mod 29', 'Euler / premiers', PI[1:NA + 1], lambda a, L: PI[a:a + L])
gaps = np.diff(PR)
suite('écart entre premiers q_{n+1} − q_n mod 29', 'Euler / premiers', gaps, lambda a, L: gaps[a - 1:a - 1 + L],
      note='0 ⇔ écart = 58, 116… (rare) mais écarts pairs')
suite('(q_n · q_{n+1}) mod 29', 'Euler / premiers', PR[:-1] * PR[1:], lambda a, L: PR[a - 1:a - 1 + L] * PR[a:a + L])
pw = np.array([pow(2, int(n), N) for n in range(1, 40000)])
suite('2^n mod 29 (racine primitive)', 'Euler / premiers', pw, lambda a, L: np.array([pow(2, int(n), N) for n in range(a, a + L)]),
      note='jamais 0, période 28')
fib = [0, 1]
for _ in range(40000):
    fib.append((fib[-1] + fib[-2]) % N)
fib = np.array(fib[1:])
suite('Fibonacci F_n mod 29', 'Euler / premiers', fib, lambda a, L: fib[a - 1:a - 1 + L])

# --- D. Réductions modulaires, chiffres, octets ---------------------------------------------------
def uniforme_sur(valeurs):
    v = np.asarray(valeurs) % N
    return np.bincount(v, minlength=N).astype(float)


# x uniforme sur 1..M puis mod 29 : la classe 0 reçoit ⌊M/29⌋ éléments → P(0) ≥ … ; on cherche le M optimal
best = min(range(29, 2000), key=lambda M: abs((M // 29) / M - P_OBS))
print(f'\n[info] x uniforme sur 1..M, s = x mod 29 : P(0) = ⌊M/29⌋/M ; le plus proche de 1/151 sur M ∈ [29, 2000] '
      f'est M = {best} → P(0) = {(best // 29) / best:.4f} (jamais < 1/57 = 0,0175 ; tend vers 1/29)')
for M in (best, 151, 256, 100):
    d = uniforme_sur(np.arange(1, M + 1))
    p0, q = loi(d)
    ajoute(f'x uniforme sur 1..{M}, s = x mod 29', 'réduction modulaire', p0, q, echant_iid(d), 'exact')
d = uniforme_sur(np.arange(0, 151))
ajoute('x uniforme sur 0..150, s = x mod 29', 'réduction modulaire', *loi(d), echant_iid(d), 'exact')
d = uniforme_sur(np.arange(0, 256))
ajoute('octet 0..255, s = x mod 29', 'octets / chiffres', *loi(d), echant_iid(d), 'exact')
d = uniforme_sur(np.arange(0, 10))
ajoute('chiffre décimal 0..9, s = chiffre', 'octets / chiffres', *loi(d), echant_iid(d), 'exact')
d = uniforme_sur(np.arange(0, 100))
ajoute('deux chiffres 00..99, s = x mod 29', 'octets / chiffres', *loi(d), echant_iid(d), 'exact')


def zero_rare(M):
    """x uniforme sur 0..M−1 ; s = 0 si x = 0, sinon 1 + ((x − 1) mod 28)."""
    d = np.zeros(N)
    d[0] = 1
    for x in range(1, M):
        d[1 + (x - 1) % NZ] += 1
    return d


for M, nat, nm in ((256, 'naturel', 'octet : s = 0 si x = 0, sinon 1 + (x−1) mod 28'),
                   (65536, 'naturel', 'mot de 16 bits : idem'),
                   (100, 'naturel', 'deux chiffres : s = 0 si 00, sinon 1 + (x−1) mod 28'),
                   (151, 'ad hoc', 'x ∈ 0..150 : s = 0 si x = 0, sinon 1 + (x−1) mod 28'),
                   (141, 'ad hoc', 'x ∈ 0..140 (1 + 5·28) : idem'),
                   (169, 'ad hoc', 'x ∈ 0..168 (1 + 6·28 = 13²) : idem')):
    d = zero_rare(M)
    ajoute(nm, 'octets / chiffres', *loi(d), echant_iid(d), 'exact', nature=nat)

# --- E. Constructions où 1/151 apparaît par le choix d'un ensemble de premiers ---------------------
# q tiré uniformément parmi les m premiers nombres premiers, produit de j tels premiers, réduit mod 29 :
# 0 ⇔ l'un des facteurs vaut 29, donc P(0) = 1 − (1 − 1/m)^j.
cand = []
for m, mnom in ((29, '29 premiers (= gématrie)'), (100, '100 premiers'), (151, '151 premiers'),
                (168, 'premiers < 1000'), (302, '302 premiers'), (464, 'premiers ≤ 3301'),
                (1000, '1000 premiers'), (3301, '3301 premiers')):
    base = np.bincount(PR[:m] % N, minlength=N).astype(float)
    dist = base.copy()
    for j in range(1, 5):
        if j > 1:
            nd = np.zeros(N)
            for a in range(N):
                for b in range(N):
                    nd[(a * b) % N] += dist[a] * base[b]
            dist = nd
        p0 = 1 - (1 - 1 / m) ** j
        cand.append((abs(p0 - P_OBS) / SIG, m, mnom, j, dist.copy()))
print('\n[info] produit de j premiers tirés parmi les m premiers nombres premiers, mod 29 : P(0) = 1 − (1 − 1/m)^j')
print('       ' + '  '.join(f'{mnom}: ' + ', '.join(f'j={j}→{(1-(1-1/m)**j):.4f}' for j in range(1, 5))
                          for _, m, mnom, _, _ in cand[::4]))
for zz, m, mnom, j, dist in sorted(cand)[:6]:
    p0, q = loi(dist)
    ajoute(f'produit de {j} premier(s) uniformes parmi les {mnom}', 'ensemble de premiers', p0, q,
           echant_iid(dist), 'exact', nature='semi-naturel (m et j choisis)')

# --- F. Deux conditions rares qui coïncident, et clé anglaise -------------------------------------
# F1 : s = 0 ⇔ (rune de clé = ᚾ) ET (rune de clé précédente = ᚾ) ; sinon uniforme : (1/29)² trop rare
p_and = (1 / N) ** 2
d = np.full(N, (1 - p_and) / NZ)
d[0] = p_and
ajoute('0 ⇔ deux runes de clé uniformes consécutives valent ᚾ', 'coïncidences', p_and, np.full(NZ, 1 / NZ),
       echant_iid(d), 'exact')
# F2 : s = 0 ⇔ (clé = ᚾ, prob 1/29) ET (clair en tête de mot, prob ≈ 0,22) → dépend de la position
pos_tete = 1 / np.mean([len(w) for w in C.reference_english_words()[:200000]])
p_f2 = pos_tete / N
d = np.full(N, (1 - p_f2) / NZ)
d[0] = p_f2
ajoute('0 ⇔ clé = ᚾ ET première lettre du mot', 'coïncidences', p_f2, np.full(NZ, 1 / NZ), echant_iid(d), 'exact',
       clair='le doublet serait toujours en tête de mot (E1/E2 : position indifférente)', nature='ad hoc')
# F3 : clé = texte anglais ; s = 0 ⇔ rune de clé = r (rune anglaise de fréquence ≈ 1/151) ;
#      sinon s = (k − r) · 2^p mod 29 (produit dans le groupe multiplicatif ; p = clair anglais)
r = int(np.argmin(np.abs(F_ENG - P_OBS)))
dk = np.zeros(N)
for k in range(N):
    dk[(k - r) % N] += F_ENG[k]
dp = np.zeros(N)
for p in range(N):
    dp[pow(2, p, N)] += F_ENG[p]
dist = np.zeros(N)
for a in range(N):
    for b in range(N):
        dist[(a * b) % N] += dk[a] * dp[b]
parts = []
for pt in morceaux_anglais():
    o = int(rng.integers(0, eng.size - pt.size))
    k = eng[o:o + pt.size]
    parts.append((((k - r) % N) * np.array([pow(2, int(x), N) for x in pt])) % N)
ajoute(f'clé anglaise, 0 ⇔ clé = {RUNES[r]} ({LATIN[r]}, f = {F_ENG[r]:.4f}), sinon (k−r)·2^p', 'coïncidences',
       *loi(dist), parts, 'exact', nature='ad hoc')

# ---------------------------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------------------------
for R in resultats:
    p0 = R['p0']
    R['z'] = (p0 - P_OBS) / SIG
    R['p_taux'] = float(st.binomtest(K0, N_PAIRS, p0).pvalue) if 0 < p0 < 1 else 0.0
    q = R['q']
    lam = N_NZ * NZ * float(((q - 1 / NZ) ** 2).sum())
    R['lam'] = lam
    R['p_unif'] = float(st.ncx2.cdf(CHI2_OBS, 27, lam)) if lam > 1e-9 else float(st.chi2.cdf(CHI2_OBS, 27))
    allv = np.concatenate(R['echant'])
    cnt = np.bincount(allv, minlength=N)[1:]
    R['chi2_ech'] = float(st.chisquare(cnt + 1e-12).statistic) if cnt.sum() else float('nan')
    R['chi_ind'], R['p_ind'], R['zz'] = contingence(R['echant'])
    if R['p_taux'] < 1e-3:
        v = 'exclu par le taux de 0'
    elif R['p_unif'] < 0.01:
        v = 'exclu par la non-uniformité'
    elif R['p_ind'] < 1e-3:
        v = 'exclu par la dépendance s_i/s_{i−1}'
    elif R['clair']:
        v = 'exclu : le 0 dépend du clair (E2)'
    else:
        v = 'compatible'
    R['verdict'] = v
    R['rang'] = (v != 'compatible', ['compatible', 'exclu : le 0 dépend du clair (E2)', 'exclu par la dépendance s_i/s_{i−1}',
                                     'exclu par la non-uniformité', 'exclu par le taux de 0'].index(v), abs(R['z']))

print('\n== Détail par générateur')
for R in resultats:
    print(f"- [{R['famille']}] {R['nom']}")
    print(f"    P(0) = {R['p0']:.5f} ({R['mode']}) ; écart = {R['z']:+.1f} σ ; p(86 sur {N_PAIRS}) = {R['p_taux']:.2g}")
    print(f"    reste sur 1..28 : λ = {R['lam']:.1f} → E[χ²] ≈ {27 + R['lam']:.1f} ; P(χ² ≤ {CHI2_OBS:.1f}) = {R['p_unif']:.3g} ;"
          f" χ² d'un échantillon = {R['chi2_ech']:.1f}")
    print(f"    indépendance : χ² 28×28 = {R['chi_ind']:.0f}, p = {R['p_ind']:.2g} ; « 0 puis 0 » = {R['zz']}")
    if R['clair']:
        print(f"    dépendance au clair : {R['clair']}")
    if R['note']:
        print(f"    note : {R['note']}")
    print(f"    → {R['verdict']} ({R['nature']})")

print('\n== Tableau final (trié par compatibilité)')
print(f"{'générateur':66s} {'P(0)':>8s} {'z':>7s} {'E[χ²]':>8s} {'P(χ²≤obs)':>9s} {'p indép':>8s}  verdict")
for R in sorted(resultats, key=lambda R: R['rang']):
    print(f"{R['nom'][:66]:66s} {R['p0']:8.5f} {R['z']:+7.1f} {27 + R['lam']:8.1f} {R['p_unif']:9.3g} {R['p_ind']:8.2g}  "
          f"{R['verdict']} [{R['nature']}]")

nc = [R for R in resultats if R['verdict'] == 'compatible']
print(f"\n{len(nc)} générateur(s) compatible(s) sur {len(resultats)} :")
for R in nc:
    print(f"  · {R['nom']} [{R['nature']}]")
