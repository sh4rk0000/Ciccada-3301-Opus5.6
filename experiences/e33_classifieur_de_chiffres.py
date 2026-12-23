"""E33 — Identification de la famille de chiffre par apprentissage.

Idée : au lieu de tester une hypothèse à la fois, on fabrique ≈ 45 familles de chiffres appliquées à de
l'anglais réel en runes (Guerre et Paix, C.reference_english_words()), avec des clés et des paramètres
tirés au hasard, on calcule pour chaque chiffré une EMPREINTE statistique (≈ 60 mesures : IoC, doublets,
coïncidences à décalage, loi de Δc, IoC conditionnels, IoC périodiques, longueurs de mots, n-grammes
répétés, etc.), et on entraîne deux classifieurs écrits à la main en numpy :
  - k plus proches voisins (variables standardisées, k = 7) ;
  - forêt d'arbres extrêmement aléatoires (« extra-trees », seuils tirés au hasard, critère de Gini).
Longueurs des chiffrés d'entraînement : celles des 9 sections du LP (308 à 3 008 runes), plus le livre entier.

Témoins :
  - POSITIF 1 : validation croisée à 5 plis sur l'ensemble d'entraînement ;
  - POSITIF 2 (données indépendantes) : chiffrés tenus à l'écart, construits avec un AUTRE clair (fin de
    Guerre et Paix jamais vue à l'entraînement, et le clair résolu du LP lui-même, autre auteur et registre),
    d'autres clés, aux longueurs exactes des sections : le classifieur doit retrouver la famille plantée ;
  - NÉGATIF : bruit uniforme (runes tirées au hasard, structure en mots conservée) : doit tomber dans le
    groupe « masque jetable / indiscernable ».
Beaucoup de familles sont par construction INDISCERNABLES (toute clé assez « aléatoire » donne un chiffré
uniforme) : on regroupe donc les familles en super-familles à partir de la matrice de confusion
(classification ascendante sur la confusion symétrisée), et on rapporte la précision aux deux niveaux.

Sur le Liber Primus : probabilités par section (forêt), voisins (kNN), distance au plus proche voisin
comparée à celle des chiffrés tenus à l'écart (le LP est-il « typique » d'une famille connue ?), et
variables où le LP s'écarte le plus de sa famille la plus proche. Vérification indépendante : les 9
sections sont 9 jeux de données disjoints ; une conclusion n'est retenue que si elle est stable entre
sections. Ablation : on retire les variables qui dépendent des doublets (le trait le plus fort du LP),
pour voir à quoi le LP ressemble « par ailleurs ».

Un seul processus ; ≈ 5 à 10 minutes.
"""
import math
import os
import sys
import time

import numpy as np

from lp import corpus as C
from lp.gematria import N, nth_primes

T0 = time.time()
RNG = np.random.default_rng(33013301)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, 'resultats', 'e33_classifieur_de_chiffres.txt')
_lines = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    _lines.append(s)


# ============================================================== clairs anglais
REF = C.reference_english_words()
WORDS_ALL = REF
CUT = int(len(REF) * 0.70)          # 70 % pour l'entraînement, 30 % (fin du livre) pour les témoins
W_TRAIN, W_TEST = REF[:CUT], REF[CUT:]
# flux de clé courante anglaise : on prend des mots du segment d'entraînement mais à une autre position
KEYFLAT = np.fromiter((x for w in REF for x in w), dtype=np.int64)
LP_PLAIN = []
for n in C.SOLVED:
    LP_PLAIN.extend(C.load_plain(n).words)
LP_LEN = [len(s) for s in C.unsolved()]
PRIMES = np.array(nth_primes(20000), dtype=np.int64)


def tirer_clair(words, L, rng):
    """Mots consécutifs à partir d'un mot aléatoire, au moins 1,3 L runes (marge pour les chiffres qui
    allongent ou raccourcissent). Si le corpus est court (clair LP), on le parcourt circulairement."""
    out, wl = [], []
    i = int(rng.integers(0, len(words)))
    while len(out) < 1.3 * L + 40:
        w = words[i % len(words)]
        out.extend(w)
        wl.append(len(w))
        i += 1
    return np.array(out, dtype=np.int64), wl


def cle_anglaise(n, rng):
    s = int(rng.integers(0, KEYFLAT.size - n - 1))
    return KEYFLAT[s:s + n].copy()


def perm(rng, m=N):
    return rng.permutation(m)


# ============================================================== familles de chiffres
# Chaque fonction : (p, wl, rng) -> c  ou  (c, wl2). c est un tableau d'entiers 0..28.

def f_substitution(p, wl, r):
    return perm(r)[p]


def f_decalage(p, wl, r):
    s = 1 if r.random() < .5 else -1
    return (s * p + r.integers(0, N)) % N


def _vig(p, P, r, sig=False, beaufort=False):
    k = r.integers(0, N, P)
    kk = k[np.arange(p.size) % P]
    q = perm(r)[p] if sig else p
    return (kk - q) % N if beaufort else (q + kk) % N


def f_vig_3_12(p, wl, r): return _vig(p, int(r.integers(3, 13)), r)
def f_vig_13_60(p, wl, r): return _vig(p, int(r.integers(13, 61)), r)
def f_vig_61_400(p, wl, r): return _vig(p, int(r.integers(61, 401)), r)
def f_vig_401_2000(p, wl, r): return _vig(p, int(r.integers(401, 2001)), r)
def f_beaufort(p, wl, r): return _vig(p, int(r.integers(3, 31)), r, beaufort=True)
def f_vig_sigma(p, wl, r): return _vig(p, int(r.integers(3, 31)), r, sig=True)


def f_vig_mult(p, wl, r):
    P = int(r.integers(3, 31))
    k = r.integers(1, N, P)
    return (p * k[np.arange(p.size) % P]) % N


def f_cle_anglaise(p, wl, r):
    return (p + cle_anglaise(p.size, r)) % N


def f_cle_anglaise_st(p, wl, r):
    return (perm(r)[p] + perm(r)[cle_anglaise(p.size, r)]) % N


def f_cle_chiffres(p, wl, r):
    d = r.integers(0, 10, p.size)
    return (perm(r)[p] + perm(r)[d]) % N


def f_masque(p, wl, r):
    return (p + r.integers(0, N, p.size)) % N


def f_autocle_clair(p, wl, r):
    tau = perm(r)
    prev = np.concatenate([[r.integers(0, N)], p[:-1]])
    return (perm(r)[p] + tau[prev]) % N


def f_autocle_clair_lag(p, wl, r):
    Lg = int(r.integers(2, 11))
    prim = r.integers(0, N, Lg)
    prev = np.concatenate([prim, p[:-Lg]])
    return (p + prev) % N


def _chaine(s, r):
    return (np.cumsum(s) + r.integers(0, N)) % N


def f_autocle_chiffre(p, wl, r):
    return _chaine(perm(r)[p], r)


def _chaine_inc(p, k, q, r):
    """c_i = c_{i-1} + s_i, s_i = 1 + ((σ(p) + k) mod 28) ∈ 1..28 ; avec probabilité q, s_i = 0 (doublet)."""
    s = 1 + (perm(r)[p] + k) % 28
    s[r.random(p.size) < q] = 0
    return _chaine(s, r)


def f_chaine_masque_ev(p, wl, r): return _chaine_inc(p, r.integers(0, 28, p.size), r.uniform(0, .04), r)
def f_chaine_masque_0(p, wl, r): return _chaine_inc(p, r.integers(0, 28, p.size), 0., r)
def f_chaine_anglaise_ev(p, wl, r): return _chaine_inc(p, perm(r)[cle_anglaise(p.size, r)], r.uniform(0, .04), r)


def f_chaine_vig_ev(p, wl, r):
    P = int(r.integers(3, 61))
    k = r.integers(0, 28, P)[np.arange(p.size) % P]
    return _chaine_inc(p, k, r.uniform(0, .04), r)


def f_chaine_periodique(p, wl, r):
    P = int(r.integers(3, 61))
    k = r.integers(0, N, P)[np.arange(p.size) % P]
    return _chaine(p + k, r)


def f_saut_collision(p, wl, r, jusqu=False):
    k = r.integers(0, N, 3 * p.size + 10)
    c = np.empty_like(p)
    j, prev = 0, -1
    for i in range(p.size):
        v = (p[i] + k[j]) % N
        j += 1
        if v == prev:
            v = (p[i] + k[j]) % N
            j += 1
            while jusqu and v == prev:
                v = (p[i] + k[j]) % N
                j += 1
        c[i] = v
        prev = v
    return c


def f_saut_jusqu(p, wl, r): return f_saut_collision(p, wl, r, True)


def f_cle_repetitions(p, wl, r):
    rho = r.uniform(.05, .5)
    k = r.integers(0, N, p.size)
    rep = r.random(p.size) < rho
    for i in range(1, p.size):
        if rep[i]:
            k[i] = k[i - 1]
    return (p + k) % N


def f_autosync1(p, wl, r):
    T = np.array([perm(r) for _ in range(N)])
    c = np.empty_like(p)
    prev = int(r.integers(0, N))
    for i in range(p.size):
        prev = T[prev, p[i]]
        c[i] = prev
    return c


def f_autosync2(p, wl, r):
    T = np.argsort(r.random((N * N, N)), axis=1)
    c = np.empty_like(p)
    a, b = int(r.integers(0, N)), int(r.integers(0, N))
    for i in range(p.size):
        v = T[a * N + b, p[i]]
        c[i] = v
        a, b = b, v
    return c


def f_progressive(p, wl, r):
    a = int(r.integers(1, N))
    return (p + a * np.arange(p.size) + r.integers(0, N)) % N


def f_totient(p, wl, r):
    o = int(r.integers(0, 5000))
    k = (PRIMES[o:o + p.size] - 1) % N
    return (perm(r)[p] + k) % N


def f_vig_interruptions(p, wl, r):
    P = int(r.integers(3, 31))
    k = r.integers(0, N, P)
    c = np.empty_like(p)
    j = 0
    for i in range(p.size):
        if p[i] == 0 and r.random() < .5:
            c[i] = 0
        else:
            c[i] = (p[i] + k[j % P]) % N
            j += 1
    return c


def _transpo(p, r):
    w = int(r.integers(5, 31))
    n = p.size - p.size % w
    m = p[:n].reshape(-1, w)
    return np.concatenate([m[:, perm(r, w)].T.ravel(), p[n:]])


def f_transposition(p, wl, r): return _transpo(p, r)
def f_transpo_subst(p, wl, r): return perm(r)[_transpo(p, r)]
def f_transpo_vig(p, wl, r): return _vig(_transpo(p, r), int(r.integers(3, 31)), r)


def f_homophonique(p, wl, r):
    freq = np.bincount(KEYFLAT[:200000], minlength=N)
    order = np.argsort(freq)                      # croissant
    nf = int(r.integers(3, 9))                    # nf paires de lettres rares fusionnées -> nf symboles libérés
    sym_of = {}
    s = 0
    for t in range(nf):
        a, b = order[2 * t], order[2 * t + 1]
        sym_of[a] = [s]; sym_of[b] = [s]; s += 1
    for l in order[2 * nf:]:
        sym_of[l] = [s]; s += 1
    for l in order[::-1][:nf]:                    # homophones supplémentaires pour les plus fréquentes
        sym_of[l].append(s); s += 1
    assert s == N
    sig = perm(r)
    choices = r.random(p.size)
    out = np.array([sym_of[x][int(choices[i] * len(sym_of[x]))] for i, x in enumerate(p)])
    return sig[out]


def _nulls(p, wl, r):
    out, wl2, i = [], [], 0
    lam = r.uniform(.2, .6)
    for L in wl:
        w = list(p[i:i + L]); i += L
        if i > p.size:
            break
        for _ in range(r.poisson(lam)):
            w.insert(int(r.integers(0, len(w) + 1)), int(r.integers(0, N)))
        out.extend(w); wl2.append(len(w))
    return np.array(out, dtype=np.int64), wl2


def f_nulls_subst(p, wl, r):
    q, wl2 = _nulls(perm(r)[p], wl, r)
    return q, wl2


def f_nulls_vig(p, wl, r):
    q, wl2 = _nulls(p, wl, r)
    return _vig(q, int(r.integers(3, 31)), r), wl2


def f_nulls_chaine_ev(p, wl, r):
    q, wl2 = _nulls(p, wl, r)
    return f_chaine_masque_ev(q, wl2, r), wl2


def f_playfair(p, wl, r):
    """Playfair sur une grille 5×6 (29 runes + 1 case de remplissage, notée 29 ; en sortie → rune aléatoire)."""
    g = perm(r, 30)
    pos = np.empty(30, dtype=np.int64); pos[g] = np.arange(30)
    seq, i = [], 0
    pl = list(p)
    while i < len(pl):
        a = pl[i]
        b = pl[i + 1] if i + 1 < len(pl) else 29
        if a == b:
            b = 29; i += 1
        else:
            i += 2
        seq.append((a, b))
    out = []
    for a, b in seq:
        ra, ca = divmod(int(pos[a]), 6); rb, cb = divmod(int(pos[b]), 6)
        if ra == rb:
            x, y = g[ra * 6 + (ca + 1) % 6], g[rb * 6 + (cb + 1) % 6]
        elif ca == cb:
            x, y = g[((ra + 1) % 5) * 6 + ca], g[((rb + 1) % 5) * 6 + cb]
        else:
            x, y = g[ra * 6 + cb], g[rb * 6 + ca]
        out += [x, y]
    out = np.array(out)
    m = out == 29
    out[m] = r.integers(0, N, m.sum())
    return out


def f_bifide(p, wl, r):
    """Bifide sur une grille 6×6 (29 runes + 7 cases vides ; une case vide en sortie → rune aléatoire)."""
    g = perm(r, 36)
    pos = np.empty(36, dtype=np.int64); pos[g] = np.arange(36)
    P = int(r.integers(4, 12))
    n = p.size - p.size % P
    out = []
    for s in range(0, n, P):
        blk = pos[p[s:s + P]]
        rows, cols = blk // 6, blk % 6
        seq = np.concatenate([rows, cols])
        out.extend(g[seq[0::2] * 6 + seq[1::2]])
    out = np.array(out)
    m = out >= N
    out[m] = r.integers(0, N, m.sum())
    return out


def f_digraphique(p, wl, r):
    n = p.size - p.size % 2
    t = perm(r, N * N)[p[0:n:2] * N + p[1:n:2]]
    return np.stack([t // N, t % N], 1).ravel()


def _hill(p, d, r):
    while True:
        M = r.integers(0, N, (d, d))
        det = int(round(np.linalg.det(M))) % N
        if det != 0:
            break
    n = p.size - p.size % d
    return ((p[:n].reshape(-1, d) @ M.T) % N).ravel()


def f_hill2(p, wl, r): return _hill(p, 2, r)
def f_hill3(p, wl, r): return _hill(p, 3, r)


def f_gromark(p, wl, r):
    k = list(r.integers(0, N, 5))
    while len(k) < p.size:
        k.append((k[-5] + k[-4]) % N)
    return (perm(r)[p] + np.array(k[:p.size])) % N


def f_chaocipher(p, wl, r):
    left, right = list(perm(r)), list(perm(r))
    nad = N // 2
    out = np.empty_like(p)
    for i, x in enumerate(p):
        j = right.index(int(x))
        c = left[j]
        out[i] = c
        left = left[j:] + left[:j]
        ch = left.pop(1); left.insert(nad, ch)
        right = right[j:] + right[:j]
        right = right[1:] + right[:1]
        ch = right.pop(2); right.insert(nad, ch)
    return out


def f_rotor(p, wl, r):
    R = perm(r)
    i = np.arange(p.size) + r.integers(0, N)
    return (R[(p + i) % N] - i) % N


def f_bruit(p, wl, r):
    return r.integers(0, N, p.size)


FAMILLES = [
    ('substitution', f_substitution), ('decalage_atbash', f_decalage),
    ('vigenere_P3-12', f_vig_3_12), ('vigenere_P13-60', f_vig_13_60),
    ('vigenere_P61-400', f_vig_61_400), ('vigenere_P401-2000', f_vig_401_2000),
    ('beaufort_P3-30', f_beaufort), ('vigenere_sigma_P3-30', f_vig_sigma), ('vigenere_multiplicatif', f_vig_mult),
    ('cle_courante_anglaise', f_cle_anglaise), ('cle_courante_anglaise_sigma_tau', f_cle_anglaise_st),
    ('cle_chiffres_decimaux', f_cle_chiffres), ('masque_jetable', f_masque),
    ('autocle_clair', f_autocle_clair), ('autocle_clair_decale', f_autocle_clair_lag),
    ('autocle_chiffre', f_autocle_chiffre),
    ('chaine_masque_evenement', f_chaine_masque_ev), ('chaine_masque_sans_doublet', f_chaine_masque_0),
    ('chaine_cle_anglaise_evenement', f_chaine_anglaise_ev), ('chaine_vigenere_evenement', f_chaine_vig_ev),
    ('chaine_periodique', f_chaine_periodique),
    ('saut_sur_collision', f_saut_collision), ('saut_jusqu_a_disparition', f_saut_jusqu),
    ('cle_a_repetitions', f_cle_repetitions), ('auto_synchronisant_m1', f_autosync1),
    ('auto_synchronisant_m2', f_autosync2), ('cle_progressive', f_progressive),
    ('flux_totient_premiers', f_totient), ('vigenere_interruptions', f_vig_interruptions),
    ('transposition_colonnes', f_transposition), ('transposition_substitution', f_transpo_subst),
    ('transposition_vigenere', f_transpo_vig), ('homophonique_29', f_homophonique),
    ('nulls_substitution', f_nulls_subst), ('nulls_vigenere', f_nulls_vig),
    ('nulls_chaine_evenement', f_nulls_chaine_ev),
    ('playfair_5x6', f_playfair), ('bifide_6x6', f_bifide), ('digraphique_aleatoire', f_digraphique),
    ('hill_2x2', f_hill2), ('hill_3x3', f_hill3), ('gromark_fibonacci', f_gromark),
    ('chaocipher_29', f_chaocipher), ('rotor_progressif', f_rotor),
    ('bruit_uniforme', f_bruit),
]
K = len(FAMILLES)
NAMES = [n for n, _ in FAMILLES]


def chiffrer(fi, words, L, rng):
    p, wl = tirer_clair(words, L, rng)
    res = FAMILLES[fi][1](p, wl, rng)
    if isinstance(res, tuple):
        c, wl = res
    else:
        c = res
    c = np.asarray(c, dtype=np.int64)[:L]
    # longueurs de mots tronquées à L (le chiffré garde les séparateurs du clair, sauf nulls)
    out, s = [], 0
    for w in wl:
        if s >= L:
            break
        out.append(min(w, L - s)); s += out[-1]
    return c, out


# ============================================================== empreinte statistique
def _ioc(a, m):
    n = a.size
    cnt = np.bincount(a, minlength=m).astype(float)
    return m * (cnt * (cnt - 1)).sum() / max(n * (n - 1), 1)


FEAT_NAMES = []
DOUBLET_DEP = set()


def empreinte(c, wl):
    c = np.asarray(c, dtype=np.int64)
    L = c.size
    f = []
    nm = []

    def add(name, v, dd=False):
        f.append(float(v)); nm.append(name)
        if dd:
            DOUBLET_DEP.add(name)

    add('log_longueur', math.log(L))
    cnt = np.bincount(c, minlength=N).astype(float)
    pr = cnt / L
    add('ioc', _ioc(c, N))
    nz = pr[pr > 0]
    add('entropie_1', -(nz * np.log(nz)).sum() / math.log(N))
    sp = np.sort(pr)[::-1]
    add('freq_max', sp[0] * N); add('freq_top5', sp[:5].sum()); add('freq_min', sp[-1] * N)
    # coïncidences à décalage
    for d in range(1, 11):
        add(f'coinc_lag{d}', (c[d:] == c[:-d]).mean() * N, dd=(d == 1))
    zs = []
    for d in range(11, 201):
        n = L - d
        k = (c[d:] == c[:-d]).sum()
        zs.append((k - n / N) / math.sqrt(n / N * (1 - 1 / N)))
    zs = np.array(zs)
    add('coinc_lag11_200_zmax', zs.max()); add('coinc_lag11_200_zmoy', zs.mean())
    # Δc
    D = (c[1:] - c[:-1]) % N
    add('freq_delta0', (D == 0).mean() * N, dd=True)
    Dn = D[D > 0]
    u = Dn - 1
    add('ioc_u_chaine', _ioc(u, 28))
    hu = np.bincount(u, minlength=28) / max(u.size, 1)
    add('u_freq_max', hu.max() * 28)
    add('u_chi2_norm', (((hu - 1 / 28) ** 2) * 28).sum() * u.size / 27)
    D2 = (c[2:] - c[:-2]) % N
    add('ioc_delta2', _ioc(D2, N))
    S = (c[1:] + c[:-1]) % N
    add('ioc_somme1', _ioc(S, N))
    add('ioc_somme_delta_u', _ioc((u[1:] - u[:-1]) % 28, 28))
    # bigrammes, conditionnels
    big = c[:-1] * N + c[1:]
    add('ioc_bigrammes', _ioc(big, N * N), dd=True)
    m2 = (L // 2) * 2
    add('ioc_bigr_pairs0', _ioc(c[0:m2:2] * N + c[1:m2:2], N * N))
    m3 = ((L - 1) // 2) * 2
    add('ioc_bigr_pairs1', _ioc(c[1:m3 + 1:2] * N + c[2:m3 + 2:2], N * N))
    tab = np.bincount(big, minlength=N * N).reshape(N, N).astype(float)
    nctx = tab.sum(1)
    add('ioc_cond_m1', N * (tab * (tab - 1)).sum() / max((nctx * (nctx - 1)).sum(), 1), dd=True)
    # m1 sans les doublets : on retire la diagonale (rapport corrigé)
    td = tab.copy(); np.fill_diagonal(td, 0); nd = td.sum(1)
    add('ioc_cond_m1_hors_diag', (N - 1) * (td * (td - 1)).sum() / max((nd * (nd - 1)).sum(), 1))
    tri = (c[:-2] * N + c[1:-1]) * N + c[2:]
    t3 = np.bincount(tri, minlength=N ** 3).astype(float).reshape(N * N, N)
    n3 = t3.sum(1)
    add('ioc_cond_m2', N * (t3 * (t3 - 1)).sum() / max((n3 * (n3 - 1)).sum(), 1))
    # contexte = Δ précédent (chaînes, autoclés sur le chiffré)
    tdd = np.bincount(D[:-1] * N + D[1:], minlength=N * N).reshape(N, N).astype(float)
    ndd = tdd.sum(1)
    add('ioc_cond_delta', N * (tdd * (tdd - 1)).sum() / max((ndd * (ndd - 1)).sum(), 1), dd=True)
    # IoC périodiques
    idx = np.arange(L)
    per = []
    for P in range(2, 201):
        cc = np.bincount((idx % P) * N + c, minlength=P * N).reshape(P, N).astype(float)
        ng = cc.sum(1)
        per.append(N * (cc * (cc - 1)).sum() / max((ng * (ng - 1)).sum(), 1))
    per = np.array(per)
    add('ioc_per_max_2_30', per[:29].max()); add('ioc_per_max_31_200', per[29:].max())
    add('ioc_per_moy', per.mean())
    # périodes sur u (chaîne périodique)
    iu = np.arange(u.size)
    peru = []
    for P in range(2, 61):
        cc = np.bincount((iu % P) * 28 + u, minlength=P * 28).reshape(P, 28).astype(float)
        ng = cc.sum(1)
        peru.append(28 * (cc * (cc - 1)).sum() / max((ng * (ng - 1)).sum(), 1))
    add('ioc_u_per_max_2_60', max(peru))
    # clé progressive : max_a IoC(c − a·i)
    a = np.arange(1, N)
    M = (c[None, :] - a[:, None] * idx[None, :]) % N
    cm = np.bincount((np.arange(N - 1)[:, None] * N + M).ravel(), minlength=(N - 1) * N).reshape(N - 1, N)
    cm = cm.astype(float)
    add('ioc_progressif_max', (N * (cm * (cm - 1)).sum(1) / (L * (L - 1))).max())
    # dépendance à la position modulo 29 (rotor)
    tp = np.bincount((idx % N) * N + c, minlength=N * N).reshape(N, N).astype(float)
    e = np.outer(tp.sum(1), tp.sum(0)) / L
    add('chi2_pos_mod29', ((tp - e) ** 2 / np.maximum(e, 1e-9)).sum() / L)
    # mots
    wl = np.asarray(wl)
    add('mot_long_moy', wl.mean()); add('mot_long_ecart', wl.std())
    for k in (1, 2, 3):
        add(f'mot_frac_{k}', (wl == k).mean())
    add('mot_frac_ge8', (wl >= 8).mean())
    starts = np.concatenate([[0], np.cumsum(wl)[:-1]])
    ends = np.cumsum(wl) - 1
    add('ioc_premiere_rune', _ioc(c[starts], N)); add('ioc_derniere_rune', _ioc(c[ends], N))
    wid = np.repeat(np.arange(wl.size), wl)
    for d in (1, 2):
        eq = c[d:] == c[:-d]
        same = wid[d:] == wid[:-d]
        add(f'coinc_lag{d}_dans_mot', eq[same].mean() * N if same.any() else 1., dd=(d == 1))
        add(f'coinc_lag{d}_entre_mots', eq[~same].mean() * N if (~same).any() else 1., dd=(d == 1))
    # IoC intra-mot (E19)
    cw = np.bincount(wid * N + c, minlength=wl.size * N).astype(float)
    add('ioc_intra_mot', N * (cw * (cw - 1)).sum() / max((wl * (wl - 1)).sum(), 1), dd=True)
    pos = idx - starts[wid]
    pc = np.minimum(pos, 5)
    tp = np.bincount(pc * N + c, minlength=6 * N).reshape(6, N).astype(float)
    e = np.outer(tp.sum(1), tp.sum(0)) / L
    add('chi2_pos_dans_mot', ((tp - e) ** 2 / np.maximum(e, 1e-9)).sum() / L)
    # n-grammes répétés
    for n in (3, 4, 5):
        h = np.zeros(L - n + 1, dtype=np.int64)
        for j in range(n):
            h = h * N + c[j:L - n + 1 + j]
        _, ct = np.unique(h, return_counts=True)
        rep = (ct * (ct - 1) / 2).sum()
        attendu = (L - n + 1) ** 2 / 2 / N ** n
        add(f'ngram{n}_repet_rapport', rep / max(attendu, 1e-9))
    if not FEAT_NAMES:
        FEAT_NAMES.extend(nm)
    return np.array(f)


# ============================================================== classifieurs (numpy)
class KNN:
    def __init__(self, k=7):
        self.k = k

    def fit(self, X, y):
        self.mu = np.median(X, 0)
        q = np.percentile(X, 75, 0) - np.percentile(X, 25, 0)
        self.sd = np.where(q > 1e-12, q, X.std(0) + 1e-9)
        self.X = (X - self.mu) / self.sd
        self.y = y
        return self

    def dist(self, Z):
        Z = (Z - self.mu) / self.sd
        d2 = (Z ** 2).sum(1)[:, None] + (self.X ** 2).sum(1)[None, :] - 2 * Z @ self.X.T
        return np.sqrt(np.maximum(d2, 0))

    def predict_proba(self, Z):
        D = self.dist(Z)
        nn = np.argsort(D, 1)[:, :self.k]
        P = np.zeros((Z.shape[0], K))
        for i in range(Z.shape[0]):
            P[i] = np.bincount(self.y[nn[i]], minlength=K)
        return P / self.k, D


class ExtraTrees:
    """Forêt d'arbres extrêmement aléatoires (Geurts et al. 2006), écrite en numpy."""

    def __init__(self, n_trees=60, max_depth=18, min_leaf=2, n_thr=6, rng=None):
        self.n_trees, self.max_depth, self.min_leaf, self.n_thr = n_trees, max_depth, min_leaf, n_thr
        self.rng = rng or np.random.default_rng(0)

    def _tree(self, X, y):
        r = self.rng
        nf = X.shape[1]
        mtry = max(1, int(math.sqrt(nf)))
        feat, thr, left, right, val = [], [], [], [], []

        def new():
            feat.append(-1); thr.append(0.); left.append(-1); right.append(-1); val.append(None)
            return len(feat) - 1

        root = new()
        stack = [(root, np.arange(X.shape[0]), 0)]
        while stack:
            nd, ix, dep = stack.pop()
            yy = y[ix]
            cnt = np.bincount(yy, minlength=K)
            if dep >= self.max_depth or ix.size < 2 * self.min_leaf or cnt.max() == ix.size:
                val[nd] = cnt / cnt.sum(); continue
            oh = np.zeros((ix.size, K)); oh[np.arange(ix.size), yy] = 1
            best = (-1, None, None)
            fs = r.choice(nf, mtry, replace=False)
            for fj in fs:
                v = X[ix, fj]
                lo, hi = v.min(), v.max()
                if hi <= lo:
                    continue
                t = r.uniform(lo, hi, self.n_thr)
                Lm = (v[:, None] < t[None, :]).astype(float)
                cl = oh.T @ Lm                       # (K, n_thr)
                nl = cl.sum(0); cr = cnt[:, None] - cl; nr = ix.size - nl
                ok = (nl >= self.min_leaf) & (nr >= self.min_leaf)
                g = ((cl ** 2).sum(0) / np.maximum(nl, 1) + (cr ** 2).sum(0) / np.maximum(nr, 1))
                g[~ok] = -1
                b = int(np.argmax(g))
                if g[b] > best[0]:
                    best = (g[b], fj, t[b])
            if best[1] is None:
                val[nd] = cnt / cnt.sum(); continue
            fj, t = best[1], best[2]
            m = X[ix, fj] < t
            feat[nd], thr[nd] = fj, t
            l, rr = new(), new()
            left[nd], right[nd] = l, rr
            stack.append((l, ix[m], dep + 1)); stack.append((rr, ix[~m], dep + 1))
        V = np.array([v if v is not None else np.zeros(K) for v in val])
        return np.array(feat), np.array(thr), np.array(left), np.array(right), V

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.n_trees):
            b = self.rng.integers(0, X.shape[0], X.shape[0])
            self.trees.append(self._tree(X[b], y[b]))
        return self

    def predict_proba(self, Z):
        P = np.zeros((Z.shape[0], K))
        for feat, thr, left, right, V in self.trees:
            nd = np.zeros(Z.shape[0], dtype=np.int64)
            for _ in range(64):
                f = feat[nd]
                leaf = f < 0
                if leaf.all():
                    break
                go = Z[np.arange(Z.shape[0]), np.maximum(f, 0)] < thr[nd]
                nxt = np.where(go, left[nd], right[nd])
                nd = np.where(leaf, nd, nxt)
            P += V[nd]
        return P / len(self.trees)


# ============================================================== jeux de données
def longueur(rng):
    L = LP_LEN[int(rng.integers(0, len(LP_LEN)))]
    return int(max(250, round(L * rng.uniform(.9, 1.1))))


def construire(n_par_famille, words, rng, longueurs=None):
    X, y, Ls = [], [], []
    for fi in range(K):
        for j in range(n_par_famille):
            L = longueurs[j % len(longueurs)] if longueurs else longueur(rng)
            c, wl = chiffrer(fi, words, L, rng)
            X.append(empreinte(c, wl)); y.append(fi); Ls.append(L)
    return np.array(X), np.array(y), np.array(Ls)


def super_familles(conf, seuil=0.15):
    """Regroupe les familles mutuellement confondues : lien simple sur la confusion symétrisée normalisée."""
    Cn = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    S = (Cn + Cn.T) / 2
    parent = list(range(K))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(K):
        for j in range(i + 1, K):
            if S[i, j] >= seuil:
                parent[find(i)] = find(j)
    roots = sorted(set(find(i) for i in range(K)))
    lab = np.array([roots.index(find(i)) for i in range(K)])
    return lab


def main():
    log('E33 — Identification de la famille de chiffre par apprentissage')
    log(f'{K} familles ; clair d\'entraînement = 70 % de Guerre et Paix ({sum(map(len, W_TRAIN))} runes) ;'
        f' témoins = 30 % restants + clair résolu du LP ({sum(map(len, LP_PLAIN))} runes)')
    # ---------------------------------------------------------- entraînement
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 110
    t = time.time()
    Xtr, ytr, Ltr = construire(NTR, W_TRAIN, RNG)
    log(f'Entraînement : {Xtr.shape[0]} chiffrés, {Xtr.shape[1]} variables ({time.time() - t:.0f} s)')
    nfeat = Xtr.shape[1]
    keep_nodd = np.array([n not in DOUBLET_DEP for n in FEAT_NAMES])
    # variables de longueur des mots : elles reflètent la structure en mots du LP (E6 : mots plus longs que
    # Guerre et Paix, indécidable entre nulls et registre) ; un témoin négatif a montré qu'elles suffisent à
    # attirer du bruit pur vers « nulls_* » -> modèle sans elles (ET3).
    keep_nw = np.array([not n.startswith('mot_') for n in FEAT_NAMES])

    # ---------------------------------------------------------- témoin positif 1 : validation croisée 5 plis
    perm_idx = RNG.permutation(Xtr.shape[0])
    folds = np.array_split(perm_idx, 5)
    pred_cv = np.zeros(Xtr.shape[0], dtype=np.int64)
    pred_cv_knn = np.zeros(Xtr.shape[0], dtype=np.int64)
    t = time.time()
    for k, te in enumerate(folds):
        tr = np.setdiff1d(perm_idx, te)
        et = ExtraTrees(n_trees=30, rng=np.random.default_rng(k)).fit(Xtr[tr], ytr[tr])
        pred_cv[te] = et.predict_proba(Xtr[te]).argmax(1)
        kn = KNN().fit(Xtr[tr], ytr[tr])
        pred_cv_knn[te] = kn.predict_proba(Xtr[te])[0].argmax(1)
    conf = np.zeros((K, K), dtype=np.int64)
    np.add.at(conf, (ytr, pred_cv), 1)
    acc_et, acc_knn = (pred_cv == ytr).mean(), (pred_cv_knn == ytr).mean()
    log(f'\n[TÉMOIN POSITIF 1] Validation croisée 5 plis ({time.time() - t:.0f} s) :'
        f' extra-trees {acc_et:.3f}, kNN {acc_knn:.3f} (hasard {1 / K:.3f})')
    lab = super_familles(conf)
    G = lab.max() + 1
    acc_sf = (lab[pred_cv] == lab[ytr]).mean()
    log(f'Super-familles (confusion mutuelle ≥ 15 %) : {G} groupes ; précision au niveau super-famille : {acc_sf:.3f}')
    for g in range(G):
        mem = [NAMES[i] for i in range(K) if lab[i] == g]
        accg = np.mean([conf[i, i] / conf[i].sum() for i in range(K) if lab[i] == g])
        log(f'  SF{g:02d} ({len(mem)}) précision famille moy. {accg:.2f} : ' + ', '.join(mem))

    # ---------------------------------------------------------- modèle final
    t = time.time()
    ET = ExtraTrees(n_trees=60, rng=np.random.default_rng(99)).fit(Xtr, ytr)
    KN = KNN().fit(Xtr, ytr)
    ET2 = ExtraTrees(n_trees=60, rng=np.random.default_rng(98)).fit(Xtr[:, keep_nodd], ytr)
    ET3 = ExtraTrees(n_trees=60, rng=np.random.default_rng(97)).fit(Xtr[:, keep_nw], ytr)
    log(f'\nModèles finaux entraînés ({time.time() - t:.0f} s) ; ablation sans les {(~keep_nodd).sum()} variables'
        f' dépendant des doublets : ' + ', '.join(n for n in FEAT_NAMES if n in DOUBLET_DEP))

    # ---------------------------------------------------------- témoin positif 2 : données indépendantes
    rng_te = np.random.default_rng(777)
    res = {}
    for nom, words in (('fin de Guerre et Paix', W_TEST), ('clair résolu du LP', LP_PLAIN)):
        Xte, yte, Lte = construire(18, words, rng_te, longueurs=LP_LEN * 2)
        P = ET.predict_proba(Xte)
        pr = P.argmax(1)
        pk = KN.predict_proba(Xte)[0].argmax(1)
        pr2 = ET2.predict_proba(Xte[:, keep_nodd]).argmax(1)
        pr3 = ET3.predict_proba(Xte[:, keep_nw]).argmax(1)
        res[nom] = (Xte, yte, Lte, P)
        log(f'\n[TÉMOIN POSITIF 2] chiffrés tenus à l\'écart, clair = {nom} ({Xte.shape[0]} chiffrés, longueurs des 9 sections) :')
        log(f'  extra-trees : famille {(pr == yte).mean():.3f}, super-famille {(lab[pr] == lab[yte]).mean():.3f} ;'
            f' kNN famille {(pk == yte).mean():.3f} ; ablation (sans doublets) famille {(pr2 == yte).mean():.3f} ;'
            f' sans longueurs de mots famille {(pr3 == yte).mean():.3f}, super-famille {(lab[pr3] == lab[yte]).mean():.3f}')
        for L in LP_LEN:
            m = Lte == L
            log(f'    L = {L:5d} : famille {(pr[m] == yte[m]).mean():.2f}, super-famille {(lab[pr[m]] == lab[yte[m]]).mean():.2f}')
        # la famille-clé : chaîne avec événement de doublet
        for fam in ('chaine_masque_evenement', 'chaine_cle_anglaise_evenement', 'masque_jetable', 'bruit_uniforme'):
            fi = NAMES.index(fam)
            m = yte == fi
            top = np.bincount(pr[m], minlength=K)
            best = ', '.join(f'{NAMES[j]} {top[j]}' for j in np.argsort(top)[::-1][:3] if top[j])
            log(f'    plantée {fam:32s} -> {best}')

    # distribution de la distance au plus proche voisin (typicité) sur les témoins tenus à l'écart
    Xte_all = np.vstack([res[k][0] for k in res])
    yte_all = np.concatenate([res[k][1] for k in res])
    _, Dte = KN.predict_proba(Xte_all)
    dnn_te = np.sort(Dte, 1)[:, :7].mean(1)

    # ---------------------------------------------------------- Liber Primus
    secs = C.unsolved()
    XL = np.array([empreinte(np.array(s.runes), [len(w) for w in s.words]) for s in secs])
    PL = ET.predict_proba(XL)
    PK, DL = KN.predict_proba(XL)
    PL2 = ET2.predict_proba(XL[:, keep_nodd])
    dnn_L = np.sort(DL, 1)[:, :7].mean(1)
    log('\n=== LIBER PRIMUS (9 sections, chacune classée indépendamment) ===')
    log('section   L     | extra-trees : 3 familles les plus probables              | super-famille | kNN (7 voisins) | dist. NN (centile témoins)')
    for i, s in enumerate(secs):
        top = np.argsort(PL[i])[::-1][:3]
        sfp = np.bincount(lab, weights=PL[i], minlength=G)
        g = int(sfp.argmax())
        kn = np.argsort(PK[i])[::-1][:2]
        cent = (dnn_te < dnn_L[i]).mean() * 100
        log(f'{s.name:8s} {len(s):5d} | ' + ' ; '.join(f'{NAMES[j]} {PL[i, j]:.2f}' for j in top)
            + f' | SF{g:02d} {sfp[g]:.2f} | ' + ', '.join(f'{NAMES[j]} {PK[i, j]:.2f}' for j in kn if PK[i, j] > 0)
            + f' | {dnn_L[i]:.2f} ({cent:.0f} %)')
    log('\nAblation (sans variables dépendant des doublets) — famille la plus probable par section :')
    for i, s in enumerate(secs):
        top = np.argsort(PL2[i])[::-1][:3]
        log(f'  {s.name:8s} ' + ' ; '.join(f'{NAMES[j]} {PL2[i, j]:.2f}' for j in top))
    # agrégé sur les 9 sections (log-probabilités sommées, lissées)
    agg = np.log(PL + 1e-3).sum(0)
    order = np.argsort(agg)[::-1]
    log('\nAgrégat sur les 9 sections (somme des log-probabilités extra-trees, lissage 1e-3) :')
    for j in order[:8]:
        log(f'  {NAMES[j]:34s} {agg[j]:8.2f}   (sections où elle est 1re : {(PL.argmax(1) == j).sum()})')
    agg2 = np.log(PL2 + 1e-3).sum(0)
    log('Agrégat, ablation sans doublets :')
    for j in np.argsort(agg2)[::-1][:8]:
        log(f'  {NAMES[j]:34s} {agg2[j]:8.2f}   (sections où elle est 1re : {(PL2.argmax(1) == j).sum()})')

    # témoin négatif : bruit uniforme sur la structure en mots du LP
    rn = np.random.default_rng(5)
    XN = np.array([empreinte(rn.integers(0, N, len(s)), [len(w) for w in s.words]) for s in secs])
    PN = ET.predict_proba(XN)
    log('\n[TÉMOIN NÉGATIF] bruit uniforme avec la structure en mots du LP — classe prédite (super-famille) :')
    log('  ' + ' ; '.join(f'{s.name}: {NAMES[PN[i].argmax()]} (SF{lab[PN[i].argmax()]:02d})' for i, s in enumerate(secs)))
    log('  -> si le bruit pur est classé « nulls_* », c\'est la STRUCTURE EN MOTS du LP qui décide, pas le chiffre.')

    # ---------------------------------------------------------- modèle sans longueurs de mots (ET3)
    PL3 = ET3.predict_proba(XL[:, keep_nw])
    PN3 = ET3.predict_proba(XN[:, keep_nw])
    log('\n=== LIBER PRIMUS, modèle SANS variables de longueur de mots (ET3) ===')
    for i, s in enumerate(secs):
        top = np.argsort(PL3[i])[::-1][:3]
        sfp = np.bincount(lab, weights=PL3[i], minlength=G)
        g = int(sfp.argmax())
        log(f'  {s.name:8s} ' + ' ; '.join(f'{NAMES[j]} {PL3[i, j]:.2f}' for j in top) + f' | SF{g:02d} {sfp[g]:.2f}')
    agg3 = np.log(PL3 + 1e-3).sum(0)
    order3 = np.argsort(agg3)[::-1]
    log('Agrégat ET3 sur les 9 sections :')
    for j in order3[:8]:
        log(f'  {NAMES[j]:34s} {agg3[j]:8.2f}   (sections où elle est 1re : {(PL3.argmax(1) == j).sum()})')
    log('[TÉMOIN NÉGATIF, ET3] bruit uniforme, structure en mots du LP :')
    log('  ' + ' ; '.join(f'{s.name}: {NAMES[PN3[i].argmax()]}' for i, s in enumerate(secs)))
    aggN3 = np.log(PN3 + 1e-3).sum(0)
    log('  agrégat bruit : ' + ' ; '.join(f'{NAMES[j]} {aggN3[j]:.1f}' for j in np.argsort(aggN3)[::-1][:4]))
    # même chose pour 5 tirages de bruit avec DOUBLETS RARES au taux du LP (c_i ≠ c_{i-1} sauf 1/151) :
    # témoin « masque jetable dépendant du chiffré » sans aucun clair
    XD = []
    for s in secs:
        c = rn.integers(0, N, len(s))
        for t in range(1, c.size):
            if c[t] == c[t - 1] and rn.random() > (1 / 151) * 29:
                c[t] = (c[t - 1] + rn.integers(1, N)) % N
        XD.append(empreinte(c, [len(w) for w in s.words]))
    PD3 = ET3.predict_proba(np.array(XD)[:, keep_nw])
    aggD3 = np.log(PD3 + 1e-3).sum(0)
    log('[TÉMOIN] bruit uniforme à doublets rares (≈ 1/151, sans clair) : ' + ' ; '.join(
        f'{NAMES[j]} {aggD3[j]:.1f}' for j in np.argsort(aggD3)[::-1][:4]))

    # ---------------------------------------------------------- écarts du LP à sa famille la plus proche
    best = order3[0]
    log(f'\nVariables où le LP s\'écarte le plus de « {NAMES[best]} » (z = (LP − moyenne famille) / écart-type,'
        f' famille simulée aux longueurs de chaque section) :')
    rz = np.random.default_rng(11)
    Z = np.zeros((len(secs), nfeat))
    for i, s in enumerate(secs):
        Xs = np.array([empreinte(*chiffrer(best, W_TEST, len(s), rz)) for _ in range(40)])
        Z[i] = (XL[i] - Xs.mean(0)) / (Xs.std(0) + 1e-9)
    zc = Z.sum(0) / math.sqrt(len(secs))   # combinaison de Stouffer sur les 9 sections indépendantes
    for j in np.argsort(-np.abs(zc))[:12]:
        log(f'  {FEAT_NAMES[j]:26s} z combiné = {zc[j]:+6.2f}   (par section : ' + ' '.join(f'{v:+.1f}' for v in Z[:, j]) + ')')
    log(f'  (seuil Bonferroni à 5 % pour {nfeat} variables : |z| > {abs(_ppf(0.025 / nfeat)):.2f})')

    log(f'\nDurée totale : {time.time() - T0:.0f} s')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(_lines) + '\n')


def _ppf(p):
    from scipy.stats import norm
    return norm.ppf(p)


if __name__ == '__main__':
    main()
