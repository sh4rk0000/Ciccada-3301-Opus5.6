"""E44 — La paire ᛞᛄᚢ•ᛒᛖᛁ comme ancre LOCALE pour une clé-livre qui repart d'un point quelconque à chaque section.

Hypothèse testée. La clé est un livre (une lettre de clé par rune, translittération du LP), qui repart d'un point
quelconque o_s à chaque section (o_s indépendants : c'est le cas que E36, partie C, ne couvrait pas — E36 imposait
le même o à toutes les sections ou une clé continue). Le clair est le même aux deux occurrences de ᛞᛄᚢ•ᛒᛖᛁ
(p27-32 runes 28-33 ; p54-55 runes 302-307).
  * modèle chaîne (M2) c_i = c_{i-1} + 1 + ((σ(p_i) + τ(k_i)) mod 28) : les lettres de clé 1..5 de la paire sont
    égales aux deux endroits et la lettre 0 diffère (E36, partie A). Si a = o1 + 29 et b = o2 + 303, le livre a
    le même 5-gramme en a et en b, et livre[a-1] ≠ livre[b-1] ;
  * modèle additif (M1) c = σ(p) + τ(k) : les 6 lettres sont égales : même 6-gramme en o1 + 28 et o2 + 302.

Procédure (seuils fixés AVANT de regarder le Liber Primus, cf. constantes ci-dessous) :
  Étape 0 — pour chaque livre, ensemble des o1 « compatibles avec l'ancre » (dépend du livre seul). Leur nombre
            total N_tot sur le corpus fixe la correction de Bonferroni de l'étape 2.
  Étape 1 — filtre rapide sur TOUTE la section p27-32 : on ne garde que les paires de positions (i, i+δ), δ ≤ D,
            et l'on compte N1 = #{paires de même valeur chiffrée et même lettre de clé}, N0 = #{paires de même
            lettre de clé}. Sous H0, N1 ≈ N0/m ; z1 binomial recalé sur la dispersion empirique du livre.
            On garde les o1 compatibles avec z1 ≥ Z1.
  Étape 2 — IoC regroupé EXACT (E17) sur p27-32 entier à chaque o1 retenu, z2 contre 2 000 décalages aléatoires
            du même livre ; signal si z2 > seuil de Bonferroni (5 %) sur N_tot (les deux modèles cumulés).
            L'étape 1 n'est qu'un filtre : la famille de tests est bien celle des N_tot o1 compatibles.
  Étape 3 — vérification indépendante sur p54-55 (données disjointes) aux SEULS o2 fixés d'avance par le livre
            (les b du même 5-gramme / 6-gramme que a) : IoC regroupé de p54-55, z3 contre 2 000 décalages
            aléatoires, Bonferroni sur le nombre de o2 testés. Exécutée pour tout o1 signalé à l'étape 2, et, à
            titre de contrôle descriptif, pour les 5 meilleurs o1 de chaque modèle.
Témoins positifs (réalistes) : faux p27-32 et faux p54-55 de mêmes longueurs, clair = Guerre et Paix (relikd,
  absent du corpus de clés), même clair de 6 runes planté aux deux occurrences de la paire, clé = un livre du corpus
  à un couple (o1, o2) tiré au hasard parmi les couples compatibles, σ, τ aléatoires, doublets du LP (≈ 1/151)
  reproduits ; le livre-clé est noyé parmi 5 autres livres, et les seuils sont ceux du corpus entier.
  Témoin dégradé : même chose avec une clé tirée d'une « autre édition » (0,3 % d'insertions/suppressions).
Témoin négatif : chiffré en chaîne aléatoire (doublets 1/151), même procédure sur les mêmes 6 livres.
"""
import glob
import math
import os
import re
import time

import numpy as np
from scipy.stats import norm

from lp import corpus as C
from lp.gematria import N, INDEX
from lp.translit import word_to_runes

T0 = time.time()
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXTES = os.path.join(HERE, 'sources', 'textes')
rng = np.random.default_rng(44)

# ------------------------------------------------------------------ seuils et paramètres fixés d'avance
D = 80            # étape 1 : écart maximal des paires
Z1 = 4.0          # étape 1 : seuil de filtrage
MAX_KEEP = 20000  # étape 1 : au plus tant de candidats par livre et par modèle (les meilleurs z1)
NUL = 2000        # étape 2 : nombre de décalages aléatoires pour le modèle nul
NUL3 = 100000     # étape 3 : modèle nul EMPIRIQUE (p54-55 est courte : l'IoC regroupé y est asymétrique, la queue
                  # normale serait trop optimiste) ; décision sur p empirique × nombre de o2 testés
ALPHA = 0.05      # risque global
MIN_RUNES = 2000  # livres plus courts ignorés (la section p27-32 fait 1 433 runes)
MIN_ENTROPIE = 3.6  # bits : en dessous, le fichier n'est pas un texte (ex. données PGP en hexadécimal)

SECS = {s.name: s for s in C.unsolved()}
C1 = np.array(SECS['p27-32'].runes)
C2 = np.array(SECS['p54-55'].runes)
I1, I2 = 28, 302                         # début de la paire dans chaque section
assert [int(x) for x in C1[I1:I1 + 6]] == [INDEX[r] for r in 'ᛞᛄᚢᛒᛖᛁ']
assert [int(x) for x in C2[I2:I2 + 6]] == [INDEX[r] for r in 'ᛞᛄᚢᛒᛖᛁ']


def t():
    return f'[{time.time() - T0:.0f} s]'


# ------------------------------------------------------------------ corpus de clés
_memo = {}


def translit(text):
    """Translittération LP (lp/translit.py) avec mémoïsation par mot."""
    out = []
    for tok in text.split():
        r = _memo.get(tok)
        if r is None:
            r = [INDEX[x] for x in word_to_runes(tok)]
            _memo[tok] = r
        out.extend(r)
    return np.array(out, dtype=np.int8)


def corps_gutenberg(txt):
    m1 = re.search(r'\*\*\* ?START OF.*?\*\*\*', txt)
    m2 = re.search(r'\*\*\* ?END OF', txt)
    return txt[m1.end() if m1 else 0: m2.start() if m2 else len(txt)]


def charger_corpus():
    chemins = sorted(p for p in glob.glob(os.path.join(TEXTES, '**', '*'), recursive=True)
                     if os.path.isfile(p) and not p.endswith('.csv'))
    livres, ignores = {}, {'court': 0, 'pas un texte': []}
    for p in chemins:
        txt = open(p, encoding='utf-8', errors='ignore').read()
        if os.path.basename(p).startswith('pg'):
            txt = corps_gutenberg(txt)
        b = translit(txt)
        if b.size < MIN_RUNES:
            ignores['court'] += 1
            continue
        f = np.bincount(b, minlength=N) / b.size
        h = -(f[f > 0] * np.log2(f[f > 0])).sum()
        nom = os.path.relpath(p, TEXTES)
        if h < MIN_ENTROPIE:
            ignores['pas un texte'].append(f'{nom[:60]} (H = {h:.2f} bits)')
            continue
        livres[nom] = b
    return livres, ignores


# ------------------------------------------------------------------ séries chiffrées
def serie(c, model):
    """Valeurs testées et masque de validité : additif v = c ; chaîne v = Δc − 1 mod 28 (Δc ≠ 0, i ≥ 1)."""
    c = np.asarray(c)
    if model == 'M1':
        return c.astype(np.int64), np.ones(c.size, bool), N
    d = np.diff(c, prepend=c[0]) % N
    ok = d != 0
    ok[0] = False
    return ((d - 1) % 28).astype(np.int64), ok, 28


# ------------------------------------------------------------------ étape 0 : o1 compatibles avec l'ancre
def codes(b, k):
    """Code entier du k-gramme commençant en chaque position (longueur b.size − k + 1)."""
    L = b.size - k + 1
    x = np.zeros(L, np.int64)
    for j in range(k):
        x = x * N + b[j:j + L]
    return x


def ancre(b, model, n1=C1.size, n2=C2.size):
    """Masque des o1 compatibles (o1 ∈ [0, L − n1]) et fonction donnant les o2 imposés par o1."""
    L = b.size
    # positions b admissibles côté p54-55 : o2 = b − 303 (M2) ou b0 − 302 (M1), o2 ∈ [0, L − n2]
    if model == 'M2':
        g5 = codes(b, 5)                               # 5-gramme en x (x = a ou b)
        g6 = codes(b, 6)                               # (lettre 0, 5-gramme) commençant en x − 1
        lo, hi = I2 + 1, L - n2 + I2 + 1               # b ∈ [303, L − n2 + 303]
        sel = np.arange(lo, min(hi + 1, g5.size))
        u5, cnt5 = np.unique(g5[sel], return_counts=True)
        u6, cnt6 = np.unique(g6[sel - 1], return_counts=True)
        o1 = np.arange(0, L - n1 + 1)
        a = o1 + I1 + 1
        ga5, ga6 = g5[a], g6[a - 1]
        k5 = np.searchsorted(u5, ga5)
        c5 = np.where((k5 < u5.size) & (u5[np.minimum(k5, u5.size - 1)] == ga5), cnt5[np.minimum(k5, u5.size - 1)], 0)
        k6 = np.searchsorted(u6, ga6)
        c6 = np.where((k6 < u6.size) & (u6[np.minimum(k6, u6.size - 1)] == ga6), cnt6[np.minimum(k6, u6.size - 1)], 0)
        ok = c5 > c6                                   # il existe un b de même 5-gramme et de lettre 0 différente

        def o2_de(o):
            aa = o + I1 + 1
            bb = sel[(g5[sel] == g5[aa]) & (g6[sel - 1] != g6[aa - 1])]
            return bb - (I2 + 1)
        return ok, c5 - c6, o2_de
    g6 = codes(b, 6)
    lo, hi = I2, L - n2 + I2
    sel = np.arange(lo, min(hi + 1, g6.size))
    u6, cnt6 = np.unique(g6[sel], return_counts=True)
    o1 = np.arange(0, L - n1 + 1)
    a0 = o1 + I1
    ga = g6[a0]
    k6 = np.searchsorted(u6, ga)
    c6 = np.where((k6 < u6.size) & (u6[np.minimum(k6, u6.size - 1)] == ga), cnt6[np.minimum(k6, u6.size - 1)], 0)
    # en additif, b0 = a0 (o2 = o1 − 274 : mêmes positions du livre sous la paire) est toujours admissible : l'ancre
    # ne contraint alors presque pas o1, elle ne fait qu'énumérer les o2
    nb = c6
    ok = nb > 0

    def o2_de(o):
        aa = o + I1
        bb = sel[g6[sel] == g6[aa]]
        return bb - I2
    return ok, nb, o2_de


# ------------------------------------------------------------------ étape 1 : filtre par paires proches
def filtre(b, c, model):
    """z1 pour tous les o1 ∈ [0, L − n] (statistique N1 vs N0/m sur les paires d'écart ≤ D de toute la section)."""
    v, ok, m = serie(c, model)
    n = c.size
    Lo = b.size - n + 1
    N1 = np.zeros(Lo, np.int32)
    N0 = np.zeros(Lo, np.int32)
    bb = b.astype(np.int8)
    for d in range(1, D + 1):
        eq = (bb[:-d] == bb[d:]).astype(np.int32)       # eq[x] = [livre[x] == livre[x + d]]
        i = np.arange(n - d)
        both = ok[i] & ok[i + d]
        same = both & (v[i] == v[i + d])
        for ii in i[same]:
            N1 += eq[ii:ii + Lo]
        cs = np.concatenate(([0], np.cumsum(eq)))
        N0 += (cs[n - d:n - d + Lo] - cs[:Lo]).astype(np.int32)
        for ii in i[~both]:
            N0 -= eq[ii:ii + Lo]
    p = 1.0 / m
    z = (N1 - N0 * p) / np.sqrt(np.maximum(N0, 1) * p * (1 - p))
    # recalage sur la dispersion empirique (médiane / MAD sur un échantillon de positions)
    smp = z[rng.integers(0, Lo, min(Lo, 200000))]
    med = np.median(smp)
    mad = 1.4826 * np.median(np.abs(smp - med))
    return (z - med) / mad


# ------------------------------------------------------------------ étapes 2 et 3 : IoC regroupé exact
def ioc_groupe(b, offs, c, model, excl=()):
    v, ok, m = serie(c, model)
    ok = ok.copy()
    ok[list(excl)] = False
    idx = np.nonzero(ok)[0]
    vals = v[idx]
    out = []
    offs = np.asarray(offs, np.int64)
    for chunk in np.array_split(offs, max(1, offs.size // 256)):
        if chunk.size == 0:
            continue
        K = b[chunk[:, None] + idx[None, :]].astype(np.int64)
        R = K.shape[0]
        flat = (np.arange(R)[:, None] * (N * m) + K * m + vals[None, :]).ravel()
        cnt = np.bincount(flat, minlength=R * N * m).reshape(R, N, m)
        ng = cnt.sum(axis=2)
        num = (cnt * (cnt - 1)).sum(axis=(1, 2))
        den = (ng * (ng - 1)).sum(axis=1)
        out.append(m * num / np.maximum(den, 1))
    return np.concatenate(out) if out else np.array([])


def nul(b, c, model, excl=()):
    offs = rng.integers(0, b.size - c.size + 1, NUL)
    g = ioc_groupe(b, offs, c, model, excl)
    return g.mean(), g.std()


EXCL2 = range(I2, I2 + 6)      # positions de la paire exclues du test p54-55 (aucun biais, par prudence)


def analyser(livres, c1, c2, model, z2_seuil, etiquette='', verbose=False):
    """Étapes 1-2 sur chaque livre ; renvoie les candidats (z2, nom, o1) et statistiques de coût."""
    res, stats = [], {'n_o1': 0, 'n_pos': 0, 'n_f1': 0, 't1': 0.0, 't2': 0.0}
    for nom, b in livres.items():
        if b.size < c1.size + 10:
            continue
        ok, _, _ = ancre(b, model)
        tt = time.time()
        z1 = filtre(b, c1, model)
        stats['t1'] += time.time() - tt
        stats['n_o1'] += int(ok.sum())
        stats['n_pos'] += ok.size
        cand = np.nonzero(ok & (z1 >= Z1))[0]
        if cand.size > MAX_KEEP:
            cand = cand[np.argsort(-z1[cand])[:MAX_KEEP]]
        stats['n_f1'] += cand.size
        tt = time.time()
        if cand.size:
            mu, sd = nul(b, c1, model)
            z2 = (ioc_groupe(b, cand, c1, model) - mu) / sd
            for k in np.argsort(-z2)[:5]:
                res.append((float(z2[k]), nom, int(cand[k]), float(z1[cand[k]])))
        stats['t2'] += time.time() - tt
        if verbose:
            print(f'    {etiquette}{nom[:58]:58s} L = {b.size:8d}  o1 compatibles {int(ok.sum()):8d}'
                  f' ({ok.mean():.1%})  retenus étape 1 : {cand.size:5d}'
                  + (f'  z2 max {max(r[0] for r in res if r[1] == nom):6.2f}' if cand.size else ''), flush=True)
    res.sort(reverse=True)
    return res, stats


def etape3(b, o1, c2, model):
    """p54-55 aux seuls o2 imposés par o1 et le livre ; renvoie (n_o2, z3 max, o2 du max, p empirique du max)."""
    _, _, o2_de = ancre(b, model)
    o2 = o2_de(o1)
    o2 = o2[(o2 >= 0) & (o2 + c2.size <= b.size)]
    if o2.size == 0:
        return 0, None, None, None
    gn = ioc_groupe(b, rng.integers(0, b.size - c2.size + 1, NUL3), c2, model, EXCL2)
    g = ioc_groupe(b, o2, c2, model, EXCL2)
    k = int(g.argmax())
    z3 = (g[k] - gn.mean()) / gn.std()
    p = ((gn >= g[k]).sum() + 1) / (gn.size + 1)
    return o2.size, float(z3), int(o2[k]), float(p)


# ------------------------------------------------------------------ fabrication des témoins
def chiffrer(p, k, sig, tau, model, c0, doublets=True):
    if model == 'M1':
        return (sig[p] + tau[k]) % N
    s = 1 + (sig[p] % 28 + tau[k] % 28) % 28
    if doublets:
        s[rng.random(s.size) < 1 / 151] = 0           # doublets rares comme dans le LP
    return (c0 + np.cumsum(s)) % N


def edition_degradee(b, taux):
    """« Autre édition » : insertions / suppressions aléatoires au taux donné."""
    out, i = [], 0
    while i < b.size:
        r = rng.random()
        if r < taux / 2:
            i += 1                                     # suppression
            continue
        if r < taux:
            out.append(rng.integers(N))                # insertion
        out.append(b[i])
        i += 1
    return np.array(out, np.int8)


def faux_chiffre(cle, plain, model, taux=0.0):
    """Couple (o1, o2) compatible tiré au hasard dans le livre-clé ; renvoie faux c1, c2 et (o1, o2)."""
    ok, _, o2_de = ancre(cle, model)
    o1s = np.nonzero(ok)[0]
    while True:
        o1 = int(o1s[rng.integers(o1s.size)])
        o2s = o2_de(o1)
        o2s = o2s[(o2s >= 0) & (o2s + C2.size <= cle.size)]
        if o2s.size:
            break
    o2 = int(o2s[rng.integers(o2s.size)])
    st = rng.integers(0, plain.size - 5000)
    p1 = plain[st:st + C1.size].copy()
    p2 = plain[st + 3000:st + 3000 + C2.size].copy()
    p2[I2:I2 + 6] = p1[I1:I1 + 6]                     # même clair aux deux occurrences de la paire
    sig, tau = rng.permutation(N), rng.permutation(N)
    k1 = cle[o1:o1 + C1.size].astype(np.int64)
    k2 = cle[o2:o2 + C2.size].astype(np.int64)
    if taux:                                           # le chiffreur a utilisé une autre édition du livre
        k1 = edition_degradee(cle[o1:o1 + C1.size + 50], taux)[:C1.size].astype(np.int64)
        k2 = edition_degradee(cle[o2:o2 + C2.size + 50], taux)[:C2.size].astype(np.int64)
    c1 = chiffrer(p1, k1, sig, tau, model, int(C1[0]))
    c2 = chiffrer(p2, k2, sig, tau, model, int(C2[0]))
    return c1, c2, o1, o2


def main():
    print(__doc__)
    print(f'Paramètres fixés d\'avance : D = {D}, Z1 = {Z1}, au plus {MAX_KEEP} candidats/livre/modèle, '
          f'nul = {NUL} décalages, α = {ALPHA} (Bonferroni)\n')
    livres, ign = charger_corpus()
    tot = sum(b.size for b in livres.values())
    print(f'Corpus : {len(livres)} textes translittérés, {tot:,} runes ; {ign["court"]} fichiers < {MIN_RUNES} runes '
          f'ignorés ; écartés car non textuels : {ign["pas un texte"]}  {t()}')

    # ---------------- étape 0 sur le corpus seul (avant tout regard sur le LP) : N_tot et seuil de Bonferroni
    n_tot, n_pos, n_o2 = {}, {}, {}
    for model in ('M1', 'M2'):
        n_tot[model] = n_pos[model] = 0
        moy = []
        for b in livres.values():
            if b.size < C1.size + 10:
                continue
            ok, nb, _ = ancre(b, model)
            n_tot[model] += int(ok.sum())
            n_pos[model] += ok.size
            if ok.any():
                moy.append(nb[ok])
        n_o2[model] = np.concatenate(moy)
    NT = n_tot['M1'] + n_tot['M2']
    Z2 = float(norm.isf(ALPHA / NT))
    print('Étape 0 — o1 compatibles avec l\'ancre (dépend des livres seuls) :')
    for model in ('M1', 'M2'):
        q = np.percentile(n_o2[model], [50, 90, 99])
        print(f'  {model} : {n_tot[model]:,} o1 compatibles sur {n_pos[model]:,} positions ({n_tot[model] / n_pos[model]:.1%}) ;'
              f' o2 imposés par o1 : médiane {q[0]:.0f}, 90 % {q[1]:.0f}, 99 % {q[2]:.0f}, moyenne {n_o2[model].mean():.0f}')
    print(f'  → N_tot = {NT:,} ; seuil de Bonferroni étape 2 : z2 > {Z2:.2f}  {t()}\n')

    # ---------------- témoins (6 livres : le livre-clé + 5 leurres)
    grands = [k for k, b in livres.items() if b.size > 300000]
    plain = np.array([x for w in C.reference_english_words()[:300000] for x in w], np.int64)
    print('Témoins (le livre-clé noyé parmi 5 autres livres ; seuils du corpus entier) :')
    for model, taux in (('M2', 0.0), ('M1', 0.0), ('M2', 0.0), ('M2', 0.003)):
        choix = list(rng.choice(grands, 6, replace=False))
        cle = livres[choix[0]]
        c1, c2, o1, o2 = faux_chiffre(cle, plain, model, taux)
        sous = {k: livres[k] for k in choix}
        res, st = analyser(sous, c1, c2, model, Z2)
        lab = f'{model}{" édition dégradée " + str(taux * 100) + " %" if taux else ""}'
        if not res:
            print(f'  témoin positif {lab} : aucun candidat après l\'étape 1 → MANQUÉ')
            continue
        z2, nom, ob, z1 = res[0]
        trouve = (nom == choix[0] and ob == o1)
        print(f'  témoin positif {lab} : clé {choix[0][:40]} o1 = {o1}, o2 = {o2} ; meilleur : {nom[:40]} o1 = {ob},'
              f' z1 = {z1:.1f}, z2 = {z2:.1f} (seuil {Z2:.2f}) → {"RETROUVÉ" if trouve and z2 > Z2 else "MANQUÉ"}'
              f' ; 2e meilleur z2 = {res[1][0] if len(res) > 1 else float("nan"):.2f}  {t()}')
        mu, sd = nul(cle, c1, model)
        z_vrai = (ioc_groupe(cle, [o1], c1, model) - mu) / sd
        print(f'      (z2 au vrai o1, sans filtre : {z_vrai[0]:.1f})')
        if trouve:
            n, z3, o2b, pe = etape3(cle, ob, c2, model)
            print(f'      étape 3 sur p54-55 : {n} o2 imposés ; meilleur o2 = {o2b}, z3 = {z3:.1f}, p empirique = {pe:.1e},'
                  f' × {n} = {min(1, pe * n):.3f} → {"o2 RETROUVÉ" if o2b == o2 and pe * n < ALPHA else "o2 MANQUÉ"}')
    # puissance : 10 témoins M2 par taux d'insertions/suppressions (z2 au vrai o1, et réussite de l'étape 3)
    print('  puissance (M2, 10 témoins par taux d\'indels de l\'« autre édition ») :')
    for taux in (0.0, 0.0005, 0.001, 0.003):
        zs, ok3 = [], 0
        for _ in range(10):
            nom = grands[rng.integers(len(grands))]
            cle = livres[nom]
            c1, c2, o1, o2 = faux_chiffre(cle, plain, 'M2', taux)
            mu, sd = nul(cle, c1, 'M2')
            zs.append(float((ioc_groupe(cle, [o1], c1, 'M2')[0] - mu) / sd))
            n, z3, o2b, pe = etape3(cle, o1, c2, 'M2')
            ok3 += int(o2b == o2 and pe * n < ALPHA)
        zs = np.array(zs)
        print(f'    taux {taux * 100:.2f} % : z2 au vrai o1 médiane {np.median(zs):.1f} (min {zs.min():.1f}) ;'
              f' {int((zs > Z2).sum())}/10 au-dessus du seuil {Z2:.2f} ; étape 3 réussie {ok3}/10  {t()}')
    # témoin négatif
    choix = list(rng.choice(grands, 6, replace=False))
    sous = {k: livres[k] for k in choix}
    for model in ('M2', 'M1'):
        s = rng.integers(1, N, C1.size)
        s[rng.random(s.size) < 1 / 151] = 0
        cneg = np.cumsum(s) % N
        if model == 'M1':
            cneg = rng.integers(0, N, C1.size)
        res, st = analyser(sous, cneg, None, model, Z2)
        zz = res[0][0] if res else float('nan')
        print(f'  témoin négatif {model} (chiffré aléatoire, 6 livres) : {st["n_o1"]:,} o1 compatibles, {st["n_f1"]} '
              f'retenus à l\'étape 1, z2 max {zz:.2f} (seuil {Z2:.2f}) → {"faux positif !" if zz > Z2 else "rien"}  {t()}')

    # ---------------- Liber Primus
    print('\nLiber Primus, p27-32 entier (étapes 1-2) sur tout le corpus :')
    signal = False
    for model in ('M2', 'M1'):
        res, st = analyser(livres, C1, C2, model, Z2, etiquette=f'{model} ', verbose=False)
        print(f'  {model} : {st["n_o1"]:,} o1 compatibles testés, {st["n_f1"]:,} retenus à l\'étape 1 '
              f'(filtre {st["t1"]:.0f} s, IoC exact {st["t2"]:.0f} s)  {t()}')
        print(f'  {model} : 8 meilleurs z2 (seuil {Z2:.2f}) :')
        for z2, nom, o1, z1 in res[:8]:
            print(f'      z2 = {z2:6.2f}  z1 = {z1:5.2f}  {nom[:60]}  o1 = {o1}')
        sig_m = [r for r in res if r[0] > Z2]
        signal |= bool(sig_m)
        # étape 3 : obligatoire pour les o1 signalés, descriptive pour les 5 meilleurs
        a_tester = sig_m + [r for r in res[:5] if r not in sig_m]
        tot_o2 = 0
        lignes = []
        for z2, nom, o1, z1 in a_tester:
            n, z3, o2b, pe = etape3(livres[nom], o1, C2, model)
            tot_o2 += n
            lignes.append((nom, o1, z2, n, z3, o2b, pe))
        print(f'  {model} : étape 3 sur p54-55 aux o2 imposés ({tot_o2} o2 au total ; Bonferroni : p empirique × {tot_o2}'
              f' < {ALPHA} ; une vraie clé exige AUSSI z2 > {Z2:.2f} sur p27-32) :')
        for nom, o1, z2, n, z3, o2b, pe in lignes:
            if z3 is None:
                print(f'      {nom[:50]} o1 = {o1} (z2 = {z2:.2f}) : aucun o2 admissible')
                continue
            pc = min(1.0, pe * tot_o2)
            etat = ('SIGNAL (o1 et o2 significatifs)' if z2 > Z2 and pc < ALPHA else
                    'p54-55 seule sous le seuil corrigé, o1 non significatif' if pc < ALPHA else 'bruit')
            print(f'      {nom[:50]} o1 = {o1} (z2 = {z2:.2f}) : {n} o2, z3 max = {z3:.2f} (o2 = {o2b}),'
                  f' p emp. = {pe:.1e}, corrigé {pc:.3f} → {etat}')
    print(f'\nConclusion automatique : {"SIGNAL à examiner" if signal else "aucun o1 ne franchit le seuil de Bonferroni (négatif)"}'
          f'  {t()}')


if __name__ == '__main__':
    main()
