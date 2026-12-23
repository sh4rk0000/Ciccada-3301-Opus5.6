"""E36 — La paire répétée ᛞᛄᚢ•ᛒᛖᛁ comme crib.

La paire de mots ᛞᛄᚢ•ᛒᛖᛁ apparaît deux fois : p27-32 runes 28-33 (indice global 6 555) et p54-55 runes
302-307 (indice global 12 950, les deux derniers mots du livre) ; écart 274 dans la section, 6 395 dans le livre.
Hypothèse : même clair (deux mots de 3 runes) aux deux endroits. Que cela impose-t-il à la clé ?

Partie A — contraintes exactes, modèle par modèle (σ, τ substitutions inconnues quelconques) :
  * additif c = σ(p) + τ(k) : même c et même p ⇒ τ(k) égal ⇒ MÊMES 6 lettres de clé aux deux endroits ;
  * chaîne c_i = c_{i-1} + 1 + (σ(p_i) + τ(k_i) mod 28) : les runes précédentes diffèrent (ᚠ = 0 contre ᛉ = 14),
    donc u_0 = Δc_0 − 1 diffère (22 contre 8, écart 14) : avec le même p_0, la clé DIFFÈRE en position 0
    et coïncide en positions 1..5 ;
  * auto-synchronisant (contexte = rune chiffrée précédente) : positions 1..5 identiques automatiquement si le
    clair et la clé coïncident ; position 0 = coïncidence de probabilité ≈ 1/29 ;
  * clé f(position) : il faut f(i1 + j) = f(i2 + j) ; en chaîne c'est impossible pour j = 0 si f est périodique
    de période divisant l'écart (le clair devrait alors différer en position 0).
Partie B — énumération des cribs (couples de mots anglais de 3 + 3 runes) dans les 6 conventions où la
  combinaison est l'identité (c = p ± k, c = k − p ; u = p ± k, u = k − p mod 28) : clé déduite, score
  « la clé est-elle de l'anglais courant ? » (clé-livre), maximum sur les cribs comparé au même maximum sur des
  6-grammes chiffrés aléatoires. Témoin positif : crib et clé anglaise plantés.
Partie C — clé-livre avec σ, τ quelconques et alignement contraint par le crib : le livre doit contenir une
  répétition de la clé à l'écart d (274 si la clé redémarre au même point du livre à chaque section,
  6 395 si elle court sur tout le livre). Les candidats o dépendent du LIVRE SEUL (pas du chiffré) ; chacun est
  ensuite vérifié par l'IoC regroupé (E17) sur les 12 956 runes : test fixé d'avance, sans biais de sélection.
  Témoin positif : faux Liber Primus (9 sections de même longueur, clair = Guerre et Paix, crib planté,
  clé = livre au décalage o, σ, τ aléatoires).
Partie D — clés f(position) classiques (premiers, φ, Fibonacci, carrés…) : nombre de coïncidences f(i1+j) = f(i2+j).
"""
import glob
import math
import os
import re
import time
from collections import Counter

import numpy as np

from lp import corpus as C
from lp.gematria import N, RUNES, LATIN, INDEX, nth_primes
from lp.translit import text_to_indices

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXTES = os.path.join(HERE, 'sources', 'textes')
DATA = os.path.join(C.ROOT, 'data')
rng = np.random.default_rng(36)
T0 = time.time()

CRIB = [INDEX[r] for r in 'ᛞᛄᚢᛒᛖᛁ']
PREV = (INDEX['ᚠ'], INDEX['ᛉ'])
I1, I2 = 28, 302            # positions dans les sections p27-32 et p54-55
SECS = C.unsolved()
OFF = [int(x) for x in np.cumsum([0] + [len(s) for s in SECS])]
SIDX = {s.name: k for k, s in enumerate(SECS)}
G1, G2 = int(OFF[SIDX['p27-32']] + I1), int(OFF[SIDX['p54-55']] + I2)
D_SEC, D_GLOB = I2 - I1, G2 - G1


def t():
    return f'[{time.time() - T0:.0f} s]'


# ----------------------------------------------------------------------------------------------- Partie A
def partie_a():
    print('== Partie A — ce que le crib impose, modèle par modèle')
    print(f'  occurrences : p27-32 rune {I1} (global {G1}), p54-55 rune {I2} (global {G2}) ; écarts {D_SEC} et {D_GLOB}')
    c = CRIB
    dc = [(c[j] - c[j - 1]) % N for j in range(1, 6)]
    u = [(x - 1) % 28 for x in dc]
    d01, d02 = (c[0] - PREV[0]) % N, (c[0] - PREV[1]) % N
    print(f'  chaîne : Δc internes {dc} → u = {u} (communs) ; Δc_0 = {d01} contre {d02} → u_0 = {(d01 - 1) % 28}'
          f' contre {(d02 - 1) % 28} (écart {((d01 - d02) % 28)})')
    print('  additif : 6 lettres de clé égales (τ injective) ; chaîne : 5 égales (j = 1..5), j = 0 DIFFÉRENTE ;')
    print('  auto-synchronisant m = 1 : j = 1..5 automatiques, j = 0 coïncidence ≈ 1/29 ;')
    print('  clé périodique de période P | écart : compatible en additif (P | 274 : 2, 137, 274 ; P | 6395 : 5, 1279,'
          ' 6395, tous exclus par E12 avec σ, τ quelconques), INCOMPATIBLE en chaîne avec un clair identique.')


# ----------------------------------------------------------------------------------------------- Partie B
def stream_lm(seq, m):
    """Trigrammes de lettres sur un flux continu (clé courante, sans frontières de mots), lissage additif."""
    seq = np.asarray(seq) % m
    tri = np.bincount((seq[:-2] * m + seq[1:-1]) * m + seq[2:], minlength=m ** 3).reshape(m, m, m) + 0.5
    bi = tri.sum(axis=2)
    uni = bi.sum(axis=1)
    return (np.log10(uni / uni.sum()), np.log10(bi / bi.sum(axis=1, keepdims=True)),
            np.log10(tri / tri.sum(axis=2, keepdims=True)))


def key_score(K, lm):
    """K : tableau (..., 6) de lettres de clé ; log10 P sous le modèle de flux."""
    u, b, tr = lm
    s = u[K[..., 0]] + b[K[..., 0], K[..., 1]]
    for j in range(2, K.shape[-1]):
        s = s + tr[K[..., j - 2], K[..., j - 1], K[..., j]]
    return s


def univers_cribs(words, lp_words):
    """Mots de 3 runes (Guerre et Paix + clair résolu du LP) et prior log10 P(w1, w2) interpolé."""
    uni = Counter(tuple(w) for w in words)
    for w in lp_words:
        uni[tuple(w)] += 20          # on renforce le vocabulaire de Cicada
    tot = sum(uni.values())
    big = Counter()
    for seq in (words, lp_words):
        for a, b in zip(seq[:-1], seq[1:]):
            if len(a) == 3 and len(b) == 3:
                big[(tuple(a), tuple(b))] += 1 if seq is words else 20
    btot = sum(big.values())
    v3 = [w for w, n in uni.most_common() if len(w) == 3][:700]
    lpv = {tuple(w) for w in lp_words if len(w) == 3}
    v3 = list(dict.fromkeys(v3 + sorted(lpv)))
    W = np.array(v3)
    pu = np.array([uni[w] / tot for w in v3])
    n = len(v3)
    P = np.empty((n * n, 6), int)
    P[:, :3] = np.repeat(W, n, axis=0)
    P[:, 3:] = np.tile(W, (n, 1))
    pri = 0.5 * np.outer(pu, pu).ravel()
    idx = {w: i for i, w in enumerate(v3)}
    for (a, b), k in big.items():
        if a in idx and b in idx:
            pri[idx[a] * n + idx[b]] += 0.5 * k / btot
    return P, np.log10(pri), v3, big


CONV = ['A: c=p+k', 'A: c=p-k', 'A: c=k-p', 'C: u=p+k', 'C: u=p-k', 'C: u=k-p']


def cles(conv, P, cip):
    """Clé(s) déduite(s) du crib P (n, 6). cip = (c 6-gramme) en additif ; (u0_occ1, u0_occ2, u1..u5) en chaîne.
    Renvoie une liste de tableaux (n, 6) (une clé par occurrence ; une seule en additif)."""
    k = CONV.index(conv)
    if k < 3:
        c = np.asarray(cip)
        K = [(c - P) % N, (P - c) % N, (c + P) % N][k]
        return [K]
    u0a, u0b, *ur = cip
    out = []
    Pm = P % 28
    for u0 in (u0a, u0b):
        u = np.array([u0] + list(ur))
        out.append([(u - Pm) % 28, (Pm - u) % 28, (u + Pm) % 28][k - 3])
    return out


def joint(conv, P, pri, cip, lm29, lm28):
    Ks = cles(conv, P, cip)
    lm = lm29 if conv.startswith('A') else lm28
    return pri + sum(key_score(K, lm) for K in Ks), Ks


def cip_reel(conv):
    if conv.startswith('A'):
        return CRIB
    c = CRIB
    u = [((c[j] - c[j - 1]) % N - 1) % 28 for j in range(1, 6)]
    return [((c[0] - PREV[0]) % N - 1) % 28, ((c[0] - PREV[1]) % N - 1) % 28] + u


def cip_hasard(conv):
    if conv.startswith('A'):
        return list(rng.integers(0, N, 6))
    return list(rng.integers(0, 28, 7))


def repetitions_chaine(book, n=2000):
    """Couples (x, y) du livre avec book[x+1..x+5] = book[y+1..y+5] et book[x] ≠ book[y] (clés de chaîne compatibles)."""
    b = np.asarray(book) % 28
    h = np.zeros(b.size - 6, np.int64)
    for j in range(1, 6):
        h = h * 28 + b[j:j + h.size]
    order = np.argsort(h, kind='stable')
    hs = h[order]
    same = np.nonzero(hs[1:] == hs[:-1])[0]
    rng.shuffle(same)
    out = []
    for s in same:
        x, y = order[s], order[s + 1]
        if b[x] != b[y]:
            out.append((x, y))
        if len(out) >= n:
            break
    return out


def partie_b(words, lp_words, keybook):
    print('\n== Partie B — énumération des cribs 3+3 runes, combinaisons identité (clé = texte anglais courant)')
    P, pri, v3, big = univers_cribs(words, lp_words)
    print(f'  univers : {len(v3)} mots de 3 runes → {P.shape[0]} cribs ; {len(big)} couples attestés')
    stream = np.array([INDEX[ch] for ch in open(os.path.join(DATA, 'baseline-rune-stream.txt'), encoding='utf-8').read()
                       if ch in INDEX])
    lm29, lm28 = stream_lm(stream[:1_500_000], N), stream_lm(stream[:1_500_000], 28)
    # seuil « clé anglaise plausible » : 5e centile du score de vrais 6-grammes de Guerre et Paix (hors apprentissage)
    test = stream[1_600_000:]
    xs = rng.integers(0, test.size - 6, 20000)
    G = test[xs[:, None] + np.arange(6)]
    thr29 = np.percentile(key_score(G, lm29), 5)
    thr28 = np.percentile(key_score(G % 28, lm28), 5)
    # cribs « attestés » (tirage du témoin positif) : couples réellement consécutifs, pondérés par leur fréquence
    att = [(a, b) for (a, b), k in big.items() for _ in range(min(k, 50))]
    pos_idx = {tuple(w): i for i, w in enumerate(v3)}
    att = [pos_idx[a] * len(v3) + pos_idx[b] for a, b in att if a in pos_idx and b in pos_idx]
    reps = repetitions_chaine(keybook)
    kb = np.asarray(keybook)
    resume = []
    for conv in CONV:
        thr = thr29 if conv.startswith('A') else thr28
        J, Ks = joint(conv, P, pri, cip_reel(conv), lm29, lm28)
        ok = np.all([key_score(K, lm29 if conv.startswith('A') else lm28) >= thr for K in Ks], axis=0)
        reel_T, reel_ok = J.max(), int(ok.sum())
        # témoin négatif : 6-grammes chiffrés aléatoires
        nulT, nulOK = [], []
        for _ in range(150):
            Jn, Kn = joint(conv, P, pri, cip_hasard(conv), lm29, lm28)
            nulT.append(Jn.max())
            nulOK.append(int(np.all([key_score(K, lm29 if conv.startswith('A') else lm28) >= thr for K in Kn], axis=0).sum()))
        nulT, nulOK = np.array(nulT), np.array(nulOK)
        # témoin positif : crib attesté + vraie clé anglaise (Emerson), chiffré construit selon la convention
        posT, ranks = [], []
        for r in range(60):
            ci = att[rng.integers(len(att))]
            p = P[ci]
            k = CONV.index(conv)
            if k < 3:
                x = rng.integers(0, kb.size - 6)
                key = kb[x:x + 6]
                c = [(p + key) % N, (p - key) % N, (key - p) % N][k]
                cip = list(c)
            else:
                x, y = reps[rng.integers(len(reps))]
                ka, kbb = kb[x:x + 6] % 28, kb[y:y + 6] % 28
                pm = p % 28
                ua = [(pm + ka) % 28, (pm - ka) % 28, (ka - pm) % 28][k - 3]
                ub = [(pm + kbb) % 28, (pm - kbb) % 28, (kbb - pm) % 28][k - 3]
                cip = [ua[0], ub[0]] + list(ua[1:])
            Jp, _ = joint(conv, P, pri, cip, lm29, lm28)
            posT.append(Jp.max())
            ranks.append(int((Jp > Jp[ci]).sum()) + 1)
        posT = np.array(posT)
        q95 = np.percentile(nulT, 95)
        power = (posT > q95).mean()
        p_reel = ((nulT >= reel_T).sum() + 1) / (nulT.size + 1)
        top = np.argsort(-J)[:5]
        tops = ', '.join(f'{LATIN_W(P[i, :3])} {LATIN_W(P[i, 3:])}→{LATIN_W(Ks[0][i])}' for i in top)
        print(f'  {conv}: T réel = {reel_T:.2f} ; hasard {nulT.mean():.2f} ± {nulT.std():.2f} (p = {p_reel:.3f}) ;'
              f' témoin + : T = {posT.mean():.2f}, puissance à 5 % = {power:.2f}, rang médian du vrai crib'
              f' {int(np.median(ranks))} / {P.shape[0]} (top 10 : {np.mean(np.array(ranks) <= 10):.2f})')
        print(f'      cribs dont la clé passe le seuil anglais : réel {reel_ok} ; hasard {nulOK.mean():.0f} ± {nulOK.std():.0f}'
              f' ({reel_ok / P.shape[0]:.1%} des cribs) {t()}')
        print(f'      meilleurs cribs (clair → clé occ. 1) : {tops}')
        resume.append((conv, p_reel, power))
    # cribs « de fin de livre » choisis à la main (orthographe du LP)
    print('  cribs choisis (fin de livre, LP) et score de la clé (seuil 5 % anglais : '
          f'{thr29:.2f} en 29 lettres, {thr28:.2f} en mod 28) :')
    for a, b in [('OUR', 'OWN'), ('AND', 'DIE'), ('YOU', 'ARE'), ('ARE', 'ONE'), ('THE', 'END'), ('ALL', 'ONE'),
                 ('FOR', 'YOU'), ('WHO', 'ARE'), ('YOU', 'ALL'), ('AND', 'SEE'), ('NOT', 'END'), ('THIS', 'WAY'),
                 ('WITH', 'GOD'), ('OUR', 'WAY'), ('AND', 'BEING'), ('DEATH', 'AND'), ('THIS', 'END')]:
        from lp.translit import word_to_runes
        ra, rb = word_to_runes(a), word_to_runes(b)
        if len(ra) != 3 or len(rb) != 3:
            continue
        p = np.array([[INDEX[x] for x in ra + rb]])
        s = []
        for conv in CONV:
            Ks = cles(conv, p, cip_reel(conv))
            lm = lm29 if conv.startswith('A') else lm28
            s.append(f'{conv[3:]}:{"/".join(LATIN_W(K[0]) for K in Ks)}({min(key_score(K, lm)[0] for K in Ks):.1f})')
        print(f'    {a} {b} : ' + ' '.join(s))
    return resume


def LATIN_W(w):
    return '-'.join(LATIN[int(x) % N] for x in w)


# ----------------------------------------------------------------------------------------------- Partie C
def charger_livres():
    livres = {}
    for path in sorted(glob.glob(os.path.join(TEXTES, 'pg*.txt'))):
        txt = open(path, encoding='utf-8', errors='ignore').read()
        m = re.search(r'^Title:\s*(.+)$', txt, re.M)
        m1 = re.search(r'\*\*\* ?START OF.*?\*\*\*', txt)
        m2 = re.search(r'\*\*\* ?END OF', txt)
        body = txt[m1.end() if m1 else 0: m2.start() if m2 else len(txt)]
        name = (m.group(1).strip()[:40] if m else os.path.basename(path))
        livres[name] = body
    livres['Liber AL vel Legis'] = open(os.path.join(TEXTES, 'liber_al.txt'), encoding='utf-8', errors='ignore').read()
    return livres


def series_globale(model, exclude):
    """Valeurs (c en additif, u = Δc − 1 en chaîne), positions de clé (section, rang) valides, hors positions exclues."""
    vals, sec_i, glob_i = [], [], []
    for k, s in enumerate(SECS):
        c = np.asarray(s.runes)
        if model == 'M1':
            v, ok = c, np.ones(c.size, bool)
        else:
            d = np.diff(c, prepend=c[0]) % N
            v, ok = (d - 1) % 28, d != 0
            ok[0] = False
        idx = np.arange(c.size)
        ok &= ~np.isin(idx + OFF[k], exclude)
        vals.append(v[ok]); sec_i.append(idx[ok]); glob_i.append(idx[ok] + OFF[k])
    return np.concatenate(vals), np.concatenate(sec_i), np.concatenate(glob_i)


def ioc_groupe(vals, m, K, A):
    """IoC moyen pondéré des groupes (lettre de clé K, alphabet A) ; vals dans 0..m-1. Vectorisé sur les lignes de K."""
    K = np.atleast_2d(K)
    R = K.shape[0]
    flat = (np.arange(R)[:, None] * (A * m) + K * m + vals[None, :]).ravel()
    cnt = np.bincount(flat, minlength=R * A * m).reshape(R, A, m)
    ng = cnt.sum(axis=2)
    num = (cnt * (cnt - 1)).sum(axis=(1, 2))
    den = (ng * (ng - 1)).sum(axis=1)
    return m * num / np.maximum(den, 1)


def candidats(book, d, model):
    """Positions x du livre où la clé se répète à l'écart d selon le modèle (additif : 6 égales ; chaîne : j=1..5
    égales, j=0 différente)."""
    b = np.asarray(book)
    L = b.size - d - 6
    if L <= 0:
        return np.array([], int)
    js = range(6) if model == 'M1' else range(1, 6)
    ok = np.ones(L, bool)
    for j in js:
        ok &= b[j:j + L] == b[d + j:d + j + L]
    if model == 'M2':
        ok &= b[:L] != b[d:d + L]
    return np.nonzero(ok)[0]


def scan_livre(book, A, model, ser, nul_n=300):
    """Pour chaque hypothèse d'alignement (redémarrage par section : d = 274 ; clé continue : d = 6395) : candidats
    o tirés du livre seul, puis IoC regroupé sur tout le chiffré, z contre des décalages aléatoires."""
    vals, sec_i, glob_i = ser
    m = N if model == 'M1' else 28
    b = np.asarray(book)
    out = {}
    for hyp, d, idx, base in (('section', D_SEC, sec_i, I1), ('continue', D_GLOB, glob_i, G1)):
        span = idx.max() + 1
        x = candidats(b, d, model)
        o = x - base
        o = o[(o >= 0) & (o + span <= b.size)]
        if b.size <= span + 10:
            out[hyp] = (0, None, None, 0)
            continue
        on = rng.integers(0, b.size - span, nul_n)
        nul = np.concatenate([ioc_groupe(vals, m, b[oo[:, None] + idx[None, :]], A) for oo in np.array_split(on, 6)])
        mu, sd = nul.mean(), nul.std()
        if o.size:
            g = np.concatenate([ioc_groupe(vals, m, b[oo[:, None] + idx[None, :]], A)
                                for oo in np.array_split(o, max(1, o.size // 50))])
            z = (g - mu) / sd
            k = int(z.argmax())
            out[hyp] = (o.size, z[k], int(o[k]), g[k])
        else:
            out[hyp] = (0, None, None, 0)
    return out


def partie_c(livres, words):
    print('\n== Partie C — clé-livre (σ, τ quelconques) alignée par le crib, vérifiée sur les 12 956 runes')
    print(f'  hypothèses : « section » (clé redémarrant au même point o du livre à chaque section, écart {D_SEC}) ;'
          f' « continue » (clé courant sur tout le livre, écart {D_GLOB})')
    excl = np.array([G1 + j for j in range(6)] + [G2 + j for j in range(6)])
    sers = {m: series_globale(m, excl) for m in ('M1', 'M2')}
    keys = {}
    for name, txt in livres.items():
        keys[('runes', name)] = (np.array(text_to_indices(txt)), N)
        lat = np.frombuffer(re.sub('[^A-Z]', '', txt.upper()).encode(), np.uint8).astype(int) - 65
        keys[('latin', name)] = (lat, 26)
    lp = np.array([x for n in C.SOLVED for x in C.load_plain(n).runes])
    keys[('runes', 'Liber Primus, clair résolu')] = (lp, N)
    wp = np.array([x for w in words[:400000] for x in w])
    keys[('runes', 'Guerre et Paix (réf.)')] = (wp, N)

    # --- témoin positif : faux LP, crib planté, clé = livre à un o compatible
    print('  témoins positifs (faux LP de 12 956 runes, clair = Guerre et Paix, crib planté, σ, τ aléatoires) :')
    kj = keys[('runes', 'The King James Version of the Bible')][0]
    plain_src = np.array([x for w in words[100000:160000] for x in w])
    for model in ('M1', 'M2'):
        for hyp, d, base in (('section', D_SEC, I1), ('continue', D_GLOB, G1)):
            x = candidats(kj, d, model)
            span = (max(len(s) for s in SECS) if hyp == 'section' else OFF[-1])
            o_all = x - base
            o_all = o_all[(o_all >= 0) & (o_all + span <= kj.size)]
            if not o_all.size:
                print(f'    {model} {hyp}: aucun o compatible dans la KJV (témoin impossible)')
                continue
            o = int(o_all[rng.integers(o_all.size)])
            sig, tau = rng.permutation(N), rng.permutation(N)
            st = rng.integers(0, plain_src.size - 20000)
            p = plain_src[st:st + OFF[-1]].copy()
            p[G2:G2 + 6] = p[G1:G1 + 6]                          # même clair aux deux occurrences
            fake = []
            for k, s in enumerate(SECS):
                pp = p[OFF[k]:OFF[k + 1]]
                kk = kj[o + np.arange(len(s))] if hyp == 'section' else kj[o + OFF[k] + np.arange(len(s))]
                if model == 'M1':
                    c = (sig[pp] + tau[kk]) % N
                else:
                    c = np.cumsum(1 + (sig[pp] % 28 + tau[kk] % 28) % 28) % N
                fake.append(c)
            saved = [s.runes for s in SECS]
            for s, c in zip(SECS, fake):
                s.runes = list(c)
            ser = series_globale(model, excl)
            res = scan_livre(kj, N, model, ser)
            for s, r in zip(SECS, saved):
                s.runes = r
            nC, z, ob, g = res[hyp]
            print(f'    {model} {hyp:8s}: o planté {o}, {nC} candidats tirés du livre ; meilleur o = {ob}, z = {z:.1f},'
                  f' IoC regroupé {g:.2f} → {"RETROUVÉ" if ob == o else "MANQUÉ"} {t()}')
    # --- témoin négatif : chiffré aléatoire de même structure
    saved = [s.runes for s in SECS]
    for s in SECS:
        s.runes = list(np.cumsum(rng.integers(1, N, len(s))) % N)
    zneg = []
    for model in ('M1', 'M2'):
        res = scan_livre(kj, N, model, series_globale(model, excl))
        zneg += [(model, h, r[0], r[1]) for h, r in res.items()]
    for s, r in zip(SECS, saved):
        s.runes = r
    print('  témoin négatif (chiffré aléatoire, KJV) : ' +
          '; '.join(f'{m} {h}: {n} cand., z max {z if z is None else round(z, 1)}' for m, h, n, z in zneg))

    # --- le vrai Liber Primus
    print('  Liber Primus :')
    tot_cand, best = 0, []
    for (alph, name), (b, A) in keys.items():
        if b.size < 20000:
            continue
        row = []
        for model in ('M1', 'M2'):
            res = scan_livre(b, A, model, sers[model], nul_n=200)
            for hyp, (nC, z, o, g) in res.items():
                tot_cand += nC
                if z is not None:
                    best.append((z, alph, name, model, hyp, o, g, nC))
                row.append(f'{model[1]}{hyp[0]}:{nC}/{"-" if z is None else f"{z:.1f}"}')
        print(f'    {alph:5s} {name[:40]:40s} ' + ' '.join(row), flush=True)
    best.sort(reverse=True)
    zthr = -_norm_ppf(0.05 / max(tot_cand, 1))
    print(f'  total : {tot_cand} alignements candidats imposés par le crib ; seuil de Bonferroni (5 %) z > {zthr:.2f}')
    for z, alph, name, model, hyp, o, g, nC in best[:8]:
        print(f'    z = {z:.2f}  IoC regroupé {g:.3f}  {alph} {name[:38]} {model} {hyp} o = {o}')
    # vérification indépendante des meilleurs candidats : modèle nul plus précis (3 000 décalages) et IoC regroupé
    # sur chaque moitié du chiffré séparément (un vrai alignement donne ≈ 1,7 dans les DEUX moitiés, cf. témoins).
    print('  vérification des 3 meilleurs (nul à 3 000 décalages ; IoC regroupé par moitié du chiffré) :')
    for z, alph, name, model, hyp, o, g, nC in best[:3]:
        b, A = keys[(alph, name)]
        vals, sec_i, glob_i = sers[model]
        idx = sec_i if hyp == 'section' else glob_i
        m = N if model == 'M1' else 28
        on = rng.integers(0, b.size - idx.max() - 1, 3000)
        nul = np.concatenate([ioc_groupe(vals, m, b[oo[:, None] + idx[None, :]], A) for oo in np.array_split(on, 60)])
        z2 = (g - nul.mean()) / nul.std()
        h = vals.size // 2
        g1 = ioc_groupe(vals[:h], m, b[o + idx[:h]], A)[0]
        g2 = ioc_groupe(vals[h:], m, b[o + idx[h:]], A)[0]
        p2 = ((nul >= g).sum() + 1) / (nul.size + 1)
        print(f'    {alph} {name[:30]} {model} {hyp} o = {o} : z = {z2:.2f} (p brut = {p2:.4f}, ×{tot_cand} essais'
              f' = {min(1, p2 * tot_cand):.2f}) ; moitiés : IoC {g1:.3f} et {g2:.3f} (vrai alignement ≈ 1,7)')
    print(f'  {t()}')
    return tot_cand, best[0] if best else None, zthr


def _norm_ppf(p):
    from scipy.stats import norm
    return norm.ppf(p)


# ----------------------------------------------------------------------------------------------- Partie D
def partie_d():
    print('\n== Partie D — clés f(position) : coïncidences f(i1 + j) = f(i2 + j), j = 0..5')
    pr = np.array(nth_primes(14000))
    def phi(n):
        r, m, q = n, n, 2
        while q * q <= m:
            if m % q == 0:
                while m % q == 0:
                    m //= q
                r -= r // q
            q += 1
        if m > 1:
            r -= r // m
        return r
    fib = [0, 1]
    while len(fib) < 14000:
        fib.append((fib[-1] + fib[-2]) % N)
    fams = {'premiers': lambda i: pr[i] % N, 'premiers − 1': lambda i: (pr[i] - 1) % N,
            'φ(n)': lambda i: phi(i + 1) % N,
            'Fibonacci': lambda i: fib[i], 'n': lambda i: i % N, 'n²': lambda i: (i * i) % N,
            'n³': lambda i: (i ** 3) % N, 'triangulaires': lambda i: (i * (i + 1) // 2) % N,
            '2^n': lambda i: pow(2, i, N), '3^n': lambda i: pow(3, i, N)}
    # témoin positif : clé périodique de période 137 (divise 274) → 6/6 en « section »
    per = rng.integers(0, N, 137)
    fams_t = dict(fams, **{'TÉMOIN période 137': lambda i: per[i % 137]})
    tot, hits = 0, []
    for nom, f in fams_t.items():
        line = []
        for hyp, a, b in (('section', I1, I2), ('continue', G1, G2)):
            for b1 in (0, 1):
                eq = [int(f(a + j + b1) == f(b + j + b1)) for j in range(6)]
                n6, n5 = sum(eq), sum(eq[1:])
                line.append(f'{hyp[0]}{b1}:{n6}')
                if not nom.startswith('TÉMOIN'):
                    tot += 1
                    hits.append(n6)
        print(f'  {nom:20s} ' + ' '.join(line) + '   (coïncidences sur 6 ; s/c = section/continue, 0/1 = indexation)')
    print(f'  {tot} essais : coïncidences moyennes {np.mean(hits):.2f} (hasard 6/29 = {6 / 29:.2f}), max {max(hits)} ;'
          ' il faudrait 6/6 (additif) ou 5/5 sur j = 1..5 (chaîne)')


def main():
    words = C.reference_english_words()
    lp_words = [w for n in C.SOLVED for w in C.load_plain(n).words]
    partie_a()
    livres = charger_livres()
    emer = np.array(text_to_indices(livres['Essays by Ralph Waldo Emerson']))
    resB = partie_b(words, lp_words, emer)
    print(t())
    partie_d()
    resC = partie_c(livres, words)
    print('\n== Résumé')
    for conv, p, pw in resB:
        print(f'  B {conv}: p = {p:.3f} (puissance du test {pw:.2f})')
    print(f'  C : {resC[0]} candidats ; meilleur {resC[1][:7] if resC[1] else None} ; seuil z > {resC[2]:.2f}')
    print(t())


if __name__ == '__main__':
    main()
