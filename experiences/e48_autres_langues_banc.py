"""E48 — Banc d'essai et attaques E11, E15, E16 rejouées avec des modèles de langue LATIN et FRANÇAIS.

Motivation : E41 n'a pas pu départager l'anglais, le latin et le français pour le clair (longueurs de mots
compatibles). Or le banc (lp/banc.py) et les attaques E11 (chiffres historiques de Cicada), E15 (flux « page 56 »
avec interruptions inconnues, Viterbi) et E16 (clés calculables sans secret) jugeaient leurs candidats avec un
modèle de langue ANGLAIS (Guerre et Paix). On les rejoue avec des modèles latin et français, et on mesure aussi si
le juge anglais aurait déjà vu un clair latin ou français (matrice croisée).

Données (Projet Gutenberg, miroir gutenberg.pglaf.org, déjà en cache dans sources/textes/e41 depuis E41 :
aucun nouveau téléchargement n'est nécessaire ; la fonction fetch d'E41 télécharge un fichier à la fois si besoin) :
  - APPRENTISSAGE des modèles (texte A) : latin = Augustin, Confessiones (33849) ; français = Descartes, Discours de
    la méthode (13846) ; anglais = Guerre et Paix en runes (corpus de référence du banc, inchangé).
  - TÉMOINS (texte B, auteur différent, jamais vu par le modèle) : latin = Descartes, Meditationes (23306) ;
    français = Rousseau, Rêveries (65434) ; anglais = Emerson, Essays (2944).
  Translittération : celle d'E41 (orthographe du LP : TH, EA, EO, IO, IA, AE, OE, NG, ING → une rune ; K, Q → ᚳ ;
  V → ᚢ ; Z → ᛋ ; œ → OE, æ → AE ; accents retirés). Témoin DURCI : le texte B translittéré autrement
  (seuls TH, NG/ING, QU fusionnés : pas de ᛠ ᛇ ᛡ ᚫ ᛟ) alors que le modèle a appris la translittération standard.

Modèles : trigrammes de runes avec frontières de mots (classe TrigramLM du banc, α = 0,1) pour E11 ;
bigrammes (même construction qu'E15/E16) pour E15 et E16.

Attaques (hypothèses STRICTEMENT identiques aux originaux, importées de leurs modules) :
  E11 : 206 hypothèses (décalages, atbash, Vigenère sur 17 mots-clés, flux totient), sur les 9 sections ensemble
        ET section par section ; score = trigrammes de la langue.
  E15 : 7 familles de flux × 2 sens × (avec/sans atbash), décalages 0..199, meilleur sous-ensemble d'interruptions ᚠ
        par Viterbi (code d'E15), score = bigrammes de la langue.
  E16 : 168 règles additives (sommes cumulées, gématrie des mots, autoclé…) ; les 42 règles en chaîne d'E16 sont
        jugées par l'IoC, indépendant de la langue : déjà couvertes, non rejouées.

Témoins positifs (par langue, avant de regarder le Liber Primus) :
  E11 : texte B de la taille totale des 9 sections (12 956 runes), puis de 308 runes (p54-55), chiffré par une
        hypothèse tirée au hasard parmi les 206 (sans interruption) ; témoin durci = translittération alternative.
  E15 : texte B de 1 021 runes (p23-26) et de 308 runes, flux q − 1 (page 56), décalage aléatoire 0..199, 40 % des ᚠ
        du clair en interruptions ; durci = translittération alternative.
  E16 : texte B de 1 021 et 308 runes, règle tirée au hasard parmi les 168 (y compris source = chiffré) ; durci idem.
Témoins négatifs : la même recherche complète sur un bruit uniforme ayant EXACTEMENT la structure (mots, phrases, ᚠ
non contrôlés) de chaque section ; et le chiffré d'une page résolue (attendu : rejeté).

Règle de décision FIXÉE D'AVANCE (avant tout calcul sur le Liber Primus) :
  pour une attaque, une langue L et une section s, marge_L = ½ (score du témoin − meilleur score du bruit, même taille) ;
  seuil(s) = meilleur score de la même recherche sur le bruit de structure s + marge_L.
  Un dépassement n'est un SIGNAL que s'il survit à la vérification indépendante : re-score avec un modèle appris sur
  le texte B (autre auteur) au-dessus du même seuil, ET texte lisible. Le nombre de cellules testées
  (3 attaques × 2 langues nouvelles × 10 cellules) est rapporté ; la marge (≈ 0,5 à 0,8 log10/rune) est très
  supérieure à la dispersion du maximum du bruit (≈ 0,02), ce qui couvre la correction pour tests multiples.
"""
import math
import os
import re
import sys
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from lp import corpus as C                                   # noqa: E402
from lp.banc import TrigramLM                                # noqa: E402
from lp.gematria import N, F, INDEX, RUNES, LATIN, atbash   # noqa: E402
from lp.translit import SINGLE                               # noqa: E402
from experiences import e11_banc_essai as E11                # noqa: E402
from experiences import e15_interruptions_viterbi as E15     # noqa: E402
from experiences import e16_cles_sans_secret as E16          # noqa: E402
from experiences.e41_autres_langues import fetch, normalise, WORD_RE, to_words   # noqa: E402

T0 = time.time()
rng = np.random.default_rng(4848)
BOUND = N
LANGS = ['anglais', 'latin', 'français']
TRAIN = {'latin': 33849, 'français': 13846}
CTRL = {'anglais': 2944, 'latin': 23306, 'français': 65434}


def t():
    return f'[{time.time() - T0:5.0f} s]'


# ------------------------------------------------------------------ translittération et jetons
DIG_ALT = [('ING', 'ᛝ'), ('QU', 'ᚳᚹ'), ('TH', 'ᚦ'), ('NG', 'ᛝ')]


def word_alt(w):
    """Translittération alternative (témoin durci) : seuls TH, NG/ING, QU sont fusionnés."""
    out, i = [], 0
    while i < len(w):
        for dg, r in DIG_ALT:
            if w.startswith(dg, i):
                out.append(r)
                i += len(dg)
                break
        else:
            out.append(SINGLE[w[i]])
            i += 1
    return ''.join(out)


def tokens_of(text, lang, alt=False):
    """Suite (rune, début de mot, début de phrase) d'un texte ; phrases terminées par . ! ? ;"""
    from lp.translit import word_to_runes
    tr = word_alt if alt else word_to_runes
    t_ = normalise(text, lang)
    out = []
    for sent in re.split(r'[.!?;]+', t_):
        ns = True
        for tok in WORD_RE.findall(sent):
            w = re.sub(r"['’\-]", '', tok)
            if not w:
                continue
            nw = True
            for r in tr(w):
                out.append((INDEX[r], nw, ns))
                nw = ns = False
    return out


def window(tok, n, lo=0.1, hi=0.8):
    """Fenêtre de n runes commençant à un début de phrase, tirée dans [lo, hi] du texte (évite préfaces et annexes)."""
    starts = [i for i in range(int(lo * len(tok)), int(hi * len(tok)) - n) if tok[i][2]]
    s = starts[int(rng.integers(len(starts)))]
    return tok[s:s + n]


def section_tokens(name):
    return E16.tokens(name)


def struct(tok):
    """runes, pos (position dans le mot), nw."""
    r = np.array([x[0] for x in tok])
    nw = np.array([x[1] for x in tok])
    pos = np.zeros(len(tok), int)
    for i in range(1, len(tok)):
        pos[i] = 0 if nw[i] else pos[i - 1] + 1
    return r, pos, nw


# ------------------------------------------------------------------ modèles de langue
def bigram_from_words(words):
    cnt = Counter()
    for w in words:
        seq = [BOUND] + list(w) + [BOUND]
        for a, b in zip(seq, seq[1:]):
            cnt[(a, b)] += 1
    T = np.zeros((N + 1, N + 1))
    for a in range(N + 1):
        tot = sum(cnt[(a, b)] for b in range(N + 1))
        for b in range(N + 1):
            T[a, b] = math.log10((cnt[(a, b)] + 0.1) / (tot + 0.1 * (N + 1)))
    return T


def words_of_tok(tok):
    out = []
    for r, nw, _ in tok:
        if nw or not out:
            out.append([])
        out[-1].append(r)
    return out


class Scorer:
    """Scores vectorisés pour une structure de mots fixée (positions de début de mot)."""

    def __init__(self, nw):
        nw = np.asarray(nw, bool).copy()
        nw[0] = True
        self.nw = nw
        n = nw.size
        self.n = n
        # trigrammes : séquence par mot [B, B, w..., B]
        starts = np.flatnonzero(nw)
        ends = np.append(starts[1:], n)
        idx = []      # indice dans le candidat (−1 = frontière)
        for s, e in zip(starts, ends):
            idx += [-1, -1] + list(range(s, e)) + [-1]
        idx = np.array(idx)
        valid = np.ones(idx.size, bool)
        # un trigramme (j-2, j-1, j) est compté si j n'est pas l'un des deux B de tête d'un mot
        head = np.zeros(idx.size, bool)
        k = 0
        for s, e in zip(starts, ends):
            head[k] = head[k + 1] = True
            k += 2 + (e - s) + 1
        valid &= ~head
        self.tri_idx = idx
        self.tri_j = np.flatnonzero(valid)
        self.prev_bound = nw.copy()                      # bigrammes à la E16
        self.ends = np.flatnonzero(nw[1:])               # i tel que i+1 commence un mot : T[p_i, B]

    def trigram(self, table, p):
        p = np.asarray(p)
        seq = np.where(self.tri_idx < 0, BOUND, p[np.maximum(self.tri_idx, 0)])
        j = self.tri_j
        return float(table[seq[j - 2], seq[j - 1], seq[j]].sum() / j.size)

    def trigram_many(self, table, P):
        """P : matrice (h, n) de candidats."""
        P = np.asarray(P)
        seq = np.where(self.tri_idx[None, :] < 0, BOUND, P[:, np.maximum(self.tri_idx, 0)])
        j = self.tri_j
        return table[seq[:, j - 2], seq[:, j - 1], seq[:, j]].sum(1) / j.size

    def bigram(self, T, p):
        p = np.asarray(p)
        a = np.empty_like(p)
        a[0] = BOUND
        a[1:] = p[:-1]
        a = np.where(self.prev_bound, BOUND, a)
        s = T[a, p].sum() + T[p[self.ends], BOUND].sum()
        return float(s / p.size)


# ------------------------------------------------------------------ E11
HYP = list(E11.hypotheses())
HYP_NOSKIP = [(n, f) for n, f in HYP if 'interr.' not in n and n != 'brut' and 'décalage' not in n]


def e11_encrypt(f, p):
    """Chiffrement par l'inverse d'une hypothèse sans interruption : position par position, bijective."""
    n = len(p)
    D = np.array([f([v] * n) for v in range(N)])            # D[v, i] = déchiffrement de v en position i
    p = np.asarray(p)
    hit = D == p[None, :]
    return list(hit.argmax(0))


def e11_search(cipher_secs, scorers, tables):
    """Pour chaque hypothèse : score par section et score combiné (pondéré par le nombre de trigrammes)."""
    names = [n for n, _ in HYP]
    res = {L: np.zeros((len(HYP), len(cipher_secs) + 1)) for L in tables}
    for h, (_, f) in enumerate(HYP):
        dec = [f(list(c)) for c in cipher_secs]
        for L, tab in tables.items():
            tot = w = 0.0
            for s, (d, sc) in enumerate(zip(dec, scorers)):
                v = sc.trigram(tab, d)
                res[L][h, s] = v
                tot += v * sc.tri_j.size
                w += sc.tri_j.size
            res[L][h, -1] = tot / w
    return names, res


# ------------------------------------------------------------------ E15
FAMS = E15.families(5000)


def e15_encrypt(plain, key, off, frac=0.4):
    out, j = [], off
    for x in plain:
        if x == F and rng.random() < frac:
            out.append(F)
            continue
        out.append(int((x + key[j]) % N))
        j += 1
    return out


def e15_search(c, pos, T, fams=FAMS):
    best = (-9, '', 0)
    for at in (False, True):
        cc = [atbash(x) for x in c] if at else list(c)
        for name, key in fams.items():
            for sign in (1, -1):
                b = E15.viterbi(cc, pos, key, T, sign)
                o = int(b.argmax())
                if b[o] > best[0]:
                    best = (float(b[o]), f'{name} {"−" if sign > 0 else "+"}{" atbash" if at else ""}', o)
    return best


# ------------------------------------------------------------------ E16
RULES16 = [(k, r, s, src, at) for k in E16.KINDS for r in E16.RESETS for s in (1, -1)
           for src in ('chiffré', 'clair') for at in (False, True)]


def rule_name(rule):
    k, r, s, src, at = rule
    return f'{k} / remise {r} / {"c−k" if s > 0 else "c+k"} / source {src}{" / atbash" if at else ""}'


def e16_encrypt(tok_plain, rule):
    """Chiffrement général inverse de E16.decrypt (source clair ou chiffré, ± k, atbash)."""
    kind, reset, sign, src, at = rule
    ks = E16.KeyState(kind, reset)
    out = []
    for p, nw, ns in tok_plain:
        ks.boundary(nw, ns)
        c2 = (p + sign * ks.key()) % N
        c = atbash(c2) if at else c2
        out.append((c, nw, ns))
        ks.push(c if src == 'chiffré' else p)
    return out


def e16_search(tok, sc, tables):
    best = {L: (-9, '') for L in tables}
    for rule in RULES16:
        p = np.array(E16.decrypt(tok, *rule))
        for L, T in tables.items():
            v = sc.bigram(T, p)
            if v > best[L][0]:
                best[L] = (v, rule_name(rule), p)
    return best


# ------------------------------------------------------------------ utilitaires
def noise_like(tok):
    return [(int(rng.integers(N)), nw, ns) for _, nw, ns in tok]


def latin_text(p, k=90):
    return '-'.join(LATIN[x] for x in p[:k])


def main():
    print('E48 — banc d\'essai et attaques E11, E15, E16 avec des modèles de langue latin et français\n')
    # ---------------- textes et modèles
    words_train = {'anglais': C.reference_english_words()}
    tok_ctrl, tok_ctrl_alt, words_ctrlB = {}, {}, {}
    for L in ('latin', 'français'):
        words_train[L] = to_words(fetch(TRAIN[L]), L)
    for L in LANGS:
        txt = fetch(CTRL[L])
        tok_ctrl[L] = tokens_of(txt, L)
        tok_ctrl_alt[L] = tokens_of(txt, L, alt=True)
        words_ctrlB[L] = words_of_tok(tok_ctrl[L])
    tri = {'anglais': TrigramLM(words_train['anglais'][::3]).table}
    big = {'anglais': bigram_from_words(words_train['anglais'][::2])}
    for L in ('latin', 'français'):
        tri[L] = TrigramLM(words_train[L]).table
        big[L] = bigram_from_words(words_train[L])
    # modèles de VÉRIFICATION (appris sur le texte B, autre auteur) : ne servent qu'à vérifier un éventuel signal
    triB = {L: TrigramLM(words_ctrlB[L]).table for L in LANGS}
    bigB = {L: bigram_from_words(words_ctrlB[L]) for L in LANGS}
    print('Textes (runes) :')
    for L in LANGS:
        ntr = sum(len(w) for w in words_train[L])
        print(f'  {L:9s} apprentissage {ntr:8d} runes ; témoin (texte B) {len(tok_ctrl[L]):7d} runes'
              f' (Gutenberg {CTRL[L]}) ; IoC du témoin {ioc([x[0] for x in tok_ctrl[L]]):.2f},'
              f' ᚠ : {100 * np.mean([x[0] == F for x in tok_ctrl[L]]):.1f} %')
    print(f'  {t()}')

    # ---------------- 0. matrice croisée du banc (trigrammes) : texte B (≈ 5 000 runes) jugé par chaque modèle
    print('\n== 0. Banc : clair témoin (texte B) jugé par chaque modèle de trigrammes (log10/rune ; bruit ≈ −2,3)')
    print('   clair \\ modèle   ' + ''.join(f'{L:>11s}' for L in LANGS) + '     bruit (même structure)')
    for L in LANGS:
        w = window(tok_ctrl[L], 5000)
        sc = Scorer([x[1] for x in w])
        p = [x[0] for x in w]
        wa = window(tok_ctrl_alt[L], 5000)
        sca = Scorer([x[1] for x in wa])
        pa = [x[0] for x in wa]
        z = [x[0] for x in noise_like(w)]
        print(f'   {L:9s}        ' + ''.join(f'{sc.trigram(tri[M], p):11.3f}' for M in LANGS)
              + '     ' + ' '.join(f'{sc.trigram(tri[M], z):.3f}' for M in LANGS))
        print(f'   {L + " (alt.)":16s} ' + ''.join(f'{sca.trigram(tri[M], pa):11.3f}' for M in LANGS))
    lp_plain = [t_ for n in C.SOLVED for t_ in E16.tokens(n, plain=True)]
    sc = Scorer([x[1] for x in lp_plain])
    print('   clair LP résolu   ' + ''.join(f'{sc.trigram(tri[M], [x[0] for x in lp_plain]):11.3f}' for M in LANGS))
    ciph_solved = [t_ for n in C.SOLVED for t_ in E16.tokens(n)]
    print('   chiffré résolu    ' + ''.join(f'{sc.trigram(tri[M], [x[0] for x in ciph_solved]):11.3f}' for M in LANGS)
          + '   (témoin négatif)')
    print(f'  {t()}')

    sections = {n: section_tokens(n) for n in C.UNSOLVED}
    cells = 0
    signals = []

    # ================================================================ E11
    print('\n== 1. E11 : 206 chiffres historiques de Cicada, jugés par trigrammes (anglais / latin / français)')
    sec_names = list(sections)
    scorers = [Scorer([x[1] for x in sections[n]]) for n in sec_names]
    total = sum(len(sections[n]) for n in sec_names)
    # témoins positifs
    marg11, ctrl_info = {}, {}
    for L in LANGS:
        for label, size, alt in (('12 956 runes', total, False), ('308 runes', 308, False),
                                 ('12 956 runes, transl. alt.', total, True)):
            w = window(tok_ctrl_alt[L] if alt else tok_ctrl[L], size, 0.05, 0.85)
            hname, f = HYP_NOSKIP[int(rng.integers(len(HYP_NOSKIP)))]
            # découpage aux longueurs des 9 sections du LP (la clé repart au début de chaque morceau, comme dans E11)
            cuts = np.cumsum([0] + [len(sections[n]) for n in sec_names]) if size == total else np.array([0, size])
            pieces = [w[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
            cs = [e11_encrypt(f, [x[0] for x in pc]) for pc in pieces]
            scs = [Scorer([x[1] for x in pc]) for pc in pieces]
            names, res = e11_search(cs, scs, {L: tri[L]})
            r = res[L][:, -1]
            zc = [[x[0] for x in noise_like(pc)] for pc in pieces]
            _, resn = e11_search(zc, scs, {L: tri[L]})
            rn = resn[L][:, -1]
            top = int(r.argmax())
            ok = names[top] == hname
            print(f'   témoin {L:9s} {label:27s} : chiffré par « {hname} » → 1er = « {names[top]} »'
                  f' {r[top]:.3f} ; bruit max {rn.max():.3f} → {"RETROUVÉ" if ok else "MANQUÉ"}')
            if label == '12 956 runes':
                marg11[L] = 0.5 * (r[top] - rn.max())
            if label == '308 runes':
                ctrl_info[L] = 0.5 * (r[top] - rn.max())
    # bruit de structure LP (seuils)
    noise_secs = [[x[0] for x in noise_like(sections[n])] for n in sec_names]
    _, resN = e11_search(noise_secs, scorers, tri)
    print(f'  {t()}')
    print('   Seuils fixés avant le LP : combiné = max bruit + ½(témoin 12 956 − bruit) ; par section = max bruit de la'
          ' section + ½(témoin 308 − bruit 308)')
    names, resLP = e11_search([[x[0] for x in sections[n]] for n in sec_names], scorers, tri)
    for L in LANGS:
        thr_c = resN[L][:, -1].max() + marg11[L]
        top = int(resLP[L][:, -1].argmax())
        flag = resLP[L][top, -1] > thr_c
        cells += 1
        print(f'   {L:9s} combiné : meilleur « {names[top]} » {resLP[L][top, -1]:.3f} ; bruit max'
              f' {resN[L][:, -1].max():.3f} ; seuil {thr_c:.3f} → {"DÉPASSEMENT" if flag else "bruit"}')
        if flag:
            signals.append(('E11', L, 'combiné', names[top]))
        line = []
        for s, n in enumerate(sec_names):
            thr = resN[L][:, s].max() + ctrl_info[L]
            h = int(resLP[L][:, s].argmax())
            v = resLP[L][h, s]
            cells += 1
            mark = '*' if v > thr else ''
            if v > thr:
                signals.append(('E11', L, n, names[h]))
            line.append(f'{n} {v:.2f}/{thr:.2f}{mark}')
        print('      par section (meilleur/seuil) : ' + ' ; '.join(line))
    print(f'  {t()}')

    # ================================================================ E15
    print('\n== 2. E15 : flux « page 56 » avec interruptions inconnues (Viterbi), jugé par bigrammes')
    marg15 = {}
    for L in LANGS:
        for label, size, alt in (('1 021 runes', 1021, False), ('308 runes', 308, False),
                                 ('1 021 runes, transl. alt.', 1021, True)):
            w = window(tok_ctrl_alt[L] if alt else tok_ctrl[L], size)
            p, pos, _ = struct(w)
            off = int(rng.integers(200))
            c = e15_encrypt(p, FAMS['q−1 (page 56)'], off)
            b = e15_search(c, pos, big[L])
            zc = [int(rng.integers(N)) for _ in p]
            bn = e15_search(zc, pos, big[L])
            ok = b[1] == 'q−1 (page 56) −' and b[2] == off
            print(f'   témoin {L:9s} {label:26s} : décalage {off:3d} → « {b[1]} » décalage {b[2]:3d} score {b[0]:.3f} ;'
                  f' bruit {bn[0]:.3f} → {"RETROUVÉ" if ok else "MANQUÉ"}')
            if label == '308 runes':
                marg15[L] = min(marg15.get(L, 9), 0.5 * (b[0] - bn[0]))
            if label == '1 021 runes':
                marg15[L] = min(marg15.get(L, 9), 0.5 * (b[0] - bn[0]))
    print(f'  {t()}')
    print('   Seuil par section = meilleur score de la même recherche sur un bruit de même structure + marge'
          ' (½ écart témoin−bruit, la plus petite des deux tailles)')
    # anglais : déjà fait par E15 (même code) ; non rejoué ici pour tenir le budget de calcul
    for L in ('latin', 'français'):
        line = []
        for n in sec_names:
            p, pos, _ = struct(sections[n])
            b = e15_search(list(p), pos, big[L])
            zc = [int(rng.integers(N)) for _ in p]
            bn = e15_search(zc, pos, big[L])
            thr = bn[0] + marg15[L]
            cells += 1
            mark = ''
            if b[0] > thr:
                mark = '*'
                signals.append(('E15', L, n, f'{b[1]} décalage {b[2]}'))
            line.append(f'{n} {b[0]:.2f}/{thr:.2f}{mark}')
        print(f'   {L:9s} ' + ' ; '.join(line))
        print(f'  {t()}')

    # ================================================================ E16
    print('\n== 3. E16 : 168 clés calculables sans secret (additives), jugées par bigrammes')
    marg16 = {}
    for L in LANGS:
        for label, size, alt in (('1 021 runes', 1021, False), ('308 runes', 308, False),
                                 ('1 021 runes, transl. alt.', 1021, True)):
            w = window(tok_ctrl_alt[L] if alt else tok_ctrl[L], size)
            rule = RULES16[int(rng.integers(len(RULES16)))]
            c = e16_encrypt(w, rule)
            sc_ = Scorer([x[1] for x in w])
            b = e16_search(c, sc_, {L: big[L]})[L]
            bn = e16_search(noise_like(w), sc_, {L: big[L]})[L]
            # plusieurs règles peuvent être équivalentes (même déchiffrement) : on juge sur le texte retrouvé
            frac = float(np.mean(b[2] == np.array([x[0] for x in w])))
            ok = frac > 0.95
            print(f'   témoin {L:9s} {label:26s} : « {rule_name(rule)} » → « {b[1]} » {b[0]:.3f}'
                  f' ({100 * frac:.0f} % du clair) ; bruit {bn[0]:.3f} → {"RETROUVÉ" if ok else "MANQUÉ"}')
            if label != '1 021 runes, transl. alt.':
                marg16[L] = min(marg16.get(L, 9), 0.5 * (b[0] - bn[0]))
    print(f'  {t()}')
    res_lp, res_n = {}, {}
    for n in sec_names:
        sc_ = Scorer([x[1] for x in sections[n]])
        res_lp[n] = e16_search(sections[n], sc_, big)
        res_n[n] = e16_search(noise_like(sections[n]), sc_, big)
    for L in ('latin', 'français', 'anglais'):
        line = []
        for n in sec_names:
            v, nm, p = res_lp[n][L]
            thr = res_n[n][L][0] + marg16[L]
            cells += 1
            mark = ''
            if v > thr:
                mark = '*'
                signals.append(('E16', L, n, nm))
            line.append(f'{n} {v:.2f}/{thr:.2f}{mark}')
        print(f'   {L:9s} ' + ' ; '.join(line))
    print(f'  {t()}')

    # ================================================================ vérification
    print(f'\n== 4. Bilan : {cells} cellules (attaque × langue × section ou combiné) testées')
    if not signals:
        print('   Aucun dépassement du seuil fixé d\'avance : aucune vérification à faire.')
    for s in signals:
        print('   DÉPASSEMENT', s)
    # vérification indépendante : même recherche, même règle de seuil, mais modèle appris sur le texte B
    # (autre auteur) ; un signal réel doit survivre, et le texte doit être lisible.
    for att, L, n, hyp in signals:
        if n == 'combiné':
            n_list = sec_names
        else:
            n_list = [n]
        for nn in n_list:
            tok = sections[nn]
            sc_ = Scorer([x[1] for x in tok])
            p, pos, _ = struct(tok)
            zt = noise_like(tok)
            if att == 'E11':
                names, r = e11_search([list(p)], [sc_], {L: triB[L]})
                _, rn = e11_search([[x[0] for x in zt]], [sc_], {L: triB[L]})
                h = int(r[L][:, 0].argmax())
                v, thr = r[L][h, 0], rn[L][:, 0].max() + ctrl_info[L]
                dec = dict(HYP)[names[h]](list(p))
                txt = latin_text(dec)
                lab = names[h]
            elif att == 'E15':
                b = e15_search(list(p), pos, bigB[L])
                bn = e15_search([x[0] for x in zt], pos, bigB[L])
                v, thr, txt, lab = b[0], bn[0] + marg15[L], '(chemin non reconstruit)', f'{b[1]} {b[2]}'
            else:
                b = e16_search(tok, sc_, {L: bigB[L]})[L]
                bn = e16_search(zt, sc_, {L: bigB[L]})[L]
                v, thr, txt, lab = b[0], bn[0] + marg16[L], latin_text(b[2]), b[1]
            print(f'   vérif. {att} {L} {nn} (modèle B) : « {lab} » {v:.3f} / seuil {thr:.3f} →'
                  f' {"TIENT" if v > thr else "NE TIENT PAS"} ; début : {txt}')
    print(f'\nDurée totale {time.time() - T0:.0f} s')
    return signals, triB, bigB


def ioc(seq):
    a = np.asarray(seq)
    cnt = np.bincount(a, minlength=N).astype(float)
    return float(N * (cnt * (cnt - 1)).sum() / (a.size * (a.size - 1)))


if __name__ == '__main__':
    main()
