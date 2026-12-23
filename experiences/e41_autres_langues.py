"""E41 — Et si le clair n'était pas de l'anglais ?

E6 : les mots chiffrés sont plus longs (4,47 runes, 15,5 % de mots de 2 runes) que dans le clair anglais du LP
(4,09 ; 24 %). Les séparateurs de mots étant recopiés par le chiffre (contrôle E6 sur les pages résolues), la suite
des longueurs de mots chiffrés EST celle du clair. On teste ici d'autres langues pour le clair : latin, vieil anglais,
allemand, gallois, français, et l'anglais (plusieurs textes) comme référence.

Protocole :
  0. Textes du Projet Gutenberg (miroir gutenberg.pglaf.org, un téléchargement à la fois, cache sources/textes/e41).
     Deux textes indépendants par langue : A = DÉCOUVERTE, B = VÉRIFICATION (le choix de la meilleure langue se fait
     sur A, la vérification sur B, pour ne pas se laisser piéger par les tests multiples).
     Translittération « raisonnable » en runes : orthographe du LP (lp/translit.py : TH, EA, EO, IO, IA, AE, OE, NG, ING
     → une rune ; K, Q → ᚳ ; V → ᚢ ; Z → ᛋ), plus, selon la langue : þ, ð → ᚦ ; æ, ä (vieil anglais) → ᚫ ;
     ƿ → ᚹ ; allemand ä → ᚫ, ö → ᛟ, ü → ᚢ, ß → SS ; gallois DD → ᚦ ; français œ → ᛟ ; accents retirés.
     Apostrophes et traits d'union internes : le mot reste soudé (convention du LP : « I'M » = un mot) ;
     variante de sensibilité : coupure.
  1. Longueur des mots (méthode E6) : distribution, moyenne, % de mots de 1, 2, 8+ runes, et variabilité entre
     tranches de 1 000 mots d'un même texte. Distance : χ² d'homogénéité (classes 1..11, 12+) entre une tranche
     du chiffré et une tranche du texte, comparée à la distribution du même χ² entre deux tranches du même texte
     (intra-texte) et entre tranches de deux textes de la même langue (inter-texte, référence réaliste).
     p_lang = fraction des paires inter-texte (même langue) dont le χ² dépasse celui du chiffré.
     Ajustement de l'insertion Poisson λ (modèle E6) nécessaire pour passer de chaque texte au chiffré.
     TÉMOIN POSITIF : un faux « chiffré » de 2 000 mots tiré du texte B de chaque langue (et un anglais avec
     insertion de 0,42 rune/mot, modèle E6) doit être attribué à sa langue par la même méthode (référence = textes A).
  2. Validité des détecteurs principaux pour chaque langue :
     - IoC du clair en runes et taux de lettres doublées (puissance de E7, E10, E17, E19…) ;
     - test par regroupement (E17) : témoin positif = clair de la langue chiffré en chaîne, clé = Emerson au
       décalage 12 345, σ, τ aléatoires (fenêtre 400 runes) ; témoin négatif = chiffré aléatoire ;
     - profil positionnel (E2) avec les profils de la langue : témoin positif (chaîne, L = rune rare de la langue),
       témoin négatif (doublets au hasard, 20 tirages → seuil), puis le vrai LP ;
     - sommes premières (E9) : le texte naturel de chaque langue ne doit pas avoir d'excès de phrases à somme
       première (le critère resterait alors discriminant) ; témoin positif par sélection de phrases.
"""
import os
import re
import subprocess
import time
import unicodedata
from itertools import combinations

import numpy as np
from scipy import stats as st
from scipy.optimize import minimize_scalar

from lp import corpus as C
from lp.gematria import N, PRIMES, RUNES, LATIN, INDEX
from lp.translit import word_to_runes
from experiences.e17_cle_livre_regroupee import grouped_scan, series, zmax, fetch as fetch_e17
from experiences.e2_lettre_fantome import profiles, observations, llr_table, synthetic_chain

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(HERE, 'sources', 'textes', 'e41')
rng = np.random.default_rng(4141)
T0 = time.time()

# (langue, rôle) -> (identifiant Gutenberg, description)
TEXTES = {
    ('latin', 'A'): (33849, 'Augustin, Confessiones'),
    ('latin', 'B'): (23306, 'Descartes, Meditationes de prima philosophia'),
    ('vieil anglais', 'A'): (9700, 'Beowulf, vers 1-1600 (éd. Harrison-Sharp)'),
    ('vieil anglais', 'B'): (9700, 'Beowulf, vers 1601-fin + Finnsburh + Physiologus (14529)'),
    ('allemand', 'A'): (7205, 'Nietzsche, Also sprach Zarathustra'),
    ('allemand', 'B'): (7204, 'Nietzsche, Jenseits von Gut und Böse'),
    ('gallois', 'A'): (3680, 'O. M. Edwards, Cartrefi Cymru'),
    ('gallois', 'B'): (57981, 'T. Gwynn Jones, Brethyn Cartref'),
    ('français', 'A'): (13846, 'Descartes, Discours de la méthode (éd. avec préface)'),
    ('français', 'B'): (65434, 'Rousseau, Rêveries du promeneur solitaire'),
    ('anglais', 'A'): (2944, 'Emerson, Essays (First Series)'),
    ('anglais', 'B'): (1998, 'Nietzsche, Zarathustra (trad. anglaise)'),
}
LANGUES = ['anglais', 'latin', 'vieil anglais', 'allemand', 'gallois', 'français']
K = 1000          # taille des tranches (mots)
CL = 12           # classes de longueur 1..11, 12+


# ---------------------------------------------------------------- textes
def fetch(gid):
    """Téléchargement (un à la fois) depuis le miroir pglaf, avec cache ; renvoie le corps du texte."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f'pg{gid}.txt')
    if not os.path.exists(path):
        alt = os.path.join(HERE, 'sources', 'textes', f'pg{gid}.txt')
        if os.path.exists(alt):
            path = alt
        else:
            url = f'https://gutenberg.pglaf.org/cache/epub/{gid}/pg{gid}.txt'
            subprocess.run(['curl', '-sS', '-L', '--max-time', '120', '-o', path, url], check=True)
    txt = open(path, encoding='utf-8', errors='ignore').read()
    m1 = re.search(r'\*\*\* ?START OF.*?\*\*\*', txt)
    m2 = re.search(r'\*\*\* ?END OF', txt)
    return txt[m1.end() if m1 else 0: m2.start() if m2 else len(txt)]


def beowulf_lines():
    """Vers du poème (éd. 9700) : lignes indentées entre « Hwät! » et la liste des noms ; numéros retirés."""
    lines = fetch(9700).split('\n')
    i0 = next(i for i, l in enumerate(lines) if l.strip().startswith('Hwät! we Gâr-Dena'))
    i1 = next(i for i, l in enumerate(lines) if l.strip().startswith('LIST OF NAMES; NOTES; AND GLOSSARY'))
    out = []
    for l in lines[i0:i1]:
        if not re.match(r'^(\s{3,}|\d+\s+)\S', l):
            continue
        s = re.sub(r'^\s*\d+\s+', '', l).strip()
        if not s or s.isupper() or s.startswith('[') or s.startswith('{'):
            continue
        out.append(s)
    return out


def physiologus_oe():
    """Sections en vieil anglais du Physiologus (14529) : blocs séparés par des rangées d'astérisques,
    retenus si les lettres propres au vieil anglais (þ ð æ et voyelles longues) y sont fréquentes."""
    body = fetch(14529)
    blocs = re.split(r'\n\s*\*\s+\*\s+\*\s+\*\s+\*\s*\n', body)
    keep = []
    for b in blocs:
        lettres = [c for c in b if c.isalpha()]
        if not lettres:
            continue
        frac = sum(c in 'þðæǣāēīōūȳÞÐÆ' for c in lettres) / len(lettres)
        if frac > 0.03:
            keep.append(b)
    return '\n'.join(keep)


def raw_text(lang, role):
    if lang == 'vieil anglais':
        v = beowulf_lines()
        if role == 'A':
            return '\n'.join(v[:1600])
        return '\n'.join(v[1600:]) + '\n' + physiologus_oe()
    gid = TEXTES[(lang, role)][0]
    if lang == 'anglais':
        return fetch_e17(gid) if os.path.exists(os.path.join(HERE, 'sources', 'textes', f'pg{gid}.txt')) else fetch(gid)
    return fetch(gid)


PRE = {
    'vieil anglais': [('þ', 'TH'), ('ð', 'TH'), ('Þ', 'TH'), ('Ð', 'TH'), ('ǣ', 'AE'), ('æ', 'AE'), ('Æ', 'AE'),
                      ('ä', 'AE'), ('Ä', 'AE'), ('ƿ', 'W')],
    'allemand': [('ä', 'AE'), ('Ä', 'AE'), ('ö', 'OE'), ('Ö', 'OE'), ('ü', 'U'), ('Ü', 'U'), ('ß', 'SS')],
    'français': [('œ', 'OE'), ('Œ', 'OE'), ('æ', 'AE'), ('Æ', 'AE')],
    'latin': [('æ', 'AE'), ('Æ', 'AE'), ('œ', 'OE'), ('Œ', 'OE')],
    'gallois': [],
    'anglais': [('æ', 'AE'), ('Æ', 'AE')],
}
WORD_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")


def normalise(text, lang):
    text = re.sub(r'\[[^\]]*\]', ' ', text, flags=re.S)    # notes, manchettes [Sidenote: …], [Footnote …]
    text = text.replace('_', ' ')
    for a, b in PRE[lang]:
        text = text.replace(a, b)
    text = unicodedata.normalize('NFD', text)
    text = ''.join(ch for ch in text if unicodedata.category(ch) != 'Mn')
    text = text.upper()
    if lang == 'gallois':
        text = text.replace('DD', 'TH')
    return text


def to_words(text, lang, split_joints=False):
    """Mots en runes (listes d'indices). split_joints : apostrophes et traits d'union coupent le mot."""
    t = normalise(text, lang)
    out = []
    for tok in WORD_RE.findall(t):
        parts = re.split(r"['’\-]", tok) if split_joints else [re.sub(r"['’\-]", '', tok)]
        for p in parts:
            if p:
                out.append([INDEX[r] for r in word_to_runes(p)])
    return out


def sentences(text, lang):
    """Phrases (fin = . ! ?) en runes concaténées."""
    t = normalise(text, lang)
    out = []
    for s in re.split(r'[.!?]+', t):
        r = [INDEX[x] for tok in WORD_RE.findall(s) for x in word_to_runes(re.sub(r"['’\-]", '', tok))]
        if r:
            out.append(r)
    return out


# ---------------------------------------------------------------- longueurs
def lens_of(words):
    return np.array([len(w) for w in words])


def counts(lens):
    l = np.minimum(lens, CL)
    return np.bincount(l, minlength=CL + 1)[1:].astype(float)


def chi2_2(a, b):
    """χ² d'homogénéité entre deux vecteurs d'effectifs (classes vides retirées)."""
    m = (a + b) > 0
    t = np.vstack([a[m], b[m]])
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    return float(((t - e) ** 2 / e).sum())


def blocks(lens, k=K):
    n = len(lens) // k
    return [counts(lens[i * k:(i + 1) * k]) for i in range(n)]


def fmt_pct(lens):
    c = counts(lens)
    p = 100 * c / c.sum()
    return ' '.join(f'{x:5.1f}' for x in p)


def poisson_ins(praw, lam, R=60):
    out = np.zeros(R + 1)
    k = np.arange(R + 1)
    pk = st.poisson.pmf(k, lam)
    pk[-1] += 1 - pk.sum()
    for L in range(1, R + 1):
        if praw[L] > 0:
            np.add.at(out, np.minimum(L + k, R), praw[L] * pk)
    return out


def fit_lambda(cip_lens, base_lens, R=60):
    praw = np.bincount(np.minimum(base_lens, R), minlength=R + 1).astype(float)
    praw[1:] += 0.5   # lissage
    praw[0] = 0
    praw /= praw.sum()
    obs = np.bincount(np.minimum(cip_lens, R), minlength=R + 1).astype(float)

    def nll(lam):
        q = np.maximum(poisson_ins(praw, lam, R), 1e-12)
        return -float((obs * np.log(q)).sum())
    r = minimize_scalar(nll, bounds=(-0.0, 2.0), method='bounded', options={'xatol': 1e-4})
    return float(r.x), -float(r.fun), -nll(0.0)


def p_against(target_blocks, ref_A, ref_B, nmax=400):
    """χ² médian entre les tranches cibles et les tranches du texte A ; p = fraction des paires
    (tranche A, tranche B) de la même langue dont le χ² est ≥ (référence inter-texte réaliste)."""
    obs = np.median([chi2_2(t, a) for t in target_blocks for a in ref_A])
    inter = np.array([chi2_2(a, b) for a in ref_A for b in ref_B])
    intra = np.array([chi2_2(a, b) for a, b in combinations(ref_A, 2)])
    if inter.size > nmax:
        inter = rng.choice(inter, nmax, replace=False)
    p = (1 + (inter >= obs).sum()) / (1 + inter.size)
    return obs, np.median(intra) if intra.size else np.nan, np.median(inter), p


# ---------------------------------------------------------------- E9
SIEVE = np.ones(400000, bool)
SIEVE[:2] = False
for _k in range(2, int(400000 ** 0.5) + 1):
    if SIEVE[_k]:
        SIEVE[_k * _k::_k] = False
PR = np.array(PRIMES)


def prime_sentence_z(sents, T=200):
    lens = np.array([len(s) for s in sents])
    pool = np.concatenate([np.array(s) for s in sents])
    idx = np.repeat(np.arange(len(sents)), lens)
    obs = SIEVE[np.bincount(idx, weights=PR[pool]).astype(int)].sum()
    sims = []
    for _ in range(T):
        pp = rng.permutation(pool)
        sims.append(SIEVE[np.bincount(idx, weights=PR[pp]).astype(int)].sum())
    sims = np.array(sims)
    return obs, sims.mean(), (obs - sims.mean()) / sims.std()


# ---------------------------------------------------------------- E17
def chain_cipher(p, key, off):
    sigma, tau = rng.permutation(N), rng.permutation(N)
    k = key[off:off + p.size]
    s = 1 + (sigma[p] % 28 + tau[k] % 28) % 28
    return np.cumsum(s) % N


# =====================================================================
def main():
    print('E41 — autres langues pour le clair du Liber Primus\n')
    secs = C.unsolved()
    cip_words = [w for s in secs for w in s.words]
    cip_lens = lens_of(cip_words)
    plain_lp = lens_of([w for n in C.SOLVED for w in C.load_plain(n).words])
    wp_lens = lens_of(C.reference_english_words())

    print('== 0. Textes et translittération')
    W, Wsplit, S, RUN = {}, {}, {}, {}
    for (lang, role), (gid, desc) in TEXTES.items():
        raw = raw_text(lang, role)
        W[(lang, role)] = to_words(raw, lang)
        Wsplit[(lang, role)] = to_words(raw, lang, split_joints=True)
        S[(lang, role)] = sentences(raw, lang)
        RUN[(lang, role)] = np.array([x for w in W[(lang, role)] for x in w])
        from collections import Counter
        top = Counter(''.join(RUNES[x] for x in w) for w in W[(lang, role)]).most_common(8)
        top_l = ' '.join('-'.join(LATIN[INDEX[r]] for r in t) for t, _ in top)
        print(f'  {lang:13s} {role} pg{gid:<6d} {desc:58s} {len(W[(lang, role)]):7d} mots  mots fréquents : {top_l}')
    print(f'  [{time.time() - T0:.0f} s]')

    # ------------------------------------------------------------------ 1
    print('\n== 1. Distribution des longueurs de mots (en runes ; %, classes 1..11, 12+)')
    hdr = ' '.join(f'{i:>5d}' for i in range(1, CL)) + '   12+'
    print(f"{'corpus':28s} {'mots':>7s} {'moy':>5s}  {hdr}")

    def row(name, l):
        print(f'{name:28s} {len(l):7d} {l.mean():5.2f}  {fmt_pct(l)}')
    row('CHIFFRÉ non résolu', cip_lens)
    row('clair LP résolu', plain_lp)
    row('Guerre et Paix (relikd)', wp_lens)
    for lang in LANGUES:
        for role in 'AB':
            row(f'{lang} {role}', lens_of(W[(lang, role)]))
    print('  variante « apostrophes / traits d\'union coupent le mot » :')
    for lang in LANGUES:
        for role in 'AB':
            row(f'  {lang} {role} (coupé)', lens_of(Wsplit[(lang, role)]))

    print(f'\n  Variabilité entre tranches de {K} mots (moyenne de longueur ; chiffré : 2 896 mots, moy 4.47,'
          f' 2 runes {100 * (cip_lens == 2).mean():.1f} %)')
    print(f"  {'texte':18s} {'tranches':>8s} {'moy min':>7s} {'médiane':>7s} {'max':>6s} {'σ':>6s}"
          f" {'z(chiffré, σ ramené à 2896 mots)':>34s}  {'%2 min':>6s} {'%2 max':>6s}")
    for lang in LANGUES:
        for role in 'AB':
            l = lens_of(W[(lang, role)])
            n = len(l) // K
            mu = np.array([l[i * K:(i + 1) * K].mean() for i in range(n)])
            f2 = np.array([(l[i * K:(i + 1) * K] == 2).mean() for i in range(n)])
            sd = mu.std(ddof=1) * np.sqrt(K / len(cip_lens))
            z = (cip_lens.mean() - l.mean()) / sd
            print(f'  {lang + " " + role:18s} {n:8d} {mu.min():7.2f} {np.median(mu):7.2f} {mu.max():6.2f} '
                  f'{mu.std(ddof=1):6.3f} {z:34.1f}  {100 * f2.min():6.1f} {100 * f2.max():6.1f}')

    # distances χ²
    cip_blocks = blocks(cip_lens)            # 2 tranches de 1 000 mots
    cip_blocks.append(counts(cip_lens[2 * K:]) * (K / (len(cip_lens) - 2 * K)))  # reste (896 mots) remis à l'échelle
    BL = {key: blocks(lens_of(w)) for key, w in W.items()}
    print(f'\n  Distance χ² (homogénéité, {CL} classes) entre tranches de {K} mots :')
    print(f"  {'langue':14s} {'χ² intra A':>10s} {'χ² inter A-B':>12s} {'χ² chiffré-A':>12s} {'p_lang (A)':>10s}"
          f" {'χ² chiffré-B':>12s} {'p_lang (B)':>10s}")
    PL = {}
    for lang in LANGUES:
        A, B = BL[(lang, 'A')], BL[(lang, 'B')]
        oA, iA, xA, pA = p_against(cip_blocks, A, B)
        oB, iB, xB, pB = p_against(cip_blocks, B, A)
        PL[lang] = (pA, pB, oA, oB)
        print(f'  {lang:14s} {iA:10.1f} {xA:12.1f} {oA:12.1f} {pA:10.4f} {oB:12.1f} {pB:10.4f}')
    nl = len(LANGUES)
    print(f'  (p_lang = probabilité qu\'un autre texte de la même langue soit aussi éloigné de A que le chiffré ;'
          f' seuil corrigé de Bonferroni pour {nl} langues : {0.05 / nl:.4f} ; résolution : p ≥ 1/(1 + nombre de'
          f' paires inter-texte), soit 0,0137 pour le vieil anglais (8 × 9 tranches), 0,0025 ailleurs)')

    print('\n  Mots d\'une rune (le chiffré en a 83 sur 2 896, 2,9 %) : attendu sous chaque texte et p (Poisson, bilatéral)')
    n1 = int((cip_lens == 1).sum())
    for lang in LANGUES:
        for role in 'AB':
            f1 = (lens_of(W[(lang, role)]) == 1).mean()
            e = f1 * len(cip_lens)
            p = 2 * min(st.poisson.cdf(n1, e), st.poisson.sf(n1 - 1, e)) if e > 0 else 0.0
            print(f'    {lang + " " + role:18s} fréquence {100 * f1:5.2f} %  attendu {e:6.1f}  p = {min(p, 1):.2e}')

    print('\n  Insertion Poisson λ (runes ajoutées par mot, modèle E6) pour passer de chaque texte au chiffré :')
    print(f"  {'base':22s} {'λ̂':>6s} {'logL(λ̂)':>10s} {'logL(0)':>10s} {'Δ':>7s}")
    for name, base in [('clair LP résolu', plain_lp), ('Guerre et Paix', wp_lens)] + \
            [(f'{lang} {role}', lens_of(W[(lang, role)])) for lang in LANGUES for role in 'AB']:
        lam, ll, ll0 = fit_lambda(cip_lens, base)
        print(f'  {name:22s} {lam:6.3f} {ll:10.1f} {ll0:10.1f} {ll - ll0:7.1f}')
    print(f'  [{time.time() - T0:.0f} s]')

    # témoin positif : attribution de faux chiffrés à leur langue
    print('\n  TÉMOIN POSITIF — attribution d\'un faux « chiffré » (2 000 mots contigus du texte B, ou anglais'
          ' + insertion) à une langue, référence = textes A (même méthode : χ² médian aux tranches de A) :')
    ins_eng = None
    tests = [(lang, lens_of(W[(lang, 'B')])) for lang in LANGUES]
    lB = lens_of(W[('anglais', 'B')])
    tests.append(('anglais B + insertion λ=0,42', None))
    ok = 0
    for name, l in tests:
        rep = []
        for t in range(5):
            if l is None:
                st0 = rng.integers(0, len(lB) - 2000)
                ll = lB[st0:st0 + 2000]
                ll = ll + rng.poisson(0.42, ll.size)
            else:
                st0 = rng.integers(0, len(l) - 2000)
                ll = l[st0:st0 + 2000]
            tb = blocks(ll)
            d = {lang: np.median([chi2_2(x, a) for x in tb for a in BL[(lang, 'A')]]) for lang in LANGUES}
            rep.append(min(d, key=d.get))
        if l is not None:
            ok += sum(r == name for r in rep)
        print(f'    {name:30s} → attribué à : {", ".join(rep)}')
    print(f'    → {ok}/{5 * len(LANGUES)} faux chiffrés attribués à leur propre langue')

    d_cip = {lang: np.median([chi2_2(x, a) for x in cip_blocks for a in BL[(lang, 'A')]]) for lang in LANGUES}
    best = min(d_cip, key=d_cip.get)
    print('\n  LIBER PRIMUS — χ² médian aux tranches des textes A (découverte) : ' +
          ', '.join(f'{k} {v:.1f}' for k, v in sorted(d_cip.items(), key=lambda kv: kv[1])))
    print(f'  → langue la plus proche en découverte : {best} ; vérification sur le texte B : '
          f'p_lang(B) = {PL[best][1]:.4f} (χ² {PL[best][3]:.1f}) ; anglais : p_lang(A) = {PL["anglais"][0]:.4f},'
          f' p_lang(B) = {PL["anglais"][1]:.4f}')

    # ------------------------------------------------------------------ 2
    print('\n== 2. Validité des détecteurs pour chaque langue')
    print('  2a. IoC du clair en runes (1 = uniforme) et lettres doublées p_i = p_{i-1} (dans les mots)')
    from lp.stats import ioc
    for lang in LANGUES:
        r = RUN[(lang, 'A')]
        dd = np.mean([w[i] == w[i - 1] for w in W[(lang, 'A')] for i in range(1, len(w))])
        f = np.bincount(r, minlength=N) / r.size
        print(f'    {lang:14s} IoC = {ioc(r):.3f}   doublets internes = {100 * dd:4.2f} %   '
              f'runes les plus fréquentes : ' +
              ' '.join(f'{LATIN[i]}:{100 * f[i]:.1f}' for i in np.argsort(-f)[:5]) +
              f'   runes absentes/rares (<0,1 %) : {" ".join(LATIN[i] for i in range(N) if f[i] < 0.001) or "—"}')

    print('\n  2b. Test par regroupement (E17), modèle en chaîne, clé = Emerson (60 000 premières runes),'
          ' fenêtre 400 runes, σ, τ aléatoires, décalage vrai 12 345')
    key = np.array([x for w in W[('anglais', 'A')] for x in w])[:60000]
    for lang in LANGUES:
        zs, hits = [], 0
        for rep in range(3):
            r = RUN[(lang, 'A')]
            st0 = rng.integers(0, r.size - 500)
            c = chain_cipher(r[st0:st0 + 401], key, 12345)
            v, valid, m = series(c, 'M2')
            z, k = zmax(grouped_scan(v, valid, m, key))
            zs.append(z)
            hits += (k == 12345)
        print(f'    {lang:14s} témoin positif : z = {", ".join(f"{z:.1f}" for z in zs)} ; décalage exact retrouvé '
              f'{hits}/3')
    zn = []
    for rep in range(3):
        v, valid, m = series(rng.integers(0, N, 401), 'M2')
        zn.append(zmax(grouped_scan(v, valid, m, key))[0])
    print(f'    témoin négatif (chiffré aléatoire) : z max = {", ".join(f"{z:.1f}" for z in zn)}')
    print(f'  [{time.time() - T0:.0f} s]')

    print('\n  2c. Profil positionnel des doublets (E2) avec les profils de chaque langue')
    obs_lp = observations(secs)
    import random
    prng = random.Random(41)
    D = sum(d for _, d in obs_lp)
    for lang in LANGUES:
        words = W[(lang, 'A')]
        q, qdd = profiles(words)
        r = RUN[(lang, 'A')]
        f = np.bincount(r, minlength=N) / r.size
        target = D / len(obs_lp)
        cand = [i for i in range(N) if f[i] > 0.002]
        L = min(cand, key=lambda i: abs(f[i] - target))
        st0 = prng.randrange(len(words) - 3500)
        fake = synthetic_chain(words[st0:st0 + 2900], L, prng)
        _, _, rows = llr_table(observations([fake]), q, qdd)
        bestp = max(rows, key=lambda t: t[2])
        # seuil : maximum du LLR sur 30 hypothèses avec doublets placés au hasard (20 tirages)
        nulls = []
        for _ in range(20):
            neg = [(kk, prng.random() < D / len(obs_lp)) for kk, _ in obs_lp]
            nulls.append(max(t[2] for t in llr_table(neg, q, qdd)[2]))
        thr = np.percentile(nulls, 95)
        _, _, rows_lp = llr_table(obs_lp, q, qdd)
        bl = max(rows_lp, key=lambda t: t[2])
        print(f'    {lang:14s} témoin + (L={LATIN[L]}, fréq {100 * f[L]:.2f} %) → désigné {bestp[0]:>12s} LLR {bestp[2]:+6.1f}'
              f' | témoin − : max LLR médian {np.median(nulls):+5.1f}, 95 % {thr:+5.1f}'
              f' | LP : meilleur {bl[0]:>12s} LLR {bl[2]:+6.1f} '
              f'({sum(t[2] > thr for t in rows_lp)} hypothèses > seuil)')
    print(f'  [{time.time() - T0:.0f} s]')

    print('\n  2d. Sommes premières des phrases (E9) dans le texte naturel de chaque langue (permutation des runes,'
          ' structure gardée, 200 tirages, 3 000 premières phrases)')
    for lang in LANGUES:
        ss = [s for s in S[(lang, 'A')] if len(s) >= 3][:3000]
        o, e, z = prime_sentence_z(ss)
        # témoin positif : on garde toutes les phrases à somme première et une sur deux des autres
        sums = np.array([PR[np.array(s)].sum() for s in ss])
        keep = [s for s, v in zip(ss, sums) if SIEVE[v] or rng.random() < 0.5]
        o2, e2, z2 = prime_sentence_z(keep)
        print(f'    {lang:14s} {len(ss):5d} phrases : premières {o} / attendu {e:.1f}, z = {z:+.2f}'
              f'   | témoin positif (sélection) : z = {z2:+.1f}')
    print('''
== Lecture
  * Aucune des cinq langues n'explique mieux que l'anglais la distribution des longueurs : l'allemand et le vieil
    anglais n'ont presque pas de mots d'une rune (0,0-0,2 % contre 2,9 % ; p < 1e-60) ; le gallois en a trop (11 %) ;
    le latin, le vieil anglais et l'allemand ont des mots trop longs (moyenne 4,7-5,5 ; z = -4 à -9) ; le français
    a la bonne moyenne (4,6, z = -1,9 sur les deux textes) mais trop de mots de 2 runes (23-24 %, contre 15,5 %) et
    il est rejeté par la distance de forme (p_lang = 0,0075 sur A et sur B).
  * La meilleure vraisemblance reste « anglais + ≈ 0,35-0,44 rune insérée par mot » (modèle E6) ; le latin sans
    insertion est 130-140 nats plus bas. Mais l'anglais seul n'est pas rejeté non plus par la distance de forme
    quand on prend comme référence la variabilité ENTRE deux textes anglais (p_lang = 0,08 et 0,24).
  * Les détecteurs E2, E9 et E17 restent valides dans toutes ces langues (témoins positifs retrouvés ; IoC
    1,59 à 2,39) : les négatifs déjà obtenus ne dépendent pas de l'hypothèse « clair anglais » pour leur puissance
    (sauf les tests qui utilisent un modèle de langue anglais : E11, E15, E16, E22, non refaits ici).''')
    print(f'\nTemps total : {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
