"""E38 — Les artefacts numériques du Liber Primus comme clé (test par REGROUPEMENT).

Hypothèse : la clé des pages non résolues est tirée des données non runiques du livre lui-même :
  - le hachage SHA-512 de la page 56 (128 chiffres hexadécimaux) ;
  - le tableau en base 60 de p40-53 (256 cases « chiffre 0..4 + caractère base 60 ») ;
  - le carré de nombres de p15-22 (4×4), le carré de 0_wisdom (5×5, mots remplacés par leur somme
    gématrique en premiers) et le carré de jpg229 (5×5) ;
  - des étiquettes STRUCTURELLES de la mise en page : numéro de page, numéro de ligne, longueur de ligne,
    position dans la ligne, somme gématrique de la ligne précédente, rang de phrase, distance à la dernière
    ponctuation, paragraphe numéroté (1..5 de p33-39).
Lectures : valeurs, chiffres hexadécimaux, octets, chiffres décimaux, chiffres en base 29 et 28 du grand
entier, lignes ou colonnes, sens direct ou inverse ; réduction mod 29 ou mod 28 ; indexation de la clé par
rune, par mot ou par ligne ; flux lus EN BOUCLE (tous ces artefacts font moins de 2 000 éléments : les
décalages utiles sont donc 0..P−1, P = période, et non 0..2000).

Test (comme E17) : à décalage fixé, on regroupe les positions par valeur de clé ; dans un groupe τ(k) est
constant, donc  M1 (additif) c = σ(p) + const  et  M2 (chaîne) u = Δc − 1 = σ(p) + const (mod 28)
sont des substitutions de l'anglais : le taux de coïncidence intra-groupe monte de 1/m à ≈ 0,066,
QUELLES QUE SOIENT σ et τ. Statistique : z = (S/P − p0) / sqrt(p0(1 − p0)/P), où P est le nombre de paires intra-groupe,
S le nombre de paires égales et p0 = Σ n_a(n_a − 1)/(n(n − 1)) le taux de coïncidence global de la
moitié testée (espérance exacte sous permutation ; avec p0 = 1/m, un léger écart global à l'uniforme
— jusqu'à z = 2,6 en M2 sur p54-55 — gonflait les étiquetages grossiers : corrigé).
Protocole anti-tests-multiples : balayage sur la 1re MOITIÉ de chaque section, vérification sur la
2de moitié au MÊME alignement ; seuils calibrés sur des témoins négatifs (faux livres aléatoires en chaîne
traités par exactement le même pipeline).
Remarque : en M1, la rareté des doublets fait baisser S pour les groupes de positions voisines (z négatif) :
c'est conservateur. En M2, l'étiquetage est neutre.
"""
import os
import re
import time

import numpy as np
from scipy.stats import norm

from lp import corpus as C
from lp.gematria import INDEX, N, PRIMES

T0 = time.time()
rng = np.random.default_rng(38)
PAGES = C.PAGES
PUNCT = set('⁘⁚⁖⁜')


# ---------------------------------------------------------------- mise en page des sections
def layout(name):
    """Pour chaque rune : page (bloc séparé par une ligne vide), ligne globale, ligne dans la page, position
    dans la ligne, longueur de ligne, somme gématrique (premiers) de la ligne précédente, rang de phrase,
    distance à la dernière ponctuation, paragraphe numéroté (chiffre en début de ligne), mot."""
    txt = open(os.path.join(PAGES, name + '.txt'), encoding='utf-8').read()
    runes, page, gline, pline, posl, sent, dpunct, para = [], [], [], [], [], [], [], []
    linelen_by, linesum_by = [], []
    pg, gl, sidx, since, par = 0, -1, 0, 0, 0
    blank = False
    for raw in txt.split('\n'):
        if not raw.strip():
            blank = True
            continue
        rl = [INDEX[ch] for ch in raw if ch in INDEX]
        if not rl:
            continue                      # lignes purement numériques (tableau, carré) : pas de runes
        if blank and gl >= 0:
            pg += 1
            pl = 0
        elif gl < 0:
            pl = 0
        else:
            pl += 1
        blank = False
        gl += 1
        m = re.match(r'^(\d+)', raw)
        if m:
            par = int(m.group(1))
        k = 0
        for ch in raw:
            if ch in INDEX:
                runes.append(INDEX[ch]); page.append(pg); gline.append(gl); pline.append(pl)
                posl.append(k); sent.append(sidx); dpunct.append(since); para.append(par)
                k += 1; since += 1
            elif ch in PUNCT:
                sidx += 1; since = 0
        linelen_by.append(len(rl))
        linesum_by.append(sum(PRIMES[x] for x in rl))
    s = C.load(name)
    assert runes == list(s.runes), name
    gline = np.array(gline)
    prevsum = np.array([0] + linesum_by[:-1])[gline]
    return dict(runes=np.array(runes), page=np.array(page), line=gline, pline=np.array(pline),
                posl=np.array(posl), llen=np.array(linelen_by)[gline], prevsum=prevsum,
                sent=np.array(sent), dpunct=np.array(dpunct), para=np.array(para),
                word=np.array(s.word_id))


# ---------------------------------------------------------------- artefacts numériques
B60 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwx'


def digits_base(n, b):
    out = []
    while n:
        n, r = divmod(n, b)
        out.append(r)
    return out[::-1]


def artefacts():
    A = {}
    # SHA-512 de la page 56
    t = open(os.path.join(PAGES, 'solved_p56_an_end.txt'), encoding='utf-8').read()
    hx = re.search(r'[0-9a-f]{128}', t).group(0)
    big = int(hx, 16)
    A['hash.hex'] = [int(ch, 16) for ch in hx]
    A['hash.octets'] = list(bytes.fromhex(hx))
    A['hash.dec'] = [int(ch) for ch in str(big)]
    A['hash.b29'] = digits_base(big, 29)
    A['hash.b28'] = digits_base(big, 28)
    A['hash.b60'] = digits_base(big, 60)
    # tableau base 60 de p40-53
    rows = [ln.split('\t') for ln in open(os.path.join(PAGES, 'p40-53.txt'), encoding='utf-8').read().split('\n')
            if re.match(r'^[0-9][0-9A-Za-z]\t', ln)]
    cells = [[int(c[0]) * 60 + B60.index(c[1]) for c in r] for r in rows]
    tab = np.array(cells)
    A['table.val'] = tab.ravel().tolist()
    A['table.val.col'] = tab.T.ravel().tolist()
    A['table.chiffre'] = [int(c[0]) for r in rows for c in r]
    A['table.car60'] = [B60.index(c[1]) for r in rows for c in r]
    A['table.b29'] = digits_base(int(''.join(f'{v:03d}' for v in tab.ravel())), 29)
    A['table.ligne.somme'] = tab.sum(axis=1).tolist()
    # carrés de nombres
    t = open(os.path.join(PAGES, 'p15-22.txt'), encoding='utf-8').read()
    sq1 = np.array([[int(x) for x in re.findall(r'\d+', ln)] for ln in t.split('\n')[1:5]])
    t = open(os.path.join(PAGES, '0_wisdom.txt'), encoding='utf-8').read()
    sq2 = []
    for ln in t.split('\n'):
        toks = ln.replace('⁘', ' ').split()
        if len(toks) >= 5 and any(tk.isdigit() for tk in toks):
            toks = toks[:5]
            sq2.append([int(tk) if tk.isdigit() else sum(PRIMES[INDEX[c]] for c in tk if c in INDEX) for tk in toks])
    sq2 = np.array(sq2[:5])
    t = open(os.path.join(PAGES, 'jpg229.txt'), encoding='utf-8').read()
    sq3 = np.array([[int(x) for x in re.findall(r'\d+', ln)] for ln in t.split('\n')
                    if re.match(r'^\d+\s+\d+', ln)][:5])
    for nm, sq in (('carre.p15', sq1), ('carre.wisdom', sq2), ('carre.jpg229', sq3)):
        A[nm + '.lig'] = sq.ravel().tolist()
        A[nm + '.col'] = sq.T.ravel().tolist()
        A[nm + '.dec'] = [int(ch) for ch in ''.join(str(v) for v in sq.ravel())]
    # tous les nombres du livre dans l'ordre des pages
    A['tous.nombres'] = sq1.ravel().tolist() + A['table.val']
    # lecture inverse
    for k in list(A):
        A[k + '.inv'] = A[k][::-1]
    return A, (sq1, sq2, sq3, tab)


def label_variants(A):
    """Étiquettes de clé : valeur mod 29, mod 28, et valeur brute si elle a ≤ 60 valeurs distinctes."""
    out = {}
    for k, v in A.items():
        v = np.array(v, dtype=np.int64)
        out[k + '/m29'] = v % 29
        out[k + '/m28'] = v % 28
        if v.max() < 60 and v.max() >= 29:
            out[k + '/brut'] = v
    return out


# ---------------------------------------------------------------- statistique regroupée
def series(c, model):
    if model == 'M1':
        return c.copy(), np.ones(c.size, bool), N
    d = np.diff(c, prepend=c[0]) % N
    u = (d - 1) % 28
    valid = d != 0
    valid[0] = False
    return u, valid, 28


def zgroup_offsets(vals, m, idx, lab, offs):
    """z de coïncidence intra-groupe pour chaque décalage o : groupe = lab[(o + idx) mod P]."""
    P = lab.size
    G = int(lab.max()) + 1
    K = lab[(offs[:, None] + idx[None, :]) % P]                    # (nO, n)
    flat = (np.arange(offs.size)[:, None] * (G * m) + K * m + vals[None, :]).ravel()
    cnt = np.bincount(flat, minlength=offs.size * G * m).reshape(offs.size, G, m)
    ng = cnt.sum(axis=2)
    S = (cnt * (cnt - 1)).sum(axis=(1, 2)) / 2
    Pp = (ng * (ng - 1)).sum(axis=1) / 2
    # base empirique (espérance exacte sous permutation des valeurs) : neutralise un léger écart global
    # à l'uniforme, qui sinon gonfle z pour les étiquetages grossiers (peu de groupes)
    na = np.bincount(vals, minlength=m).astype(float)
    p0 = (na * (na - 1)).sum() / max(vals.size * (vals.size - 1), 1)
    return (S / np.maximum(Pp, 1) - p0) / np.sqrt(p0 * (1 - p0) / np.maximum(Pp, 1))


def zgroup_labels(vals, m, g):
    g = np.unique(g, return_inverse=True)[1]
    return zgroup_offsets(vals, m, g, np.arange(g.max() + 1), np.array([0]))[0]


def structural(L):
    return {
        'page': L['page'], 'ligne.page': L['pline'], 'ligne.globale%29': L['line'] % 29,
        'ligne.globale%28': L['line'] % 28, 'longueur.ligne': L['llen'], 'pos.ligne': L['posl'],
        'pos.ligne+page%29': (L['posl'] + L['page']) % 29, 'pos.ligne+ligne%29': (L['posl'] + L['line']) % 29,
        'somme.ligne.prec%29': L['prevsum'] % 29, 'somme.ligne.prec%28': L['prevsum'] % 28,
        'rang.phrase%29': L['sent'] % 29, 'rang.phrase%28': L['sent'] % 28,
        'dist.ponct%29': L['dpunct'] % 29, 'dist.ponct%28': L['dpunct'] % 28,
        'paragraphe.num': L['para'],
    }


def scan_section(c, L, labs, half_cut=None):
    """Renvoie la liste des tests : (z_A, z_B, z_tout, description) — A = 1re moitié, B = 2de moitié."""
    n = c.size
    cut = n // 2 if half_cut is None else half_cut
    res = []
    idxmodes = {'rune': np.arange(n), 'mot': L['word'] - L['word'][0], 'ligne': L['line'] - L['line'][0]}
    for model in ('M1', 'M2'):
        v, valid, m = series(c, model)
        parts = {'A': valid & (np.arange(n) < cut), 'B': valid & (np.arange(n) >= cut), 'T': valid}
        for mode, ix in idxmodes.items():
            for name, lab in labs.items():
                P = lab.size
                offs = np.arange(min(P, 2001))
                z = {h: zgroup_offsets(v[msk], m, ix[msk], lab, offs) for h, msk in parts.items()}
                for o in offs:
                    res.append((z['A'][o], z['B'][o], z['T'][o], f'{model} {mode:5s} {name} o={o}'))
        for name, g in structural(L).items():
            z = {h: zgroup_labels(v[msk], m, g[msk]) for h, msk in parts.items()}
            res.append((z['A'], z['B'], z['T'], f'{model} struct {name}'))
    return res


# ---------------------------------------------------------------- faux chiffrés
def english(n, start):
    w = ENG[start:start + n // 2]
    return np.array([x for ww in w for x in ww][:n])


def encrypt(p, k, model):
    sig, tau = rng.permutation(N), rng.permutation(N)
    if model == 'M1':
        return (sig[p] + tau[k % N]) % N
    s = 1 + (sig[p] % 28 + tau[k % N] % 28) % 28
    return np.cumsum(s) % N


def random_chain(n):
    """Témoin négatif : chaîne aléatoire avec doublets rares (≈ 1/151), comme le vrai livre."""
    s = rng.integers(1, N, n)
    s[rng.random(n) < 1 / 151] = 0
    return np.cumsum(s) % N


def summarize(res, label, out):
    zA = np.array([r[0] for r in res]); zB = np.array([r[1] for r in res]); zT = np.array([r[2] for r in res])
    k = int(np.argmax(zA)); kt = int(np.argmax(zT))
    out.append(f'  {label:10s} tests {len(res):6d} | max z_A {zA[k]:5.2f} ({res[k][3]}; z_B = {zB[k]:5.2f}) '
               f'| max z_tout {zT[kt]:5.2f} ({res[kt][3]})')
    return zA, zB, zT


def main():
    global ENG
    lines = []

    def say(s=''):
        print(s, flush=True); lines.append(s)

    ENG = C.reference_english_words()
    A, (sq1, sq2, sq3, tab) = artefacts()
    labs = label_variants(A)
    say('E38 — artefacts numériques du LP comme clé, test par regroupement')
    say(f'Artefacts lus : hachage p56 ({len(A["hash.hex"])} hex), tableau base 60 p40-53 {tab.shape} '
        f'(valeurs {tab.min()}..{tab.max()}), carrés {sq1.shape} {sq2.shape} {sq3.shape}')
    say(f'  carré p15 : {sq1.tolist()}')
    say(f'  carré wisdom (mots → somme des premiers) : {sq2.tolist()}')
    say(f'  carré jpg229 : {sq3.tolist()}')
    say(f'  nombres isolés non utilisables comme flux : « 1..5 » (paragraphes de p33-39, utilisés en étiquette '
        f'structurelle) et « 7 » (p8-14 : un décalage constant ne change aucun regroupement)')
    say(f'Flux de clé : {len(A)} lectures × réductions = {len(labs)} étiquetages ; indexation rune/mot/ligne ; '
        f'M1 et M2 ; + {len(structural(layout("p54-55")))} étiquettes structurelles par modèle')

    secs = {n: layout(n) for n in C.UNSOLVED}

    # ---------------- témoins négatifs : calibrage des seuils
    say('\n== Témoins négatifs : faux livres en chaîne aléatoire, même mise en page, même pipeline')
    negmax, negpass = [], []
    NNEG = 3
    for r in range(NNEG):
        allres = []
        for n, L in secs.items():
            allres += scan_section(random_chain(L['runes'].size), L, labs)
        zA = np.array([x[0] for x in allres]); zB = np.array([x[1] for x in allres])
        negmax.append(zA.max())
        negpass.append(int(((zA > 4.5) & (zB > 3.5)).sum()))
        say(f'  faux livre {r}: {len(allres)} tests, max z_A = {zA.max():.2f}, max z_tout = '
            f'{max(x[2] for x in allres):.2f}, candidats z_A>4,5 et z_B>3,5 : {negpass[-1]}   [{time.time() - T0:.0f} s]')
    NTEST = len(allres)
    zbonf = norm.isf(0.05 / NTEST)
    say(f'  seuil de Bonferroni (5 %, {NTEST} tests par livre) : z = {zbonf:.2f}')
    say('  RÈGLE DE DÉCISION : candidat si z_A > 4,5 ; CONFIRMÉ si de plus z_B > 3,5 (2de moitié, même alignement)'
        ' et z_tout > ' + f'{zbonf:.2f}')

    # ---------------- témoins positifs
    say('\n== Témoins positifs : anglais (Guerre et Paix, orthographe LP) chiffré avec un artefact, σ, τ aléatoires')
    cases = [
        ('p27-32', 'M1', 'rune', 'hash.octets/m29', 41),
        ('p27-32', 'M2', 'rune', 'table.val/m28', 100),
        ('p15-22', 'M2', 'mot', 'carre.wisdom.col/m29', 7),
        ('p8-14', 'M2', 'ligne', 'hash.b29/m29', 60),
        ('p23-26', 'M2', 'struct', 'pos.ligne', None),
        ('p54-55', 'M2', 'rune', 'hash.hex/m29', 5),
        ('p54-55', 'M1', 'rune', 'carre.p15.lig/m28', 3),
    ]
    okpos = 0
    for j, (sec, model, mode, name, o) in enumerate(cases):
        L = secs[sec]
        n = L['runes'].size
        p = english(n, 20000 + 3000 * j)
        if mode == 'struct':
            k = structural(L)[name]
        else:
            ix = {'rune': np.arange(n), 'mot': L['word'], 'ligne': L['line']}[mode]
            lab = labs[name]
            k = lab[(o + ix) % lab.size]
        c = encrypt(p, k, model)
        res = scan_section(c, L, labs)
        zA = np.array([x[0] for x in res]); zB = np.array([x[1] for x in res]); zT = np.array([x[2] for x in res])
        b = int(np.argmax(zT))
        want = f'{model} struct {name}' if mode == 'struct' else f'{model} {mode:5s} {name} o={o}'
        conf = (zA > 4.5) & (zB > 3.5) & (zT > zbonf)
        hit = res[b][3] == want or any(res[i][3] == want for i in np.flatnonzero(conf))
        okpos += hit and conf.any()
        say(f'  [{sec} {n} runes] planté : {want}\n      → meilleur : {res[b][3]} (z_A {zA[b]:.1f}, z_B {zB[b]:.1f}, '
            f'z_tout {zT[b]:.1f}) ; confirmés : {int(conf.sum())} ; retrouvé : {"OUI" if hit else "NON"}')
    say(f'  Témoins positifs retrouvés : {okpos}/{len(cases)}   [{time.time() - T0:.0f} s]')

    # ---------------- Liber Primus
    say('\n== Liber Primus : 9 sections non résolues')
    cands = []
    for n, L in secs.items():
        res = scan_section(L['runes'], L, labs)
        summarize(res, n, lines); print(lines[-1], flush=True)
        for r in res:
            if r[0] > 4.5:
                cands.append((n,) + r)
    say(f'\n  Candidats z_A > 4,5 : {len(cands)} (faux livres : max z_A = {", ".join(f"{x:.2f}" for x in negmax)})')
    conf = [cd for cd in cands if cd[2] > 3.5 and cd[3] > zbonf]
    for cd in sorted(cands, key=lambda x: -x[1])[:15]:
        say(f'    {cd[0]:7s} {cd[4]:45s} z_A {cd[1]:5.2f}  z_B {cd[2]:5.2f}  z_tout {cd[3]:5.2f}'
            f'  {"CONFIRMÉ" if cd in conf else "non reproduit"}')
    say(f'  CONFIRMÉS : {len(conf)}')
    say(f'\nDurée totale : {time.time() - T0:.0f} s')
    os.makedirs('resultats', exist_ok=True)
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'resultats',
                           'e38_artefacts_numeriques.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
