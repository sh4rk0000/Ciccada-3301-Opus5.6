"""E34 — Les 86 doublets au microscope.

Question : les 86 doublets c_i = c_{i-1} du chiffré non résolu portent-ils une structure (rune doublée, runes
voisines, place dans la ligne / la page / la section, distance aux ponctuations et aux chapitres, positions
premières, sommes gématriques des mots, lien avec ᛞᛄᚢ•ᛒᛖᛁ, lien avec ᚠ) ? Et la loi de Δc = c_i − c_{i−1}
dépend-elle de la rune précédente ou de la rune suivante ?

Méthode.
  * Modèle nul « positions » : on tire 86 paires (i−1, i) au hasard, sans remise, parmi les 12 947 paires
    consécutives internes aux sections (20 000 tirages) ; statistique observée comparée à cette loi
    (bilatéral pour les moyennes et effectifs, unilatéral pour les χ²).
  * Lois conditionnelles de Δc : pour chaque rune r (29 tests) : (a) P(Δc = 0 | rune voisine = r) par test
    binomial exact contre le taux global ; (b) loi complète de Δc (29 valeurs) sachant r contre la loi
    globale, χ² avec p de Monte-Carlo (multinomiale, 20 000 tirages) ; plus un χ² de contingence 29×29 global.
    Voisine = rune précédente c_{i−1}, rune suivante c_{i+1} et, en complément, Δc_{i−1} (incrément précédent).
  * Tests multiples : TOUTES les p-valeurs forment une seule famille : Holm (FWER 5 %) et Benjamini-Hochberg.
  * Vérification indépendante : la même batterie est rejouée sur la 1re moitié et sur la 2e moitié de chaque
    section ; un signal doit apparaître dans la moitié A ET se reproduire dans la moitié B.
  * Témoins : faux chiffrés « chaîne » c_i = c_{i−1} + s_i, s_i = 1 + ((p_i + k_i) mod 28), clair anglais
    (Guerre et Paix en runes), clé uniforme, et un événement « doublet » (s_i = 0) de taux moyen 86/12 947,
    sur la structure exacte du LP (mêmes lignes, pages, ponctuation). Témoins négatifs : taux constant.
    Témoins positifs : on module le taux de doublet (ou la loi de s) selon l'hypothèse testée, avec une force
    modérée, et la batterie complète (avec la même correction Holm) doit retrouver le bon test.
Un seul processus ; quelques minutes.
"""
import os
import sys
import time

import numpy as np
from scipy import stats as st

from lp import corpus as C
from lp.gematria import N, RUNES, PRIMES, INDEX, WORD_SEP, CHAPTER_MARK, SENTENCE_MARKS

T0 = time.time()
RNG = np.random.default_rng(3301)
M_PERM = 20000          # tirages du modèle nul « positions »
M_MC = 20000            # tirages Monte-Carlo pour les χ² par rune
SENT = set(SENTENCE_MARKS)  # ⁘ ⁚ ⁖
PR = np.array(PRIMES)


def est_premier(n):
    n = int(n)
    if n < 2:
        return False
    k = 2
    while k * k <= n:
        if n % k == 0:
            return False
        k += 1
    return True


PREMIER = np.array([est_premier(k) for k in range(20000)])


# ---------------------------------------------------------------------------------------------------------
# 1. Lecture fine des transcriptions : page, ligne, position, ponctuation
# ---------------------------------------------------------------------------------------------------------
def lire_section(name):
    """Pour chaque rune : page, ligne, position dans la ligne / page, catégorie du séparateur qui la précède
    (0 même mot, 1 séparateur de mot, 2 ponctuation de phrase, 3 marque de chapitre), saut de ligne, saut de page."""
    with open(os.path.join(C.PAGES, name + '.txt'), encoding='utf-8') as fh:
        lignes = fh.read().split('\n')
    R = dict(rune=[], page=[], ligne=[], sep=[], lb=[], pb=[])
    page, ligne_glob, sep, lb, pb = 0, -1, 0, False, False
    page_a_runes = False
    for L in lignes:
        if not L.strip():
            if page_a_runes:            # ligne vide = changement de page
                page += 1
                page_a_runes = False
                pb = True
            continue
        a_runes = any(ch in INDEX for ch in L)
        if a_runes:
            ligne_glob += 1
            lb = True
        for ch in L:
            if ch in INDEX:
                R['rune'].append(INDEX[ch])
                R['page'].append(page)
                R['ligne'].append(ligne_glob)
                R['sep'].append(sep)
                R['lb'].append(lb)
                R['pb'].append(pb)
                sep, lb, pb = 0, False, False
                page_a_runes = True
            elif ch == CHAPTER_MARK:
                sep = 3
            elif ch in SENT:
                sep = max(sep, 2)
            elif ch == WORD_SEP:
                sep = max(sep, 1)
            elif not ch.isspace() and ch not in '"\'':
                sep = max(sep, 1)       # chiffres, etc. : comme lp/corpus.py
    R = {k: np.array(v) for k, v in R.items()}
    R['sep'][0] = 3                     # le début de section compte comme une frontière de chapitre
    R['lb'][0] = R['pb'][0] = False
    return R


def construire():
    cols = {k: [] for k in ['rune', 'sec', 'page', 'ligne', 'pos_ligne', 'len_ligne', 'num_ligne_page',
                            'nlignes_page', 'pos_page', 'len_page', 'pos_sec', 'len_sec', 'sep', 'lb', 'pb',
                            'mot', 'pos_mot', 'len_mot', 'num_mot_sec', 'd_phr_av', 'd_phr_ap', 'd_chap_av',
                            'd_chap_ap']}
    page_off = ligne_off = mot_off = 0
    for si, name in enumerate(C.UNSOLVED):
        R = lire_section(name)
        S = C.load(name)
        assert list(R['rune']) == list(S.runes), name   # même lecture que lp/corpus.py
        n = len(S)
        pos_ligne = np.zeros(n, int)
        len_ligne = np.zeros(n, int)
        for l in np.unique(R['ligne']):
            ix = np.where(R['ligne'] == l)[0]
            pos_ligne[ix] = np.arange(ix.size)
            len_ligne[ix] = ix.size
        pos_page = np.zeros(n, int)
        len_page = np.zeros(n, int)
        num_lp = np.zeros(n, int)
        nl_p = np.zeros(n, int)
        for p in np.unique(R['page']):
            ix = np.where(R['page'] == p)[0]
            pos_page[ix] = np.arange(ix.size)
            len_page[ix] = ix.size
            ls = R['ligne'][ix]
            u = np.unique(ls)
            num_lp[ix] = np.searchsorted(u, ls)
            nl_p[ix] = u.size
        # distances (en runes) à la frontière de phrase / de chapitre précédente et suivante
        fr_phr = R['sep'] >= 2           # une frontière de phrase précède la rune
        fr_chap = R['sep'] >= 3
        d_av = np.zeros(n, int); d_ca = np.zeros(n, int)
        c1 = c2 = 0
        for i in range(n):
            c1 = 0 if fr_phr[i] else c1 + 1
            c2 = 0 if fr_chap[i] else c2 + 1
            d_av[i], d_ca[i] = c1, c2
        d_ap = np.zeros(n, int); d_cp = np.zeros(n, int)
        c1 = c2 = 0
        for i in range(n - 1, -1, -1):
            nxt_phr = (i == n - 1) or fr_phr[i + 1]
            nxt_chap = (i == n - 1) or fr_chap[i + 1]
            c1 = 0 if nxt_phr else c1 + 1
            c2 = 0 if nxt_chap else c2 + 1
            d_ap[i], d_cp[i] = c1, c2
        cols['rune'].append(R['rune']); cols['sec'].append(np.full(n, si))
        cols['page'].append(R['page'] + page_off); cols['ligne'].append(R['ligne'] + ligne_off)
        cols['pos_ligne'].append(pos_ligne); cols['len_ligne'].append(len_ligne)
        cols['num_ligne_page'].append(num_lp); cols['nlignes_page'].append(nl_p)
        cols['pos_page'].append(pos_page); cols['len_page'].append(len_page)
        cols['pos_sec'].append(np.arange(n)); cols['len_sec'].append(np.full(n, n))
        cols['sep'].append(R['sep']); cols['lb'].append(R['lb']); cols['pb'].append(R['pb'])
        cols['mot'].append(np.array(S.word_id) + mot_off); cols['pos_mot'].append(np.array(S.pos))
        cols['len_mot'].append(np.array(S.wlen)); cols['num_mot_sec'].append(np.array(S.word_id))
        cols['d_phr_av'].append(d_av); cols['d_phr_ap'].append(d_ap)
        cols['d_chap_av'].append(d_ca); cols['d_chap_ap'].append(d_cp)
        page_off += R['page'].max() + 1
        ligne_off += R['ligne'].max() + 1
        mot_off += len(S.words)
    return {k: np.concatenate(v) for k, v in cols.items()}


D = construire()
NR = D['rune'].size
c_lp = D['rune'].copy()
same_sec_prev = np.r_[False, D['sec'][1:] == D['sec'][:-1]]
PAIRES = np.where(same_sec_prev)[0]          # indice i de la 2e rune de chaque paire (i−1, i)
NP = PAIRES.size
OFF = {name: int(np.where(D['sec'] == k)[0][0]) for k, name in enumerate(C.UNSOLVED)}
# ᛞᛄᚢ•ᛒᛖᛁ : runes 28..33 de p27-32 et 302..307 de p54-55 (cf. lp/banc.py)
DJU_POS = np.r_[OFF['p27-32'] + np.arange(28, 34), OFF['p54-55'] + np.arange(302, 308)]
DJU_SET = {INDEX[r] for r in 'ᛞᛄᚢᛒᛖᛁ'}
assert [RUNES[c_lp[k]] for k in DJU_POS[:6]] == list('ᛞᛄᚢᛒᛖᛁ') == [RUNES[c_lp[k]] for k in DJU_POS[6:]]
# moitiés A / B de chaque section, pour la vérification indépendante
MOITIE = (D['pos_sec'] >= D['len_sec'] // 2).astype(int)

out_lines = []


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    out_lines.append(s)


# ---------------------------------------------------------------------------------------------------------
# 2. Caractéristiques des paires (structurelles : ne dépendent pas des runes)
# ---------------------------------------------------------------------------------------------------------
i2 = PAIRES
i1 = PAIRES - 1
STRUCT = {}
STRUCT['pos_ligne_norm'] = ('moy', (D['pos_ligne'][i2] + 0.5) / D['len_ligne'][i2])
STRUCT['bord_de_ligne'] = ('eff', ((D['pos_ligne'][i2] <= 1) | (D['pos_ligne'][i2] >= D['len_ligne'][i2] - 1)).astype(float))
STRUCT['pos_page_norm'] = ('moy', (D['pos_page'][i2] + 0.5) / D['len_page'][i2])
STRUCT['ligne_dans_page_norm'] = ('moy', (D['num_ligne_page'][i2] + 0.5) / D['nlignes_page'][i2])
STRUCT['pos_section_norm'] = ('moy', (D['pos_sec'][i2] + 0.5) / D['len_sec'][i2])
STRUCT['debut_ou_fin_de_page(<=10)'] = ('eff', ((D['pos_page'][i2] < 10) | (D['pos_page'][i2] >= D['len_page'][i2] - 10)).astype(float))
STRUCT['saut_de_ligne_entre'] = ('eff', D['lb'][i2].astype(float))
STRUCT['saut_de_page_entre'] = ('eff', D['pb'][i2].astype(float))
STRUCT['separateur_entre(0/1/2/3)'] = ('chi', D['sep'][i2], 4)
STRUCT['repartition_par_page'] = ('chi', D['page'][i2], int(D['page'].max() + 1))
STRUCT['repartition_par_section'] = ('chi', D['sec'][i2], 9)
STRUCT['seconde_moitie_de_section'] = ('eff', (D['pos_sec'][i2] >= D['len_sec'][i2] // 2).astype(float))
dphr = np.minimum(D['d_phr_av'][i1], D['d_phr_ap'][i2])
dchap = np.minimum(D['d_chap_av'][i1], D['d_chap_ap'][i2])
STRUCT['dist_ponctuation_log'] = ('moy', np.log1p(dphr))
STRUCT['a_<=2_runes_d_une_ponctuation'] = ('eff', (dphr <= 2).astype(float))
STRUCT['dist_chapitre_log'] = ('moy', np.log1p(dchap))
STRUCT['pos_section_0based_premier'] = ('eff', PREMIER[D['pos_sec'][i2]].astype(float))
STRUCT['pos_section_1based_premier'] = ('eff', PREMIER[D['pos_sec'][i2] + 1].astype(float))
STRUCT['pos_livre_0based_premier'] = ('eff', PREMIER[i2].astype(float))
STRUCT['pos_livre_1based_premier'] = ('eff', PREMIER[i2 + 1].astype(float))
STRUCT['pos_ligne_1based_premier'] = ('eff', PREMIER[D['pos_ligne'][i2] + 1].astype(float))
STRUCT['pos_page_1based_premier'] = ('eff', PREMIER[D['pos_page'][i2] + 1].astype(float))
STRUCT['num_mot_1based_premier'] = ('eff', PREMIER[D['num_mot_sec'][i2] + 1].astype(float))
dju_dist = np.min(np.abs(i2[:, None] - DJU_POS[None, :]), axis=1)
STRUCT['dist_DJUBEI_log'] = ('moy', np.log1p(dju_dist))
# paires internes à un mot (pour les tests de sommes gématriques et de longueur de mot)
INMOT = D['mot'][i1] == D['mot'][i2]


# ---------------------------------------------------------------------------------------------------------
# 3. La batterie
# ---------------------------------------------------------------------------------------------------------
def tirages(eligible, k, M, rng):
    """M tirages sans remise de k indices parmi `eligible` (indices dans 0..NP−1)."""
    out = np.empty((M, k), int)
    for m in range(M):
        out[m] = rng.choice(eligible, k, replace=False)
    return out


def p_bilat(obs, null):
    lo = (np.sum(null <= obs + 1e-12) + 1) / (null.size + 1)
    hi = (np.sum(null >= obs - 1e-12) + 1) / (null.size + 1)
    return min(1.0, 2 * min(lo, hi))


def p_hyper(obs, n_tot, n_vrai, k):
    """p exacte bilatérale (méthode « moins probable ») : nombre de paires marquées parmi k tirées sans remise."""
    d = st.hypergeom(n_tot, n_vrai, k)
    sup = np.arange(max(0, k - (n_tot - n_vrai)), min(k, n_vrai) + 1)
    pm = d.pmf(sup)
    return float(min(1.0, pm[pm <= d.pmf(int(round(obs))) * (1 + 1e-7)].sum()))


def p_moy(obs, f_el, k):
    """p bilatérale (approximation normale, correction de population finie) pour la moyenne de k valeurs tirées
    sans remise ; la loi de permutation est calculée à côté pour contrôle."""
    n = f_el.size
    sd = f_el.std() * np.sqrt((n - k) / ((n - 1) * k))
    return float(2 * st.norm.sf(abs(obs - f_el.mean()) / max(sd, 1e-12)))


def chi_stat(counts, expected):
    return ((counts - expected) ** 2 / np.maximum(expected, 1e-12)).sum(-1)


def chi_null(cat, K, idx, base_w):
    """χ² d'effectifs par catégorie (observé + nul) contre l'attendu proportionnel au nombre de paires."""
    M, k = idx.shape
    vals = cat[idx] + K * np.arange(M)[:, None]
    cnt = np.bincount(vals.ravel(), minlength=M * K).reshape(M, K)
    exp = base_w * k
    return chi_stat(cnt, exp)


def batterie(c, masque, M=M_PERM, rng=None, detail=False):
    """Toutes les p-valeurs pour la séquence c (runes globales) restreinte aux paires où masque est vrai.
    Renvoie une liste (nom, statistique observée, moyenne nulle, p)."""
    rng = rng if rng is not None else np.random.default_rng(1)
    res = []
    dbl_all = (c[i2] == c[i1])
    el = np.where(masque)[0]
    dbl = np.where(masque & dbl_all)[0]
    k = dbl.size
    idx = tirages(el, k, M, rng)
    # --- structurels
    for nom, spec in STRUCT.items():
        if spec[0] in ('moy', 'eff'):
            f = spec[1]
            agg = np.mean if spec[0] == 'moy' else np.sum
            obs = agg(f[dbl])
            null = f[idx].mean(1) if spec[0] == 'moy' else f[idx].sum(1)
            pa = p_moy(obs, f[el], k) if spec[0] == 'moy' else p_hyper(obs, el.size, int(f[el].sum()), k)
            res.append((nom, obs, null.mean(), pa, p_bilat(obs, null)))
        else:
            cat, K = spec[1], spec[2]
            w = np.bincount(cat[el], minlength=K) / el.size
            obs = chi_null(cat, K, dbl[None, :], w)[0]
            null = chi_null(cat, K, idx, w)
            pp = (np.sum(null >= obs) + 1) / (M + 1)
            res.append((nom, obs, null.mean(), pp, pp))
    # --- runes autour du doublet
    prev2 = np.where(D['sec'][np.maximum(i1 - 1, 0)] == D['sec'][i1], c[np.maximum(i1 - 1, 0)], -1)
    nxt_ok = np.r_[D['sec'][i2[:-1] + 1] == D['sec'][i2[:-1]], False] if True else None
    nxt_ix = np.minimum(i2 + 1, NR - 1)
    nxt_ok = (i2 + 1 < NR) & (D['sec'][nxt_ix] == D['sec'][i2])
    nxt = np.where(nxt_ok, c[nxt_ix], -1)
    runes_tests = [('rune_doublee', c[i1]), ('rune_c(i-2)', prev2), ('rune_c(i+1)', nxt),
                   ('delta_avant c(i-1)-c(i-2)', np.where(prev2 >= 0, (c[i1] - prev2) % N, -1)),
                   ('delta_apres c(i+1)-c(i)', np.where(nxt >= 0, (nxt - c[i2]) % N, -1))]
    for nom, cat in runes_tests:
        ok = cat >= 0
        el2 = np.where(masque & ok)[0]
        dbl2 = np.where(masque & ok & dbl_all)[0]
        if dbl2.size < 5:
            continue
        idx2 = tirages(el2, dbl2.size, M, rng)
        w = np.bincount(cat[el2], minlength=N) / el2.size
        obs = chi_null(cat.clip(0), N, dbl2[None, :], w)[0]
        null = chi_null(cat.clip(0), N, idx2, w)
        pp = (np.sum(null >= obs) + 1) / (idx2.shape[0] + 1)
        res.append((nom + ' (χ²)', obs, null.mean(), pp, pp))
    eff_tests = [('rune_doublee_dans_DJUBEI', np.isin(c[i1], list(DJU_SET)).astype(float)),
                 ('rune_doublee_=F', (c[i1] == 0).astype(float)),
                 ('voisin_F (c(i-2) ou c(i+1))', ((prev2 == 0) | (nxt == 0)).astype(float)),
                 ('triple c(i-2)=c(i-1)=c(i)', (prev2 == c[i1]).astype(float))]
    # distance au ᚠ le plus proche (dans la section)
    Fpos = np.where(c == 0)[0]
    j = np.searchsorted(Fpos, i1)
    dl = np.where(j > 0, i1 - Fpos[np.maximum(j - 1, 0)], 9999)
    j2 = np.searchsorted(Fpos, i2, side='right')
    dr = np.where(j2 < Fpos.size, Fpos[np.minimum(j2, Fpos.size - 1)] - i2, 9999)
    dF = np.log1p(np.minimum(dl, dr))
    for nom, f in eff_tests:
        obs = f[dbl].sum()
        null = f[idx].sum(1)
        res.append((nom, obs, null.mean(), p_hyper(obs, el.size, int(f[el].sum()), k), p_bilat(obs, null)))
    obs = dF[dbl].mean(); null = dF[idx].mean(1)
    res.append(('dist_F_log', obs, null.mean(), p_moy(obs, dF[el], k), p_bilat(obs, null)))
    # --- mots contenant un doublet interne : somme gématrique première, longueur du mot.
    # Nul conditionnel : paire interne au mot tirée au hasard, rune c_i remplacée par c_{i−1} (le mot « contient »
    # alors un doublet), pour comparer à armes égales.
    el3 = np.where(masque & INMOT)[0]
    dbl3 = np.where(masque & INMOT & dbl_all)[0]
    if dbl3.size >= 5:
        mot_somme = np.bincount(D['mot'], weights=PR[c], minlength=D['mot'].max() + 1)
        s_cond = (mot_somme[D['mot'][i2]] - PR[c[i2]] + PR[c[i1]]).astype(int)
        f = PREMIER[np.minimum(s_cond, PREMIER.size - 1)].astype(float)
        idx3 = tirages(el3, dbl3.size, M, rng)
        k3 = dbl3.size
        obs = f[dbl3].sum(); null = f[idx3].sum(1)
        res.append(('somme_gematrique_mot_premiere', obs, null.mean(), p_hyper(obs, el3.size, int(f[el3].sum()), k3),
                    p_bilat(obs, null)))
        f2 = (s_cond % N == 0).astype(float)
        obs = f2[dbl3].sum(); null = f2[idx3].sum(1)
        res.append(('somme_gematrique_mot_=0_mod29', obs, null.mean(), p_hyper(obs, el3.size, int(f2[el3].sum()), k3),
                    p_bilat(obs, null)))
        f3 = D['len_mot'][i2].astype(float)
        obs = f3[dbl3].mean(); null = f3[idx3].mean(1)
        res.append(('longueur_mot (doublet interne)', obs, null.mean(), p_moy(obs, f3[el3], k3), p_bilat(obs, null)))
    # --- écarts entre doublets successifs premiers (dans une même section)
    def ecarts_premiers(sel):
        g = np.diff(i2[sel])
        same = D['sec'][i2[sel]][1:] == D['sec'][i2[sel]][:-1]
        return PREMIER[np.minimum(g[same], PREMIER.size - 1)].sum()
    obs = ecarts_premiers(np.sort(dbl))
    null = np.array([ecarts_premiers(np.sort(r)) for r in idx[:4000]])
    pp = p_bilat(obs, null)
    res.append(('ecarts_entre_doublets_premiers', obs, null.mean(), pp, pp))
    # --- ᚠ comme « interruption » : c_{i+1} = c_{i−1} quand c_i = ᚠ ?
    mid = i2[:-1]
    okm = masque[:-1] & masque[1:] & (D['sec'][mid + 1] == D['sec'][mid])
    sk = (c[mid + 1] == c[mid - 1])
    isF = c[mid] == 0
    tab = np.array([[np.sum(okm & isF & sk), np.sum(okm & isF & ~sk)],
                    [np.sum(okm & ~isF & sk), np.sum(okm & ~isF & ~sk)]])
    res.append(('saut_par_F c(i+1)=c(i-1) si c(i)=F (Fisher)', tab[0, 0], tab[0].sum() * tab[:, 0].sum() / tab.sum(),
                st.fisher_exact(tab)[1], float('nan')))
    # --- lois conditionnelles de Δc, rune par rune
    delta = (c[i2] - c[i1]) % N
    glob = np.bincount(delta[masque], minlength=N) / masque.sum()
    p0 = glob[0]
    dprev = np.where(D['sec'][np.maximum(i1 - 1, 0)] == D['sec'][i1], (c[i1] - c[np.maximum(i1 - 1, 0)]) % N, -1)
    conds = [('prec', c[i1]), ('suiv', nxt), ('dprec', dprev)]
    for cn, cond in conds:
        okc = masque & (cond >= 0)
        tabc = np.zeros((N, N))
        np.add.at(tabc, (cond[okc], delta[okc]), 1)
        if cn != 'dprec':
            for r in range(N):
                row = tabc[r]
                n_r = int(row.sum())
                pb = st.binomtest(int(row[0]), n_r, p0).pvalue
                res.append((f'P(Δ=0|{cn}={RUNES[r]})', row[0], n_r * p0, pb, float('nan')))
                e = n_r * glob
                obs = chi_stat(row, e)
                sims = rng.multinomial(n_r, glob, size=M_MC)
                null = chi_stat(sims, e)
                pp = (np.sum(null >= obs) + 1) / (M_MC + 1)
                res.append((f'loi Δ|{cn}={RUNES[r]} (χ² MC)', obs, null.mean(), pp, pp))
        keep = tabc.sum(0) > 0
        chi2, pc, dof, _ = st.chi2_contingency(tabc[:, keep][tabc[:, keep].sum(1) > 0])
        res.append((f'contingence Δ × {cn} (29×29)', chi2, dof, pc, float('nan')))
    return res


def corriger(res, alpha=0.05):
    p = np.array([r[3] for r in res])
    m = p.size
    o = np.argsort(p)
    holm = np.zeros(m, bool)
    for rank, j in enumerate(o):
        if p[j] <= alpha / (m - rank):
            holm[j] = True
        else:
            break
    q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    return holm, np.minimum(q, 1)


# ---------------------------------------------------------------------------------------------------------
# 4. Faux chiffrés (témoins)
# ---------------------------------------------------------------------------------------------------------
WP = np.concatenate([np.array(w) for w in C.reference_english_words()])
TAUX = 86 / NP


def simuler(rng, poids=None, loi_s=None, apres_doublet=None):
    """Chaîne c_i = c_{i−1} + s_i sur la structure du LP. poids[j] module le taux de doublet de la paire j
    (normalisé pour garder ≈ 86 doublets en moyenne) ; loi_s(c_prev) -> loi de s ∈ 1..28 (sinon uniforme
    via la clé) ; apres_doublet : ensemble de s autorisés juste après un doublet."""
    o = rng.integers(0, WP.size - NR)
    p = WP[o:o + NR]
    k = rng.integers(0, N, NR)
    w = np.ones(NP) if poids is None else poids / poids.mean()
    q = np.zeros(NR); q[i2] = np.minimum(TAUX * w, 1)
    ev = rng.random(NR) < q
    c = np.empty(NR, int)
    prev_dbl = False
    for i in range(NR):
        if not same_sec_prev[i]:
            c[i] = rng.integers(0, N); prev_dbl = False
            continue
        if ev[i]:
            s = 0
        elif prev_dbl and apres_doublet is not None:
            s = int(rng.choice(apres_doublet))
        elif loi_s is not None and (pl := loi_s(c[i - 1])) is not None:
            s = 1 + int(rng.choice(28, p=pl))
        else:
            s = 1 + (p[i] + k[i]) % 28
        c[i] = (c[i - 1] + s) % N
        prev_dbl = (s == 0)
    return c


def resume_temoin(nom, res, cibles):
    holm, q = corriger(res)
    noms = [r[0] for r in res]
    det = []
    for cbl in cibles:
        j = noms.index(cbl)
        det.append(f"{cbl}: p={res[j][3]:.2g} Holm={'OUI' if holm[j] else 'non'}")
    autres = [noms[j] for j in range(len(res)) if holm[j] and noms[j] not in cibles]
    P(f"  {nom:38s} | " + ' ; '.join(det) + f" | autres rejets Holm : {len(autres)} {autres[:4]}")
    return any(holm[noms.index(cb)] for cb in cibles), len(autres)


# ---------------------------------------------------------------------------------------------------------
# 5. Exécution
# ---------------------------------------------------------------------------------------------------------
P('E34 — Les doublets au microscope')
P(f'{NR} runes, {NP} paires internes aux sections, {int((c_lp[i2] == c_lp[i1]).sum())} doublets ; '
  f'{int(D["page"].max() + 1)} pages, {int(D["ligne"].max() + 1)} lignes')

P('\n== 1. Catalogue des doublets')
P('  #  section  page ligne pos/len  rune  c(i-2) c(i+1)  sép  d_ponct d_chap  pos_sec  mot (runes, Σ premiers)')
dbl_ix = np.where(c_lp[i2] == c_lp[i1])[0]
for n_, j in enumerate(dbl_ix):
    a, b = i1[j], i2[j]
    sec = C.UNSOLVED[D['sec'][b]]
    pg = D['page'][b] - D['page'][OFF[sec]]
    ln = D['ligne'][b] - D['ligne'][OFF[sec]]
    mot = np.where(D['mot'] == D['mot'][b])[0]
    motr = ''.join(RUNES[c_lp[x]] for x in mot)
    sm = int(PR[c_lp[mot]].sum())
    pr2 = RUNES[c_lp[a - 1]] if D['sec'][a - 1] == D['sec'][a] else '-'
    nx = RUNES[c_lp[b + 1]] if b + 1 < NR and D['sec'][b + 1] == D['sec'][b] else '-'
    P(f'{n_ + 1:3d}  {sec:7s} {pg:4d} {ln:5d} {D["pos_ligne"][b]:3d}/{D["len_ligne"][b]:<3d}  {RUNES[c_lp[b]]}     {pr2}      {nx}     '
      f'{D["sep"][b]}   {int(dphr[j]):5d} {int(dchap[j]):6d}  {D["pos_sec"][b]:6d}  {motr} ({sm}{"*" if PREMIER[sm] else ""})')
cnt = np.bincount(c_lp[i1][dbl_ix], minlength=N)
P('  runes doublées : ' + ' '.join(f'{RUNES[r]}{cnt[r]}' for r in np.argsort(-cnt) if cnt[r]))
P(f'  doublets internes à un mot : {int(INMOT[dbl_ix].sum())} (attendu si indifférent {86 * INMOT.mean():.1f})')

P('\n== 2. Témoins (faux chiffrés « chaîne », structure exacte du LP, ~86 doublets, Holm sur toute la batterie)')
MT = 8000   # tirages nuls des témoins (χ² : p min 1,2e-4) ; le LP utilise 20 000 ; effectifs : p exactes
rng_t = np.random.default_rng(29)
masque_tout = np.ones(NP, bool)
temoins = []
nb_neg_rejets = []
for t in range(3):
    c = simuler(rng_t)
    res = batterie(c, masque_tout, M=MT, rng=rng_t)
    holm, q = corriger(res)
    nb_neg_rejets.append((int(holm.sum()), int((q < 0.1).sum())))
    P(f'  négatif {t + 1} : {int((c[i2] == c[i1]).sum())} doublets, {len(res)} tests, rejets Holm = {int(holm.sum())}, BH q<0,1 = {int((q < 0.1).sum())}, '
      f'plus petite p = {min(r[3] for r in res):.2g}')
r0 = INDEX['ᛗ']
plans = []
w = np.ones(NP); w[c_lp[i1] == r0] = 1  # (le poids rune se calcule sur la séquence simulée : voir plus bas)
plans.append(('P1 rune ᛗ doublée ×6', 'rune', ['rune_doublee (χ²)', 'P(Δ=0|prec=ᛗ)']))
w2 = np.where(STRUCT['bord_de_ligne'][1] > 0, 4.0, 1.0)
plans.append(('P2 bord de ligne ×4', w2, ['bord_de_ligne']))
w3 = np.where(STRUCT['pos_section_1based_premier'][1] > 0, 4.0, 1.0)
plans.append(('P3 position première ×4', w3, ['pos_section_1based_premier']))
w4 = np.where(dphr <= 2, 4.0, 1.0)
plans.append(('P4 près d\'une ponctuation ×4', w4, ['a_<=2_runes_d_une_ponctuation', 'dist_ponctuation_log']))
w5 = np.where(dju_dist < 600, 5.0, 1.0)
plans.append(('P5 près de ᛞᛄᚢ•ᛒᛖᛁ (<600) ×5', w5, ['dist_DJUBEI_log']))
plans.append(('P6 loi de s biaisée si c(i-1)=ᛗ', 'loi', ['loi Δ|prec=ᛗ (χ² MC)', 'contingence Δ × prec (29×29)']))
plans.append(('P7 après doublet, s ∈ 1..7', 'apres', ['delta_apres c(i+1)-c(i) (χ²)', 'rune_c(i+1) (χ²)']))
plans.append(('P8 doublet juste après un ᚠ ×6', 'F', ['voisin_F (c(i-2) ou c(i+1))', 'rune_c(i-2) (χ²)']))
plans.append(('P9 mots à somme première ×3', 'somme', ['somme_gematrique_mot_premiere']))
pl_s = np.r_[np.full(14, 2.0), np.full(14, 1.0)]; pl_s /= pl_s.sum()
for nom, plan, cibles in plans:
    if isinstance(plan, np.ndarray):
        c = simuler(rng_t, poids=plan)
    elif plan == 'rune':
        # taux ×6 quand la rune précédente est ᛗ : on simule pas à pas via une loi de s dépendant de c_prev
        # reconstruction : on rejoue la chaîne avec taux dépendant de la rune précédente
        o = rng_t.integers(0, WP.size - NR); pp = WP[o:o + NR]; kk = rng_t.integers(0, N, NR)
        base = 86 / (NP + 5 * NP / 29)
        c = np.empty(NR, int)
        for i in range(NR):
            if not same_sec_prev[i]:
                c[i] = rng_t.integers(0, N); continue
            qq = base * (6 if c[i - 1] == r0 else 1)
            s = 0 if rng_t.random() < qq else 1 + (pp[i] + kk[i]) % 28
            c[i] = (c[i - 1] + s) % N
    elif plan == 'F':
        o = rng_t.integers(0, WP.size - NR); pp = WP[o:o + NR]; kk = rng_t.integers(0, N, NR)
        base = 86 / (NP + 5 * NP / 29)
        c = np.empty(NR, int)
        for i in range(NR):
            if not same_sec_prev[i]:
                c[i] = rng_t.integers(0, N); continue
            qq = base * (6 if (i >= 2 and same_sec_prev[i - 1] and c[i - 2] == 0) else 1)
            s = 0 if rng_t.random() < qq else 1 + (pp[i] + kk[i]) % 28
            c[i] = (c[i - 1] + s) % N
    elif plan == 'loi':
        c = simuler(rng_t, loi_s=lambda cp: pl_s if cp == r0 else None)
    elif plan == 'apres':
        c = simuler(rng_t, apres_doublet=np.arange(1, 8))
    elif plan == 'somme':
        # taux ×3 pour les paires internes à un mot dont la somme (avec c_i := c_{i−1}) serait première :
        # on simule d'abord, puis on « force » des doublets aux paires éligibles avec ce poids.
        c = simuler(rng_t, poids=np.full(NP, 1e-9))
        msom = np.bincount(D['mot'], weights=PR[c], minlength=D['mot'].max() + 1)
        s_c = (msom[D['mot'][i2]] - PR[c[i2]] + PR[c[i1]]).astype(int)
        wgt = np.where(INMOT & PREMIER[s_c], 3.0, 1.0)
        pick = rng_t.random(NP) < TAUX * wgt / wgt.mean()
        # forcer le doublet en recopiant c_{i−1} (on modifie la rune i ; effet de bord local négligeable)
        for j in np.where(pick)[0]:
            c[i2[j]] = c[i1[j]]
    res = batterie(c, masque_tout, M=MT, rng=rng_t)
    ok, nautres = resume_temoin(nom, res, cibles)
    temoins.append((nom, ok))
P(f'  bilan témoins positifs : {sum(o for _, o in temoins)}/{len(temoins)} retrouvés après Holm')
P(f'  (temps écoulé {time.time() - T0:.0f} s)')

P('\n== 3. Liber Primus : batterie complète (20 000 tirages nuls)')
res = batterie(c_lp, masque_tout, M=M_PERM, rng=np.random.default_rng(7))
holm, q = corriger(res)
P(f'  {len(res)} tests ; rejets Holm (5 %) : {int(holm.sum())} ; BH q < 0,10 : {int((q < 0.1).sum())}')
order = np.argsort([r[3] for r in res])
P('  -- tests structurés (hors lois Δ rune par rune), triés par p :')
P(f"  {'test':48s} {'obs':>9s} {'nul':>9s} {'p':>9s} {'p_perm':>8s} {'q_BH':>6s}   (p : exacte hypergéométrique pour les effectifs, normale pour les moyennes, permutation pour les χ²)")
for j in order:
    nm = res[j][0]
    if nm.startswith('P(Δ=0|') or nm.startswith('loi Δ|'):
        continue
    P(f"  {nm:48s} {res[j][1]:9.3f} {res[j][2]:9.3f} {res[j][3]:9.2g} {res[j][4]:8.2g} {q[j]:6.2f}{'  HOLM' if holm[j] else ''}")
P('  -- lois de Δc rune par rune : 10 plus petites p (sur 116)')
k_ = 0
for j in order:
    nm = res[j][0]
    if nm.startswith('P(Δ=0|') or nm.startswith('loi Δ|'):
        P(f"  {nm:48s} {res[j][1]:9.1f} {res[j][2]:9.1f} {res[j][3]:9.2g} {q[j]:6.2f}{'  HOLM' if holm[j] else ''}")
        k_ += 1
        if k_ >= 10:
            break
# uniformité des p-valeurs par rune (test global de la famille)
for fam in ['P(Δ=0|prec', 'loi Δ|prec', 'P(Δ=0|suiv', 'loi Δ|suiv']:
    ps = np.array([r[3] for r in res if r[0].startswith(fam)])
    fisher = -2 * np.log(ps).sum()
    P(f'  famille {fam}…) : 29 p, min {ps.min():.3f}, combinaison de Fisher p = {st.chi2.sf(fisher, 58):.3f} '
      f'(approx. ; les p discrètes/MC la rendent conservatrice)')

P('\n== 4. Vérification indépendante : moitié A (1re moitié de chaque section) → moitié B')
mA = MOITIE[i2] == 0
mB = ~mA
resA = batterie(c_lp, mA, M=10000, rng=np.random.default_rng(11))
resB = batterie(c_lp, mB, M=10000, rng=np.random.default_rng(12))
hA, qA = corriger(resA)
P(f'  doublets : A = {int((mA & (c_lp[i2] == c_lp[i1])).sum())}, B = {int((mB & (c_lp[i2] == c_lp[i1])).sum())}')
P(f'  moitié A : rejets Holm {int(hA.sum())}, BH q<0,10 : {int((qA < 0.1).sum())}')
candidats = [j for j in range(len(resA)) if qA[j] < 0.1 or resA[j][3] < 0.01]
candidats += [j for j in range(len(res)) if holm[j] and j not in candidats]
if not candidats:
    P('  aucun candidat dans A (p < 0,01 ou q < 0,10)')
for j in candidats:
    jb = [r[0] for r in resB].index(resA[j][0]) if resA[j][0] in [r[0] for r in resB] else None
    pb = resB[jb][3] if jb is not None else float('nan')
    P(f"  {resA[j][0]:48s} A: obs {resA[j][1]:.3f} nul {resA[j][2]:.3f} p {resA[j][3]:.2g} → B: obs "
      f"{resB[jb][1]:.3f} nul {resB[jb][2]:.3f} p {pb:.2g}  (seuil de reproduction p < {0.05 / max(len(candidats), 1):.3g})")
nrep = sum(1 for j in candidats if [r[3] for r in resB if r[0] == resA[j][0]] and
           [r[3] for r in resB if r[0] == resA[j][0]][0] < 0.05 / max(len(candidats), 1))
P(f'  reproduits dans B (Bonferroni sur les candidats) : {nrep}/{len(candidats)}')

P('  complément (excès nominal de doublets en 1re moitié de section, p = 0,03 non corrigée) : détail par section')
dd = c_lp[i2] == c_lp[i1]
for k_s, name in enumerate(C.UNSOLVED):
    ms = D['sec'][i2] == k_s
    a_, b_ = int((ms & mA & dd).sum()), int((ms & mB & dd).sum())
    P(f'    {name:8s} 1re moitié {a_:3d}  2e moitié {b_:3d}')
for lab, grp in [('sections paires (p0-2, p8-14, p23-26, p33-39, p54-55)', [0, 2, 4, 6, 8]),
                 ('sections impaires (p3-7, p15-22, p27-32, p40-53)', [1, 3, 5, 7])]:
    ms = np.isin(D['sec'][i2], grp)
    a_, b_ = int((ms & mA & dd).sum()), int((ms & mB & dd).sum())
    P(f'    {lab}: {a_} contre {b_}, binomial p = {st.binomtest(a_, a_ + b_, mA[ms].mean()).pvalue:.2f}')

P('\n== 5. Verdict')
P(f'  témoins négatifs : rejets Holm {[a for a, _ in nb_neg_rejets]} (BH {[b for _, b in nb_neg_rejets]})')
P(f'  témoins positifs : {sum(o for _, o in temoins)}/{len(temoins)} retrouvés')
P(f'  Liber Primus : {int(holm.sum())} rejet(s) Holm sur {len(res)} tests ; reproduits sur moitié indépendante : {nrep}')
P(f'  temps total {time.time() - T0:.0f} s')

os.makedirs('resultats', exist_ok=True)
with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'resultats',
                       'e34_doublets_approfondis.txt'), 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(out_lines) + '\n')
