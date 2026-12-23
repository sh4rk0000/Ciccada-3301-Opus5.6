"""E30 — Ordre de lecture et transposition.

Hypothèse : les runes ne sont pas lues dans l'ordre naturel ; une transposition a lieu avant ou après la
substitution. On teste, section par section, des ordres de lecture plausibles construits sur la géométrie des
pages (fichiers sources/LiberPrayground/pages/*.txt : retour à la ligne = ligne de l'image, ligne vide = page) :
inversé, chaque ligne inversée, boustrophédon, colonnes de la page (4 variantes), lignes de la page dans l'ordre
inverse, pages dans l'ordre inverse, décimation par pas premiers (i·k mod n), transposition en colonnes de
largeur w (w = 2..200), et une carte générale des coïncidences à distance d (d = 1..1500) et entre voisins
géométriques (dessous, diagonales) dans la page.

Idée clé. Dans le modèle en chaîne, le déficit de doublets n'existe qu'entre runes CONSÉCUTIVES DANS L'ORDRE
DE CHIFFREMENT. Si le chiffrement avait suivi un ordre π et que l'on relisait dans l'ordre naturel, une paire
naturelle ne serait consécutive dans π qu'avec une fraction a des paires, et
    P(doublet naturel) = a·r + (1 − a)·q,  r = taux de la chaîne, q ≈ 1/29.
Le taux observé (0,66 %) borne donc a par en dessous, même si r = 0.
Proposition (transposition AVANT substitution). Si le clair est permuté puis chiffré en chaîne dans l'ordre
naturel avec une clé indépendante du clair, la loi du chiffré ne dépend pas de l'ordre du clair : u_i = σ(p_i) + k_i
mod 28 avec k_i uniforme rend u_i uniforme quel que soit p. Aucune statistique du chiffré seul (doublets, Δc,
E7, E12, E14, regroupement E17-E25 qui n'utilisent que la LOI des lettres du clair et non leur ORDRE) ne peut
la voir. Seuls les critères de langue (banc E11, E15, E16, E22) dépendent de l'ordre du clair ; ils supposent
une clé connue. Cette partie de l'hypothèse est donc inaccessible ici ; on le dit plutôt que de tester à vide.

Détecteurs appliqués à chaque ordre principal : taux de doublets (z binomial, p exact), loi de Δc (χ²),
E7 (coïncidences à contexte fixé m = 1..3, avec la correction des doublets rares), E12 (périodes 2..500,
modèles additif et chaîne, z par permutation) et E14 (structure des mots, seulement si l'ordre garde les mots
contigus).

Témoins positifs : chiffre en chaîne appliqué dans un ordre transposé π sur de l'anglais disposé dans la
géométrie réelle du LP, puis relu dans l'ordre naturel ; le balayage doit désigner π. Témoins spécifiques
pour E7 (auto-synchronisant m = 2 en boustrophédon), E12 (chaîne de période 211 en colonnes de page) et E14
(chaîne remise à zéro en début de mot, lignes inversées). Témoin négatif : chaîne dans l'ordre naturel.
"""
import random
import sys
import time
from math import gcd

import numpy as np
from scipy import stats as st

from lp import corpus as C
from lp.corpus import Section
from lp.gematria import N, INDEX, SEPARATORS
from experiences.e7_auto_synchronisant import coincidences

T0 = time.time()
rng = np.random.default_rng(30)
prng = random.Random(30)
R_CHAINE = 1 / 151           # taux de doublets autorisé par la chaîne (E3)
PRIMES = [p for p in range(2, 200) if all(p % q for q in range(2, int(p ** .5) + 1))]
LARGEURS = list(range(2, 201))
LAGS = 1500


# ------------------------------------------------------------------ géométrie des pages
def geometrie(name):
    """Pour chaque rune de la section : (page, ligne dans la page, colonne dans la ligne), et le mot."""
    s = C.load(name)
    txt = open(f'{C.PAGES}/{name}.txt', encoding='utf-8').read()
    page = ligne = col = 0
    geo = []
    i = 0
    while i < len(txt):
        ch = txt[i]
        if ch == '\n':
            j = i
            while j < len(txt) and txt[j] == '\n':
                j += 1
            if j - i >= 2:       # ligne vide = changement de page
                page += 1
                ligne = 0
            else:
                ligne += 1
            col = 0
            i = j
            continue
        if ch in INDEX:
            geo.append((page, ligne, col))
            col += 1
        i += 1
    geo = np.array(geo)
    assert len(geo) == len(s), (name, len(geo), len(s))
    # renumérote les lignes contiguës (une ligne vide de fin de fichier ne crée pas de page vide)
    return s, geo


def ordres_principaux(geo):
    """Ordres de lecture géométriques : dict nom -> (permutation, garde_les_mots)."""
    n = len(geo)
    pg, li, co = geo[:, 0], geo[:, 1], geo[:, 2]
    nat = np.arange(n)
    o = {'naturel': (nat, True), 'inversé': (nat[::-1], True)}
    o['lignes inversées'] = (np.lexsort((-co, li, pg)), True)
    o['boustrophédon'] = (np.lexsort((np.where(li % 2 == 1, -co, co), li, pg)), True)
    o['boustrophédon (paires)'] = (np.lexsort((np.where(li % 2 == 0, -co, co), li, pg)), True)
    o['colonnes ↓ gauche→droite'] = (np.lexsort((li, co, pg)), False)
    o['colonnes ↑ gauche→droite'] = (np.lexsort((-li, co, pg)), False)
    # colonnes depuis la droite : on aligne les lignes à droite (colonne comptée depuis la fin de ligne)
    long_ligne = {}
    for p, l, c in geo:
        long_ligne[(p, l)] = max(long_ligne.get((p, l), 0), c + 1)
    cod = np.array([long_ligne[(p, l)] - 1 - c for p, l, c in geo])
    o['colonnes ↓ droite→gauche'] = (np.lexsort((li, cod, pg)), False)
    o['colonnes serpent'] = (np.lexsort((np.where(co % 2 == 1, -li, li), co, pg)), False)
    o['lignes de page inversées'] = (np.lexsort((co, -li, pg)), True)
    o['pages inversées'] = (np.lexsort((co, li, -pg)), True)
    return o


def ordres_famille(n):
    """Décimations i·k mod n (k premier, gcd(k, n) = 1) et transpositions en colonnes de largeur w."""
    o = {}
    for k in PRIMES:
        if gcd(k, n) == 1 and k < n:
            o[f'pas {k}'] = (np.arange(n) * k) % n
    for w in LARGEURS:
        if w < n // 2:
            o[f'largeur {w}'] = np.concatenate([np.arange(j, n, w) for j in range(w)])
    return o


# ------------------------------------------------------------------ détecteurs
def doublets(c):
    return int((c[1:] == c[:-1]).sum()), c.size - 1


def q_hasard(c):
    """Probabilité que deux positions distinctes portent la même rune (estimateur sans biais de Σ f²)."""
    cnt = np.bincount(c, minlength=N).astype(float)
    return float((cnt * (cnt - 1)).sum() / (c.size * (c.size - 1)))


def p_bas(k, n, q):
    return float(st.binom.cdf(k, n, q))


def chi2_delta(c):
    d = np.diff(c) % N
    d = d[d != 0]
    cnt = np.bincount(d, minlength=N)[1:]
    return float(st.chisquare(cnt).pvalue)


def col_ioc(x, valid, P, m):
    idx = (np.arange(x.size) % P) * m + x
    cnt = np.bincount(idx[valid], minlength=P * m).reshape(P, m).astype(float)
    nn = cnt.sum(axis=1)
    pairs = (nn * (nn - 1)).sum()
    return m * (cnt * (cnt - 1)).sum() / pairs


def e12(c, Pmax=500, nperm=20):
    """Meilleure période (z par permutation) pour les modèles additif (c) et chaîne (u = Δc − 1 mod 28)."""
    d = np.diff(c) % N
    u = np.concatenate([[0], (d - 1) % 28])
    vu = np.concatenate([[False], d != 0])
    res = {}
    for nom, x, v, m in (('additif', c, np.ones(c.size, bool), N), ('chaîne', u, vu, 28)):
        Ps = np.arange(2, Pmax + 1)
        obs = np.array([col_ioc(x, v, P, m) for P in Ps])
        null = []
        for _ in range(nperm):
            pm = rng.permutation(x.size)
            null.append([col_ioc(x[pm], v[pm], P, m) for P in Ps])
        null = np.array(null)
        z = (obs - null.mean(0)) / null.std(0)
        k = int(np.argmax(z))
        res[nom] = (int(Ps[k]), float(z[k]))
    return res


def e14(secs):
    """χ² de contingence : c selon la position dans le mot, Δc selon frontière de mot."""
    cp, cv, db, dv = [], [], [], []
    for s in secs:
        r = s.runes
        for i in range(len(r)):
            cp.append(min(s.pos[i], 3))
            cv.append(r[i])
            if i:
                db.append(int(s.pos[i] == 0))
                dv.append((r[i] - r[i - 1]) % N)
    out = []
    for cats, vals in ((cp, cv), (db, dv)):
        cats, vals = np.asarray(cats), np.asarray(vals)
        tab = np.array([np.bincount(vals[cats == k], minlength=N) for k in sorted(set(cats.tolist()))])
        tab = tab[:, tab.sum(0) > 0]
        out.append(float(st.chi2_contingency(tab)[1]))
    return out


def reordonner(sec, perm, mots):
    """Section relue dans l'ordre perm ; si l'ordre garde les mots contigus, on recalcule pos/wlen."""
    s = Section(sec.name)
    s.runes = [sec.runes[i] for i in perm]
    if mots:
        wid = [sec.word_id[i] for i in perm]
        pos, k = [], 0
        for t in range(len(wid)):
            k = k + 1 if t and wid[t] == wid[t - 1] else 0
            pos.append(k)
        s.pos = pos
        # longueur du mot dans le nouvel ordre (morceau contigu)
        wl, t = [0] * len(wid), 0
        while t < len(wid):
            u = t
            while u + 1 < len(wid) and wid[u + 1] == wid[t]:
                u += 1
            for v in range(t, u + 1):
                wl[v] = u - t + 1
            t = u + 1
        s.wlen = wl
    else:
        s.pos = [0] * len(perm)
        s.wlen = [1] * len(perm)
    return s


# ------------------------------------------------------------------ cartes de coïncidences
def carte_lags(secs, D=LAGS):
    """Coïncidences c_i = c_{i+d} à l'intérieur des sections, d = 1..D : z par rapport à Σ f²."""
    obs = np.zeros(D + 1)
    tot = np.zeros(D + 1)
    exp = np.zeros(D + 1)
    for c in secs:
        q = q_hasard(c)
        for d in range(1, min(D, c.size - 1) + 1):
            k = int((c[d:] == c[:-d]).sum())
            obs[d] += k
            tot[d] += c.size - d
            exp[d] += (c.size - d) * q
    z = (obs[1:] - exp[1:]) / np.sqrt(exp[1:] * (1 - exp[1:] / np.maximum(tot[1:], 1)))
    return obs[1:], exp[1:], z


def voisins(secs_geo):
    """Coïncidences entre voisins géométriques de la page (même page) et à travers les retours à la ligne."""
    rel = {'dessous (même colonne)': (1, 0), 'diagonale ↘': (1, 1), 'diagonale ↙': (1, -1),
           'deux lignes dessous': (2, 0)}
    out = {k: [0, 0.0, 0] for k in rel}
    out['retour à la ligne (fin→début)'] = [0, 0.0, 0]
    out['changement de page'] = [0, 0.0, 0]
    for c, geo in secs_geo:
        q = q_hasard(c)
        where = {tuple(g): i for i, g in enumerate(geo)}
        for k, (dl, dc) in rel.items():
            for i, (p, l, co) in enumerate(geo):
                j = where.get((p, l + dl, co + dc))
                if j is not None:
                    out[k][0] += int(c[i] == c[j])
                    out[k][1] += q
                    out[k][2] += 1
        for i in range(1, len(geo)):
            if geo[i, 0] != geo[i - 1, 0]:
                key = 'changement de page'
            elif geo[i, 1] != geo[i - 1, 1]:
                key = 'retour à la ligne (fin→début)'
            else:
                continue
            out[key][0] += int(c[i] == c[i - 1])
            out[key][1] += q
            out[key][2] += 1
    return out


# ------------------------------------------------------------------ faux chiffrés
def anglais(n):
    words = C.reference_english_words()
    st0 = prng.randrange(len(words) - n)
    flat = [x for w in words[st0:st0 + n] for x in w]
    return np.array(flat[:n])


TABLE_AUTOSYNC = {}   # table secrète commune à toutes les sections pour le témoin auto-synchronisant


def chaine_dans_ordre(p, perm, periode=None, reset_mots=None, autosync=None):
    """Chiffre p (ordre naturel) en suivant l'ordre de chiffrement perm ; renvoie c en ordre naturel.
    chaîne : c_t = c_{t-1} + s_t, s_t = 1 + (σ(p) + k_t mod 28), sauf (1/151) s_t = 0.
    periode : clé de période donnée (dans l'ordre de chiffrement) ; reset_mots : masque « début de mot »
    (dans l'ordre de chiffrement) où la clé vaut 7 ; autosync : m, chiffre c_t = table[c_{t-m..t-1}][p_t]."""
    n = p.size
    sigma = rng.permutation(N) % 28
    key = rng.integers(0, 28, periode if periode else n)
    out = np.zeros(n, int)
    prev = int(rng.integers(N))
    hist = [int(rng.integers(N)) for _ in range(3)]
    table = TABLE_AUTOSYNC
    for t, pos in enumerate(perm):
        x = int(p[pos])
        if autosync:
            ctx = tuple(hist[-autosync:])
            if ctx not in table:
                table[ctx] = rng.permutation(N)
            c = int(table[ctx][x])
            hist.append(c)
        else:
            k = key[t % len(key)]
            if reset_mots is not None and reset_mots[t]:
                k = 7
            s = 0 if rng.random() < R_CHAINE else 1 + (sigma[x] + k) % 28
            c = (prev + s) % N
        out[pos] = c
        prev = c
    return out


# ------------------------------------------------------------------ balayage
def balayage_doublets(secs, geos, titre, verbose=True):
    """Doublets dans chaque ordre (principaux + familles), agrégés sur les sections. Renvoie le classement."""
    lignes = []
    noms_p = list(ordres_principaux(geos[0]).keys())
    agg = {}
    for c, geo in zip(secs, geos):
        q = q_hasard(c)
        for nom, (perm, _) in ordres_principaux(geo).items():
            k, n = doublets(c[perm])
            a = agg.setdefault(nom, [0, 0, 0.0])
            a[0] += k; a[1] += n; a[2] += n * q
        for nom, perm in ordres_famille(c.size).items():
            k, n = doublets(c[perm])
            a = agg.setdefault(nom, [0, 0, 0.0])
            a[0] += k; a[1] += n; a[2] += n * q
    for nom, (k, n, e) in agg.items():
        z = (k - e) / np.sqrt(e * (1 - e / n))
        pv = float(st.poisson.cdf(k, e))
        lignes.append((z, nom, k, n, e, pv))
    lignes.sort()
    if verbose:
        print(f'\n--- {titre} : doublets selon l\'ordre de lecture ({len(lignes)} ordres, agrégé sur les sections)')
        print(f'  {"ordre":28s} {"doublets":>8s} {"paires":>7s} {"attendu":>8s} {"z":>7s} {"p (bas)":>9s}')
        for nom in noms_p:
            z, _, k, n, e, pv = next(l for l in lignes if l[1] == nom)
            print(f'  {nom:28s} {k:8d} {n:7d} {e:8.1f} {z:+7.1f} {pv:9.2g}')
        autres = [l for l in lignes if l[1] not in noms_p]
        print('  5 ordres de famille au plus faible taux (pas premiers, largeurs) :')
        for z, nom, k, n, e, pv in autres[:5]:
            print(f'  {nom:28s} {k:8d} {n:7d} {e:8.1f} {z:+7.1f} {pv:9.2g}')
    return lignes


def detecteurs(secs_obj, geos, titre, ordres=None, e12_on=True):
    print(f'\n--- {titre} : détecteurs par ordre (E7 m=1..3, E12 P≤500, E14 si mots contigus, Δc)')
    print(f'  {"ordre":28s} {"E7 z m=1":>8s} {"m=2":>6s} {"m=3":>6s} | {"E12 additif":>14s} {"E12 chaîne":>14s}'
          f' | {"E14 p(c|pos)":>11s} {"p(Δc|fr.)":>9s} | {"Δc p":>6s}')
    noms = ordres or list(ordres_principaux(geos[0]).keys())
    res = {}
    for nom in noms:
        rs = []
        mots = True
        for s, geo in zip(secs_obj, geos):
            perm, m = ordres_principaux(geo)[nom]
            mots = mots and m
            rs.append(reordonner(s, perm, m))
        zs = [coincidences(rs, m)[3] for m in (1, 2, 3)]
        flux = np.concatenate([np.asarray(r.runes) for r in rs])
        if e12_on:
            r12 = e12(flux)
            t12 = f'P={r12["additif"][0]:3d} z={r12["additif"][1]:+4.1f}  P={r12["chaîne"][0]:3d} z={r12["chaîne"][1]:+4.1f}'
        else:
            r12, t12 = None, f'{"—":>14s} {"—":>14s}'
        p14 = e14(rs) if mots else [float('nan')] * 2
        pd = chi2_delta(flux)
        res[nom] = (zs, r12, p14, pd)
        print(f'  {nom:28s} {zs[0]:+8.1f} {zs[1]:+6.1f} {zs[2]:+6.1f} | {t12} |'
              f' {p14[0]:11.2g} {p14[1]:9.2g} | {pd:6.2f}')
        sys.stdout.flush()
    return res


def jonctions(cs, geos, titre):
    """Doublets sur les paires d'un ordre absentes de l'ordre naturel, et sur les paires naturelles qu'il perd."""
    print(f'  {titre}')
    print(f'  {"ordre":28s} {"jonctions : doublets/attendus/paires":>38s} {"paires naturelles perdues : idem":>36s}')
    for nom in ['inversé', 'lignes inversées', 'boustrophédon', 'boustrophédon (paires)', 'lignes de page inversées',
                'pages inversées']:
        jo = je = jn = po = pe = pn = 0
        for c, geo in zip(cs, geos):
            q = q_hasard(c)
            perm = ordres_principaux(geo)[nom][0]
            adj_nat = {(i, i + 1) for i in range(c.size - 1)}
            adj_o = {tuple(sorted((int(perm[t]), int(perm[t + 1])))) for t in range(c.size - 1)}
            for a, b in adj_o - adj_nat:
                jo += int(c[a] == c[b]); je += q; jn += 1
            for a, b in adj_nat - adj_o:
                po += int(c[a] == c[b]); pe += q; pn += 1
        print(f'  {nom:28s} {jo:12d} / {je:6.1f} / {jn:5d} (p bas={st.poisson.cdf(jo, je) if jn else 1:.2g})'
              f'   {po:6d} / {pe:6.1f} / {pn:5d} (p bas={st.poisson.cdf(po, pe) if pn else 1:.2g})')


# ------------------------------------------------------------------ programme principal
def main():
    print('E30 — Ordre de lecture et transposition')
    print('=' * 72)
    data = [geometrie(n) for n in C.UNSOLVED]
    secs_obj = [s for s, _ in data]
    geos = [g for _, g in data]
    cs = [np.asarray(s.runes) for s in secs_obj]
    print('Géométrie lue : ' + ', '.join(f'{s.name} {len(s)} runes / {g[:, 0].max() + 1} pages / '
                                         f'{len(set(map(tuple, g[:, :2])))} lignes' for s, g in data))

    # ---------- 1. témoins positifs du balayage des doublets
    print('\n' + '=' * 72)
    print('1. TÉMOINS : chaîne chiffrée dans l\'ordre π, relue dans l\'ordre naturel (anglais, géométrie réelle du LP)')
    temoins = ['naturel', 'boustrophédon', 'lignes inversées', 'colonnes ↓ gauche→droite', 'colonnes serpent',
               'pas 17', 'largeur 37', 'pages inversées']
    bilan = []
    for vrai in temoins:
        fx = []
        for c, geo in zip(cs, geos):
            p = anglais(c.size)
            if vrai in ordres_principaux(geo):
                perm = ordres_principaux(geo)[vrai][0]
            else:
                perm = ordres_famille(c.size)[vrai]
            fx.append(chaine_dans_ordre(p, perm))
        lig = balayage_doublets(fx, geos, f'témoin π = {vrai}', verbose=(vrai in ('naturel', 'colonnes ↓ gauche→droite')))
        nat = next(l for l in lig if l[1] == 'naturel')
        top = lig[0]
        ex = [l[1] for l in lig if l[0] <= top[0] + 2.0]
        ok = vrai in ex
        bilan.append((vrai, nat[0], top[1], top[0], ok, len(ex)))
    print('\n  Récapitulatif des témoins :')
    print(f'  {"ordre de chiffrement π":26s} {"z doublets naturel":>18s} {"ordre le plus creux":>26s} {"z":>7s}  retrouvé ?')
    for vrai, zn, tn, tz, ok, nex in bilan:
        print(f'  {vrai:26s} {zn:+18.1f} {tn:>26s} {tz:+7.1f}  {"OUI" if ok else "NON"}'
              f' ({nex} ordre(s) à moins de 2 σ du meilleur)')
    print('  NB : naturel/inversé, et pages inversées/naturel, ont les mêmes paires consécutives (à quelques frontières')
    print('  près) : le taux de doublets ne peut pas les départager ; c\'est une limite de principe, pas du détecteur.')

    # ---------- 2. le vrai Liber Primus
    print('\n' + '=' * 72)
    print('2. LIBER PRIMUS : doublets selon l\'ordre de lecture')
    lig = balayage_doublets(cs, geos, 'LIBER PRIMUS')
    M = len(lig)
    print(f'  Seuil de Bonferroni (0,05 / {M} ordres) : p < {0.05 / M:.1e}')
    sig = [l for l in lig if l[5] < 0.05 / M]
    print('  Ordres au déficit significatif : ' + ', '.join(f'{l[1]} (z={l[0]:+.1f})' for l in sig))

    # section par section (l'ordre pourrait changer d'une section à l'autre)
    print('\n  Section par section : ordre le plus creux hors ordres équivalents au naturel')
    equiv = {'naturel', 'inversé', 'pages inversées', 'lignes de page inversées'}
    ntests = 0
    for c, geo, s in zip(cs, geos, secs_obj):
        q = q_hasard(c)
        rows = []
        allo = {k: v[0] for k, v in ordres_principaux(geo).items()}
        allo.update(ordres_famille(c.size))
        for nom, perm in allo.items():
            k, n = doublets(c[perm])
            rows.append((p_bas(k, n, q), nom, k, n * q))
        ntests += len(rows)
        rows.sort()
        best = next(r for r in rows if r[1] not in equiv)
        natr = next(r for r in rows if r[1] == 'naturel')
        print(f'  {s.name:7s} naturel : {natr[2]:3d} doublets / {natr[3]:5.1f} attendus (p={natr[0]:.1e}) ;'
              f' meilleur autre : {best[1]:24s} {best[2]:3d} / {best[3]:5.1f} (p={best[0]:.2g})')
    print(f'  ({ntests} tests section × ordre ; seuil de Bonferroni p < {0.05 / ntests:.1e})')

    # niveau de bruit du balayage : meilleur ordre « non équivalent » sur des chaînes simulées dans l'ordre naturel
    print('\n  Bruit du balayage (20 chaînes simulées dans l\'ordre naturel, même géométrie) : z du meilleur ordre')
    print('  hors ordres qui gardent les paires naturelles (naturel, inversé, lignes, boustrophédons, pages)')
    garde = {'naturel', 'inversé', 'lignes inversées', 'boustrophédon', 'boustrophédon (paires)',
             'lignes de page inversées', 'pages inversées'}
    zmins = []
    for _ in range(20):
        fx = [chaine_dans_ordre(anglais(c.size), np.arange(c.size)) for c in cs]
        lg = balayage_doublets(fx, geos, '', verbose=False)
        zmins.append(next(l[0] for l in lg if l[1] not in garde))
    zlp = next(l[0] for l in lig if l[1] not in garde)
    zmins = np.array(zmins)
    print(f'  simulations : z min médian {np.median(zmins):+.2f}, intervalle [{zmins.min():+.2f}, {zmins.max():+.2f}] ;'
          f' LIBER PRIMUS : {zlp:+.2f} (fraction des simulations au moins aussi extrêmes : {(zmins <= zlp).mean():.2f})')

    # ---------- 2b. paires de jonction : le test qui départage les ordres qui gardent presque toutes les paires
    print('\n  Paires de jonction : doublets sur les paires consécutives d\'un ordre qui NE sont PAS consécutives dans')
    print('  l\'ordre naturel (ex. fin de ligne → fin de ligne suivante en boustrophédon). Si cet ordre était l\'ordre de')
    print('  chiffrement, ces paires seraient creuses (≈ 1/151) ; et les paires naturelles perdues (retours à la ligne)')
    print('  seraient au taux du hasard (≈ 1/29).')
    fx = [chaine_dans_ordre(anglais(c.size), ordres_principaux(g)['boustrophédon'][0]) for c, g in zip(cs, geos)]
    jonctions(fx, geos, 'témoin positif : chaîne chiffrée en boustrophédon, relue naturellement')
    jonctions(cs, geos, 'LIBER PRIMUS')

    # ---------- 3. borne sur la fraction d'adjacences conservées
    print('\n' + '=' * 72)
    print('3. Quelle fraction a des paires naturelles est consécutive dans l\'ordre de chiffrement ?')
    k = sum(doublets(c)[0] for c in cs)
    n = sum(doublets(c)[1] for c in cs)
    q = np.mean([q_hasard(c) for c in cs])
    kmax = st.poisson.ppf(0.975, k)
    for r in (0.0, R_CHAINE / 2):
        a_hat = (q - k / n) / (q - r)
        a_low = (q - kmax / n) / (q - r)
        print(f'  si la chaîne donne r = {r:.4f} : a = {a_hat:.3f} (borne inférieure à 97,5 % : {a_low:.3f})')

    # ---------- 4. carte des coïncidences à distance d et voisins géométriques
    print('\n' + '=' * 72)
    print(f'4. Carte des coïncidences c_i = c_(i+d), d = 1..{LAGS} (couvre toutes les transpositions en colonnes et')
    print('   décimations : sous un chiffrement en chaîne dans l\'ordre π, le déficit apparaît à la distance des voisins de π)')
    # témoin : chaîne en largeur 37 → déficit attendu à d = 37
    fx = [chaine_dans_ordre(anglais(c.size), ordres_famille(c.size)['largeur 37']) for c in cs]
    _, _, zt = carte_lags(fx)
    o = np.argsort(zt)[:3]
    print('  témoin (chaîne en colonnes de largeur 37) : distances les plus creuses ' +
          ', '.join(f'd={i + 1} (z={zt[i]:+.1f})' for i in o))
    obs, exp, z = carte_lags(cs)
    o = np.argsort(z)[:6]
    print('  LIBER PRIMUS : distances les plus creuses ' + ', '.join(f'd={i + 1} (z={z[i]:+.1f})' for i in o))
    o = np.argsort(-z)[:3]
    print('                 distances les plus riches ' + ', '.join(f'd={i + 1} (z={z[i]:+.1f})' for i in o))
    zsim = []
    for _ in range(20):
        fx = [chaine_dans_ordre(anglais(c.size), np.arange(c.size)) for c in cs]
        zsim.append(carte_lags(fx)[2][1:].min())
    zsim = np.array(zsim)
    print(f'  bruit (20 chaînes naturelles simulées) : z min sur d ≥ 2 médian {np.median(zsim):+.2f},'
          f' intervalle [{zsim.min():+.2f}, {zsim.max():+.2f}]')
    zz = z[1:]
    print(f'  d ≥ 2 : z moyen {zz.mean():+.2f}, écart-type {zz.std():.2f}, min {zz.min():+.1f}, max {zz.max():+.1f}'
          f' (seuil de Bonferroni bilatéral pour {LAGS} distances : |z| > {st.norm.isf(0.025 / LAGS):.1f})')
    print('\n  Voisins géométriques dans la page')
    fx_col = [chaine_dans_ordre(anglais(c.size), ordres_principaux(g)['colonnes ↓ gauche→droite'][0])
              for c, g in zip(cs, geos)]
    for titre, src in (('témoin (chaîne en colonnes ↓)', fx_col), ('LIBER PRIMUS', cs)):
        print(f'  {titre}')
        for kk, (o_, e_, n_) in voisins(list(zip(src, geos))).items():
            zv = (o_ - e_) / np.sqrt(e_) if e_ else float('nan')
            print(f'    {kk:30s} {o_:4d} coïncidences / {e_:6.1f} attendues sur {n_:5d} paires, z = {zv:+5.1f},'
                  f' p(bas) = {st.poisson.cdf(o_, e_):.2g}')

    # ---------- 5. détecteurs E7, E12, E14 dans chaque ordre
    print('\n' + '=' * 72)
    print('5. Détecteurs E7 / E12 / E14 dans chaque ordre principal')
    # témoins spécifiques, construits dans la géométrie réelle
    print('\n  Témoins spécifiques (anglais, géométrie du LP, chiffré dans l\'ordre π puis relu dans l\'ordre naturel)')
    # E7 : auto-synchronisant m = 2 en boustrophédon
    fake = []
    for s, c, g in zip(secs_obj, cs, geos):
        perm = ordres_principaux(g)['boustrophédon'][0]
        f = Section(s.name); f.runes = list(chaine_dans_ordre(anglais(c.size), perm, autosync=2))
        f.word_id, f.pos, f.wlen = s.word_id, s.pos, s.wlen
        fake.append(f)
    detecteurs(fake, geos, 'témoin E7 : auto-synchronisant m = 2 chiffré en boustrophédon',
               ordres=['naturel', 'boustrophédon', 'lignes inversées'], e12_on=False)
    # E12 : chaîne de période 211 en colonnes de page
    fake = []
    for s, c, g in zip(secs_obj, cs, geos):
        perm = ordres_principaux(g)['colonnes ↓ gauche→droite'][0]
        f = Section(s.name); f.runes = list(chaine_dans_ordre(anglais(c.size), perm, periode=211))
        f.word_id, f.pos, f.wlen = s.word_id, s.pos, s.wlen
        fake.append(f)
    # (la clé de période 211 redémarre à chaque section : le flux concaténé garde la période si on ne mélange pas)
    detecteurs(fake, geos, 'témoin E12 : chaîne de période 211 chiffrée en colonnes de page',
               ordres=['naturel', 'colonnes ↓ gauche→droite'])
    # E14 : chaîne remise à 7 au début de chaque mot, lignes inversées
    fake = []
    for s, c, g in zip(secs_obj, cs, geos):
        perm = ordres_principaux(g)['lignes inversées'][0]
        rs = reordonner(s, perm, True)
        debut = np.array([x == 0 for x in rs.pos])
        f = Section(s.name); f.runes = list(chaine_dans_ordre(anglais(c.size), perm, reset_mots=debut))
        f.word_id, f.pos, f.wlen = s.word_id, s.pos, s.wlen
        fake.append(f)
    detecteurs(fake, geos, 'témoin E14 : chaîne remise à zéro en début de mot, chiffrée lignes inversées',
               ordres=['naturel', 'lignes inversées'], e12_on=False)
    # négatif : chaîne uniforme naturelle
    fake = []
    for s, c in zip(secs_obj, cs):
        f = Section(s.name); f.runes = list(chaine_dans_ordre(anglais(c.size), np.arange(c.size)))
        f.word_id, f.pos, f.wlen = s.word_id, s.pos, s.wlen
        fake.append(f)
    detecteurs(fake, geos, 'témoin négatif : chaîne à clé uniforme, ordre naturel')

    print('\n  LIBER PRIMUS')
    res = detecteurs(secs_obj, geos, 'LIBER PRIMUS')
    n_tests = len(res) * (3 + 2 + 2 + 1)
    print(f'  {n_tests} statistiques au total ; seuil de Bonferroni : |z| > {st.norm.isf(0.025 / n_tests):.1f} pour E7,'
          f' p < {0.05 / n_tests:.1e} pour E14 et Δc ; pour E12 (499 périodes × 2 modèles déjà maximisés)')
    print('  le meilleur z du témoin négatif sert de référence.')
    print(f'\nTemps total : {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
