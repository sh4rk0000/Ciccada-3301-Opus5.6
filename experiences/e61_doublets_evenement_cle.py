"""E61 — Généralisation d'E60 : le doublet marque-t-il un ÉVÉNEMENT DE BIGRAMME de la clé ?

E60 testait « doublet ⇔ la lettre de clé vaut ℓ » (négatif sur le corpus local et Gutenberg jusqu'au rang 1 080).
Variantes naturelles du même « événement de clé indépendant du clair » (E3), testées ici de la même façon (corrélation
par FFT de la suite des 86 doublets avec l'indicatrice de l'événement dans le texte-clé, attendu par densité locale
±250 lettres, p de Poisson avec Bonferroni sur les décalages ; LP entier et sections longues séparément) :
  (a) la clé contient le bigramme (a, b) aux positions j−1, j : tous les bigrammes de fréquence 0,1 % à 3 % ;
  (b) la lettre de clé est doublée (k_j = k_{j−1}), toutes lettres confondues, et par lettre (fréquence ≥ 0,1 %).
Seuils inchangés (d'E60) : log10 p_continu < −12, ou deux sections longues à log10 p < −9 avec décalages cohérents
(|Δo| ≤ 400). Le nombre d'événements par livre (≈ 100 à 200) ne pèse que ≈ 2,3 en log10, sous la marge des seuils.
  python3 -m experiences.e61_doublets_evenement_cle temoin
  python3 -m experiences.e61_doublets_evenement_cle balayer LISTE SORTIE
"""
import os
import sys
import time

import numpy as np

import experiences.e60_doublets_lettre_rare as E60
from experiences.e43_cle_livre_tolerante import translits
from experiences.e17_cle_livre_regroupee import fetch
from lp.gematria import RUNES

RNG = np.random.default_rng(61)
NTOT, D_LP, LONGUES, STARTS, SECS = E60.NTOT, E60.D_LP, E60.LONGUES, E60.STARTS, E60.SECS
FMIN, FMAX = 0.001, 0.03


def evenements(k):
    """Liste (nom, indicatrice booléenne alignée sur k : vrai en j si l'événement se termine en j)."""
    out = []
    prev = np.r_[-1, k[:-1]]
    big = prev * 29 + k
    big[0] = -1
    cnt = np.bincount(big[1:], minlength=29 * 29) / (k.size - 1)
    for b in np.where((cnt >= FMIN) & (cnt <= FMAX))[0]:
        a, c = divmod(int(b), 29)
        out.append((f'bigramme {RUNES[a]}{RUNES[c]}', big == b))
    dbl = (k == prev)
    if FMIN <= dbl.mean() <= 0.2:
        out.append(('lettre doublée (toutes)', dbl))
    for l in range(29):
        e = dbl & (k == l)
        if e.mean() >= FMIN:
            out.append((f'lettre doublée {RUNES[l]}', e))
    return out


def analyse(D, k):
    res = []
    for nom, ind in evenements(k):
        lam = E60.densite(ind)
        cont = E60.meilleur(D, ind, lam)
        secs = []
        for i in LONGUES:
            d = D[STARTS[i]:STARTS[i] + SECS[i].size]
            m, o, p = E60.meilleur(d, ind, lam)
            secs.append((m, o - int(STARTS[i]), p))
        res.append((nom, float(ind.mean()), cont, secs))
    return res


def verdict(res):
    hits = []
    for nom, f, cont, secs in res:
        if cont[2] < -12:
            hits.append(f'{nom} continu m={cont[0]} log10p={cont[2]:.1f}')
        good = [s for s in secs if s[2] < -9]
        for a in range(len(good)):
            for b in range(a + 1, len(good)):
                if abs(good[a][1] - good[b][1]) <= 400:
                    hits.append(f'{nom} sections cohérentes {good[a]} {good[b]}')
    return hits


def resume(res):
    nom, f, cont, secs = min(res, key=lambda r: min([r[2][2]] + [s[2] for s in r[3]]))
    bs = min(secs, key=lambda s: s[2])
    return (f'{len(res)} évén. ; meilleur {nom} ({100 * f:.2f} %) : continu m={cont[0]} log10p={cont[2]:.1f} ; '
            f'section m={bs[0]} log10p={bs[2]:.1f}')


def faux_D(k, ind, rate=0.002):
    st = int(RNG.integers(1000, k.size - 2 * NTOT))
    seg, pos = [], st
    while len(seg) < NTOT:
        r = RNG.random()
        if r < rate / 2:
            pos += 1
            continue
        if r < rate:
            seg.append(False)
        seg.append(bool(ind[pos]))
        pos += 1
    D = np.array(seg[:NTOT])
    D[STARTS] = False
    return D


def temoin():
    em = translits(fetch(2944))['LP'].astype(np.int64)
    ev = dict(evenements(em))
    print(f'E61 témoin : Emerson, {len(ev)} événements testés par livre', flush=True)
    t0 = time.time()
    choix = sorted(ev, key=lambda n: abs(ev[n].mean() - 0.0066))[:3] + ['lettre doublée (toutes)']
    for nom in choix:
        for rate in (0.0, 0.002):
            D = faux_D(em, ev[nom], rate)
            res = analyse(D, em)
            print(f'  vrai « {nom} » ({100 * ev[nom].mean():.2f} %) erreurs {rate} : {int(D.sum())} doublets ; '
                  f'{resume(res)} ; {"DÉTECTÉ" if verdict(res) else "raté"}  [{time.time() - t0:.0f} s]', flush=True)
    for r in range(4):
        D = np.zeros(NTOT, bool)
        D[RNG.choice(NTOT, int(D_LP.sum()), replace=False)] = True
        D[STARTS] = False
        res = analyse(D, em)
        print(f'  bruit {r} : {resume(res)} ; {"FAUX POSITIF" if verdict(res) else "ok"}', flush=True)
    res = analyse(D_LP, em)
    print(f'  (Emerson contre le vrai LP : {resume(res)} ; {verdict(res) or "rien"})', flush=True)


def balayer(liste, sortie):
    files = [l.strip() for l in open(liste, encoding='utf-8') if l.strip()]
    t0, n_hits = time.time(), 0
    with open(sortie, 'w', encoding='utf-8') as fh:
        fh.write(f'E61 : {len(files)} textes ; LP et LATIN26 ; {int(D_LP.sum())} doublets\n')
        for path in files:
            tr = translits(open(path, encoding='utf-8', errors='ignore').read())
            parts, hits = [], []
            for t in ('LP', 'LATIN26'):
                k = tr[t].astype(np.int64)
                if k.size < NTOT + 10:
                    continue
                res = analyse(D_LP, k)
                if res:
                    parts.append(f'{t}: {resume(res)}')
                    hits += [f'{t} {h}' for h in verdict(res)]
            flag = ('\t<<< DÉPASSEMENT : ' + ' ; '.join(hits)) if hits else ''
            n_hits += bool(hits)
            fh.write(f'{os.path.relpath(path)}\t' + (' | '.join(parts) or 'trop court') + flag + '\n')
            fh.flush()
        fh.write(f'fini en {time.time() - t0:.0f} s ; {n_hits} texte(s) en dépassement\n')


if __name__ == '__main__':
    if sys.argv[1] == 'temoin':
        temoin()
    else:
        balayer(sys.argv[2], sys.argv[3])
