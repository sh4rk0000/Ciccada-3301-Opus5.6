"""E60 — Les doublets marquent-ils les positions d'une lettre RARE de la clé ? Test direct, indépendant de σ, τ.

Idée. E3 : le doublet est autorisé par un « événement de clé indépendant du clair, de probabilité ≈ 1/151 ». Si la clé
est un texte, l'événement le plus simple est « la lettre de clé vaut ℓ » pour une lettre rare ℓ (fréquence ≈ 0,66 %
en runes : entre ᛠ 0,56 % et ᛝ 1,05 % en anglais) : à cette lettre, le chiffreur n'avance pas (c_i = c_{i−1}, rune
nulle insérée). Les lettres rares se regroupent dans un texte (noms propres, mots particuliers), ce qui expliquerait
l'autocorrélation positive des écarts entre doublets successifs (r = +0,38, p = 0,0005, reproduit ici).
Test : la suite des 86 doublets D_i (concaténation des 9 sections, doublet = c_i = c_{i−1} dans une même section)
doit coïncider avec l'indicatrice K_ℓ[o + i] du texte-clé pour un décalage o (corrélation par FFT, tous les o).
  - mode CONTINU : un seul o pour tout le LP (clé continue) ;
  - mode SECTION : chaque section longue (≥ 1 900 runes) a son propre o (tolérant aux sauts entre sections et aux
    erreurs d'édition qui s'accumulent) ; statistique = nombre de doublets alignés au meilleur o, comparé à la loi
    du maximum sous le nul. Version 2 (après le corpus local, où trois « dépassements » venaient de zones de chiffres
    romains, X groupés contre la grappe de doublets des pages 27-32) : l'attendu en chaque décalage utilise la DENSITÉ
    LOCALE de ℓ dans la clé (±250 lettres) au lieu de sa fréquence globale ; p de Poisson, Bonferroni sur les décalages.
Lettres testées : toutes celles de fréquence 0,1 % à 3 % dans le texte (≈ 10 lettres). Correction pour le nombre de
lettres et de textes : seuil fixé d'avance p_sec < 1e-9 dans au moins 2 sections longues avec des o cohérents
(|o_s − o_s'| ≤ 400), ou p_continu < 1e-12.
  python3 -m experiences.e60_doublets_lettre_rare temoin
  python3 -m experiences.e60_doublets_lettre_rare balayer FICHIER_LISTE SORTIE
"""
import os
import sys
import time

import numpy as np
from scipy.stats import poisson

from lp import corpus as C
from lp.gematria import RUNES
from experiences.e43_cle_livre_tolerante import translits
from experiences.e17_cle_livre_regroupee import fetch

RNG = np.random.default_rng(60)
SECS = [np.asarray(s.runes) for s in C.unsolved()]
NAMES = [s.name for s in C.unsolved()]
STARTS = np.cumsum([0] + [s.size for s in SECS[:-1]])
NTOT = int(sum(s.size for s in SECS))
LONGUES = [i for i, s in enumerate(SECS) if s.size >= 1900]
FMIN, FMAX = 0.001, 0.03


def doublets(secs):
    return np.concatenate([np.r_[False, s[1:] == s[:-1]] for s in secs])


D_LP = doublets(SECS)


def corrf(d, x):
    """Σ_i d_i x[o + i] pour o = 0 .. len(x) − len(d) (flottant, par FFT)."""
    n, L = d.size, x.size
    size = 1 << int(np.ceil(np.log2(n + L)))
    m = np.fft.irfft(np.fft.rfft(x.astype(np.float64), size) * np.conj(np.fft.rfft(d.astype(np.float64), size)), size)
    return m[:L - n + 1]


def corr(d, kl):
    """m(o) = Σ_i d_i kl[o + i] (entier)."""
    return np.rint(corrf(d, kl)).astype(np.int64)


HW = 250    # demi-largeur de la densité locale


def densite(kl):
    """Densité locale de la lettre dans la clé (moyenne glissante sur ±HW lettres, plancher = fréquence/4)."""
    cs = np.concatenate([[0], np.cumsum(kl, dtype=np.float64)])
    i = np.arange(kl.size)
    a, b = np.maximum(0, i - HW), np.minimum(kl.size, i + HW + 1)
    lam = (cs[b] - cs[a]) / (b - a)
    return np.maximum(lam, kl.mean() / 4)


def meilleur(d, kl, lam):
    """(m, o, log10 p ajusté) au décalage le plus improbable, l'attendu e(o) = Σ d_i λ(o+i) tenant compte des grappes
    de la lettre dans la clé (chiffres romains, noms propres…), avec correction de Bonferroni sur les L décalages.
    Calcul creux exact (E62) : m(o) = histogramme des différences j − i (j occurrence dans la clé, i doublet) ;
    p évalué seulement aux décalages où m ≥ 2 (ailleurs le p ajusté vaut 0 en log10, bien loin des seuils)."""
    dpos = np.flatnonzero(d)
    L = kl.size - d.size + 1
    if dpos.size == 0 or L <= 0:
        return 0, 0, 0.0
    kpos = np.flatnonzero(kl)
    diff = (kpos[None, :] - dpos[:, None]).ravel()
    diff = diff[(diff >= 0) & (diff < L)]
    m = np.bincount(diff, minlength=L)
    cand = np.flatnonzero(m >= 2)
    if cand.size == 0:
        return int(m.max()), int(np.argmax(m)), 0.0
    e = np.maximum(lam[cand[:, None] + dpos[None, :]].sum(axis=1), 1e-6)
    lp = poisson.logsf(m[cand] - 1, e) / np.log(10)
    j = int(np.argmin(lp))
    return int(m[cand[j]]), int(cand[j]), float(min(0.0, lp[j] + np.log10(L)))


def analyse(D, k):
    """Pour chaque lettre ℓ de fréquence dans [FMIN, FMAX] : (ℓ, f, continu (m, o, log10 p), sections [(m, o, log10 p)])."""
    out = []
    f_all = np.bincount(k, minlength=29) / k.size
    for l in range(29):
        f = f_all[l]
        if not (FMIN <= f <= FMAX):
            continue
        kl = (k == l)
        if kl.size < NTOT + 10:
            continue
        lam = densite(kl)
        cont = meilleur(D, kl, lam)
        secs = []
        for i in LONGUES:
            d = D[STARTS[i]:STARTS[i] + SECS[i].size]
            mm, oo, pp = meilleur(d, kl, lam)
            secs.append((mm, oo - int(STARTS[i]), pp))
        out.append((l, f, cont, secs))
    return out


def verdict(res, D=None, k=None):
    hits = []
    for l, f, cont, secs in res:
        h = []
        if cont[2] < -12:
            h.append(f'{RUNES[l]} continu m={cont[0]} log10p={cont[2]:.1f}')
        good = [s for s in secs if s[2] < -9]
        for a in range(len(good)):
            for b in range(a + 1, len(good)):
                if abs(good[a][1] - good[b][1]) <= 400:
                    h.append(f'{RUNES[l]} sections cohérentes {good[a]} {good[b]}')
        hits += h
    return [x for x in hits if not x.startswith('(')], [x for x in hits if x.startswith('(')]


def resume(res):
    best = min(res, key=lambda r: min([r[2][2]] + [s[2] for s in r[3]]))
    l, f, cont, secs = best
    bs = min(secs, key=lambda s: s[2])
    return f'meilleure lettre {RUNES[l]} ({100 * f:.2f} %) : continu m={cont[0]} log10p={cont[2]:.1f} ; section m={bs[0]} log10p={bs[2]:.1f}'


def faux_D(k, l, rate=0.002):
    """Doublets d'un faux LP : positions de la lettre l dans la clé (départ aléatoire, erreurs d'édition)."""
    st = int(RNG.integers(1000, k.size - 2 * NTOT))
    seg = []
    pos = st
    while len(seg) < NTOT:
        r = RNG.random()
        if r < rate / 2:
            pos += 1
            continue
        if r < rate:
            seg.append(k[RNG.integers(k.size)])
        seg.append(k[pos])
        pos += 1
    seg = np.array(seg[:NTOT])
    D = seg == l
    for s0 in STARTS:          # pas de doublet en 1re position de section
        D[s0] = False
    return D, st


def temoin():
    em = translits(fetch(2944))['LP']
    t0 = time.time()
    print(f'E60 témoin : clé Emerson ({em.size} lettres) ; LP : {int(D_LP.sum())} doublets', flush=True)
    for l in [RUNES.index('ᛠ'), RUNES.index('ᛡ'), RUNES.index('ᛝ'), RUNES.index('ᚷ')]:
        for rate in (0.0, 0.002, 0.005):
            D, st = faux_D(em, l, rate)
            res = analyse(D, em)
            print(f'  vrai ℓ={RUNES[l]} erreurs {rate:.3f} : {int(D.sum())} doublets ; {resume(res)} ; '
                  f'verdict {"DÉTECTÉ" if verdict(res, D, em)[0] else "raté"}  [{time.time() - t0:.0f} s]', flush=True)
    for r in range(6):
        D = np.zeros(NTOT, bool)
        D[RNG.choice(NTOT, int(D_LP.sum()), replace=False)] = True
        for s0 in STARTS:
            D[s0] = False
        res = analyse(D, em)
        print(f'  bruit {r} : {resume(res)} ; verdict {"FAUX POSITIF" if verdict(res, D, em)[0] else "ok"}', flush=True)
    res = analyse(D_LP, em)
    print(f'  (Emerson contre le vrai LP : {resume(res)} ; verdict {verdict(res, D_LP, em)[0] or "rien"})')


def balayer(liste, sortie):
    files = [l.strip() for l in open(liste, encoding='utf-8') if l.strip()]
    t0 = time.time()
    n_hits = 0
    with open(sortie, 'w', encoding='utf-8') as fh:
        fh.write(f'E60 : {len(files)} textes ; translittérations LP et LATIN26 ; {int(D_LP.sum())} doublets\n')
        for path in files:
            try:
                tr = translits(open(path, encoding='utf-8', errors='ignore').read())
            except Exception as e:
                fh.write(f'{path}\terreur {e}\n')
                continue
            parts, hits, notes = [], [], []
            for t in ('LP', 'LATIN26'):
                k = tr[t].astype(np.int64)
                if k.size < NTOT + 10:
                    continue
                res = analyse(D_LP, k)
                if res:
                    parts.append(f'{t}: {resume(res)}')
                    v, ecartes = verdict(res, D_LP, k)
                    hits += [f'{t} {h}' for h in v]
                    notes += [f'{t} {h}' for h in ecartes]
            flag = ('\t<<< DÉPASSEMENT : ' + ' ; '.join(hits)) if hits else ''
            n_hits += bool(hits)
            flag += ('\t' + ' ; '.join(notes)) if notes else ''
            fh.write(f'{os.path.relpath(path)}\t' + (' | '.join(parts) or 'trop court') + flag + '\n')
            fh.flush()
        fh.write(f'fini en {time.time() - t0:.0f} s ; {n_hits} texte(s) en dépassement\n')


def gutenberg(debut, fin, sortie):
    """E60 seul sur les rangs [debut, fin) du classement d'E25 (livres re-téléchargés poliment, jamais gardés)."""
    from experiences.e25_balayage_gutenberg import catalog, download
    t0, n_hits = time.time(), 0
    with open(sortie, 'a', encoding='utf-8') as fh:
        for rang, (_, gid, title) in enumerate(catalog()[debut:fin], start=debut):
            txt = download(gid)
            if not txt:
                fh.write(f'{rang}\t{gid}\téchec téléchargement\n')
                continue
            tr = translits(txt)
            parts, hits = [], []
            for t in ('LP', 'LATIN26'):
                k = tr[t].astype(np.int64)
                if k.size < NTOT + 10:
                    continue
                res = analyse(D_LP, k)
                if res:
                    parts.append(f'{t}: {resume(res)}')
                    hits += [f'{t} {h}' for h in verdict(res)[0]]
            flag = ('\t<<< DÉPASSEMENT : ' + ' ; '.join(hits)) if hits else ''
            n_hits += bool(hits)
            fh.write(f'{rang}\t{gid}\t' + (' | '.join(parts) or 'trop court') + flag + '\n')
            fh.flush()
        fh.write(f'rangs [{debut}, {fin}) finis en {time.time() - t0:.0f} s ; {n_hits} dépassement(s)\n')


if __name__ == '__main__':
    if sys.argv[1] == 'temoin':
        temoin()
    elif sys.argv[1] == 'gutenberg':
        gutenberg(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        balayer(sys.argv[2], sys.argv[3])
