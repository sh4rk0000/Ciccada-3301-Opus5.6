"""Vérification sceptique d'E51 (clé-livre qui repart d'un point quelconque à chaque page).

Ce script NE MODIFIE PAS e51 : il en importe les fonctions et refait, avec une autre graine, les contrôles clés.
  V1. Recomptage indépendant des pages (blocs séparés par une ligne vide, ≥ 60 runes).
  V2. Les Z par page du LP pour Liber AL recalculés avec l'implémentation ORIGINALE d'E17 (grouped_scan, lente) au lieu
      du balayage rapide d'E51 → écart maximal, S1, meilleures pages.
  V3. Témoins positifs NEUFS (graine 777, autres positions du clair) : Liber AL exact σ+τ, Liber AL table F générale
      + 0,5 % indels, Blake 1934 exact σ+τ (petit livre), Mabinogion exact σ+τ (gros livre, aucun témoin dans E51).
  V4. Nul CONDITIONNEL (u du LP permutés dans chaque page, R répétitions) pour les deux livres les plus hauts du LP
      (Mabinogion +0,97, Blake 1934 +0,62) : z du LP contre ce nul, qui garde la composition exacte du LP.
  V5. Normalisation par longueur (piste proposée par E51) : p-valeur empirique par page contre un nul de MÊME longueur
      (Liber AL et Blake 1934, livres courts, R = 40), combinaison de Fisher et min-p corrigé (Bonferroni 58 pages).
      Sert à vérifier que les pages « en tête » (p40-53#9, p54-55#1) ne cachent pas un signal.
Seuils (fixés avant de lancer) : un livre est « signal » si z > 3,32 (Bonferroni 22 tests, α = 0,01) ; pour V5, Fisher
p < 0,01/2 et min-p×58 < 0,01. Un seul processus, mono-fil.

Usage : OMP_NUM_THREADS=1 python3 -m experiences.e51_cle_par_page_verif > resultats/e51_cle_par_page_verif.txt
"""
import os
import re
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.stats import norm, chi2

from lp import corpus as C
from lp.translit import text_to_indices
from experiences import e51_cle_par_page as E
from experiences.e17_cle_livre_regroupee import fetch, grouped_scan, series
from experiences.e18_regroupement_etendu import liber_al

T0 = time.time()
E.RNG = np.random.default_rng(777)      # graine différente de celle d'E51 (5151)
RNG = E.RNG
Z_SEUIL = 3.32


def t():
    return f'[{time.time() - T0:.0f} s]'


def nul_bruit(lv, longueurs, R):
    return np.array([[lv.best(E.page_bruit(n))[0] for n in longueurs] for _ in range(R)])


def permute_u(c):
    """u permutés à l'intérieur de la page, doublets gardés en place (comme N2 d'E51)."""
    c = np.asarray(c)
    d = np.diff(c) % 29
    nz = np.flatnonzero(d != 0)
    d[nz] = d[nz][RNG.permutation(nz.size)]
    return (c[0] + np.concatenate([[0], np.cumsum(d)])) % 29


def rapport(nom, Z, nul, pair):
    a, ap, ai = E.agrege(Z, nul), E.agrege(Z, nul, pair), E.agrege(Z, nul, ~pair)
    print(E.ligne(nom, a, ap, ai), flush=True)
    return a


def main():
    print(__doc__)
    # ---------------- V1
    pages, ecartes = E.pages_lp()
    n_ind = []
    for name in C.UNSOLVED:
        txt = open(os.path.join(C.PAGES, name + '.txt'), encoding='utf-8').read()
        for b in re.split(r'\n\s*\n', txt):
            if b.strip():
                r = C.parse(b).runes
                if len(r) >= 60:
                    n_ind.append(len(r))
    tot_unsolved = sum(len(C.load(n).runes) for n in C.UNSOLVED) if hasattr(C, 'load') else None
    longueurs = [len(r) for _, _, r in pages]
    print(f'V1 pages : E51 {len(pages)} pages / {sum(longueurs)} runes ; recomptage {len(n_ind)} / {sum(n_ind)} ; '
          f'total sections non résolues = {tot_unsolved} ; écartés = {[len(r) for _, _, r in ecartes]}')
    print(f'   (NB : la docstring d\'E51 annonce « 12 896 runes » alors que la sortie donne {sum(longueurs)} ; '
          f'runes réellement scorées (1re de chaque page exclue) = {sum(longueurs) - len(longueurs)})\n')
    P = len(pages)
    pair = np.array([j % 2 == 0 for j in range(P)])
    lp_pages = [np.asarray(r) for _, _, r in pages]
    dmax = max(longueurs)
    words = C.reference_english_words()
    clair = np.array([x for w in words[60000:160000] for x in w])   # autre portion de Guerre et Paix qu'E51

    # ---------------- V2 : Liber AL, implémentation d'origine E17
    keyAL = np.array(text_to_indices(liber_al()))
    lv = E.Livre('AL', keyAL, dmax)
    Zf, Zs, ecart = [], [], 0.0
    for c in lp_pages:
        v, valid, m = series(c, 'M2')
        s1 = lv.scan(v, valid, m)
        s2 = grouped_scan(v, valid, m, keyAL.astype(np.int64))
        ecart = max(ecart, np.abs(s1 - s2).max())
        Zf.append(((s1 - s1.mean()) / s1.std()).max())
        Zs.append(((s2 - s2.mean()) / s2.std()).max())
    Zs = np.array(Zs)
    top = np.argsort(-Zs)[:3]
    print(f'V2 Liber AL sur les 58 pages du LP : écart max rapide/E17 = {ecart:.2e} ; S1(E17) = {Zs.sum():.1f} '
          f'(E51 : 289,5) ; meilleures : ' + ' ; '.join(f'{pages[j][0]}#{pages[j][1]} Z={Zs[j]:.2f}' for j in top)
          + f' {t()}\n', flush=True)

    # ---------------- V3 + V5 (Liber AL)
    print('V3 témoins positifs neufs (graine 777) — chaque témoin testé contre son livre')
    nulAL = nul_bruit(lv, longueurs, 40)
    T, dep = E.faux_lp(longueurs, clair, keyAL, 'sigma_tau', 0.0)
    res = [lv.best(c) for c in T]
    rapport('T3\' Liber AL exact σ+τ', [r[0] for r in res], nulAL[:6], pair)
    print(f'     décalage exact retrouvé : {sum(abs(k - o) == 0 for (z, k), o in zip(res, dep))}/{P}')
    T, dep = E.faux_lp(longueurs, clair, keyAL, 'general', 0.005)
    res = [lv.best(c) for c in T]
    rapport('T4 Liber AL F général +0,5 % indels', [r[0] for r in res], nulAL[:6], pair)
    print(f'     décalage exact retrouvé : {sum(abs(k - o) == 0 for (z, k), o in zip(res, dep))}/{P}')
    rapport('LP contre Liber AL (nul R=40)', Zf, nulAL, pair)

    def v5(nom, Z, nul):
        Z = np.asarray(Z)
        p = np.array([((nul[:, j] >= Z[j]).sum() + 1) / (nul.shape[0] + 1) for j in range(P)])
        F = -2 * np.log(p).sum()
        pf = chi2.sf(F, 2 * P)
        j = int(p.argmin())
        print(f'   V5 {nom} : Fisher p = {pf:.3f} ; min-p = {p[j]:.3f} ({pages[j][0]}#{pages[j][1]}, '
              f'n={longueurs[j]}) → min-p×58 = {min(1, p[j] * P):.2f} ; p p40-53#9 / p54-55#1 = '
              + ' / '.join(f'{p[k]:.2f}' for k in range(P) if (pages[k][0], pages[k][1]) in
                           (('p40-53', 9), ('p54-55', 1))), flush=True)
    v5('Liber AL', Zf, nulAL)
    del lv

    # ---------------- Blake 1934
    key = np.array(text_to_indices(fetch(1934)))
    lv = E.Livre('Blake 1934', key, dmax)
    nulB = nul_bruit(lv, longueurs, 40)
    T, dep = E.faux_lp(longueurs, clair, key, 'sigma_tau', 0.0)
    res = [lv.best(c) for c in T]
    rapport('T5 Blake 1934 exact σ+τ', [r[0] for r in res], nulB[:6], pair)
    print(f'     décalage exact retrouvé : {sum(abs(k - o) == 0 for (z, k), o in zip(res, dep))}/{P}')
    ZB = [lv.best(c)[0] for c in lp_pages]
    rapport('LP contre Blake 1934 (nul bruit R=40)', ZB, nulB, pair)
    v5('Blake 1934', ZB, nulB)
    nulP = np.array([[lv.best(permute_u(c))[0] for c in lp_pages] for _ in range(40)])
    rapport('V4 LP contre Blake 1934 (nul u permutés R=40)', ZB, nulP, pair)
    print(f'   {t()}\n', flush=True)
    del lv

    # ---------------- Mabinogion (gros livre)
    key = np.array(text_to_indices(fetch(5160)))
    lv = E.Livre('Mabinogion', key, dmax)
    print(f'Mabinogion : {key.size} runes {t()}', flush=True)
    nulM = nul_bruit(lv, longueurs, 6)
    T, dep = E.faux_lp(longueurs, clair, key, 'sigma_tau', 0.0)
    res = [lv.best(c) for c in T]
    rapport('T6 Mabinogion exact σ+τ', [r[0] for r in res], nulM, pair)
    print(f'     décalage exact retrouvé : {sum(abs(k - o) == 0 for (z, k), o in zip(res, dep))}/{P} {t()}')
    ZM = [lv.best(c)[0] for c in lp_pages]
    rapport('LP contre Mabinogion (nul bruit R=6)', ZM, nulM, pair)
    nulMP = np.array([[lv.best(permute_u(c))[0] for c in lp_pages] for _ in range(8)])
    rapport('V4 LP contre Mabinogion (nul u permutés R=8)', ZM, nulMP, pair)
    print(f'\nDurée totale {t()}')


if __name__ == '__main__':
    main()
