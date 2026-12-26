"""E66 : autoclé sur le clair à LONG lag, la clé courant d'une section à l'autre.

E54 a exclu u_i = σ(p_i) + τ(p_{i−L}) pour L ≲ 1 000, mais en comptant seulement les paires (i, i+L) à l'intérieur
d'une même section. Au-delà de ≈ 1 500, il n'y avait presque plus de paires : la plus longue section fait 3 008 runes.
Si le chiffrement est continu sur tout le livre, ce qui est le cas du modèle d'E52, les paires traversent les
frontières de section et on peut tester L jusqu'à ≈ 10 000.

On garde le même protocole qu'E54 :
  - χ² 28 × 28 de la table des paires (u_i, u_{i+L}) ;
  - deux systèmes, brut (doublets = trous) et compressé (doublets = nulles) ;
  - nul par permutation des u valides à l'intérieur de chaque section ;
  - correction max-T sur tous les (système, L), α = 0,05, N_L ≥ 200.
Le seul changement : les paires peuvent traverser les sections, et L va de 1 à LMAX = 10 000.
La première rune de chaque section reste invalide, car on ignore si la chaîne c_i continue d'une section à l'autre.
Témoins positifs : autoclé L = 1 500, 3 000, 6 000, 9 000, et L = 4 000 mélangée à 50 % avec un flux uniforme.
Témoins négatifs : deux chaînes à clé uniforme.
Le LP n'est chargé qu'après tous les témoins.
  python3 -m experiences.e66_autocle_continue
"""
import time

import numpy as np

import experiences.e54_dependance_distance as E54
from lp import corpus as C

E54.LMAX = 10000
E54.RNG = np.random.default_rng(66)
B_TEMOIN, B_LP = 60, 200


def tableau_continu(us, compresse):
    morceaux = [u[u != E54.INV] if compresse else u for u in us]
    a = np.concatenate(morceaux).astype(np.int32)
    return a, np.zeros(len(a), dtype=np.int32)      # une seule « section » : les paires traversent les frontières


E54.tableau_padde = tableau_continu


def main():
    t0 = time.time()
    print('E66 : autoclé sur le clair, clé continue entre sections, L = 1..10000')
    bilan = []
    for L in (1500, 3000, 6000, 9000):
        r = E54.analyse(E54.u_depuis_c(E54.faux_autocle([L])), B_TEMOIN, f'TÉMOIN : autoclé L = {L}', vrai=L)
        bilan.append((f'autoclé L={L}', r))
        print(f'    [total {time.time() - t0:.0f} s]', flush=True)
    r = E54.analyse(E54.u_depuis_c(E54.faux_autocle([4000], mix=0.5)), B_TEMOIN,
                    'TÉMOIN DUR : autoclé L = 4000 mélangée à 50 %', vrai=4000)
    bilan.append(('mix50 L=4000', r))
    for k in range(2):
        r = E54.analyse(E54.u_depuis_c(E54.faux_autocle([], uniforme=True)), B_TEMOIN, f'TÉMOIN NÉGATIF n° {k + 1}')
        bilan.append((f'négatif {k + 1}', r))
    print('\n================ BILAN DES TÉMOINS')
    for nom, r in bilan:
        print(f"    {nom:16s} z_max = {r['zmax']:7.2f} à L = {r['L']:5d} ({r['sys']}), p_maxT = {r['p']:.4f}", flush=True)

    print('\n================ LIBER PRIMUS')
    lp = [s.runes for s in C.unsolved()]
    us = E54.u_depuis_c(lp)
    r = E54.analyse(us, B_LP, 'LIBER PRIMUS (clé continue)')
    z = r['z']
    ordre = np.argsort(-np.where(np.isfinite(z), z, -np.inf))[:10]
    print('    Dix meilleurs (z, système, L, N_L) :')
    for k in ordre:
        s = ('brut', 'compresse')[k // E54.LMAX]
        L = k % E54.LMAX + 1
        print(f'    z = {z[k]:5.2f}  {s:9s} L = {L:5d}  N = {int(r["N"][k // E54.LMAX][L - 1])}')
    print(f'\n    VERDICT LP : {"SIGNAL" if r["p"] <= E54.ALPHA else "aucun signal"} (p_maxT = {r["p"]:.4f})')
    print(f'Durée totale : {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
