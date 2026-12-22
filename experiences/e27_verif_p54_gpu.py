"""E27 — Second filtre pour les candidats de p54-55 signalés par le balayage GPU (liste « a_verifier »).

p54-55 (308 runes) n'a pas de fenêtre de vérification : le balayage y produit beaucoup de z > 6 par pur hasard
(≈ 25 % des livres). Second filtre : tentative de déchiffrement réel au décalage signalé (méthode E22 :
décalages de groupe par montée sur l'IoC fusionné, puis substitution injective par recuit simulé, modèle de
trigrammes). Repères E22 : témoins (vraie clé) ≈ −1,58 ; surajustement sur un alignement aléatoire ≈ −1,75.
Un candidat n'est retenu que s'il dépasse nettement le surajustement ET produit des mots lisibles.

Usage : python3 -m experiences.e27_verif_p54_gpu GID:DECALAGE:Z [GID:DECALAGE:Z ...]
"""
import sys

import numpy as np

from lp.translit import text_to_indices
from experiences.e17_cle_livre_regroupee import fetch
from experiences.e22_dechiffrement_p54 import attempt, SEC


def main(args):
    c = np.asarray(SEC.runes)
    rng = np.random.default_rng(3301)
    for a in args:
        gid, o, z = a.split(':')
        key = np.array(text_to_indices(fetch(int(gid))))
        ioc, sc, txt = attempt(c, 'M2', key, int(o))
        ioc_r, sc_r, _ = attempt(c, 'M2', key, int(rng.integers(0, key.size - 400)))  # surajustement, même livre
        verdict = 'À EXAMINER' if sc > max(sc_r, -1.75) + 0.1 else 'bruit'
        print(f'#{gid} o={o} z={z} : score LM {sc:.3f} (alignement aléatoire du même livre : {sc_r:.3f}) → {verdict}\n'
              f'      « {txt[:110]}… »', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
