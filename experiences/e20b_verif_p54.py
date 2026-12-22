"""E20b — Vérification par moitiés des candidats de p54-55 (section trop courte pour la fenêtre suivante).

Au bon alignement, un vrai livre-clé donne un IoC regroupé ≈ 1,7 sur CHACUNE des deux moitiés de la
section ; un pic de bruit vient d'ordinaire d'une moitié. Candidats : tous ceux de p54-55 à z > 6 dans
E17 et E20 (relus dans resultats/), recalculés ici. Contrôle positif : faux chiffré à clé-livre connue.
"""
import os
import re

import numpy as np

from lp import corpus as C
from lp.translit import text_to_indices
from experiences.e17_cle_livre_regroupee import BOOKS as B17, fetch, series, grouped_ioc_at, synthetic, HERE
from experiences.e20_bibliotheque import BOOKS as B20


def halves(c, model, key, o):
    v, valid, m = series(c, model)
    h = valid.size // 2
    va, vb = valid.copy(), valid.copy()
    va[h:] = False
    vb[:h] = False
    return grouped_ioc_at(v, va, m, key, o), grouped_ioc_at(v, vb, m, key, o)


def main():
    books = {**B17, **B20}
    c = np.asarray(C.load('p54-55').runes)
    # contrôle positif
    key = np.array(text_to_indices(fetch(B17['The Mabinogion'])))
    words = C.reference_english_words()
    p = np.array([x for w in words[3000:3100] for x in w][:c.size])
    fake = synthetic(p, key, 5555, 'M2')
    a, b = halves(fake, 'M2', key, 5555)
    print(f'contrôle positif (M2, Mabinogion au décalage 5555) : moitiés {a:.2f} / {b:.2f}')
    cands = []
    for f in ('e17_cle_livre_regroupee.txt', 'e20_bibliotheque.txt'):
        txt = open(os.path.join(HERE, 'resultats', f), encoding='utf-8').read()
        cands += re.findall(r'p54-55 (M[12]) (.+?) o=(\d+) z=([\d.]+) : section trop courte', txt)
    print(f'{len(cands)} candidats de p54-55')
    cache = {}
    for model, book, o, z in cands:
        if book not in cache:
            cache[book] = np.array(text_to_indices(fetch(books[book])))
        a, b = halves(c, model, cache[book], int(o))
        verdict = 'CONFIRMÉ' if min(a, b) > 1.4 else 'non reproduit'
        print(f'  {model} {book:38s} o={int(o):8d} z={float(z):.1f} → moitiés {a:.2f} / {b:.2f} ({verdict})')


if __name__ == '__main__':
    main()


def null_check(reps=6):
    """Même procédure (meilleur alignement sur ~1,5 million de décalages, puis moitiés) appliquée à un
    chiffré ALÉATOIRE de 308 runes : si les moitiés y sont aussi « confirmées », le test n'a aucune puissance."""
    from experiences.e17_cle_livre_regroupee import grouped_scan, zmax
    rng = np.random.default_rng(7)
    key = np.concatenate([np.array(text_to_indices(fetch(B20[b]))) for b in
                          ('Thoreau, Walden', 'Whitman, Leaves of Grass', 'Milton, Paradise Lost')])
    print(f'\n== Contrôle de la procédure sur du bruit ({reps} chiffrés aléatoires de 308 runes, {key.size} décalages)')
    n_conf = 0
    for r in range(reps):
        c = rng.integers(0, 29, 308)
        for model in ('M1', 'M2'):
            v, valid, m = series(c, model)
            z, o = zmax(grouped_scan(v, valid, m, key))
            a, b = halves(c, model, key, o)
            n_conf += min(a, b) > 1.4
            print(f'  bruit #{r} {model} : z max {z:.1f} → moitiés {a:.2f} / {b:.2f}')
    print(f'  « confirmés » sur du bruit pur : {n_conf} / {2 * reps} → le test par moitiés est biaisé par la sélection'
          ' et ne vérifie rien pour p54-55.')


if __name__ == '__main__':
    null_check()
