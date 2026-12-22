"""E14 — Le chiffre « voit-il » les mots ? Homogénéité de c et de Δc selon la position dans le mot.

Sous un masque jetable (ou une chaîne à clé uniforme) qui ignore les séparateurs, la loi de c_i et celle de
Δc_i = c_i − c_{i−1} sont les mêmes partout. Si la clé redémarre, avance ou change de règle à chaque mot
(ou si les premières lettres sont traitées à part), la loi diffère selon :
  - la position dans le mot (0 = première lettre, 1, 2, 3+), la longueur du mot (1, 2, 3, 4+) ;
  - le fait que la paire (c_{i−1}, c_i) chevauche une frontière de mot ou non.
Tests : χ² de contingence (catégorie × valeur). Contrôle positif : chaîne dont la clé est remise à la même
valeur au début de chaque mot (un défaut réaliste de chiffreur) sur de l'anglais réel ; contrôle négatif :
chaîne à clé uniforme.
"""
import random

import numpy as np
from scipy import stats as st

from lp import corpus as C
from lp.corpus import Section
from lp.gematria import N

prng = random.Random(3301)


def table_test(cats, vals, m):
    cats = np.asarray(cats)
    vals = np.asarray(vals)
    keys = sorted(set(cats.tolist()))
    tab = np.array([np.bincount(vals[cats == k], minlength=m) for k in keys])
    tab = tab[:, tab.sum(axis=0) > 0]
    chi2, p, dof, _ = st.chi2_contingency(tab)
    return chi2, dof, p


def features(secs):
    c_pos, c_val, d_pos, d_val, d_bnd, c_len = [], [], [], [], [], []
    for s in secs:
        r = s.runes
        for i in range(len(r)):
            pc = min(s.pos[i], 3)
            c_pos.append(pc)
            c_val.append(r[i])
            c_len.append(min(s.wlen[i], 4))
            if i:
                d_pos.append(pc)
                d_val.append((r[i] - r[i - 1]) % N)
                d_bnd.append(int(s.pos[i] == 0))
    return c_pos, c_val, d_pos, d_val, d_bnd, c_len


def run(title, secs):
    c_pos, c_val, d_pos, d_val, d_bnd, c_len = features(secs)
    print(f'\n--- {title}')
    for label, cats, vals in (('c selon la position dans le mot', c_pos, c_val),
                              ('c selon la longueur du mot', c_len, c_val),
                              ('Δc selon la position dans le mot', d_pos, d_val),
                              ('Δc : frontière de mot ou non', d_bnd, d_val)):
        chi2, dof, p = table_test(cats, vals, N)
        print(f'  {label:36s} χ² = {chi2:7.1f} (ddl {dof:3d}), p = {p:.3g}')


def synthetic(words, reset):
    s = Section('synthétique')
    c = prng.randrange(N)
    for w in words:
        for k, x in enumerate(w):
            key = 7 if (reset and k == 0) else prng.randrange(28)  # clé remise à 7 en début de mot
            c = (c + 1 + (x + key) % 28) % N
            s.runes.append(c)
            s.pos.append(k)
            s.wlen.append(len(w))
    return [s]


def main():
    ref = C.reference_english_words()
    st0 = prng.randrange(len(ref) - 4000)
    words = ref[st0:st0 + 2900]
    run('CONTRÔLE POSITIF : chaîne, clé remise à une valeur fixe au début de chaque mot', synthetic(words, True))
    run('CONTRÔLE NÉGATIF : chaîne à clé uniforme', synthetic(words, False))
    run('LIBER PRIMUS (9 sections non résolues)', C.unsolved())


if __name__ == '__main__':
    main()
