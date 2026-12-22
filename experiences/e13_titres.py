"""E13 — Les titres des sections non résolues se lisent-ils avec un chiffre « historique » ?

Titre = mots avant la première marque de chapitre ⁜. Sur les pages résolues ce sont des formules courtes
(A WARNING, WELCOME, SOME WISDOM, A KOAN, AN INSTRUCTION, AN END, PARABLE), chiffrées avec la méthode de la page.
Pour chaque section non résolue et chacune des 206 hypothèses du banc E11 (clé démarrant au début de la
section), on déchiffre le titre et on regarde si TOUS ses mots sont des mots anglais courants
(mots de Guerre et Paix vus au moins 5 fois, plus le vocabulaire du clair résolu du LP). Modèle nul : la même probabilité pour des runes
aléatoires de même découpage, estimée par Monte-Carlo, ce qui donne le nombre de « succès » attendu par hasard.
Contrôle positif : les titres des pages résolues chiffrées, avec leur vraie méthode, doivent passer.
"""
from collections import Counter

import numpy as np

from lp import corpus as C
from lp.gematria import N, LATIN
from experiences.e11_banc_essai import hypotheses

rng = np.random.default_rng(3301)


def common_words(minc=5):
    """Mots de Guerre et Paix vus au moins `minc` fois, plus tous les mots du clair résolu du Liber Primus
    (l'orthographe propre à Cicada : WARNNG, COAN, BOOC…)."""
    cnt = Counter(tuple(w) for w in C.reference_english_words())
    vocab = {w for w, k in cnt.items() if k >= minc}
    for n in C.SOLVED:
        vocab |= {tuple(w) for w in C.load_plain(n).words}
    return vocab


TITLED = ['p0-2', 'p3-7', 'p23-26', 'p27-32', 'p33-39', 'p54-55']  # sections dont le titre précède un ⁜ proche


def title(sec):
    """Mots du titre : ceux qui précèdent la première marque ⁜ dans le fichier."""
    import os
    with open(os.path.join(C.PAGES, sec.name + '.txt'), encoding='utf-8') as fh:
        txt = fh.read()
    head = txt.split('⁜')[0]
    from lp.corpus import parse
    t = parse(head)
    return t.words, len(t.runes)


def readable(words, vocab):
    return all(tuple(w) in vocab for w in words)


def main():
    vocab = common_words()
    print(f'{len(vocab)} mots dans le vocabulaire')
    print('\n== Contrôle positif : titres des pages résolues, avec leur vraie méthode')
    for n in ['0_warning', '0_welcome', '0_koan_1', 'jpg107-167', 'p56_an_end']:
        p = C.load_plain(n)
        tw, k = title(C.load(n))
        words, it = [], iter(p.runes[:k])
        for w in tw:
            words.append([next(it) for _ in w])
        print(f"  {n:12s} {' '.join(''.join(LATIN[x] for x in w) for w in words):20s} lisible : {readable(words, vocab)}")

    print('\n== Titres des sections non résolues')
    H = list(hypotheses())
    total_hits, total_exp = 0, 0.0
    for sec in (C.load(n) for n in TITLED):
        tw, k = title(sec)
        lens = [len(w) for w in tw]
        hits = []
        for name, f in H:
            dec = f(sec.runes)[:k]
            it = iter(dec)
            words = [[next(it) for _ in w] for w in tw]
            if readable(words, vocab):
                hits.append((name, ' '.join(''.join(LATIN[x] for x in w) for w in words)))
        # probabilité qu'un découpage aléatoire soit entièrement lisible
        T = 20000
        r = rng.integers(0, N, (T, k))
        ok = 0
        for row in r:
            it = iter(row)
            ok += readable([[next(it) for _ in range(L)] for L in lens], vocab)
        pr = ok / T
        total_hits += len(hits)
        total_exp += pr * len(H)
        print(f'  {sec.name:7s} titre {"+".join(map(str, lens)):10s} lisibles : {len(hits):2d} / {len(H)}'
              f' (attendu par hasard {pr * len(H):.2f})', '; '.join(f'{a} → {b}' for a, b in hits[:4]))
    print(f'\nTotal : {total_hits} titres « lisibles » pour {total_exp:.1f} attendus par hasard')


if __name__ == '__main__':
    main()
