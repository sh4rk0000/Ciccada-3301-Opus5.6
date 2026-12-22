"""E8 — La répétition ᛞᛄᚢ•ᛒᛖᛁ est-elle significative ?

Elle apparaît deux fois : mots 3-4 du corps de p27-32 (juste après le titre) et 2 derniers mots du livre.
On calibre par Monte-Carlo, en gardant EXACTEMENT la structure en mots du vrai corpus et sa rareté des
doublets (chaîne c_i = c_{i-1} + s_i, s_i ≠ 0 sauf 1 fois sur 151), la probabilité d'observer :
  A. au moins une n-gramme répétée (n = 5, 6) n'importe où (comptée dans le flux de runes) ;
  B. au moins une paire de MOTS consécutifs répétée avec les mêmes frontières, de longueur totale ≥ 6 ;
  C. comme B, avec en plus l'une des occurrences en début ou en fin de section (≤ 5 mots du bord).
On contrôle aussi ce qu'implique la répétition sous le modèle en chaîne (incréments s identiques).
"""
import random
from collections import Counter, defaultdict

import numpy as np

from lp import corpus as C
from lp.gematria import N, RUNES, LATIN

rng = random.Random(3301)


def word_pairs(sections, minlen=6):
    """Paires de mots consécutifs (même section), clés = (mot1, mot2) ; renvoie les clés répétées et leurs positions."""
    seen = defaultdict(list)
    for si, s in enumerate(sections):
        W = s.words
        for w in range(len(W) - 1):
            if len(W[w]) + len(W[w + 1]) >= minlen:
                seen[(tuple(W[w]), tuple(W[w + 1]))].append((si, w, len(W)))
    return {k: v for k, v in seen.items() if len(v) > 1}


def ngram_repeats(sections, n):
    cnt = Counter()
    for s in sections:
        r = s.runes
        for i in range(len(r) - n + 1):
            cnt[tuple(r[i:i + n])] += 1
    return sum(v - 1 for v in cnt.values() if v > 1)


def near_edge(occ, edge=5):
    return any(w < edge or w >= L - 1 - edge for _, w, L in occ)


def simulate(sections):
    from lp.corpus import Section
    out = []
    for s in sections:
        t = Section(s.name)
        c = rng.randrange(N)
        for w in s.words:
            word = []
            for _ in w:
                c = c if rng.random() < 1 / 151 else (c + rng.randrange(1, N)) % N
                word.append(c)
                t.runes.append(c)
            t.words.append(word)
        out.append(t)
    return out


def main():
    real = C.unsolved()
    rp = word_pairs(real)
    print('Paires de mots consécutifs répétées (longueur totale ≥ 6) dans le vrai corpus :')
    for (a, b), occ in rp.items():
        txt = ''.join(RUNES[x] for x in a) + '•' + ''.join(RUNES[x] for x in b)
        print(f'  {txt}  ({"-".join(LATIN[x] for x in a)} • {"-".join(LATIN[x] for x in b)}) :',
              ', '.join(f'{real[si].name} mot {w}/{L}' for si, w, L in occ))
    obs5, obs6 = ngram_repeats(real, 5), ngram_repeats(real, 6)
    print(f'n-grammes répétées : n=5 → {obs5}, n=6 → {obs6}')

    # sous le modèle en chaîne, la répétition impose des incréments égaux
    a = [RUNES.index(x) for x in 'ᛞᛄᚢᛒᛖᛁ']
    print('incréments internes s = Δc :', [(a[i] - a[i - 1]) % N for i in range(1, 6)],
          '; rune précédente : ᚠ (p27-32) contre ᛉ (p54-55), donc 1er incrément différent :',
          (a[0] - RUNES.index('ᚠ')) % N, 'contre', (a[0] - RUNES.index('ᛉ')) % N)

    T = 2000
    hits = Counter()
    s5, s6 = [], []
    for _ in range(T):
        sim = simulate(real)
        r5, r6 = ngram_repeats(sim, 5), ngram_repeats(sim, 6)
        s5.append(r5)
        s6.append(r6)
        wp = word_pairs(sim)
        hits['A6'] += r6 >= 1
        hits['B'] += bool(wp)
        hits['C'] += any(near_edge(v) for v in wp.values())
    s5, s6 = np.array(s5), np.array(s6)
    print(f'\nMonte-Carlo ({T} corpus simulés, même structure en mots, doublets rares) :')
    print(f'  5-grammes répétées : {s5.mean():.2f} ± {s5.std():.2f} en moyenne ; P(≥ {obs5}) = {(s5 >= obs5).mean():.3f}')
    print(f'  6-grammes répétées : {s6.mean():.3f} en moyenne ; P(≥ {obs6}) = {(s6 >= obs6).mean():.3f}')
    print(f'  B. paire de mots répétée (≥ 6 runes) : P = {hits["B"] / T:.4f}')
    print(f'  C. idem, avec une occurrence à ≤ 5 mots d’un bord de section : P = {hits["C"] / T:.4f}')


def key_reuse_and_transforms():
    """Deux explications testées : (1) réutilisation de la clé dans le flux du livre au décalage qui aligne
    les deux occurrences ; (2) mot « spécial » laissé avec une transformation fixe (atbash et/ou décalage)."""
    from lp.gematria import INDEX, PRIMES
    import os
    secs = C.unsolved()
    c = np.concatenate([s.runes for s in secs])
    tgt, lag = 6555, 12950 - 6555
    print(f'\n(1) Réutilisation de clé au décalage {lag} (zone répétée exclue) :')
    for name, x in (('c', c), ('Δc', np.diff(c) % N)):
        a, b = x[:-lag], x[lag:]
        m = a == b
        excl = np.arange(tgt - 3, tgt + 10)
        m[excl[excl < m.size]] = False
        rate = m.sum() / (m.size - 13)
        vals = np.array([(x[:-L] == x[L:]).mean() for L in range(3000, 9000)])
        print(f'  {name:3s}: {rate:.4f} (hasard {vals.mean():.4f} ± {vals.std():.4f}, z = {(rate - vals.mean()) / vals.std():+.2f} ;'
              f' clé réutilisée sur de l’anglais ≈ 0,066)')
    d3 = set()
    path = os.path.join(C.ROOT, 'data', 'dictionary_3.txt')
    for line in open(path, encoding='utf-8'):
        w = tuple(INDEX[ch] for ch in line.strip() if ch in INDEX)
        if w:
            d3.add(w)
    A0, B0 = [INDEX[x] for x in 'ᛞᛄᚢ'], [INDEX[x] for x in 'ᛒᛖᛁ']
    both = []
    for at in (0, 1):
        for sh in range(N):
            f = lambda x: ((N - 1 - x if at else x) + sh) % N
            A, B = tuple(map(f, A0)), tuple(map(f, B0))
            if A in d3 and B in d3:
                both.append(('atbash' if at else 'direct', sh, '-'.join(LATIN[x] for x in A) + ' • ' + '-'.join(LATIN[x] for x in B)))
    print(f'(2) 58 transformations simples ; les deux mots au dictionnaire ({len(d3)} « mots » de 3 runes, très permissif) :', both)
    print('    sommes gématriques : ᛞᛄᚢ =', sum(PRIMES[x] for x in A0), '; ᛒᛖᛁ =', sum(PRIMES[x] for x in B0))


if __name__ == '__main__':
    main()
    key_reuse_and_transforms()
