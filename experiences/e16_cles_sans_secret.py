"""E16 — Clés calculables SANS secret, à partir du texte lui-même (« leurs nombres sont la direction »).

E7 a exclu toute table secrète indexée par les m ≤ 3 runes précédentes. Ici, la mémoire est illimitée
mais il n'y a pas de secret : la clé de la rune i est une fonction déterministe de ce qui précède.
Sources de la clé (calculées sur le CHIFFRÉ, ou sur le CLAIR déjà déchiffré pour les autoclés) :
  somme cumulée des indices, somme cumulée des nombres premiers, somme gématrique du mot précédent,
  somme gématrique du mot en cours, rang de la rune dans la phrase, produit cumulé des premiers mod 29,
  nombre de runes déjà écrites, mélange « somme cumulée des premiers + rang ».
Remises à zéro : jamais (section), à chaque phrase (⁘ ⁜), à chaque mot.
Combinaisons : p = c − k et p = c + k (mod 29), avec et sans atbash préalable ; en plus, modèle en chaîne
(u = Δc − 1 mod 28, sortie u ∓ k mod 28, jugée par l'IoC, indépendant de la substitution inconnue).
Juge : modèle de bigrammes du banc (score par rune) pour l'additif ; IoC pour la chaîne.
Contrôle positif : clair LP résolu chiffré par une des règles (autoclé sur la somme cumulée des premiers du
clair, remise à zéro par phrase) — la règle doit sortir en tête avec un score d'anglais.
"""
import math
import os
from collections import Counter

import numpy as np

from lp import corpus as C
from lp.gematria import N, PRIMES, INDEX, SEPARATORS, atbash
from lp.stats import ioc

BOUND = N


def bigram_table():
    cnt = Counter()
    for w in C.reference_english_words()[::2]:
        seq = [BOUND] + w + [BOUND]
        for a, b in zip(seq, seq[1:]):
            cnt[(a, b)] += 1
    T = np.zeros((N + 1, N + 1))
    for a in range(N + 1):
        tot = sum(cnt[(a, b)] for b in range(N + 1))
        for b in range(N + 1):
            T[a, b] = math.log10((cnt[(a, b)] + 0.1) / (tot + 0.1 * (N + 1)))
    return T


def tokens(name, plain=False):
    """Suite des runes avec, pour chacune, (début de mot ?, début de phrase ?)."""
    fn = ('solved_' if plain else '') + name + '.txt'
    with open(os.path.join(C.PAGES, fn), encoding='utf-8') as fh:
        txt = fh.read()
    out, new_word, new_sent = [], True, True
    for ch in txt:
        if ch in INDEX:
            out.append((INDEX[ch], new_word, new_sent))
            new_word = new_sent = False
        elif ch in SEPARATORS:
            new_word = True
            if ch in ('⁘', '⁜'):
                new_sent = True
    return out


class KeyState:
    """Calcule la clé k_i à partir de l'historique (runes « source » : chiffré ou clair)."""

    def __init__(self, kind, reset):
        self.kind, self.reset = kind, reset
        self.clear_all()

    def clear_all(self):
        self.csum = self.psum = self.count = 0
        self.prod = 1
        self.cur_word = self.prev_word = 0

    def boundary(self, new_word, new_sent):
        if new_word:
            self.prev_word, self.cur_word = self.cur_word, 0
        if (self.reset == 'phrase' and new_sent) or (self.reset == 'mot' and new_word):
            self.clear_all()

    def key(self):
        k = {'Σ indices': self.csum, 'Σ premiers': self.psum, 'mot précédent': self.prev_word,
             'mot en cours': self.cur_word, 'rang': self.count, 'Π premiers': self.prod,
             'Σ premiers + rang': self.psum + self.count}[self.kind]
        return k % N

    def push(self, r):
        self.csum += r
        self.psum += PRIMES[r]
        self.count += 1
        self.prod = (self.prod * PRIMES[r]) % N
        self.cur_word += PRIMES[r]


KINDS = ['Σ indices', 'Σ premiers', 'mot précédent', 'mot en cours', 'rang', 'Π premiers', 'Σ premiers + rang']
RESETS = ['section', 'phrase', 'mot']


def decrypt(tok, kind, reset, sign, source, at):
    ks = KeyState(kind, reset)
    out = []
    for c, nw, ns in tok:
        ks.boundary(nw, ns)
        c2 = atbash(c) if at else c
        p = (c2 - sign * ks.key()) % N
        out.append(p)
        ks.push(c if source == 'chiffré' else p)
    return out


def encrypt(tok_plain, kind, reset):
    """Chiffrement de contrôle : autoclé sur le clair, p → c = p + k."""
    ks = KeyState(kind, reset)
    out = []
    for p, nw, ns in tok_plain:
        ks.boundary(nw, ns)
        out.append(((p + ks.key()) % N, nw, ns))
        ks.push(p)
    return out


def score(tok, plain, T):
    s = n = 0
    prev = BOUND
    for (c, nw, _), p in zip(tok, plain):
        if nw:
            s += T[prev, BOUND] if n else 0
            prev = BOUND
        s += T[prev, p]
        prev = p
        n += 1
    return s / n


def chain_ioc(tok, kind, reset, sign):
    ks = KeyState(kind, reset)
    vals, prev_c = [], None
    for c, nw, ns in tok:
        ks.boundary(nw, ns)
        if prev_c is not None and c != prev_c:
            u = ((c - prev_c) % N - 1) % 28
            vals.append((u - sign * ks.key()) % 28)
        ks.push(c)
        prev_c = c
    return ioc(vals, 28)


def battery(tok, T, chain=True):
    rows = []
    for kind in KINDS:
        for reset in RESETS:
            for sign in (1, -1):
                for source in ('chiffré', 'clair'):
                    for at in (False, True):
                        p = decrypt(tok, kind, reset, sign, source, at)
                        rows.append((score(tok, p, T), f'{kind} / remise {reset} / {"c−k" if sign > 0 else "c+k"}'
                                     f' / source {source}{" / atbash" if at else ""}'))
    best_chain = None
    if chain:
        for kind in KINDS:
            for reset in RESETS:
                for sign in (1, -1):
                    v = chain_ioc(tok, kind, reset, sign)
                    if best_chain is None or v > best_chain[0]:
                        best_chain = (v, f'{kind} / remise {reset} / {"u−k" if sign > 0 else "u+k"}')
    rows.sort(reverse=True)
    return rows, best_chain


def main():
    T = bigram_table()
    plain_tok = [t for n in C.SOLVED for t in tokens(n, plain=True)]
    ctrl = encrypt(plain_tok, 'Σ premiers', 'phrase')
    rows, _ = battery(ctrl, T, chain=False)
    print('== Contrôle positif : clair LP chiffré par autoclé « Σ premiers du clair », remise par phrase')
    for sc, name in rows[:3]:
        print(f'   {sc:.3f}  {name}')
    rng = np.random.default_rng(3301)
    noise = [(int(rng.integers(N)), nw, ns) for _, nw, ns in plain_tok]
    rows_n, _ = battery(noise, T, chain=False)
    print(f'   bruit uniforme : meilleur score {rows_n[0][0]:.3f} ({len(rows_n)} règles)')

    print(f'\n== Pages non résolues ({len(rows)} règles additives + {len(KINDS) * len(RESETS) * 2} règles en chaîne par section)')
    for name in C.UNSOLVED:
        tok = tokens(name)
        rows, bc = battery(tok, T)
        print(f'  {name:7s} additif : {rows[0][0]:.3f} ({rows[0][1]})')
        print(f'          chaîne  : IoC {bc[0]:.3f} ({bc[1]})')


if __name__ == '__main__':
    main()
