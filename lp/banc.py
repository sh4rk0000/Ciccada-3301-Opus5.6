"""Banc d'essai : juger automatiquement un déchiffrement candidat des pages non résolues.

Trois critères indépendants :
  1. Modèle de langue : log10-probabilité moyenne par rune sous un modèle de trigrammes de runes appris sur
     Guerre et Paix (frontières de mots comprises). Étalonnage (E11) : vrai clair du LP ≈ −0,83 ; bruit ou chiffré ≈ −2,3 ; seuil −1,35.
  2. Sommes de phrases premières (E9) : Cicada écrit des phrases dont la somme gématrique est souvent première ;
     on donne un z contre la permutation des runes du candidat à structure fixe.
  3. Paire ᛞᛄᚢ•ᛒᛖᛁ (E8) : un bon déchiffrement doit vraisemblablement donner le MÊME clair aux deux occurrences
     (p27-32, runes 28-33 ; p54-55, runes 302-307). On compte les runes égales sur 6.
Le candidat est un dictionnaire {nom de section: liste d'indices 0..28}, de même longueur que le chiffré
(un chiffre qui conserve la longueur, comme sur toutes les pages résolues).
"""
import math
import os
from collections import Counter

import numpy as np

from . import corpus as C
from .gematria import N, PRIMES, INDEX, SEPARATORS

BOUND = N  # symbole « frontière de mot »
DJU = {'p27-32': 28, 'p54-55': 302}

_LM = None


class TrigramLM:
    def __init__(self, words, alpha=0.1):
        tri, bi = Counter(), Counter()
        for w in words:
            seq = [BOUND, BOUND] + w + [BOUND]
            for i in range(2, len(seq)):
                tri[(seq[i - 2], seq[i - 1], seq[i])] += 1
                bi[(seq[i - 2], seq[i - 1])] += 1
        V = N + 1
        self.table = np.zeros((V, V, V))
        for a in range(V):
            for b in range(V):
                tot = bi[(a, b)]
                for c in range(V):
                    self.table[a, b, c] = math.log10((tri[(a, b, c)] + alpha) / (tot + alpha * V))

    def score_words(self, words):
        """log10-probabilité moyenne par symbole (lettres + fins de mot)."""
        s = n = 0
        for w in words:
            seq = [BOUND, BOUND] + list(w) + [BOUND]
            for i in range(2, len(seq)):
                s += self.table[seq[i - 2], seq[i - 1], seq[i]]
                n += 1
        return s / n


def lm():
    global _LM
    if _LM is None:
        _LM = TrigramLM(C.reference_english_words()[::3])  # un mot sur trois suffit (~190 000 mots)
    return _LM


def _sieve(limit=300000):
    s = np.ones(limit, bool)
    s[:2] = False
    for k in range(2, int(limit ** 0.5) + 1):
        if s[k]:
            s[k * k::k] = False
    return s


SIEVE = _sieve()


def sentence_groups(name):
    """Positions (indices de runes) de chaque phrase de la section, d'après le fichier de transcription."""
    with open(os.path.join(C.PAGES, name + '.txt'), encoding='utf-8') as fh:
        text = fh.read()
    groups, cur, i = [], [], 0
    for ch in text:
        if ch in INDEX:
            cur.append(i)
            i += 1
        elif ch in ('⁘', '⁜') and cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def prime_sentence_z(cands, rng, T=200):
    vals_all, groups_all, off = [], [], 0
    for name, runes in cands.items():
        vals_all.append(np.asarray([PRIMES[x] for x in runes]))
        groups_all += [np.asarray(g) + off for g in sentence_groups(name)]
        off += len(runes)
    v = np.concatenate(vals_all)
    obs = sum(SIEVE[v[g].sum()] for g in groups_all)
    sims = []
    for _ in range(T):
        pv = v[rng.permutation(v.size)]
        sims.append(sum(SIEVE[pv[g].sum()] for g in groups_all))
    sims = np.array(sims)
    return obs, len(groups_all), (obs - sims.mean()) / max(sims.std(), 1e-9)


def djubei(cands):
    if not all(k in cands for k in DJU):
        return None
    a = cands['p27-32'][28:34]
    b = cands['p54-55'][302:308]
    return int(sum(x == y for x, y in zip(a, b)))


def evaluate(cands, rng=None, T=200):
    """Renvoie un dictionnaire de scores pour un candidat {section: indices}."""
    rng = rng or np.random.default_rng(0)
    words = []
    for name, runes in cands.items():
        sec = C.load(name)
        it = iter(runes)
        words += [[next(it) for _ in w] for w in sec.words]
    k, n, z = prime_sentence_z(cands, rng, T)
    return {'lm': lm().score_words(words), 'phrases_premieres': (k, n), 'z_premieres': z, 'djubei': djubei(cands)}


def verdict(sc, lm_seuil=-1.35):
    ok_lm = sc['lm'] > lm_seuil
    ok_pr = sc['z_premieres'] > 3
    ok_dj = sc['djubei'] is None or sc['djubei'] >= 5
    if ok_lm and ok_pr:
        return 'CANDIDAT SÉRIEUX'
    if ok_lm or (ok_pr and ok_dj):
        return 'à examiner'
    return 'rejeté'
