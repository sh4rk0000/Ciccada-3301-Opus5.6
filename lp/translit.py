"""Translittération anglais → runes selon l'usage du Liber Primus.

Règles observées sur les pages résolues : ING et NG → ᛝ (THINGS → ᚦᛝᛋ, BEING → ᛒᛖᛝ), TH → ᚦ, EA → ᛠ,
OE → ᛟ, AE → ᚫ, IO et IA → ᛡ, EO → ᛇ ; K → ᚳ (comme C), QU → ᚳᚹ (CWESTION), Q → ᚳ, V → ᚢ (comme U), Z → ᛋ (comme S).
Recherche gloutonne du motif le plus long.
"""
from .gematria import INDEX

DIGRAPHS = [('ING', 'ᛝ'), ('QU', 'ᚳᚹ'), ('TH', 'ᚦ'), ('EA', 'ᛠ'), ('OE', 'ᛟ'), ('AE', 'ᚫ'), ('IO', 'ᛡ'), ('IA', 'ᛡ'),
            ('EO', 'ᛇ'), ('NG', 'ᛝ')]
SINGLE = {'F': 'ᚠ', 'U': 'ᚢ', 'V': 'ᚢ', 'O': 'ᚩ', 'R': 'ᚱ', 'C': 'ᚳ', 'K': 'ᚳ', 'Q': 'ᚳ', 'G': 'ᚷ', 'W': 'ᚹ',
          'H': 'ᚻ', 'N': 'ᚾ', 'I': 'ᛁ', 'J': 'ᛄ', 'P': 'ᛈ', 'X': 'ᛉ', 'S': 'ᛋ', 'Z': 'ᛋ', 'T': 'ᛏ', 'B': 'ᛒ',
          'E': 'ᛖ', 'M': 'ᛗ', 'L': 'ᛚ', 'D': 'ᛞ', 'A': 'ᚪ', 'Y': 'ᚣ'}


def word_to_runes(word):
    w = ''.join(ch for ch in word.upper() if 'A' <= ch <= 'Z')
    out, i = [], 0
    while i < len(w):
        for dg, r in DIGRAPHS:
            if w.startswith(dg, i):
                out.append(r)
                i += len(dg)
                break
        else:
            out.append(SINGLE[w[i]])
            i += 1
    return ''.join(out)


def text_to_indices(text):
    """Flux continu d'indices 0..28 (les séparateurs de mots disparaissent, comme dans une clé courante)."""
    out = []
    for tok in text.split():
        out.extend(INDEX[r] for r in word_to_runes(tok))
    return out
