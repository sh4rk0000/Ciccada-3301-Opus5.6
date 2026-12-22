"""Gematria Primus : les 29 runes du Liber Primus, leur indice (0..28) et leur nombre premier.

Toute l'arithmétique des chiffres de Cicada se fait sur l'indice, modulo 29.
"""

# (rune, translittération, nombre premier) dans l'ordre de la Gematria Primus
TABLE = [
    ('ᚠ', 'F', 2), ('ᚢ', 'U', 3), ('ᚦ', 'TH', 5), ('ᚩ', 'O', 7), ('ᚱ', 'R', 11),
    ('ᚳ', 'C', 13), ('ᚷ', 'G', 17), ('ᚹ', 'W', 19), ('ᚻ', 'H', 23), ('ᚾ', 'N', 29),
    ('ᛁ', 'I', 31), ('ᛄ', 'J', 37), ('ᛇ', 'EO', 41), ('ᛈ', 'P', 43), ('ᛉ', 'X', 47),
    ('ᛋ', 'S', 53), ('ᛏ', 'T', 59), ('ᛒ', 'B', 61), ('ᛖ', 'E', 67), ('ᛗ', 'M', 71),
    ('ᛚ', 'L', 73), ('ᛝ', 'NG', 79), ('ᛟ', 'OE', 83), ('ᛞ', 'D', 89), ('ᚪ', 'A', 97),
    ('ᚫ', 'AE', 101), ('ᚣ', 'Y', 103), ('ᛡ', 'IO', 107), ('ᛠ', 'EA', 109),
]
N = 29
RUNES = [r for r, _, _ in TABLE]
LATIN = [t for _, t, _ in TABLE]
PRIMES = [p for _, _, p in TABLE]
INDEX = {r: i for i, r in enumerate(RUNES)}

# séparateurs utilisés dans les transcriptions
WORD_SEP = '•'
SENTENCE_MARKS = {'⁘': '.', '⁚': ',', '⁖': ';'}
CHAPTER_MARK = '⁜'
SEPARATORS = {WORD_SEP, CHAPTER_MARK, *SENTENCE_MARKS}

F = INDEX['ᚠ']  # 0 : la rune « interruption » des pages résolues


def to_latin(indices):
    return ''.join(LATIN[i] for i in indices)


def to_runes(indices):
    return ''.join(RUNES[i] for i in indices)


def atbash(i):
    return N - 1 - i


def nth_primes(n):
    """Les n premiers nombres premiers (crible)."""
    out, k = [], 2
    while len(out) < n:
        if all(k % p for p in out if p * p <= k):
            out.append(k)
        k += 1
    return out
