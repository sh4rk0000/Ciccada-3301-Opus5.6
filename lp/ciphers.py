"""Les chiffres utilisés sur les pages résolues, écrits sous forme de déchiffrement p = f(c).

Convention des « interruptions » (communauté) : certaines runes ᚠ du chiffré sont recopiées telles
quelles et NE consomment PAS de lettre de clé. On les donne par leur rang parmi les ᚠ du chiffré.
"""
from .gematria import N, F, atbash, nth_primes


def decrypt_stream(cipher, key_at, interrupts=(), op='sub'):
    """Déchiffre avec une clé fournie par key_at(j) (j = compteur de clé, n'avance pas sur une interruption).

    op='sub' : p = c - k (Vigenère de Cicada) ; op='add' : p = c + k.
    """
    out, j, nth_f = [], 0, 0
    interrupts = set(interrupts)
    for c in cipher:
        if c == F:
            nth_f += 1
            if nth_f in interrupts:
                out.append(F)
                continue
        k = key_at(j)
        out.append((c - k) % N if op == 'sub' else (c + k) % N)
        j += 1
    return out


def vigenere(cipher, key, interrupts=()):
    return decrypt_stream(cipher, lambda j: key[j % len(key)], interrupts)


def totient_primes(cipher, interrupts=()):
    """Page 56 : p_i = c_i - (q_i - 1), q_i = i-ème nombre premier (φ(q) = q - 1)."""
    pr = nth_primes(len(cipher) + 5)
    return decrypt_stream(cipher, lambda j: pr[j] - 1, interrupts)


def atbash_all(cipher):
    return [atbash(c) for c in cipher]


def shift(cipher, s):
    return [(c + s) % N for c in cipher]


def find_interrupts(cipher, plain, key_at, op='sub'):
    """Avec le clair connu, retrouve quelles ᚠ du chiffré sont des interruptions (méthode gloutonne)."""
    inter, j, nth_f = [], 0, 0
    for c, p in zip(cipher, plain):
        if c == F:
            nth_f += 1
            k = key_at(j)
            dec = (c - k) % N if op == 'sub' else (c + k) % N
            if p == F and dec != F:
                inter.append(nth_f)
                continue
        j += 1
    return inter
