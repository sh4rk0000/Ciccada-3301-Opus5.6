"""E15 — Flux de clé « à la page 56 » avec un sous-ensemble INCONNU d'interruptions ᚠ (recherche exacte).

Sur les pages résolues, certaines ᚠ du chiffré sont recopiées telles quelles et ne consomment pas de clé
(DIVINITY : 11 interruptions, FIRFUMFERENFE : 2, page 56 : 1). Le banc E11 n'a testé que « aucune » ou
« toutes ». Ici on cherche le MEILLEUR sous-ensemble par programmation dynamique (Viterbi) :
  état d = nombre d'interruptions déjà prises ; à la position i la clé utilisée est K(o + i − d) ;
  sur une ᚠ du chiffré, deux choix : interruption (clair = ᚠ, d → d + 1) ou déchiffrement normal.
Score : modèle de bigrammes de runes (Guerre et Paix, frontières de mots comprises), approximation de Viterbi
standard (la lettre précédente est celle du meilleur chemin arrivant dans l'état), petite pénalité par interruption.
Vectorisé sur (décalage de départ o, état d). Familles : q_n − 1 (page 56), q_n, q_n + 1, φ(n), n, n², Fibonacci,
les deux sens (p = c ∓ K), avec et sans atbash préalable ; décalages o = 0..199.
Contrôle positif : le clair résolu du LP chiffré par la méthode de la page 56 avec 40 % des ᚠ du clair en
interruptions, au décalage 37 ; la recherche doit le retrouver avec un score d'anglais.
"""
import math
from collections import Counter

import numpy as np

from lp import corpus as C
from lp.gematria import N, F, nth_primes, atbash

BOUND = N
OFFSETS = 200
PEN = math.log10(0.5)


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


def families(L):
    q = np.array(nth_primes(L))
    n = np.arange(1, L + 1)
    phi = np.array([sum(1 for k in range(1, m + 1) if math.gcd(k, m) == 1) for m in range(1, min(L, 3000) + 1)])
    phi = np.resize(phi, L)
    fib = [1, 1]
    while len(fib) < L:
        fib.append((fib[-1] + fib[-2]) % N)
    return {'q−1 (page 56)': q - 1, 'q': q, 'q+1': q + 1, 'φ(n)': phi, 'n': n, 'n²': n * n, 'Fibonacci': np.array(fib)}


def viterbi(c, pos, key, T, sign):
    """Meilleur score (log10 par rune) pour chaque décalage o ; renvoie aussi le décalage gagnant et son chemin."""
    c = np.asarray(c)
    n = c.size
    nF = int((c == F).sum())
    D = nF + 1
    O = np.arange(OFFSETS)[:, None]
    dgrid = np.arange(D)[None, :]
    NEG = -1e18
    score = np.full((OFFSETS, D), NEG)
    score[:, 0] = 0.0
    prev = np.full((OFFSETS, D), BOUND, int)
    for i in range(n):
        idx = O + i - dgrid  # indice de clé pour chaque (o, d)
        k = key[np.clip(idx, 0, key.size - 1)] % N
        p = (c[i] - sign * k) % N
        a = np.where(pos[i] == 0, BOUND, prev)
        gain = T[a, p]
        new_score = score + gain
        new_prev = p
        if c[i] == F:
            # interruption : clair = ᚠ, d → d + 1
            a_int = np.where(pos[i] == 0, BOUND, prev)
            g_int = score + T[a_int, F] + PEN
            shifted = np.full_like(score, NEG)
            shifted[:, 1:] = g_int[:, :-1]
            take = shifted > new_score
            new_score = np.where(take, shifted, new_score)
            new_prev = np.where(take, F, new_prev)
        if i + 1 < n and pos[i + 1] == 0:
            new_score = new_score + T[new_prev, BOUND]
        score, prev = new_score, new_prev
    best = score.max(axis=1) / n
    return best


def run(label, c, pos, fams, T, at=False):
    c = [atbash(x) for x in c] if at else list(c)
    res = []
    for name, key in fams.items():
        for sign in (1, -1):
            b = viterbi(c, pos, key, T, sign)
            o = int(b.argmax())
            res.append((b[o], f'{name} {"−" if sign > 0 else "+"}{" atbash" if at else ""}', o))
    return res


def main():
    T = bigram_table()
    fams = families(5000)
    # étalonnage : anglais et aléatoire sous ce score
    lp_plain = [x for n in C.SOLVED for x in C.load_plain(n).runes]
    rng = np.random.default_rng(3301)

    # contrôle positif
    q = fams['q−1 (page 56)']
    plain_secs = [C.load_plain(n) for n in C.SOLVED]
    cpos = [p for s in plain_secs for p in s.pos]
    cipher, j = [], 37
    for x in lp_plain:
        if x == F and rng.random() < 0.4:
            cipher.append(F)
            continue
        cipher.append((x + q[j]) % N)
        j += 1
    res = run('contrôle', cipher, cpos, {'q−1 (page 56)': q, 'q': fams['q']}, T)
    print('== Contrôle positif (clair LP résolu, flux q − 1, 40 % des ᚠ en interruptions, décalage 37)')
    for sc, name, o in sorted(res, reverse=True):
        print(f'   {name:22s} meilleur décalage {o:3d} : score {sc:.3f}')
    noise = list(rng.integers(0, N, len(lp_plain)))
    rn = run('bruit', noise, cpos, {'q−1 (page 56)': q}, T)
    print(f'   bruit uniforme, même recherche : score max {max(r[0] for r in rn):.3f}')

    print('\n== Pages non résolues (score par rune ; anglais ≈ score du contrôle, bruit ≈ score du bruit)')
    for s in C.unsolved():
        allres = run(s.name, s.runes, s.pos, fams, T) + run(s.name, s.runes, s.pos, fams, T, at=True)
        allres.sort(reverse=True)
        top = allres[0]
        print(f'  {s.name:7s} meilleur : {top[1]:24s} décalage {top[2]:3d} score {top[0]:.3f}'
              f'   (2e : {allres[1][1]} {allres[1][0]:.3f})')


if __name__ == '__main__':
    main()
