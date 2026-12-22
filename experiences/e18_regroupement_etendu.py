"""E18 — Test par regroupement (E17) étendu : Liber AL, messages de Cicada, suites mathématiques, autres sections.

Le test par regroupement est indépendant de la substitution τ appliquée à la clé (et de σ sur le clair) :
il généralise donc E4 (qui supposait une addition directe) à TOUTE substitution de la clé.
Clés testées :
  - Liber AL vel Legis (Crowley) : le livre du code de l'énigme 2013 (« dicté à une bête ») ;
  - messages signés de Cicada 2012-2014 (archive krisyotam/cicada3301), texte seul, sans signatures ni hexadécimal ;
  - décimales de π, e, φ, √2, √3, ln 2 en base 10 (10 groupes) ; premiers, q − 1, Fibonacci, φ(n) mod 29 (29 groupes) ;
  - le chiffré (c) et les incréments (u) des AUTRES sections non résolues (des sections qui se chiffreraient l'une l'autre).
Même protocole qu'E17 : fenêtre des 400 premières runes, z sur tous les décalages, puis vérification de chaque
candidat z > 6 sur la fenêtre suivante (un vrai alignement redonne un IoC regroupé ≈ 1,7).
"""
import glob
import math
import os
import re
import subprocess
import sys

sys.set_int_max_str_digits(100000)

import numpy as np

from lp import corpus as C
from lp.gematria import N, nth_primes
from lp.translit import text_to_indices
from experiences.e17_cle_livre_regroupee import (grouped_scan, series, zmax, synthetic, grouped_ioc_at, W, CACHE)

rng = np.random.default_rng(3301)


def liber_al():
    path = os.path.join(CACHE, 'liber_al.txt')
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        subprocess.run(['curl', '-sS', '-L', '--max-time', '60', '-o', path,
                        'https://raw.githubusercontent.com/misterapol/naeq/HEAD/liberal_plaintext.txt'], check=True)
    return open(path, encoding='utf-8', errors='ignore').read()


def cicada_messages():
    """Textes des messages signés (copiés depuis l'archive dans sources/textes/cicada), sans PGP ni hexadécimal."""
    out = []
    for f in sorted(glob.glob(os.path.join(CACHE, 'cicada', '*.txt'))):
        txt = open(f, encoding='utf-8', errors='ignore').read()
        txt = re.sub(r'-----BEGIN PGP SIGNATURE-----.*?-----END PGP SIGNATURE-----', ' ', txt, flags=re.S)
        for line in txt.splitlines():
            words = re.findall(r'[A-Za-z]+', line)
            if len(words) >= 3 and not re.fullmatch(r'[0-9a-fA-F\s]+', line.strip()) and 'Hash:' not in line \
                    and 'BEGIN PGP' not in line:
                out.append(line)
    return '\n'.join(out)


def digits(name, n=12000):
    """Décimales en base 10 calculées en arithmétique entière."""
    s = 10 ** (n + 10)
    if name == 'π':
        def arctan_inv(x):
            tot, term, k, x2 = 0, s // x, 1, x * x
            while term:
                tot += term // k if (k // 2) % 2 == 0 else -(term // k)
                term //= x2
                k += 2
            return tot
        v = 4 * (4 * arctan_inv(5) - arctan_inv(239))
    elif name == 'e':
        v, term, k = 0, s, 0
        while term:
            v += term
            k += 1
            term //= k
    elif name == 'φ':
        v = (s + math.isqrt(5 * s * s)) // 2
    elif name == '√2':
        v = math.isqrt(2 * s * s)
    elif name == '√3':
        v = math.isqrt(3 * s * s)
    elif name == 'ln 2':  # ln 2 = Σ 1/(k 2^k)
        v, k, p = 0, 1, 2
        while s // p:
            v += s // (k * p)
            k += 1
            p *= 2
    return np.array([int(ch) for ch in str(v)[:n]])


def keys_all():
    keys = {'Liber AL vel Legis': np.array(text_to_indices(liber_al())),
            'Messages signés de Cicada': np.array(text_to_indices(cicada_messages()))}
    for d in ('π', 'e', 'φ', '√2', '√3', 'ln 2'):
        keys[f'décimales de {d}'] = digits(d)
    q = np.array(nth_primes(6000))
    keys['premiers mod 29'] = q % N
    keys['q − 1 mod 29'] = (q - 1) % N
    fib = [1, 1]
    while len(fib) < 6000:
        fib.append((fib[-1] + fib[-2]) % N)
    keys['Fibonacci mod 29'] = np.array(fib)
    keys['φ(n) mod 29'] = np.array([sum(1 for k in range(1, m + 1) if math.gcd(k, m) == 1) % N for m in range(1, 3001)])
    return keys


def main():
    keys = keys_all()
    for name, k in keys.items():
        print(f'  {name:28s} {k.size:7d} symboles, {len(set(k.tolist()))} valeurs')
    secs = C.unsolved()

    print('\n== Contrôle positif (clé = Liber AL au décalage 4 321, σ et τ aléatoires) et négatif')
    words = C.reference_english_words()
    p = np.array([x for w in words[9000:9200] for x in w][:W + 1])
    for model in ('M1', 'M2'):
        c = synthetic(p, keys['Liber AL vel Legis'], 4321, model)
        v, valid, m = series(c, model)
        z, k = zmax(grouped_scan(v, valid, m, keys['Liber AL vel Legis']))
        print(f'  {model} : meilleur décalage {k} (attendu 4321), z = {z:.1f}')
    # contrôle positif pour une clé à 10 symboles (décimales de π, τ quelconque sur 10 valeurs)
    tau = rng.permutation(N)[:10]
    kp = tau[keys['décimales de π'][777:777 + W + 1]]
    sig = rng.permutation(N)
    c = np.cumsum(1 + (sig[p] % 28 + kp % 28) % 28) % N
    v, valid, m = series(c, 'M2')
    z, k = zmax(grouped_scan(v, valid, m, keys['décimales de π']))
    print(f'  M2, clé = décimales de π au décalage 777 : meilleur décalage {k}, z = {z:.1f}')

    print('\n== Pages non résolues')
    hits = []
    for s in secs:
        c = np.asarray(s.runes[:W + 1])
        line = []
        for model in ('M1', 'M2'):
            v, valid, m = series(c, model)
            cand = dict(keys)
            for o in secs:  # autres sections comme clé (chiffré brut et incréments)
                if o.name != s.name and len(o) > valid.size + 10:
                    cand[f'chiffré de {o.name}'] = np.asarray(o.runes)
                    uu = (np.diff(o.runes, prepend=o.runes[0]) % N - 1) % 28
                    cand[f'incréments de {o.name}'] = uu
            best = (0, None, None)
            for name, key in cand.items():
                if key.size <= valid.size + 10:
                    continue
                z, k = zmax(grouped_scan(v, valid, m, key))
                if z > best[0]:
                    best = (z, name, k)
                if z > 6:
                    hits.append((s.name, model, name, k, z, key))
            line.append(f'{model}: z max {best[0]:.1f} ({best[1]}, o={best[2]})')
        print(f'  {s.name:7s} ' + ' | '.join(line), flush=True)

    print(f'\n== Vérification des {len(hits)} candidats z > 6 sur la fenêtre suivante')
    sec = {s.name: s.runes for s in secs}
    for name, model, kname, o, z, key in sorted(hits, key=lambda h: -h[4]):
        c = np.asarray(sec[name][W:2 * W + 1])
        if c.size < 50:
            print(f'  {name} {model} {kname} o={o} z={z:.1f} : section trop courte pour vérifier')
            continue
        v, valid, m = series(c, model)
        g = grouped_ioc_at(v, valid, m, key, o + W)
        print(f'  {name:7s} {model} {kname:28s} o={o:6d} z={z:.1f} → IoC regroupé suivant = {g:.3f}'
              f' ({"CONFIRMÉ" if g > 1.4 else "non reproduit"})')


if __name__ == '__main__':
    main()
