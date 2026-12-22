"""E17 — Clé = texte d'un livre lié à Cicada : test par REGROUPEMENT, indépendant des substitutions inconnues.

E10-E10c : une clé-livre combinée par des substitutions σ, τ choisies n'est pas détectable sans connaître
σ, τ. Mais si l'on dispose du BON livre, correctement aligné, on peut regrouper les positions du chiffré
selon la lettre de clé qui leur correspond : à l'intérieur d'un groupe, τ(k) est constant, donc
  modèle additif M1 : c = σ(p) + const       modèle chaîne M2 : u = Δc − 1 = σ(p) + const (mod 28)
est une simple substitution de l'anglais → IoC ≈ 1,7 dans chaque groupe, QUELS QUE SOIENT σ et τ.
On balaie toutes les positions de départ o dans le livre ; statistique : IoC moyen pondéré des groupes sur une
fenêtre de W = 400 runes (début de chaque section) ; z par rapport à la distribution sur tous les o.
Puissance attendue : z ≈ 11 au bon alignement ; bruit maximal sur ~10⁶ décalages ≈ 5.
Livres (Projet Gutenberg, translittérés avec l'orthographe du LP, lp/translit.py) : Emerson (Self-Reliance),
Blake (Marriage of Heaven and Hell ; Songs of Innocence and Experience), The Mabinogion, Marc Aurèle,
Tao Te King, Ainsi parlait Zarathoustra, La République, la Bible (King James), et le clair résolu du LP.
Contrôle positif : chiffré synthétique (clair = Guerre et Paix, clé = Emerson au décalage 12 345,
σ et τ aléatoires) en M1 et en M2.
"""
import os
import re
import subprocess
import time

import numpy as np

from lp import corpus as C
from lp.gematria import N
from lp.translit import text_to_indices

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(HERE, 'sources', 'textes')
BOOKS = {
    'Emerson, Essays (Self-Reliance)': 2944,
    'Emerson, Essays (recueil)': 16643,
    'Blake, Marriage of Heaven and Hell': 45315,
    'Blake, Songs of Innocence and Experience': 1934,
    'The Mabinogion': 5160,
    'Marc Aurèle, Meditations': 2680,
    'Tao Te King (Legge)': 216,
    'Nietzsche, Zarathustra': 1998,
    'Platon, La République': 1497,
    'Bible King James': 10,
}
W = 400
rng = np.random.default_rng(3301)


def fetch(gid):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f'pg{gid}.txt')
    if not os.path.exists(path):
        url = f'https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt'
        subprocess.run(['curl', '-sS', '-L', '--max-time', '120', '-o', path, url], check=True)
    txt = open(path, encoding='utf-8', errors='ignore').read()
    m1 = re.search(r'\*\*\* ?START OF.*?\*\*\*', txt)
    m2 = re.search(r'\*\*\* ?END OF', txt)
    return txt[m1.end() if m1 else 0: m2.start() if m2 else len(txt)]


def grouped_scan(vals, valid, m, key, block=4000):
    """IoC moyen pondéré des groupes (par lettre de clé) pour chaque décalage o de la clé."""
    vals = np.asarray(vals)[valid]
    cols = np.arange(valid.size)[valid]
    L = key.size - valid.size
    out = np.empty(L)
    G = N * m
    for start in range(0, L, block):
        o = np.arange(start, min(start + block, L))
        K = key[o[:, None] + cols[None, :]]
        flat = (np.arange(o.size)[:, None] * G + K * m + vals[None, :]).ravel()
        cnt = np.bincount(flat, minlength=o.size * G).reshape(o.size, N, m)
        ng = cnt.sum(axis=2)
        num = (cnt * (cnt - 1)).sum(axis=(1, 2))
        den = (ng * (ng - 1)).sum(axis=1)
        out[start:start + o.size] = m * num / np.maximum(den, 1)
    return out


def series(c, model):
    c = np.asarray(c)
    if model == 'M1':
        return c, np.ones(c.size, bool), N
    d = np.diff(c, prepend=c[0]) % N
    u = (d - 1) % 28
    valid = d != 0
    valid[0] = False
    return u, valid, 28


def zmax(scores):
    mu, sd = scores.mean(), scores.std()
    k = int(scores.argmax())
    return (scores[k] - mu) / sd, k


def synthetic(p, key, off, model):
    sigma = rng.permutation(N)
    tau = rng.permutation(N)
    k = key[off:off + p.size]
    if model == 'M1':
        return (sigma[p] + tau[k]) % N
    s = 1 + (sigma[p] % 28 + tau[k] % 28) % 28
    return np.cumsum(s) % N


def main():
    t0 = time.time()
    keys = {}
    for name, gid in BOOKS.items():
        keys[name] = np.array(text_to_indices(fetch(gid)))
    keys['Liber Primus, clair résolu'] = np.array([x for n in C.SOLVED for x in C.load_plain(n).runes])
    for name, k in keys.items():
        print(f'  {name:42s} {k.size:9d} runes')

    words = C.reference_english_words()
    p = np.array([x for w in words[5000:5200] for x in w][:W + 1])
    emer = keys['Emerson, Essays (Self-Reliance)']
    print('\n== Contrôles positifs (clé = Emerson au décalage 12 345, σ et τ aléatoires)')
    for model in ('M1', 'M2'):
        c = synthetic(p, emer, 12345, model)
        v, valid, m = series(c, model)
        z, k = zmax(grouped_scan(v, valid, m, emer))
        print(f'  {model} : meilleur décalage {k} (attendu 12345 ; M2 décalé de 0), z = {z:.1f}')
    v, valid, m = series(rng.integers(0, N, W + 1), 'M2')
    z, k = zmax(grouped_scan(v, valid, m, emer))
    print(f'  contrôle négatif (chiffré aléatoire, M2) : z max = {z:.1f}')

    print(f'\n== Pages non résolues : fenêtre des {W} premières runes de chaque section')
    hits = []
    for s in C.unsolved():
        c = np.asarray(s.runes[:W + 1])
        line = []
        for model in ('M1', 'M2'):
            v, valid, m = series(c, model)
            best = (0, None, None)
            for name, key in keys.items():
                if key.size <= valid.size + 10:
                    continue
                z, k = zmax(grouped_scan(v, valid, m, key))
                if z > best[0]:
                    best = (z, name, k)
                if z > 6:
                    hits.append((s.name, model, name, k, z))
            line.append(f'{model}: z max {best[0]:.1f} ({best[1]}, décalage {best[2]})')
        print(f'  {s.name:7s} ' + ' | '.join(line), f'[{time.time() - t0:.0f} s]', flush=True)
    print('\nCandidats z > 6 (à vérifier sur la fenêtre suivante) :', len(hits))
    verify(hits, keys)


def grouped_ioc_at(vals, valid, m, key, o):
    cols = np.arange(valid.size)[valid]
    if o + valid.size > key.size:
        return float('nan')
    K = key[o + cols]
    cnt = np.zeros((N, m))
    np.add.at(cnt, (K, np.asarray(vals)[valid]), 1)
    ng = cnt.sum(axis=1)
    return m * (cnt * (cnt - 1)).sum() / max((ng * (ng - 1)).sum(), 1)


def verify(hits, keys):
    """Un vrai alignement se reproduit sur la fenêtre suivante (runes W..2W) au décalage o + W :
    IoC regroupé ≈ 1,7 ; un faux retombe à ≈ 1,0."""
    secs = {s.name: s.runes for s in C.unsolved()}
    print(f'\n== Vérification sur la fenêtre suivante ({len(hits)} candidats)')
    for name, model, book, o, z in sorted(hits, key=lambda h: -h[4]):
        c = np.asarray(secs[name][W:2 * W + 1])
        if c.size < 50:
            print(f'  {name} {model} {book} o={o} z={z:.1f} : section trop courte pour vérifier')
            continue
        v, valid, m = series(c, model)
        g = grouped_ioc_at(v, valid, m, keys[book], o + W)
        print(f'  {name:7s} {model} {book:34s} o={o:8d} z={z:.1f} → fenêtre suivante IoC regroupé = {g:.3f}'
              f' ({"CONFIRMÉ" if g > 1.4 else "non reproduit"})')


if __name__ == '__main__':
    main()
