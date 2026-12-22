"""E9 — « Leurs nombres sont la direction » : les sommes gématriques du CHIFFRÉ sont-elles trop souvent premières ?

Indice de Cicada (2016) : « Its words are the map, their meaning is the road, and their numbers are the
direction. » Chaque rune vaut un nombre premier (Gematria Primus). Si Cicada a choisi la clé ou le
texte de façon que certaines sommes soient premières, on doit voir un excès de sommes premières à
l'échelle du mot, de la ligne (ligne de l'image), de la phrase (jusqu'à ⁘) ou de la page.

Modèle nul : on permute aléatoirement toutes les runes d'un groupe de sections en gardant EXACTEMENT la
structure (longueurs des mots, lignes, phrases, pages). Les sommes ont la même parité structurelle, ce qui
compte : une somme de premiers impairs a la parité du nombre de runes non-ᚠ.
Comparaison : les pages résolues (chiffré et clair), sur lesquelles on sait comment Cicada a travaillé.
"""
import os
import random

import numpy as np

from lp import corpus as C
from lp.gematria import INDEX, PRIMES, SEPARATORS

rng = np.random.default_rng(3301)
LIMIT = 200000
SIEVE = np.ones(LIMIT, bool)
SIEVE[:2] = False
for k in range(2, int(LIMIT ** 0.5) + 1):
    if SIEVE[k]:
        SIEVE[k * k::k] = False


def structure(name):
    """Renvoie la liste des runes (indices) et, pour chaque échelle, la liste des groupes (listes de positions)."""
    with open(os.path.join(C.PAGES, name + '.txt'), encoding='utf-8') as fh:
        text = fh.read()
    runes, groups = [], {'mot': [], 'ligne': [], 'phrase': [], 'page': []}
    cur = {k: [] for k in groups}

    def close(*levels):
        for lv in levels:
            if cur[lv]:
                groups[lv].append(cur[lv])
                cur[lv] = []

    prev_blank = False
    for line in text.split('\n'):
        if not line.strip():
            if not prev_blank:
                close('mot', 'ligne', 'page')
            prev_blank = True
            continue
        prev_blank = False
        for ch in line:
            if ch in INDEX:
                i = len(runes)
                runes.append(INDEX[ch])
                for lv in cur:
                    cur[lv].append(i)
            elif ch in SEPARATORS:
                close('mot')
                if ch == '⁘' or ch == '⁜':
                    close('phrase')
        close('ligne')  # fin de ligne de l'image (le mot peut continuer à la ligne suivante)
    close('mot', 'ligne', 'phrase', 'page')
    return runes, groups


def prime_counts(runes, groups):
    vals = np.asarray([PRIMES[r] for r in runes])
    out = {}
    for lv, gs in groups.items():
        sums = np.array([vals[g].sum() for g in gs])
        out[lv] = (int(SIEVE[sums].sum()), len(gs))
    return out


def analyse(title, names, T=2000):
    data = [structure(n) for n in names]
    obs = {lv: [0, 0] for lv in ('mot', 'ligne', 'phrase', 'page')}
    for r, g in data:
        for lv, (k, n) in prime_counts(r, g).items():
            obs[lv][0] += k
            obs[lv][1] += n
    pool = np.concatenate([np.asarray(r) for r, _ in data])
    sims = {lv: [] for lv in obs}
    for _ in range(T):
        perm = rng.permutation(pool)
        off = 0
        tot = {lv: 0 for lv in obs}
        for r, g in data:
            rr = perm[off:off + len(r)]
            off += len(r)
            for lv, (k, _) in prime_counts(rr, g).items():
                tot[lv] += k
        for lv in obs:
            sims[lv].append(tot[lv])
    print(f'\n--- {title}')
    print(f"{'échelle':8s} {'groupes':>7s} {'premières obs':>13s} {'attendu':>8s} {'z':>6s} {'p (excès)':>9s}")
    for lv in obs:
        k, n = obs[lv]
        s = np.array(sims[lv])
        z = (k - s.mean()) / s.std() if s.std() > 0 else float('nan')
        p = (1 + (s >= k).sum()) / (1 + T)
        print(f'{lv:8s} {n:7d} {k:13d} {s.mean():8.1f} {z:6.2f} {p:9.4f}')


def main():
    analyse('PAGES RÉSOLUES — chiffré', C.SOLVED, T=1000)
    analyse('PAGES RÉSOLUES — clair (fichiers solved_*)', ['solved_' + n for n in C.SOLVED], T=1000)
    analyse('PAGES NON RÉSOLUES — chiffré', C.UNSOLVED, T=2000)


if __name__ == '__main__':
    main()


def scan_cluster(W=8, T=2000, Tsim=20000):
    """Grappe de phrases à somme première : probabilité propre à chaque phrase (permutation des runes,
    structure gardée), puis statistique de balayage max_fenêtre Σ 1[premier] comparée à sa loi sous H0
    (Bernoulli indépendantes de probabilités p_i) — la correction « on a regardé partout » est incluse."""
    data = [structure(n) for n in C.UNSOLVED]
    pool = np.concatenate([np.asarray(r) for r, _ in data])
    sent = []  # (section, index global des runes de la phrase)
    off = 0
    for (r, g), n in zip(data, C.UNSOLVED):
        for ph in g['phrase']:
            sent.append((n, np.asarray(ph) + off))
        off += len(r)
    vals = np.asarray([PRIMES[x] for x in pool])
    obs = np.array([SIEVE[vals[ix].sum()] for _, ix in sent], int)
    hit = np.zeros(len(sent))
    for _ in range(T):
        v = vals[rng.permutation(pool.size)]
        hit += [SIEVE[v[ix].sum()] for _, ix in sent]
    p = hit / T

    def scan(x):
        c = np.convolve(x, np.ones(W, int), 'valid')
        return c.max(), int(c.argmax())

    m, at = scan(obs)
    sims = np.array([scan((rng.random(len(p)) < p).astype(int))[0] for _ in range(Tsim)])
    print(f'\n--- Grappe de phrases à somme première (fenêtre de {W} phrases, toutes sections à la suite)')
    print(f'  maximum observé : {m} sur {W} (à partir de la phrase {at}, section {sent[at][0]}) ;'
          f' espérance des p_i dans cette fenêtre = {p[at:at + W].sum():.2f}')
    print(f'  P(max ≥ {m}) sous H0, balayage inclus = {(sims >= m).mean():.4f}')
    print(f'  total : {obs.sum()} phrases à somme première pour {p.sum():.1f} attendues')


if __name__ == '__main__':
    scan_cluster()
