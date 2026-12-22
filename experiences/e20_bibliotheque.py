"""E20 — Test par regroupement (E17) sur une bibliothèque élargie de textes spirituels et philosophiques.

Même protocole qu'E17 (indépendant des substitutions σ, τ ; fenêtre de 400 runes ; vérification de chaque
candidat z > 6 sur la fenêtre suivante). Textes du Projet Gutenberg choisis pour leur proximité avec le
discours du Liber Primus (initiation, ego, divinité intérieure, mysticisme, philosophie).
"""
import numpy as np

from lp import corpus as C
from lp.translit import text_to_indices
from experiences.e17_cle_livre_regroupee import fetch, grouped_scan, series, zmax, grouped_ioc_at, W

BOOKS = {
    'The Kybalion': 14209, 'Bhagavad Gita (Arnold)': 2388, 'Dhammapada (Müller)': 2017, 'Upanishads (Paramananda)': 3283,
    'Épictète, Enchiridion': 45109, 'Gibran, The Prophet': 58585, 'Thoreau, Walden': 205, 'Whitman, Leaves of Grass': 1322,
    'Milton, Paradise Lost': 26, 'Dante, Divine Comedy (Longfellow)': 1004, 'Hesse, Siddhartha': 2500,
    'Sun Tzu, Art of War': 132, 'Machiavel, Le Prince': 1232, 'Carus, Gospel of Buddha': 35895,
    'Spinoza, Ethics': 3800, 'Kant, Critique of Pure Reason': 4280, 'Descartes, Discourse on Method': 59,
    'Emerson, Nature': 29433, 'Blake, Poems': 574, 'Lao Tseu, Tao Te Ching (Goddard)': 49965,
    'Boèce, Consolation of Philosophy': 14328, 'Thomas a Kempis, Imitation of Christ': 1653,
}


def main():
    keys = {}
    for name, gid in BOOKS.items():
        try:
            k = np.array(text_to_indices(fetch(gid)))
        except Exception as exc:  # livre absent ou téléchargement impossible
            print(f'  {name:38s} indisponible ({exc.__class__.__name__})')
            continue
        if k.size > 2000:
            keys[name] = k
            print(f'  {name:38s} {k.size:8d} runes')
    total = sum(k.size for k in keys.values())
    print(f'  total : {total} décalages par fenêtre')
    secs = C.unsolved()
    hits = []
    print(f'\n== Pages non résolues : fenêtre des {W} premières runes')
    for s in secs:
        c = np.asarray(s.runes[:W + 1])
        line = []
        for model in ('M1', 'M2'):
            v, valid, m = series(c, model)
            best = (0, None, None)
            for name, key in keys.items():
                z, k = zmax(grouped_scan(v, valid, m, key))
                if z > best[0]:
                    best = (z, name, k)
                if z > 6:
                    hits.append((s.name, model, name, k, z))
            line.append(f'{model}: z max {best[0]:.1f} ({best[1]})')
        print(f'  {s.name:7s} ' + ' | '.join(line), flush=True)
    print(f'\n== Vérification des {len(hits)} candidats z > 6 sur la fenêtre suivante')
    sec = {s.name: s.runes for s in secs}
    confirmed = 0
    for name, model, book, o, z in sorted(hits, key=lambda h: -h[4]):
        c = np.asarray(sec[name][W:2 * W + 1])
        if c.size < 50:
            print(f'  {name} {model} {book} o={o} z={z:.1f} : section trop courte pour vérifier')
            continue
        v, valid, m = series(c, model)
        g = grouped_ioc_at(v, valid, m, keys[book], o + W)
        confirmed += g > 1.4
        print(f'  {name:7s} {model} {book:38s} o={o:8d} z={z:.1f} → IoC regroupé suivant = {g:.3f}'
              f' ({"CONFIRMÉ" if g > 1.4 else "non reproduit"})')
    print(f'\nConfirmés : {confirmed}')


if __name__ == '__main__':
    main()
