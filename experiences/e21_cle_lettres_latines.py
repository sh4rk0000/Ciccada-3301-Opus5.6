"""E21 — Clé-livre lue en LETTRES LATINES (A..Z, 26 valeurs) et non translittérée en runes.

E17, E18 et E20 translittèrent la clé en runes (TH → ᚦ, ING → ᛝ…), ce qui fixe un alignement précis. Si
Cicada a pris les lettres latines de la clé (une lettre par rune chiffrée, sans fusionner les digrammes),
l'alignement est tout autre. Le test par regroupement s'applique tel quel avec 26 groupes (il reste
indépendant de toute substitution τ : 26 lettres → décalages mod 29 ou mod 28).
Livres : tous ceux d'E17, E18 (Liber AL, messages de Cicada) et E20, depuis le cache sources/textes.
Même protocole : fenêtre de 400 runes, z sur tous les décalages, vérification des candidats z > 6.
"""
import re

import numpy as np

from lp import corpus as C
from experiences.e17_cle_livre_regroupee import (BOOKS as B17, fetch, grouped_scan, series, zmax, grouped_ioc_at, W,
                                                 synthetic)
from experiences.e18_regroupement_etendu import liber_al, cicada_messages
from experiences.e20_bibliotheque import BOOKS as B20

LAT = 26


def latin(text):
    return np.array([ord(ch) - 65 for ch in re.sub(r'[^A-Z]', '', text.upper())])


def grouped_scan_m(vals, valid, m, key, groups=LAT, block=4000):
    """Variante de grouped_scan pour une clé à `groups` valeurs."""
    vals = np.asarray(vals)[valid]
    cols = np.arange(valid.size)[valid]
    L = key.size - valid.size
    out = np.empty(L)
    G = groups * m
    for start in range(0, L, block):
        o = np.arange(start, min(start + block, L))
        K = key[o[:, None] + cols[None, :]]
        flat = (np.arange(o.size)[:, None] * G + K * m + vals[None, :]).ravel()
        cnt = np.bincount(flat, minlength=o.size * G).reshape(o.size, groups, m)
        ng = cnt.sum(axis=2)
        num = (cnt * (cnt - 1)).sum(axis=(1, 2))
        den = (ng * (ng - 1)).sum(axis=1)
        out[start:start + o.size] = m * num / np.maximum(den, 1)
    return out


def ioc_at(vals, valid, m, key, o):
    cols = np.arange(valid.size)[valid]
    if o + valid.size > key.size:
        return float('nan')
    cnt = np.zeros((LAT, m))
    np.add.at(cnt, (key[o + cols], np.asarray(vals)[valid]), 1)
    ng = cnt.sum(axis=1)
    return m * (cnt * (cnt - 1)).sum() / max((ng * (ng - 1)).sum(), 1)


def main():
    keys = {}
    for name, gid in {**B17, **B20}.items():
        try:
            keys[name] = latin(fetch(gid))
        except Exception:
            pass
    keys['Liber AL vel Legis'] = latin(liber_al())
    keys['Messages signés de Cicada'] = latin(cicada_messages())
    print(f'{len(keys)} textes, {sum(k.size for k in keys.values())} lettres au total')

    # contrôle positif : clé = lettres latines du Liber AL au décalage 2 222, σ et τ aléatoires (τ : 26 → Z/29)
    rng = np.random.default_rng(3301)
    words = C.reference_english_words()
    p = np.array([x for w in words[7000:7200] for x in w][:W + 1])
    tau = rng.permutation(29)[:LAT]
    sig = rng.permutation(29)
    kk = tau[keys['Liber AL vel Legis'][2222:2222 + p.size]]
    for model in ('M1', 'M2'):
        c = (sig[p] + kk) % 29 if model == 'M1' else np.cumsum(1 + (sig[p] % 28 + kk % 28) % 28) % 29
        v, valid, m = series(c, model)
        z, k = zmax(grouped_scan_m(v, valid, m, keys['Liber AL vel Legis']))
        print(f'contrôle positif {model} : décalage {k} (attendu 2222), z = {z:.1f}')

    secs = C.unsolved()
    hits = []
    for s in secs:
        c = np.asarray(s.runes[:W + 1])
        line = []
        for model in ('M1', 'M2'):
            v, valid, m = series(c, model)
            best = (0, None)
            for name, key in keys.items():
                if key.size <= valid.size + 10:
                    continue
                z, k = zmax(grouped_scan_m(v, valid, m, key))
                best = max(best, (z, name))
                if z > 6:
                    hits.append((s.name, model, name, k, z))
            line.append(f'{model}: z max {best[0]:.1f} ({best[1]})')
        print(f'  {s.name:7s} ' + ' | '.join(line), flush=True)
    sec = {s.name: s.runes for s in secs}
    confirmed = 0
    print(f'\n== Vérification des {len(hits)} candidats z > 6')
    for name, model, book, o, z in sorted(hits, key=lambda h: -h[4]):
        c = np.asarray(sec[name][W:2 * W + 1])
        if c.size < 50:
            print(f'  {name} {model} {book} o={o} z={z:.1f} : section trop courte')
            continue
        v, valid, m = series(c, model)
        g = ioc_at(v, valid, m, keys[book], o + W)
        confirmed += g > 1.4
        print(f'  {name:7s} {model} {book:38s} o={o:8d} z={z:.1f} → suivant {g:.3f}'
              f' ({"CONFIRMÉ" if g > 1.4 else "non reproduit"})')
    print(f'\nConfirmés : {confirmed}')


if __name__ == '__main__':
    main()
