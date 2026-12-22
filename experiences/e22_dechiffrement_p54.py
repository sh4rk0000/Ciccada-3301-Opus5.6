"""E22 — Tentative de DÉCHIFFREMENT réel de p54-55 (dernière section du livre) aux alignements candidats.

E20b a montré que, sur 308 runes, la statistique de regroupement ne distingue pas un vrai livre-clé du bruit.
Seul juge restant : déchiffrer. Au bon alignement, avec la clé k connue (lettre du livre) :
  M1 : c = σ(p) + τ(k) mod 29      M2 : u = Δc − 1 = σ(p) + τ(k) mod 28
1. on estime les décalages t_g = τ(g) de chaque groupe g par montée de coordonnées sur l'IoC du texte fusionné
   x_i = v_i − t_{g_i} (plusieurs redémarrages) : x est alors une substitution monoalphabétique du clair ;
2. on résout la substitution π (valeurs → lettres) par montée avec redémarrages, guidée par le modèle de trigrammes
   du banc (frontières de mots connues : Cicada les conserve).
Score final : log10-probabilité moyenne par symbole (vrai clair LP ≈ −0,83 ; bruit ≈ −2,3).
Contrôles : faux chiffrés de 308 runes (clé-livre connue, σ, τ aléatoires) en M1 et M2 ; et la même procédure
sur un alignement ALÉATOIRE du vrai p54-55 (ce que donne le surajustement).
"""
import re

import numpy as np

from lp import corpus as C
from lp import banc
from lp.gematria import N, LATIN
from lp.translit import text_to_indices
from experiences.e17_cle_livre_regroupee import BOOKS as B17, fetch, series, synthetic
from experiences.e20_bibliotheque import BOOKS as B20

rng = np.random.default_rng(3301)
SEC = C.load('p54-55')


def fit_shifts(v, g, m, restarts=30):
    G = int(g.max()) + 1
    best = (-1, None)
    for _ in range(restarts):
        t = rng.integers(0, m, G)
        for _ in range(6):
            for gg in rng.permutation(G):
                sel = g == gg
                if not sel.any():
                    continue
                rest = (v[~sel] - t[g[~sel]]) % m
                base = np.bincount(rest, minlength=m)
                vals = v[sel]
                scores = []
                for s in range(m):
                    cnt = base + np.bincount((vals - s) % m, minlength=m)
                    scores.append((cnt * (cnt - 1)).sum())
                t[gg] = int(np.argmax(scores))
        x = (v - t[g]) % m
        cnt = np.bincount(x, minlength=m)
        val = m * (cnt * (cnt - 1)).sum() / (x.size * (x.size - 1))
        if val > best[0]:
            best = (val, x.copy())
    return best


def words_of(seq, valid):
    """Découpe une suite (alignée sur les runes de p54-55) en mots selon la structure de la section."""
    words, it = [], iter(range(len(SEC.runes)))
    for w in SEC.words:
        idx = [next(it) for _ in w]
        words.append([seq[i] for i in idx if valid[i]])
    return [w for w in words if w]


def solve_sub(x_full, valid, m, iters=15000, restarts=6):
    """Substitution INJECTIVE (valeurs → lettres distinctes) par recuit simulé guidé par le modèle de trigrammes.
    (Une première version autorisait plusieurs valeurs vers la même lettre : le solveur s'effondrait sur E, S, U.)"""
    lm = banc.lm()
    ref = np.bincount(np.concatenate([np.asarray(w) for w in C.reference_english_words()[:50000]]), minlength=N)
    eng_rank = np.argsort(-ref)
    best = (-9, None)

    def score(pi):
        seq = np.where(valid, pi[x_full % m], 0)
        return lm.score_words(words_of(seq, valid))

    for r in range(restarts):
        cnt = np.bincount(x_full[valid], minlength=m)
        order = np.argsort(-cnt + rng.random(m) * (2.0 if r else 0))
        pi = np.zeros(m, int)
        pi[order] = eng_rank[:m]          # m lettres distinctes (en M2, la lettre la plus rare est laissée de côté)
        spare = list(eng_rank[m:])
        cur = score(pi)
        for it in range(iters):
            T = 0.02 * (1 - it / iters) + 1e-4
            pi2 = pi.copy()
            a = rng.integers(0, m)
            if spare and rng.random() < 0.1:   # échanger avec une lettre inutilisée (M2)
                j = rng.integers(0, len(spare))
                pi2[a], spare_new = spare[j], spare[:j] + [pi[a]] + spare[j + 1:]
            else:
                b = rng.integers(0, m)
                pi2[a], pi2[b] = pi2[b], pi2[a]
                spare_new = spare
            s2 = score(pi2)
            if s2 >= cur or rng.random() < np.exp((s2 - cur) / T):
                pi, cur, spare = pi2, s2, spare_new
        if cur > best[0]:
            best = (cur, pi.copy())
    seq = np.where(valid, best[1][x_full % m], 0)
    txt = ' '.join(''.join(LATIN[i] for i in w) for w in words_of(seq, valid))
    return best[0], txt


def attempt(c, model, key, o):
    v, valid, m = series(c, model)
    g = key[o + np.arange(valid.size)]
    ioc, x = fit_shifts(v[valid], g[valid], m)
    x_full = np.zeros(valid.size, int)
    x_full[valid] = x
    sc, txt = solve_sub(x_full, valid, m)
    return ioc, sc, txt


def main():
    books = {**B17, **B20}
    c = np.asarray(SEC.runes)
    mab = np.array(text_to_indices(fetch(B17['The Mabinogion'])))
    words = C.reference_english_words()
    by_len = {}
    for w in words[:200000]:
        by_len.setdefault(len(w), []).append(w)
    p = np.array([x for w in SEC.words for x in by_len[len(w)][int(rng.integers(len(by_len[len(w)])))]])
    # (vrais mots anglais tirés au hasard, aux longueurs exactes des mots de p54-55 : le découpage en mots est juste)
    print('== Contrôles positifs (clé = Mabinogion au décalage 5555, σ, τ aléatoires, 308 runes)')
    for model in ('M1', 'M2'):
        fake = synthetic(p, mab, 5555, model)
        ioc, sc, txt = attempt(fake, model, mab, 5555)
        print(f'  {model} : IoC fusionné {ioc:.2f}, score LM {sc:.3f}\n      « {txt[:110]}… »')
    print('\n== Contrôle de surajustement : vrai p54-55, alignement aléatoire dans le Mabinogion')
    for model in ('M1', 'M2'):
        ioc, sc, txt = attempt(c, model, mab, int(rng.integers(0, mab.size - 400)))
        print(f'  {model} : IoC fusionné {ioc:.2f}, score LM {sc:.3f}\n      « {txt[:110]}… »')

    print('\n== Candidats de p54-55 (E17, E20)')
    import os
    from experiences.e17_cle_livre_regroupee import HERE
    cands = []
    for f in ('e17_cle_livre_regroupee.txt', 'e20_bibliotheque.txt'):
        txt = open(os.path.join(HERE, 'resultats', f), encoding='utf-8').read()
        cands += re.findall(r'p54-55 (M[12]) (.+?) o=(\d+) z=([\d.]+) : section trop courte', txt)
    cache = {}
    for model, book, o, z in cands:
        if book not in cache:
            cache[book] = np.array(text_to_indices(fetch(books[book])))
        ioc, sc, txt = attempt(c, model, cache[book], int(o))
        print(f'  {model} {book:36s} o={int(o):8d} : IoC fusionné {ioc:.2f}, score LM {sc:.3f}\n      « {txt[:110]}… »',
              flush=True)


if __name__ == '__main__':
    main()
