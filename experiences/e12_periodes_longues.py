"""E12 — Clé périodique de LONGUE période, dans le modèle additif ET dans le modèle en chaîne.

Motivation (E8) : les deux occurrences de ᛞᛄᚢ•ᛒᛖᛁ sont séparées de 274 runes en position dans la section
(28 contre 302) et de 6 395 runes dans le flux du livre. Une clé de période P divisant l'écart
(P ∈ {2, 137, 274} ou {5, 1279, 6395}) chiffrerait deux fois le même clair de la même façon.

Statistique : IoC moyen des colonnes (positions ≡ r mod P), sur
  c (modèle additif c = p + k) et u = (Δc − 1) mod 28 (modèle en chaîne : u = σ(p) + k mod 28 ; à clé de
  période P, chaque colonne de u est une substitution de l'anglais, IoC ≈ 1,7 quel que soit σ).
Doublets : placeholders (on garde l'alignement), exclus du comptage.
Balayage P = 2..2000 sur le flux du livre ; et, section par section, P = 2..len/4.
Contrôles positifs : chiffre en chaîne et chiffre additif de période 1279 (et 274) sur de l'anglais.
Seuil : IoC moyen des colonnes — sous H0, il fluctue d'autant plus que P est grand (≈ 10 runes par colonne
à P = 1279) ; on calcule un z contre la distribution obtenue par permutation aléatoire des positions.
"""
import random

import numpy as np

from lp import corpus as C
from lp.gematria import N

rng = np.random.default_rng(3301)
prng = random.Random(3301)


def col_ioc(x, valid, P, m):
    """IoC moyen pondéré des colonnes mod P (x entiers dans [0, m), valid = masque)."""
    idx = np.arange(x.size) % P
    xs, cs = x[valid], idx[valid]
    cnt = np.zeros((P, m))
    np.add.at(cnt, (cs, xs), 1)
    n = cnt.sum(axis=1)
    pairs = (n * (n - 1)).sum()
    if pairs == 0:
        return np.nan
    return m * (cnt * (cnt - 1)).sum() / pairs


def series(c):
    c = np.asarray(c)
    d = (np.diff(c)) % N
    u = (d - 1) % 28
    valid = d != 0
    return u, valid


def scan(x, valid, m, Ps, nperm=20):
    obs = np.array([col_ioc(x, valid, P, m) for P in Ps])
    # bruit : même statistique après permutation des positions (casse toute périodicité)
    null = []
    for _ in range(nperm):
        perm = rng.permutation(x.size)
        null.append([col_ioc(x[perm], valid[perm], P, m) for P in Ps])
    null = np.array(null)
    z = (obs - null.mean(axis=0)) / null.std(axis=0)
    return obs, z


def english(n):
    words = C.reference_english_words()
    st = prng.randrange(len(words) - n)
    flat = [x for w in words[st:st + n] for x in w]
    return np.array(flat[:n])


def make_chain(p, P):
    key = rng.integers(0, 28, P)
    sigma = rng.permutation(N) % 28
    c = [int(rng.integers(N))]
    for i, x in enumerate(p):
        c.append((c[-1] + 1 + (sigma[x] + key[i % P]) % 28) % N)
    return np.array(c[1:])


def make_add(p, P):
    key = rng.integers(0, N, P)
    return (p + key[np.arange(p.size) % P]) % N


def report(title, c, Ps, flag=(2, 5, 137, 274, 1279)):
    c = np.asarray(c)
    u, valid = series(c)
    oc, zc = scan(c, np.ones(c.size, bool), N, Ps)
    ou, zu = scan(u, valid, 28, Ps)
    print(f'\n--- {title} ({c.size} runes)')
    for name, o, z in (('additif (c)', oc, zc), ('chaîne (u)', ou, zu)):
        k = int(np.nanargmax(z))
        print(f'  {name:12s} meilleur P = {Ps[k]:4d} : IoC colonnes = {o[k]:.3f}, z = {z[k]:+.1f} ;'
              f' |z| > 5 pour {int((np.abs(z) > 5).sum())} périodes sur {len(Ps)}')
        print('               périodes motivées par E8 : ' + ', '.join(
            f'P={P}: z={z[Ps.index(P)]:+.1f}' for P in flag if P in Ps))


def main():
    Ps = list(range(2, 2001))
    n = 12956
    p = english(n)
    report('CONTRÔLE POSITIF : chaîne, clé de période 1279', make_chain(p, 1279), Ps)
    report('CONTRÔLE POSITIF : additif, clé de période 1279', make_add(p, 1279), Ps)
    report('CONTRÔLE NÉGATIF : chaîne à clé aléatoire non périodique', make_chain(p, n), Ps)
    corpus = np.concatenate([s.runes for s in C.unsolved()])
    report('LIBER PRIMUS — flux du livre', corpus, Ps)
    print('\n--- Section par section (P = 2..len/4)')
    for s in C.unsolved():
        Pss = list(range(2, max(3, len(s) // 4)))
        c = np.asarray(s.runes)
        u, valid = series(c)
        ou, zu = scan(u, valid, 28, Pss, nperm=10)
        oc, zc = scan(c, np.ones(c.size, bool), N, Pss, nperm=10)
        ku, kc = int(np.nanargmax(zu)), int(np.nanargmax(zc))
        print(f'  {s.name:7s} chaîne : P={Pss[ku]:4d} z={zu[ku]:+.1f}   additif : P={Pss[kc]:4d} z={zc[kc]:+.1f}'
              f'   ({len(Pss)} périodes)')


if __name__ == '__main__':
    main()


def recheck(cands=(('p3-7', 'additif', 244), ('p40-53', 'additif', 288), ('p33-39', 'chaîne', 189),
                   ('p23-26', 'chaîne', 240), ('p8-14', 'additif', 240), ('p40-53', 'chaîne', 40)), nperm=400):
    """Les meilleurs z section par section, recalculés avec beaucoup plus de permutations (10 → 400) :
    avec 10 permutations, l'écart-type du bruit est mal estimé et les z sont gonflés."""
    print(f'\n--- Contre-vérification des meilleurs candidats ({nperm} permutations)')
    secs = {s.name: np.asarray(s.runes) for s in C.unsolved()}
    for name, model, P in cands:
        c = secs[name]
        if model == 'chaîne':
            x, valid = series(c)
            m = 28
        else:
            x, valid, m = c, np.ones(c.size, bool), N
        obs = col_ioc(x, valid, P, m)
        null = np.array([col_ioc(x[pm], valid[pm], P, m) for pm in (rng.permutation(x.size) for _ in range(nperm))])
        print(f'  {name:7s} {model:8s} P={P:4d} : IoC colonnes = {obs:.3f}, z = {(obs - null.mean()) / null.std():+.1f},'
              f' p empirique = {(1 + (null >= obs).sum()) / (1 + nperm):.4f}')
    print('  (environ 7 000 périodes testées au total : un p de 1/400 est attendu par hasard une vingtaine de fois)')


if __name__ == '__main__':
    recheck()
