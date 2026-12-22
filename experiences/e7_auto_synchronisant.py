"""E7 — Le chiffre est-il auto-synchronisant (clé = fonction secrète des m runes chiffrées précédentes) ?

Motivation : la paire de mots ᛞᛄᚢ•ᛒᛖᛁ apparaît deux fois (début de p27-32, fin du livre). Dans un chiffre
auto-synchronisant, c_i = σ_{ctx_i}(p_i) où ctx_i = (c_{i-m}, …, c_{i-1}) et σ_ctx est une permutation SECRÈTE
quelconque (table de 29^m permutations) : un même clair, après un même contexte, redonne le même chiffré.

Test indépendant de la table : à contexte fixé, c_i est une substitution monoalphabétique du clair, donc
deux positions de MÊME contexte ont la même rune chiffrée avec probabilité Σ f_L² ≈ 0,06 (anglais),
au lieu de ≈ 1/29 = 0,0345 sans dépendance. On compte les coïncidences entre toutes les paires de positions
de même contexte (m = 1..4) et on calcule un z par rapport à l'attendu (fréquences réelles des runes).
Variante : contexte = (c_{i-1}, position dans le mot).
Contrôles positifs : vrais chiffres auto-synchronisants à table aléatoire (m = 1, 2, 3) sur de l'anglais.
"""
import random
from collections import defaultdict

import numpy as np

from lp import corpus as C
from lp.gematria import N

rng = random.Random(3301)


def coincidences(sections, m, use_pos=False):
    """Coïncidences entre positions de même contexte.

    L'attendu tient compte de la suppression des doublets : sachant c_{i-1} = a, P(c_i = a) = d (taux de
    doublets observé) et les autres runes se partagent 1 - d au prorata de leur fréquence. Sans cette
    correction, la seule rareté des doublets produit un faux signal à m = 1 (z ≈ 7,6).
    """
    groups = defaultdict(list)
    for s in sections:
        r = s.runes
        for i in range(m, len(r)):
            groups[(tuple(r[i - m:i]), s.pos[i] if use_pos else 0)].append(r[i])
    allr = np.concatenate([np.asarray(s.runes) for s in sections])
    f = np.bincount(allr, minlength=N) / allr.size
    d = sum(int((np.diff(s.runes) == 0).sum()) for s in sections) / sum(len(s) - 1 for s in sections)
    q2 = np.array([d * d + (((1 - d) * np.delete(f, a) / (1 - f[a])) ** 2).sum() for a in range(N)])
    pairs = obs = 0
    exp = var = 0.0
    for (ctx, _), vals in groups.items():
        n = len(vals)
        if n < 2:
            continue
        npairs = n * (n - 1) // 2
        pairs += npairs
        cnt = np.bincount(vals, minlength=N)
        obs += int((cnt * (cnt - 1) // 2).sum())
        pr = q2[ctx[-1]]
        exp += npairs * pr
        var += npairs * pr * (1 - pr)
    z = (obs - exp) / np.sqrt(var) if pairs else float('nan')
    return pairs, obs, exp, z


def selfsync(words, m, rng):
    """Vrai chiffre auto-synchronisant : table aléatoire de permutations indexée par les m runes précédentes."""
    from lp.corpus import Section
    table = {}
    s = Section(f'auto-synchro m={m}')
    hist = [rng.randrange(N) for _ in range(m)]
    for w in words:
        for k, x in enumerate(w):
            ctx = tuple(hist[-m:])
            if ctx not in table:
                perm = list(range(N))
                rng.shuffle(perm)
                table[ctx] = perm
            c = table[ctx][x]
            hist.append(c)
            s.runes.append(c)
            s.pos.append(k)
            s.wlen.append(len(w))
    return s


def random_section(n, rng, chain=False):
    """Runes aléatoires ; avec chain=True, chaîne c_i = c_{i-1} + s_i (s_i ≠ 0 sauf 1 fois sur 151)."""
    from lp.corpus import Section
    s = Section('aléatoire')
    c = rng.randrange(N)
    for _ in range(n):
        if chain:
            c = c if rng.random() < 1 / 151 else (c + rng.randrange(1, N)) % N
        else:
            c = rng.randrange(N)
        s.runes.append(c)
    s.pos = [0] * n
    return s


def table(title, sections):
    print(f'\n--- {title}')
    print(f"{'contexte':22s} {'paires':>9s} {'coïnc. obs':>10s} {'attendu':>9s} {'z':>7s}")
    for m in (1, 2, 3, 4):
        p, o, e, z = coincidences(sections, m)
        print(f'{"m = " + str(m) + " runes":22s} {p:9d} {o:10d} {e:9.1f} {z:7.2f}')
    p, o, e, z = coincidences(sections, 1, use_pos=True)
    print(f'{"(c_i-1, pos. dans mot)":22s} {p:9d} {o:10d} {e:9.1f} {z:7.2f}')


def main():
    ref = C.reference_english_words()
    start = rng.randrange(len(ref) - 4000)
    words = ref[start:start + 2900]  # ≈ 12 000 runes, comme le corpus réel
    for m in (1, 2, 3):
        table(f'CONTRÔLE POSITIF : chiffre auto-synchronisant, m = {m}', [selfsync(words, m, rng)])
    table('CONTRÔLE NÉGATIF : runes aléatoires (12 956)', [random_section(12956, rng)])
    table('CONTRÔLE NÉGATIF : chaîne aléatoire à doublets rares (12 956)', [random_section(12956, rng, chain=True)])
    table('LIBER PRIMUS (9 sections non résolues)', C.unsolved())


if __name__ == '__main__':
    main()
