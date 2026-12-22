"""E19 — La clé avance-t-elle d'un cran par MOT, par PHRASE ou par LIGNE (et non par rune) ?

Si la lettre de clé est constante sur une unité (mot, phrase, ligne d'image), les runes d'une même unité
partagent τ(k) : en modèle additif, c = σ(p) + const ; en chaîne, u = σ(p) + const (mod 28). Deux positions
d'une même unité coïncident alors avec la probabilité de l'anglais (≈ 0,066) au lieu de ≈ 1/29, QUELS QUE
SOIENT σ, τ et la clé elle-même (aucune hypothèse sur la suite des clés).
Statistique : taux de coïncidence entre paires de positions d'une même unité, comparé à l'attendu
(fréquences réelles) ; z. Contrôles positifs : vrais chiffres à clé constante par mot / par phrase, sur de
l'anglais ; contrôle négatif : chaîne à clé par rune.
"""
import random
from collections import defaultdict

import numpy as np

from lp import corpus as C
from lp.corpus import Section
from lp.gematria import N
from lp import banc

prng = random.Random(3301)


def unit_ids(s, unit):
    """Identifiant d'unité pour chaque rune de la section."""
    if unit == 'mot':
        return list(s.word_id)
    if unit == 'ligne':
        ids, cur = [], 0
        for i, lb in enumerate(s.line_break):
            cur += lb
            ids.append(cur)
        return ids
    if unit == 'phrase':
        groups = banc.sentence_groups(s.name)
        ids = [0] * len(s)
        for g, pos in enumerate(groups):
            for i in pos:
                ids[i] = g
        return ids


def coincidence(seqs_units, m):
    pairs = obs = 0
    allv = np.concatenate([np.asarray(v)[mask] for v, _, mask in seqs_units])
    f = np.bincount(allv, minlength=m) / allv.size
    s2 = (f ** 2).sum()
    for vals, ids, mask in seqs_units:
        groups = defaultdict(list)
        for v, g, ok in zip(vals, ids, mask):
            if ok:
                groups[g].append(v)
        for vs in groups.values():
            n = len(vs)
            if n > 1:
                pairs += n * (n - 1) // 2
                cnt = np.bincount(vs, minlength=m)
                obs += int((cnt * (cnt - 1) // 2).sum())
    exp = pairs * s2
    return pairs, obs, exp, (obs - exp) / np.sqrt(exp * (1 - s2))


def run(title, secs, units=('mot', 'phrase', 'ligne')):
    print(f'\n--- {title}')
    for unit in units:
        for model in ('additif', 'chaîne'):
            data = []
            for s in secs:
                c = np.asarray(s.runes)
                ids = unit_ids(s, unit)
                if model == 'additif':
                    data.append((c, ids, np.ones(c.size, bool)))
                else:
                    d = np.diff(c, prepend=c[0]) % N
                    u = (d - 1) % 28
                    mask = d != 0
                    mask[0] = False
                    data.append((u, ids, mask))
            p, o, e, z = coincidence(data, N if model == 'additif' else 28)
            print(f'  clé par {unit:6s} {model:8s} paires {p:8d}  coïncidences {o:6d}  attendu {e:8.1f}  z = {z:+.1f}')


def synthetic(unit):
    """Faux chiffré en chaîne, clé constante par mot ou par phrase (σ, τ aléatoires), clair = vrai clair LP
    disposé dans la structure des sections résolues (pour avoir des phrases)."""
    out = []
    sigma = list(range(N))
    prng.shuffle(sigma)
    for n in C.SOLVED:
        sec = C.load_plain(n)
        s = Section(n)
        s.runes, s.word_id, s.pos, s.wlen, s.line_break = [], sec.word_id, sec.pos, sec.wlen, sec.line_break
        ids = unit_ids(C.load(n), unit) if unit != 'rune' else list(range(len(sec)))
        keys = {}
        c = prng.randrange(N)
        for x, g in zip(sec.runes, ids):
            k = keys.setdefault(g, prng.randrange(28))
            c = (c + 1 + (sigma[x] % 28 + k) % 28) % N
            s.runes.append(c)
        out.append(s)
    return out


def main():
    run('CONTRÔLE POSITIF : chaîne, clé constante par mot', synthetic('mot'), units=('mot',))
    run('CONTRÔLE POSITIF : chaîne, clé constante par phrase', synthetic('phrase'), units=('phrase',))
    run('CONTRÔLE NÉGATIF : chaîne, clé par rune', synthetic('rune'), units=('mot', 'phrase'))
    run('LIBER PRIMUS (9 sections non résolues)', C.unsolved())


if __name__ == '__main__':
    main()
