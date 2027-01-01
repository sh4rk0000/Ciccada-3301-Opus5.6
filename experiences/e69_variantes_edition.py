"""E69 — Le détecteur E52 voit-il la clé quand Cicada a utilisé une AUTRE ÉDITION du texte ?

Les exclusions de clés-textes (≈ 84 000 textes) ne valent que pour une édition proche de celle testée. E52 tolère des
insertions et suppressions de LETTRES isolées (puissance 50 % à 1 %), et des blocs insérés (notes : E58). Mais deux
éditions réelles diffèrent autrement : orthographe, modernisation, nombres, abréviations, mots changés ou omis.

Témoins : faux LP en chaîne dont la clé est le texte TRANSFORMÉ (l'édition supposée de Cicada), détecteur E52 en
configuration rapide (celle des balayages E62/E63/E67) appliqué au texte ORIGINAL (notre édition).
Transformations :
  us        orthographe américaine (colour → color, -ise → -ize, centre → center…)
  moderne   archaïsmes modernisés (thou/thee → you, thy → your, hath → has, doth → does, -eth → -s)
  nombres   chiffres écrits en lettres (12 → twelve)
  abrev     abréviations développées (Mr. → Mister, & → and, St. → Saint…)
  mots-P    une fraction P des mots remplacés par un autre mot du texte (divergence d'édition générique)
  omis-P    une fraction P des mots supprimés
Mesure : z_S, z_AB et « candidat » (critère E56) pour chaque transformation, sur plusieurs textes et tirages.
"""
import re
import sys
import time

import numpy as np

import experiences.e52_cle_continue_sections as E52
from experiences.e17_cle_livre_regroupee import fetch
from experiences.e43_cle_livre_tolerante import translits, Cle
from experiences.e62_pipeline_unifie import regle_rapide, e52_resume

T0 = time.time()
RNG = np.random.default_rng(69)

US = [(r'\b(\w+?)our\b', r'\1or'), (r'\b(\w+?)ise\b', r'\1ize'), (r'\b(\w+?)ised\b', r'\1ized'),
      (r'\b(\w+?)ising\b', r'\1izing'), (r'\b(\w+?)tre\b', r'\1ter'), (r'\b(\w+?)lled\b', r'\1led'),
      (r'\bgrey\b', 'gray'), (r'\bshew', 'show'), (r'\bto-day\b', 'today'), (r'\bconnexion', 'connection')]
MOD = [(r'\bthou\b', 'you'), (r'\bthee\b', 'you'), (r'\bthy\b', 'your'), (r'\bthine\b', 'your'), (r'\bye\b', 'you'),
       (r'\bhath\b', 'has'), (r'\bdoth\b', 'does'), (r'\bart\b', 'are'), (r'\bshalt\b', 'shall'), (r'\bwilt\b', 'will'),
       (r'\b(\w{3,}?)eth\b', r'\1s'), (r'\b(\w{3,}?)est\b(?<!\bbest)(?<!\brest)', r'\1')]
ABR = [(r'\bMr\.', 'Mister'), (r'\bMrs\.', 'Missus'), (r'\bDr\.', 'Doctor'), (r'\bSt\.', 'Saint'), (r'&', 'and'),
       (r'\bviz\.', 'namely'), (r'\betc\.', 'et cetera'), (r'\bi\.e\.', 'that is'), (r'\be\.g\.', 'for example')]
UNITS = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen ' \
        'seventeen eighteen nineteen'.split()
TENS = 'x x twenty thirty forty fifty sixty seventy eighty ninety'.split()


def en_lettres(n):
    if n < 20:
        return UNITS[n]
    if n < 100:
        return TENS[n // 10] + ('' if n % 10 == 0 else ' ' + UNITS[n % 10])
    if n < 1000:
        return UNITS[n // 100] + ' hundred' + ('' if n % 100 == 0 else ' and ' + en_lettres(n % 100))
    if n < 1_000_000:
        return en_lettres(n // 1000) + ' thousand' + ('' if n % 1000 == 0 else ' ' + en_lettres(n % 1000))
    return ' '.join(UNITS[int(d)] for d in str(n))


def applique(t, regles):
    for a, b in regles:
        t = re.sub(a, b, t, flags=re.I)
    return t


def mots(t, p, omis):
    w = t.split()
    out = []
    for x in w:
        r = RNG.random()
        if r < p:
            if not omis:
                out.append(w[int(RNG.integers(len(w)))])
            continue
        out.append(x)
    return ' '.join(out)


def transforme(t, nom):
    if nom == 'identite':
        return t
    if nom == 'us':
        return applique(t, US)
    if nom == 'moderne':
        return applique(t, MOD)
    if nom == 'nombres':
        return re.sub(r'\d+', lambda m: en_lettres(int(m.group())), t)
    if nom == 'abrev':
        return applique(t, ABR)
    if nom.startswith('mots-'):
        return mots(t, float(nom[5:]), False)
    if nom.startswith('omis-'):
        return mots(t, float(nom[5:]), True)
    raise ValueError(nom)


def ecart(a, b):
    """Part de lettres différentes (distance approximative) entre deux translittérations : via difflib sur un extrait."""
    import difflib
    n = min(len(a), len(b), 60000)
    sm = difflib.SequenceMatcher(None, a[:n].tobytes(), b[:n].tobytes(), autojunk=False)
    return 1 - sm.ratio()


def main():
    regle_rapide()
    gids = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [10, 131, 2944]
    noms = sys.argv[2].split(',') if len(sys.argv) > 2 else \
        ['identite', 'us', 'moderne', 'nombres', 'abrev', 'mots-0.005', 'mots-0.01', 'mots-0.02', 'omis-0.01',
         'omis-0.02', 'mots-0.05']
    essais = 2
    for gid in gids:
        brut = fetch(gid)
        k0 = translits(brut)['LP']
        for nom in noms:
            kt = translits(transforme(brut, nom))['LP']
            d = ecart(k0, kt)
            res_l = []
            for _ in range(essais):
                secs, _ = E52.faux_lp(kt, 0.0)
                s, se, _ = e52_resume(E52.analyse(secs, Cle(k0), saut=False))
                res_l.append(f'{s} {"CANDIDAT" if se else "manqué"}')
            print(f'[{time.time() - T0:6.0f}s] pg{gid} {nom:11s} écart {100 * d:5.2f} % | ' + ' | '.join(res_l), flush=True)


if __name__ == '__main__':
    main()
