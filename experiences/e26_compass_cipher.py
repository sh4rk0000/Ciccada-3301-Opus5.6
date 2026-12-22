"""E26 — Le « Compass Cipher » (vidéo de The Hasbeen, 11/10/2025) : atbash, albam, achbi et décalages.

Thèse de la vidéo : les symboles des illustrations du Liber Primus désignent des transformations fixes de la
Gematria Primus — atbash (rotation de 180° de la table : i → 28 − i), albam (pliage : échange des deux moitiés,
i ↔ i + 15 pour i ≤ 13, 14 fixe), achbi (pliage puis rotation : atbash dans chaque moitié) — suivies de
décalages (« index shift »). Sur la page du koan elle retrouve « atbash puis +3 », solution déjà connue. L'auteur
dit lui-même que l'application directe aux sections non résolues « did not translate ».

Proposition. Toute composition de transformations fixes (atbash, albam, achbi, décalages) est une PERMUTATION
de Z/29, appliquée identiquement à chaque rune : l'indice de coïncidence est invariant par permutation. Les
sections non résolues ont un IoC ≈ 1,00 (anglais ≈ 1,7) : aucune composition ne peut donner de l'anglais.
Conséquence : ces transformations ne peuvent servir qu'en combinaison avec une clé variable ; elles sont alors
absorbées par les substitutions inconnues σ, τ, auxquelles les tests E10–E25 sont indifférents.
Vérification numérique : toutes les compositions (identité/atbash/albam/achbi, puis 29 décalages, et l'ordre
inverse) sur les 9 sections, IoC et score du banc (modèle de langue) ; contrôle : la page du koan.
"""
import numpy as np

from lp import corpus as C
from lp import banc
from lp.gematria import N, to_latin
from lp.stats import ioc


def atbash(i):
    return 28 - i


def albam(i):
    return i + 15 if i <= 13 else (i - 15 if i >= 15 else 14)


def achbi(i):
    return 13 - i if i <= 13 else (43 - i if i >= 15 else 14)


BASE = {'identité': lambda i: i, 'atbash': atbash, 'albam': albam, 'achbi': achbi}


def compositions():
    for bn, b in BASE.items():
        for s in range(N):
            yield f'{bn} puis +{s}', (lambda i, b=b, s=s: (b(i) + s) % N)
            yield f'+{s} puis {bn}', (lambda i, b=b, s=s: b((i + s) % N))


def main():
    rng = np.random.default_rng(3301)
    perms = list(compositions())
    assert all(sorted(f(i) for i in range(N)) == list(range(N)) for _, f in perms), 'pas une permutation'
    print(f'{len(perms)} compositions, toutes des permutations de Z/29 (vérifié)')
    koan = C.load('0_koan_1')
    f = dict(perms)['atbash puis +3']
    dec = [f(c) for c in koan.runes]
    print(f'Contrôle, page du koan, « atbash puis +3 » : « {to_latin(dec[:60])}… »'
          f" (identique au clair publié : {dec == C.load_plain('0_koan_1').runes})")
    print('\nSections non résolues : IoC avant / après la meilleure composition, et meilleur score du banc')
    secs = {s.name: s.runes for s in C.unsolved()}
    for name, r in secs.items():
        before = ioc(r)
        after = max(ioc([f(c) for c in r]) for _, f in perms)
        best = max(((banc.lm().score_words([[f(c) for c in w] for w in C.load(name).words]), n) for n, f in perms))
        print(f'  {name:7s} IoC {before:.4f} → max après composition {after:.4f} (invariant) ;'
              f' meilleur score LM {best[0]:.3f} ({best[1]}) — anglais ≈ −0,83, bruit ≈ −2,3')


if __name__ == '__main__':
    main()
