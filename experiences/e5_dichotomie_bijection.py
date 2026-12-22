"""E5 — Dichotomie « bijection » : le chiffre est-il inversible rune par rune ?

Proposition. Supposons que, pour chaque position i, le chiffrement p_i ↦ c_i soit une BIJECTION de Z/29
qui dépend seulement d'un état e_i (clé, chiffré passé, position…), et que la suite des états soit
indépendante du clair. Alors, pour chaque état e, exactement une lettre L(e) donne c_i = c_{i-1}
(l'antécédent de c_{i-1}). Donc
        P(doublet en i) = Σ_L π_L · q_L(i),   avec π_L = P(L(e_i) = L) et Σ_L π_L = 1,
où q_L(i) = P(p_i = L | longueur du mot, position dans le mot).
Avec π uniforme on retrouve 1/29 (Vigenère). Pour descendre à 0,66 % il faut que π se concentre sur
des lettres RARES, et le profil positionnel des doublets doit alors être celui de ces lettres rares.

E2 a testé chaque lettre seule. Ici on ajuste le MÉLANGE contraint (π dans le simplexe, 28 degrés de
liberté) par maximum de vraisemblance et on le compare au modèle nul (taux constant, 1 paramètre),
qui correspond aux chiffres NON bijectifs (saut de clé sur collision, etc. — cf. E3).
Contrôles : positif (chaîne bijective synthétique où l'état choisit L parmi des lettres rares),
négatif (doublets posés au hasard). p-valeur par bootstrap paramétrique sous le meilleur mélange.
"""
import random

import numpy as np
from scipy.optimize import minimize

from lp import corpus as C
from lp.gematria import N, RUNES, LATIN
from experiences.e2_lettre_fantome import profiles, observations, synthetic_chain  # noqa: F401

rng = random.Random(3301)
nrng = np.random.default_rng(3301)


def grouped(obs, q):
    keys = sorted({k for k, _ in obs})
    ix = {k: j for j, k in enumerate(keys)}
    tot = np.zeros(len(keys))
    dbl = np.zeros(len(keys))
    for k, d in obs:
        tot[ix[k]] += 1
        dbl[ix[k]] += d
    Q = np.array([[q[L, a, b] for (a, b) in keys] for L in range(N)])  # N × K
    return tot, dbl, Q


def ll_mix(theta, tot, dbl, Q):
    w = np.exp(theta - theta.max())
    pi = w / w.sum()
    P = np.clip(pi @ Q, 1e-12, 1 - 1e-12)
    return -(dbl * np.log(P) + (tot - dbl) * np.log(1 - P)).sum()


def fit_mix(tot, dbl, Q, starts=12):
    best = None
    rare = np.argsort(Q.mean(axis=1))  # lettres les plus rares d'abord
    inits = [np.zeros(N)]
    for L in rare[:8]:
        t = np.full(N, -6.0)
        t[L] = 0
        inits.append(t)
    inits += [nrng.normal(0, 2, N) for _ in range(starts - len(inits))]
    for t0 in inits:
        r = minimize(ll_mix, t0, args=(tot, dbl, Q), method='L-BFGS-B')
        if best is None or r.fun < best.fun:
            best = r
    w = np.exp(best.x - best.x.max())
    return -best.fun, w / w.sum()


def ll_null(tot, dbl):
    r = dbl.sum() / tot.sum()
    return (dbl * np.log(r) + (tot - dbl) * np.log(1 - r)).sum()


def delta(tot, dbl, Q, starts=6):
    llm, pi = fit_mix(tot, dbl, Q, starts)
    return llm - ll_null(tot, dbl), pi


def analyse(title, obs, q, boot=0):
    """Δ = log-vrais(meilleur mélange bijectif) − log-vrais(nul non bijectif).

    Le mélange a 28 paramètres libres : Δ est positif même sous le nul. On compare donc Δ observé à
    DEUX distributions simulées : sous le nul (doublets à taux constant) et sous le meilleur mélange.
    Si elles se recouvrent, le test n'a pas de puissance et la question est indécidable par ce biais.
    """
    tot, dbl, Q = grouped(obs, q)
    d_obs, pi = delta(tot, dbl, Q, starts=12)
    E = (pi @ Q * tot).sum()
    top = np.argsort(-pi)[:5]
    print(f'\n--- {title} : {int(dbl.sum())} doublets')
    print(f'  Δ observé = {d_obs:+.2f} ; doublets attendus sous le mélange = {E:.1f}')
    print('  poids π :', ', '.join(f'{RUNES[L]} {LATIN[L]} {pi[L]:.2f}' for L in top))
    if not boot:
        return d_obs
    r = dbl.sum() / tot.sum()
    P1 = pi @ Q
    sims = {}
    for name, P in (('nul (non bijectif)', np.full_like(P1, r)), ('mélange (bijectif)', P1)):
        sims[name] = np.array([delta(tot, nrng.binomial(tot.astype(int), P).astype(float), Q)[0]
                               for _ in range(boot)])
    for name, d in sims.items():
        print(f'  sous {name:20s}: Δ = {d.mean():+6.2f} ± {d.std():5.2f} ;'
              f' P(Δ ≥ observé) = {(1 + (d >= d_obs).sum()) / (1 + boot):.3f}')
    a, b = sims['nul (non bijectif)'], sims['mélange (bijectif)']
    auc = (b[:, None] > a[None, :]).mean()
    print(f'  pouvoir de séparation (AUC nul vs bijectif) = {auc:.2f}  (0,5 = aucun, 1 = parfait)')
    return d_obs


def bijective_chain(words, letters, rng):
    """Chiffre bijectif : à chaque position l'état tire la lettre « répétée » L parmi `letters`,
    puis c_i = c_{i-1} si p_i = L, sinon une valeur ≠ c_{i-1} (bijection aléatoire des 28 autres lettres)."""
    from lp.corpus import Section
    s = Section('synthétique bijective')
    c = rng.randrange(N)
    for w in words:
        for k, x in enumerate(w):
            L = rng.choice(letters)
            if x == L:
                pass
            else:
                others = [v for v in range(N) if v != L]
                targets = [v for v in range(N) if v != c]
                rng.shuffle(targets)
                c = targets[others.index(x)]
            s.runes.append(c)
            s.pos.append(k)
            s.wlen.append(len(w))
    return s


def main():
    ref = C.reference_english_words()
    q, _ = profiles(ref)
    rares = [RUNES.index(r) for r in 'ᛠᛡᚫᛟᛇᛄᛉ']
    start = rng.randrange(len(ref) - 4000)
    words = ref[start:start + 2900]

    analyse('CONTRÔLE POSITIF (chaîne bijective, L tiré parmi 7 lettres rares)',
            observations([bijective_chain(words, rares, rng)]), q, boot=60)
    neg = [(k, rng.random() < 86 / 12947) for k, _ in observations(C.unsolved())]
    analyse('CONTRÔLE NÉGATIF (doublets posés au hasard, taux 0,66 %)', neg, q, boot=60)
    analyse('LIBER PRIMUS (12 956 runes, 86 doublets)', observations(C.unsolved()), q, boot=150)


if __name__ == '__main__':
    main()
