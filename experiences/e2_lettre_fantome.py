"""E2 — La « lettre fantôme » : un doublet du chiffré trahit-il une lettre précise du clair ?

Modèle en chaîne (le seul compatible avec la suppression des doublets) :
    c_i = c_{i-1} + s_i (mod 29),  s_i ≠ 0 sauf si le clair p_i vaut une lettre L.
Alors « doublet en i » ⇔ « p_i = L ». Les séparateurs de mots étant conservés par Cicada,
on connaît pour chaque rune chiffrée la longueur ℓ de son mot et sa position k dans le mot.
Sous H_L, P(doublet en i) = q_L(ℓ_i, k_i) = P(lettre en position k = L | mot de longueur ℓ),
estimée sur un corpus anglais translittéré en runes (Guerre et Paix, ~570 000 mots) et,
en contrôle, sur le clair des pages résolues du Liber Primus.

Pour chaque L on calcule :
  E_L      nombre de doublets attendu sous H_L (doit être ≈ 86),
  LLR_forme  log-vraisemblance de H_L avec un facteur d'échelle λ ajusté (λ q_L) moins celle
             du modèle nul (taux constant) : teste la FORME du profil positionnel, pas le taux.
Hypothèse supplémentaire H_dd : « doublet ⇔ lettre doublée dans le clair (p_i = p_{i-1}) ».
Contrôle positif : on fabrique un faux chiffré en chaîne à partir d'un texte anglais avec L = ᛠ (EA)
et on vérifie que le test désigne bien ᛠ.
"""
import random
from collections import defaultdict

import numpy as np

from lp import corpus as C
from lp.gematria import N, RUNES, LATIN

LMAX = 12  # longueurs ≥ 12 regroupées


def key(l, k):
    l2 = min(l, LMAX)
    return (l2, min(k, l2 - 1))


def profiles(words):
    """q[L][(ℓ,k)] et q_dd[(ℓ,k)] estimés sur une liste de mots (listes d'indices), lissage de Laplace léger."""
    tot = defaultdict(float)
    cnt = np.zeros((N, LMAX + 1, LMAX), float)
    dd = defaultdict(float)
    prev_last = None
    for w in words:
        l = len(w)
        for k, x in enumerate(w):
            kk = key(l, k)
            tot[kk] += 1
            cnt[x, kk[0], kk[1]] += 1
            if k == 0:
                dd[kk] += prev_last == x
            else:
                dd[kk] += w[k - 1] == x
        prev_last = w[-1]
    q = np.zeros_like(cnt)
    qdd = {}
    for kk, t in tot.items():
        q[:, kk[0], kk[1]] = (cnt[:, kk[0], kk[1]] + 0.01) / (t + 0.01 * N)
        qdd[kk] = (dd[kk] + 0.01) / (t + 0.02)
    return q, qdd


def observations(sections):
    """Pour chaque paire adjacente : (ℓ, k) de la 2e rune et indicateur de doublet."""
    obs = []
    for s in sections:
        for i in range(1, len(s)):
            obs.append((key(s.wlen[i], s.pos[i]), s.runes[i] == s.runes[i - 1]))
    return obs


def llr_table(obs, q, qdd):
    y = np.array([d for _, d in obs], float)
    D, n = y.sum(), len(y)
    r = D / n
    ll0 = D * np.log(r) + (n - D) * np.log(1 - r)
    rows = []
    hyps = [(RUNES[L] + ' ' + LATIN[L], np.array([q[L, a, b] for (a, b), _ in obs])) for L in range(N)]
    hyps.append(('lettre doublée (p_i = p_{i-1})', np.array([qdd[kk] for kk, _ in obs])))
    for name, qi in hyps:
        E = qi.sum()
        lam = D / E  # MLE approchée du facteur d'échelle (exacte quand λq ≪ 1)
        pi = np.clip(lam * qi, 1e-9, 1 - 1e-9)
        ll = (y * np.log(pi) + (1 - y) * np.log(1 - pi)).sum()
        pstrict = np.clip(qi, 1e-9, 1 - 1e-9)
        ll_strict = (y * np.log(pstrict) + (1 - y) * np.log(1 - pstrict)).sum()
        rows.append((name, E, ll - ll0, ll_strict - ll0))
    return D, n, rows


def report(title, obs, q, qdd, top=8):
    D, n, rows = llr_table(obs, q, qdd)
    print(f'\n--- {title} : {int(D)} doublets sur {n} paires')
    print(f"{'hypothèse':34s} {'E (attendu)':>11s} {'LLR forme':>10s} {'LLR strict':>10s}")
    for name, E, llr, lls in sorted(rows, key=lambda t: -t[2])[:top]:
        print(f'{name:34s} {E:11.1f} {llr:10.2f} {lls:10.1f}')
    return rows


def synthetic_chain(words, L, rng):
    """Faux chiffré en chaîne : s_i = 0 si p_i = L, sinon s_i uniforme sur 1..28 (clé aléatoire)."""
    from lp.corpus import Section
    s = Section('synthétique')
    c = rng.randrange(N)
    for w in words:
        for k, x in enumerate(w):
            c = c if x == L else (c + rng.randrange(1, N)) % N
            s.runes.append(c)
            s.pos.append(k)
            s.wlen.append(len(w))
    return s


def main():
    rng = random.Random(3301)
    ref = C.reference_english_words()
    lp_plain = [w for n in C.SOLVED for w in C.load_plain(n).words]
    print(f'Corpus de référence : {len(ref)} mots anglais en runes ; clair LP résolu : {len(lp_plain)} mots')
    q_en, qdd_en = profiles(ref)
    q_lp, qdd_lp = profiles(lp_plain)
    obs = observations(C.unsolved())

    # contrôle positif : un vrai chiffré en chaîne avec L = EA, même taille que le corpus réel
    start = rng.randrange(len(ref) - 4000)
    fake = synthetic_chain(ref[start:start + 2900], RUNES.index('ᛠ'), rng)
    report('CONTRÔLE POSITIF (chaîne synthétique, L = ᛠ EA)', observations([fake]), q_en, qdd_en, top=4)

    # contrôle négatif : chiffré uniforme avec doublets tirés au hasard (même taux)
    neg = []
    for kk, _ in obs:
        neg.append((kk, rng.random() < 86 / len(obs)))
    report('CONTRÔLE NÉGATIF (doublets placés au hasard)', neg, q_en, qdd_en, top=4)

    report('LIBER PRIMUS — référence Guerre et Paix', obs, q_en, qdd_en, top=10)
    report('LIBER PRIMUS — référence clair LP résolu', obs, q_lp, qdd_lp, top=10)

    # profil positionnel observé
    from collections import Counter
    pos = Counter(min(k[1], 7) for k, d in obs if d)
    allpos = Counter(min(k[1], 7) for k, d in obs)
    print('\nPosition dans le mot de la 2e rune du doublet (0 = début de mot, 7 = 7 et plus) :')
    print('  observé :', ' '.join(f'{p}:{pos[p]}' for p in range(8)))
    print('  attendu si indifférent :', ' '.join(f'{p}:{86 * allpos[p] / len(obs):.1f}' for p in range(8)))


if __name__ == '__main__':
    main()
