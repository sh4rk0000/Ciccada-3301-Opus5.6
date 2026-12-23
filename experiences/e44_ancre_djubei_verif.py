"""E44 — vérification sceptique de « la paire ᛞᛄᚢ•ᛒᛖᛁ comme ancre locale pour une clé-livre ».

On réutilise les fonctions d'E44 (import, sans modification du fichier) et l'on ajoute des contrôles que l'agent
n'a pas faits. Seuils fixés AVANT de regarder le Liber Primus : ceux d'E44 (Z1 = 4, Bonferroni α = 5 %), et pour
le balayage « sans ancre » (V2) un Bonferroni recalculé sur TOUTES les positions des deux modèles.

  V1  Témoins plus exigeants, passant par TOUT le pipeline (filtre z1 ≥ 4 compris) :
      - chiffre en chaîne GÉNÉRAL : s = F[p, k], table arbitraire (une permutation indépendante de la clé par
        lettre claire, réduite dans 1..28), pas la forme σ(p) + τ(k) du témoin d'E44 ;
      - livre-clé tiré parmi TOUS les livres de plus de 20 000 runes (E44 ne prenait que des livres > 300 000) ;
      - 8 témoins exacts + 8 témoins « autre édition » à 0,1 % d'indels, chacun noyé parmi 5 leurres :
        on compte la réussite RÉELLE (filtre + seuil, bon livre, o1 à ±20), et non le z2 au vrai o1 (E44
        contournait le filtre) ; l'étape 3 part de l'o1 TROUVÉ.
  V2  Balayage M2 SANS l'ancre : l'ancre écarte 39 % des o1 en chaîne ; si l'hypothèse « même clair aux deux
      occurrences » est fausse, la clé pourrait s'y trouver. On refait étapes 1-2 sur toutes les positions.
  V3  Témoin négatif M1 réaliste (chiffré en CHAÎNE aléatoire avec doublets 1/151, analysé en additif ;
      E44 utilisait des runes uniformes, sans le déficit de doublets du LP).
  V4  Les deux meilleurs o1 du LP (M2 pg10, M1 pg1004) : test sur moitiés de p27-32 (une vraie clé donne
      z ≈ 20 sur chaque moitié), et contrôle de l'ancre elle-même.
"""
import importlib.util
import os
import sys
import time

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location('e44', os.path.join(HERE, 'experiences', 'e44_ancre_djubei.py'))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
from lp import corpus as C  # noqa: E402
from lp.gematria import N  # noqa: E402

T0 = time.time()
rng = np.random.default_rng(4401)
E.rng = np.random.default_rng(4402)   # graine distincte de celle d'E44 (réplication indépendante des parties aléatoires)


def t():
    return f'[{time.time() - T0:.0f} s]'


def chiffrer_general(p, k, F, model, c0):
    """Chaîne générale : s = F[p, k] (1..28), doublets 1/151 ; additif général : c = F[p, k] (0..28)."""
    if model == 'M1':
        return F[p, k] % N
    s = F[p, k].copy()
    s[rng.random(s.size) < 1 / 151] = 0
    return (c0 + np.cumsum(s)) % N


def table(model):
    """Table F[p, k] réaliste : pour chaque lettre de clé k, p ↦ F[p, k] est une permutation indépendante
    (déchiffrable). En chaîne, réduite dans 1..28 : une seule collision par k, comme σ(p) mod 28 dans E44.
    (Une première version prenait les permutations dans l'autre axe, non injective en p : trop facile, corrigée.)"""
    if model == 'M1':
        return np.array([rng.permutation(N) for _ in range(N)]).T
    return np.array([1 + rng.permutation(N) % 28 for _ in range(N)]).T


def faux(cle, plain, model, taux):
    ok, _, o2_de = E.ancre(cle, model)
    o1s = np.nonzero(ok)[0]
    for _ in range(1000):
        o1 = int(o1s[rng.integers(o1s.size)])
        o2s = o2_de(o1)
        o2s = o2s[(o2s >= 0) & (o2s + E.C2.size <= cle.size)]
        if o2s.size:
            break
    o2 = int(o2s[rng.integers(o2s.size)])
    st = int(rng.integers(0, plain.size - 5000))
    p1 = plain[st:st + E.C1.size].copy()
    p2 = plain[st + 3000:st + 3000 + E.C2.size].copy()
    p2[E.I2:E.I2 + 6] = p1[E.I1:E.I1 + 6]
    F = table(model)
    if taux:
        E.rng = rng
        k1 = E.edition_degradee(cle[o1:o1 + E.C1.size + 50], taux)[:E.C1.size].astype(np.int64)
        k2 = E.edition_degradee(cle[o2:o2 + E.C2.size + 50], taux)[:E.C2.size].astype(np.int64)
    else:
        k1 = cle[o1:o1 + E.C1.size].astype(np.int64)
        k2 = cle[o2:o2 + E.C2.size].astype(np.int64)
    c1 = chiffrer_general(p1, k1, F, model, int(E.C1[0]))
    c2 = chiffrer_general(p2, k2, F, model, int(E.C2[0]))
    return c1, c2, o1, o2


def main():
    print(__doc__)
    livres, _ = E.charger_corpus()
    print(f'Corpus : {len(livres)} textes, {sum(b.size for b in livres.values()):,} runes  {t()}')
    # seuil d'E44 (recalculé ici pour vérifier) et seuil « toutes positions »
    nt = {'M1': 0, 'M2': 0}
    npos = 0
    for b in livres.values():
        if b.size < E.C1.size + 10:
            continue
        for m in nt:
            nt[m] += int(E.ancre(b, m)[0].sum())
        npos += b.size - E.C1.size + 1
    Z2 = float(norm.isf(E.ALPHA / (nt['M1'] + nt['M2'])))
    Z2all = float(norm.isf(E.ALPHA / (2 * npos)))
    print(f'Seuil E44 recalculé : N_tot = {nt["M1"] + nt["M2"]:,}, z2 > {Z2:.2f} ; sans ancre : {2 * npos:,} essais, '
          f'z2 > {Z2all:.2f}  {t()}\n')

    plain = np.array([x for w in C.reference_english_words()[300000:] for x in w], np.int64)  # autre partie de G&P
    moyens = [k for k, b in livres.items() if b.size > 20000]
    print(f'V1 — témoins chaîne GÉNÉRALE (table F arbitraire), livre-clé parmi {len(moyens)} livres > 20 000 runes,'
          f' pipeline complet (filtre compris) :')
    for model, taux, n in (('M2', 0.0, 6), ('M1', 0.0, 2), ('M2', 0.001, 8)):
        ok2 = ok3 = 0
        for j in range(n):
            choix = list(rng.choice(moyens, 6, replace=False))
            cle = livres[choix[0]]
            c1, c2, o1, o2 = faux(cle, plain, model, taux)
            res, _ = E.analyser({k: livres[k] for k in choix}, c1, c2, model, Z2)
            mu, sd = E.nul(cle, c1, model)
            zv = float((E.ioc_groupe(cle, [o1], c1, model)[0] - mu) / sd)
            # réussite : bon livre, o1 à ±20 près (avec indels, le meilleur alignement peut être décalé), z2 > seuil
            trouve = bool(res) and res[0][1] == choix[0] and abs(res[0][2] - o1) <= 20 and res[0][0] > Z2
            ok2 += trouve
            s3 = ''
            if trouve:
                ob = res[0][2]
                nn, z3, o2b, pe = E.etape3(cle, ob, c2, model)   # o2 imposés par l'o1 TROUVÉ, pas le vrai
                r3 = o2b is not None and abs(o2b - o2) <= 20 and pe * nn < E.ALPHA
                ok3 += r3
                s3 = f' ; étape 3 : {nn} o2, z3 = {z3:.1f}, p×n = {min(1, pe * nn):.4f} → {"OK" if r3 else "manqué"}'
            best = f'{res[0][0]:.1f}' if res else 'aucun candidat'
            dec = f' (o1 trouvé − vrai = {res[0][2] - o1})' if res and res[0][1] == choix[0] else ''
            print(f'  {model} indels {taux * 100:.1f} % : clé {choix[0][:28]:28s} (L = {cle.size:8d}) z2 au vrai o1 = '
                  f'{zv:5.1f}, meilleur du pipeline = {best}{dec} → {"RETROUVÉ" if trouve else "MANQUÉ"}{s3}  {t()}')
        print(f'  → {model} indels {taux * 100:.1f} % : pipeline {ok2}/{n}, étape 3 {ok3}/{n}')

    print('\nV3 — témoin négatif M1 réaliste (chaîne aléatoire, doublets 1/151, analysée en additif), 6 livres :')
    choix = list(rng.choice([k for k, b in livres.items() if b.size > 300000], 6, replace=False))
    for rep in range(2):
        s = rng.integers(1, N, E.C1.size)
        s[rng.random(s.size) < 1 / 151] = 0
        cneg = np.cumsum(s) % N
        res, st = E.analyser({k: livres[k] for k in choix}, cneg, None, 'M1', Z2)
        print(f'  rép. {rep}: {st["n_o1"]:,} o1, {st["n_f1"]} retenus, z2 max {res[0][0] if res else float("nan"):.2f}'
              f' (seuil {Z2:.2f})  {t()}')

    print('\nV4 — meilleurs o1 du LP rapportés par E44, test par moitiés de p27-32 (vraie clé : z ≈ 20 chacune) :')
    for model, nom, o1 in (('M2', 'pg10.txt', 1566631), ('M1', 'pg1004.txt', 302726)):
        b = livres[nom]
        h = E.C1.size // 2
        zz = []
        for c, off in ((E.C1[:h], o1), (E.C1[h:], o1 + h)):
            mu, sd = E.nul(b, c, model)
            zz.append(float((E.ioc_groupe(b, [off], c, model)[0] - mu) / sd))
        print(f'  {model} {nom} o1 = {o1} : z moitié 1 = {zz[0]:.2f}, moitié 2 = {zz[1]:.2f}')
    c1, c2 = E.C1, E.C2
    print(f'  ancre : c1[27] = {c1[27]}, c2[301] = {c2[301]} (différents → lettre de clé 0 différente en chaîne) ;'
          f' p54-55 finit sur la paire (n = {c2.size}, paire en {E.I2}..{E.I2 + 5})')

    print('\nV2 — LP, modèle chaîne M2, étapes 1-2 sur TOUTES les positions (sans l\'ancre) :')
    res = []
    nf = 0
    for nom, b in livres.items():
        if b.size < c1.size + 10:
            continue
        ok, _, _ = E.ancre(b, 'M2')
        z1 = E.filtre(b, c1, 'M2')
        cand = np.nonzero(z1 >= E.Z1)[0]
        if cand.size > E.MAX_KEEP:
            cand = cand[np.argsort(-z1[cand])[:E.MAX_KEEP]]
        nf += cand.size
        if cand.size:
            mu, sd = E.nul(b, c1, 'M2')
            z2 = (E.ioc_groupe(b, cand, c1, 'M2') - mu) / sd
            for k in np.argsort(-z2)[:3]:
                res.append((float(z2[k]), nom, int(cand[k]), bool(ok[cand[k]])))
    res.sort(reverse=True)
    print(f'  {nf:,} retenus à l\'étape 1 ; 8 meilleurs z2 (seuil sans ancre {Z2all:.2f}) :  {t()}')
    for z2, nom, o1, comp in res[:8]:
        print(f'      z2 = {z2:6.2f}  {nom[:55]:55s} o1 = {o1:8d}  {"compatible" if comp else "HORS ancre"}')
    print(f'  → {"SIGNAL" if res and res[0][0] > Z2all else "aucun o1 au-dessus du seuil (négatif étendu aux o1 hors ancre)"}')
    print(f'\nDurée totale {t()}')


if __name__ == '__main__':
    main()
