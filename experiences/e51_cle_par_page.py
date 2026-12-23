"""E51 — Clé-livre qui repart d'un point QUELCONQUE du livre à chaque PAGE (modèle en chaîne).

Pourquoi. Les détecteurs de clé-livre précédents (E17 rigide, E43 tolérant à des dérives ≤ 64, E44 départ libre par
SECTION) supposent une clé continue sur toute une section. Un chiffreur à la main peut très bien rouvrir le livre à une
page quelconque pour chaque page du Liber Primus : la clé repart alors d'un décalage o_j libre et indépendant pour
chaque page j. Sur une seule page (≈ 200-270 runes) le pic du bon décalage est au niveau du bruit maximal, mais sur les
58 pages le nombre de pics au-dessus du bruit doit dépasser l'attendu. (Bonus : une clé qui repart à chaque page est
naturellement robuste aux insertions/suppressions rares de l'édition, qui ne cassent que la fin d'une page.)

Modèle (chaîne, cf. E17) : u_i = Δc_i − 1 (mod 28) = F(p_i, k_i) aux positions sans doublet ; à l'intérieur d'un
groupe de positions partageant la même lettre de clé, u est une substitution de l'anglais (IoC ≈ 1,7), quels que soient
σ, τ (ou une table F[p, k] générale).

Unités « pages » (FIXÉES AVANT tout calcul sur le LP) : blocs séparés par une ligne vide dans
sources/LiberPrayground/pages/<section>.txt, pour les 9 sections non résolues, en gardant les blocs d'au moins
60 runes (on écarte 5 blocs de 0, 0, 0, 9 et 14 runes) → 58 pages, 12 896 runes. La première rune de chaque page est
exclue (son Δc traverse la frontière de page).

Statistique par page j et par livre : score(o) = IoC regroupé (E17) de la page pour la clé livre[o : o + n_j], pour
TOUS les décalages o ; z_j(o) = (score(o) − moyenne_o) / écart-type_o ; Z_j = max_o z_j(o).
Calcul exact et rapide : num(o) = Σ sur les paires (a < b) de la page à u égal de [clé[o+a] = clé[o+b]] (tableaux
d'égalité précalculés par écart d), den(o) par sommes cumulées des lettres de clé ; identique à grouped_scan d'E17
(vérifié à 0 près ci-dessous).

Statistiques agrégées par livre (fixées d'avance) :
  S1 = Σ_j Z_j  (somme des meilleurs z par page) ; loi nulle par simulation : R pages de bruit en chaîne (u uniforme,
       doublets au taux 1/151) de MÊMES longueurs que chaque page, μ_S = Σ_j moyenne_r Z_{r,j},
       z_S1 = (S1 − μ_S) / √(58 σ̂² (1 + 1/R))  (l'incertitude de la moyenne simulée est incluse).
  S2 = nombre de pages avec Z_j ≥ q95 (quantile 95 % des Z nuls du même livre) ; p-valeur binomiale avec
       p0 = (dépassements nuls + 1) / (pages nulles + 2).
  (NB : une première version utilisait un seuil absolu Z ≥ 5,0 ; un essai à blanc sur témoins seuls, AVANT tout
  passage sur le LP, a montré que le Z nul médian vaut déjà ≈ 5 (queue lourde du score par page) : remplacé par q95.)
Seuils (fixés AVANT de regarder le LP) : risque global α = 0,01, Bonferroni sur 11 livres × 2 statistiques = 22 tests
→ p < 4,5e-4 par test (z_S1 > 3,32). Vérification sur données indépendantes : un livre retenu doit AUSSI donner
z_S1 > 2,33 séparément sur les pages de rang pair et sur les pages de rang impair (deux moitiés disjointes du LP).
Et aucun « déchiffrement » sans texte anglais lisible.

Témoins positifs réalistes (faux LP de 58 pages aux longueurs des vraies pages, clair = Guerre et Paix hors corpus de
clés, chaque page chiffrée en chaîne avec un départ aléatoire indépendant dans le livre, doublets au taux 1/151,
clé consommée au doublet) :
  T1 : Emerson 2944, σ, τ aléatoires, édition exacte ;
  T2 : Emerson 2944, table F[p, k] générale, 0,5 % d'insertions/suppressions dans la clé ;
  T3 : Liber AL, σ, τ aléatoires, édition exacte.
Chaque témoin est testé contre les 5 livres prioritaires : les AUTRES livres servent de témoins négatifs « clé fausse
mais réaliste » (chiffré à clé anglaise, loi de u pas tout à fait uniforme). Autres témoins négatifs : N1 = faux LP de
bruit en chaîne (indépendant du nul), N2 = pages du LP dont les u sont permutés aléatoirement à l'intérieur de chaque
page (casse tout alignement, garde la composition exacte du LP).

Livres : 5 prioritaires (Liber AL, Emerson 2944, Blake 45315 et 1934, Mabinogion 5160) puis, si le temps le permet,
6 autres (Emerson 16643, Marc Aurèle 2680, Tao Te King 216, Zarathoustra 1998, clair résolu du LP, République 1497).
Un seul processus, numpy mono-fil.

Usage : OMP_NUM_THREADS=1 python3 -m experiences.e51_cle_par_page > resultats/e51_cle_par_page.txt
"""
import os
import re
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.stats import norm, binom

from lp import corpus as C
from lp.gematria import N
from lp.translit import text_to_indices
from experiences.e17_cle_livre_regroupee import fetch, grouped_scan, series
from experiences.e18_regroupement_etendu import liber_al

T0 = time.time()
RNG = np.random.default_rng(5151)
MIN_RUNES = 60            # taille minimale d'une page (fixée d'avance)
Q_PAGE = 0.95             # quantile du nul servant de seuil à S2 (fixé d'avance)
N_TESTS = 22              # 11 livres × 2 statistiques (même si des livres sont sautés faute de temps)
ALPHA = 0.01
P_SEUIL = ALPHA / N_TESTS
Z_SEUIL = norm.isf(P_SEUIL)
Z_REPLI = norm.isf(0.01)  # seuil de réplication sur chaque moitié
R_PRIO = 6                # répétitions du nul (pages simulées par page réelle), livres prioritaires
R_AUTRES = 3              # idem pour les autres livres
BUDGET = 17 * 60          # au-delà, on saute les livres restants


def t():
    return f'[{time.time() - T0:.0f} s]'


# ---------------------------------------------------------------- pages du LP
def pages_lp():
    """Blocs séparés par une ligne vide, ≥ MIN_RUNES runes : liste de (section, rang du bloc, runes)."""
    out, ecartes = [], []
    for name in C.UNSOLVED:
        txt = open(os.path.join(C.PAGES, name + '.txt'), encoding='utf-8').read()
        blocs = [b for b in re.split(r'\n\s*\n', txt) if b.strip()]
        for k, b in enumerate(blocs):
            r = C.parse(b).runes
            (out if len(r) >= MIN_RUNES else ecartes).append((name, k, r))
    return out, ecartes


# ---------------------------------------------------------------- balayage exact et rapide
class Livre:
    def __init__(self, nom, key, dmax):
        self.nom = nom
        self.key = np.asarray(key, dtype=np.uint8)
        L = self.key.size
        self.L = L
        # E[d, x] = [clé[x] = clé[x + d]]
        self.E = np.zeros((dmax + 1, L), dtype=np.uint8)
        for d in range(1, dmax + 1):
            self.E[d, :L - d] = self.key[:L - d] == self.key[d:]
        # sommes cumulées des lettres de clé
        self.cum = np.zeros((N, L + 1), dtype=np.int32)
        for k in range(N):
            self.cum[k, 1:] = np.cumsum(self.key == k)

    def scan(self, v, valid, m=28):
        """IoC regroupé (comme grouped_scan d'E17) pour tous les décalages o < L − n."""
        n = valid.size
        Lo = self.L - n
        idx = np.flatnonzero(valid)
        vv = np.asarray(v)[idx]
        acc = np.zeros(Lo, dtype=np.uint16)
        E = self.E
        for a in range(m):
            pos = idx[vv == a]
            for x in range(pos.size - 1):
                i = pos[x]
                for j in pos[x + 1:]:
                    acc += E[j - i, i:i + Lo]
        inv = np.flatnonzero(~valid)
        den = np.zeros(Lo)
        for k in range(N):
            c = self.cum[k, n:n + Lo] - self.cum[k, :Lo]
            for i in inv:
                c = c - (self.key[i:i + Lo] == k)
            den += c.astype(np.float64) * (c - 1)
        return m * 2.0 * acc / np.maximum(den, 1)

    def best(self, c):
        """Meilleur z de la page de chiffré c (modèle chaîne) et son décalage."""
        v, valid, m = series(np.asarray(c), 'M2')
        s = self.scan(v, valid, m)
        z = (s - s.mean()) / s.std()
        k = int(z.argmax())
        return float(z[k]), k


# ---------------------------------------------------------------- données synthétiques
def page_bruit(n):
    """Page de bruit en chaîne : incréments uniformes 1..28, doublet (incrément 0) au taux 1/151."""
    s = RNG.integers(1, N, n)
    s[RNG.random(n) < 1 / 151] = 0
    return (RNG.integers(N) + np.cumsum(s)) % N


def cle_avec_indels(seg, taux):
    """Clé lue avec insertions/suppressions aléatoires au taux donné (autre édition)."""
    out = []
    for x in seg:
        r = RNG.random()
        if r < taux / 2:
            continue                       # suppression
        if r < taux:
            out.append(int(RNG.integers(N)))  # insertion
        out.append(int(x))
    return np.array(out)


def faux_lp(longueurs, clair, key, table='sigma_tau', indels=0.0):
    """Chaque page : clair pris à un endroit aléatoire, clé = livre à un départ aléatoire indépendant."""
    if table == 'sigma_tau':
        sig, tau = RNG.permutation(N), RNG.permutation(N)
        F = (sig[:, None] % 28 + tau[None, :] % 28) % 28
    else:  # table générale : une permutation de Z/29 par lettre de clé, réduite mod 28
        F = np.stack([RNG.permutation(N) % 28 for _ in range(N)], axis=1)
    pages, departs = [], []
    for n in longueurs:
        a = int(RNG.integers(0, clair.size - n))
        p = clair[a:a + n]
        o = int(RNG.integers(0, key.size - 2 * n))
        k = key[o:o + 2 * n]
        if indels > 0:
            k = cle_avec_indels(k, indels)
        k = k[:n]
        s = 1 + F[p, k]
        s[RNG.random(n) < 1 / 151] = 0
        pages.append((RNG.integers(N) + np.cumsum(s)) % N)
        departs.append(o)
    return pages, departs


# ---------------------------------------------------------------- statistiques agrégées
def agrege(Z, nul, sous=None):
    """Z : meilleurs z des pages testées ; nul : tableau R × P des meilleurs z de bruit (mêmes longueurs)."""
    Z = np.asarray(Z)
    if sous is not None:
        Z, nul = Z[sous], nul[:, sous]
    R, P = nul.shape
    S1 = Z.sum()
    mu = nul.mean(axis=0).sum()
    var = nul.var(ddof=1) * P * (1 + 1 / R)
    z1 = (S1 - mu) / np.sqrt(var)
    seuil = np.quantile(nul, Q_PAGE)
    k = int((Z >= seuil).sum())
    p0 = ((nul >= seuil).sum() + 1) / (nul.size + 2)
    p2 = binom.sf(k - 1, P, p0)
    return dict(S1=S1, mu=mu, z1=z1, p1=norm.sf(z1), k=k, attendu=P * p0, p2=p2)


def ligne(nom, a, ap, ai):
    ok = (a['p1'] < P_SEUIL or a['p2'] < P_SEUIL)
    rep = ap['z1'] > Z_REPLI and ai['z1'] > Z_REPLI
    verdict = 'SIGNAL (répliqué)' if ok and rep else ('dépasse mais NON répliqué' if ok else 'bruit')
    return (f'  {nom:38s} S1={a["S1"]:7.1f} (nul {a["mu"]:7.1f}) z_S1={a["z1"]:+6.2f} p={a["p1"]:.1e} | '
            f'S2={a["k"]:2d} (att. {a["attendu"]:4.1f}) p={a["p2"]:.1e} | moitiés z={ap["z1"]:+5.2f}/{ai["z1"]:+5.2f}'
            f' → {verdict}')


def main():
    print(__doc__)
    pages, ecartes = pages_lp()
    longueurs = [len(r) for _, _, r in pages]
    P = len(pages)
    pair = np.array([j % 2 == 0 for j in range(P)])
    print(f'Pages retenues : {P}, {sum(longueurs)} runes (min {min(longueurs)}, max {max(longueurs)}) ; '
          f'blocs écartés : {[(s, k, len(r)) for s, k, r in ecartes]}')
    print(f'Seuil par test : p < {P_SEUIL:.2e} (z_S1 > {Z_SEUIL:.2f}) ; réplication : z_S1 > {Z_REPLI:.2f} '
          f'sur chaque moitié (pages paires / impaires)\n')

    # livres
    prio = [('Liber AL vel Legis', lambda: text_to_indices(liber_al())),
            ('Emerson 2944 (Self-Reliance)', lambda: text_to_indices(fetch(2944))),
            ('Blake 45315 (Marriage)', lambda: text_to_indices(fetch(45315))),
            ('Blake 1934 (Songs)', lambda: text_to_indices(fetch(1934))),
            ('Mabinogion 5160', lambda: text_to_indices(fetch(5160)))]
    autres = [('Emerson 16643 (recueil)', lambda: text_to_indices(fetch(16643))),
              ('Marc Aurèle 2680', lambda: text_to_indices(fetch(2680))),
              ('Tao Te King 216', lambda: text_to_indices(fetch(216))),
              ('Zarathoustra 1998', lambda: text_to_indices(fetch(1998))),
              ('LP, clair résolu', lambda: [x for n in C.SOLVED for x in C.load_plain(n).runes]),
              ('Platon, République 1497', lambda: text_to_indices(fetch(1497)))]
    dmax = max(longueurs)

    # clair des témoins (Guerre et Paix, hors corpus de clés)
    words = C.reference_english_words()
    clair = np.array([x for w in words[:60000] for x in w])

    # vérification du balayage rapide contre grouped_scan d'E17
    keyAL = np.array(prio[0][1]())
    lv = Livre('AL', keyAL, dmax)
    v, valid, m = series(page_bruit(250), 'M2')
    ecart = np.abs(lv.scan(v, valid, m) - grouped_scan(v, valid, m, keyAL.astype(np.int64))[:keyAL.size - 250]).max()
    print(f'Contrôle d\'exactitude du balayage rapide (vs grouped_scan E17) : écart max = {ecart:.2e}\n')
    del lv

    # témoins : chiffrés construits AVANT tout passage sur le LP
    keyEm = np.array(prio[1][1]())
    T1, d1 = faux_lp(longueurs, clair, keyEm, 'sigma_tau', 0.0)
    T2, d2 = faux_lp(longueurs, clair, keyEm, 'general', 0.005)
    T3, d3 = faux_lp(longueurs, clair, keyAL, 'sigma_tau', 0.0)
    N1 = [page_bruit(n) for n in longueurs]
    N2 = []
    for _, _, r in pages:   # u permutés dans chaque page (doublets gardés en place)
        c = np.asarray(r)
        d = np.diff(c) % N
        nz = np.flatnonzero(d != 0)
        d[nz] = d[nz][RNG.permutation(nz.size)]
        N2.append((c[0] + np.concatenate([[0], np.cumsum(d)])) % N)
    temoins = [('T1 Emerson exact σ+τ', T1, d1, 'Emerson 2944 (Self-Reliance)'),
               ('T2 Emerson F général +0,5 % indels', T2, d2, 'Emerson 2944 (Self-Reliance)'),
               ('T3 Liber AL exact σ+τ', T3, d3, 'Liber AL vel Legis'),
               ('N1 bruit en chaîne', N1, None, None),
               ('N2 LP à u permutés', N2, None, None)]
    lp_pages = [np.asarray(r) for _, _, r in pages]

    resultats = {}
    for groupe, liste, R in (('prioritaires', prio, R_PRIO), ('autres', autres, R_AUTRES)):
        for nom, charge in liste:
            if time.time() - T0 > BUDGET:
                print(f'== {nom} : SAUTÉ (budget de temps dépassé)\n', flush=True)
                continue
            key = np.array(charge())
            if key.size < 3 * dmax:
                print(f'== {nom} : trop court ({key.size})\n')
                continue
            lv = Livre(nom, key, dmax)
            print(f'== {nom} ({groupe}) : {key.size} runes {t()}', flush=True)
            # nul : R pages de bruit par page réelle (mêmes longueurs)
            nul = np.array([[lv.best(page_bruit(n))[0] for n in longueurs] for _ in range(R)])
            print(f'   nul : {nul.size} pages, Z moyen {nul.mean():.2f}, écart-type {nul.std():.2f}, '
                  f'max {nul.max():.2f}, corr(Z, longueur) {np.corrcoef(np.tile(longueurs, R), nul.ravel())[0, 1]:+.2f}'
                  f' {t()}', flush=True)
            # témoins (seulement pour les livres prioritaires : coût)
            if groupe == 'prioritaires':
                for tn, tp, dep, livre_vrai in temoins:
                    if tn.startswith('N2') and nom not in ('Liber AL vel Legis', 'Emerson 2944 (Self-Reliance)'):
                        continue
                    res = [lv.best(c) for c in tp]
                    Z = [r[0] for r in res]
                    a, ap, ai = agrege(Z, nul), agrege(Z, nul, pair), agrege(Z, nul, ~pair)
                    rol = 'POSITIF' if livre_vrai == nom else 'négatif'
                    extra = ''
                    if livre_vrai == nom:
                        exact = sum(1 for (z, k), o in zip(res, dep) if abs(k - o) <= 0)
                        extra = f' | décalage exact retrouvé sur {exact}/{P} pages'
                    print(ligne(f'{tn} [{rol}]', a, ap, ai) + extra, flush=True)
            # Liber Primus
            res = [lv.best(c) for c in lp_pages]
            Z = np.array([r[0] for r in res])
            a, ap, ai = agrege(Z, nul), agrege(Z, nul, pair), agrege(Z, nul, ~pair)
            print(ligne('LIBER PRIMUS', a, ap, ai), t(), flush=True)
            top = np.argsort(-Z)[:5]
            print('   meilleures pages du LP : ' + ' ; '.join(
                f'{pages[j][0]}#{pages[j][1]} (n={longueurs[j]}) Z={Z[j]:.2f} o={res[j][1]}' for j in top))
            print(f'   quantile 95 % du nul = {np.quantile(nul, 0.95):.2f}, 99 % = {np.quantile(nul, 0.99):.2f} ; '
                  f'Z max du LP = {Z.max():.2f}\n', flush=True)
            resultats[nom] = a
            del lv

    print('== Bilan (Liber Primus)')
    for nom, a in resultats.items():
        flag = 'DÉPASSE' if (a['p1'] < P_SEUIL or a['p2'] < P_SEUIL) else 'sous le seuil'
        print(f'  {nom:38s} z_S1={a["z1"]:+6.2f}  p1={a["p1"]:.2e}  S2={a["k"]} (att. {a["attendu"]:.1f}) '
              f'p2={a["p2"]:.2e}  → {flag}')
    print(f'\nLivres testés : {len(resultats)} sur 11 (Bonferroni sur 22 tests dans tous les cas). Durée {t()}')


if __name__ == '__main__':
    main()
