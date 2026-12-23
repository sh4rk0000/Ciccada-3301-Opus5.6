"""E40 — Chiffres en chaîne INVERSIBLES qui reproduisent l'empreinte du Liber Primus.

Question : quels chiffres (déchiffrables sans ambiguïté par qui a la clé) donnent à la fois
  (a) 0,66 % de doublets c_i = c_{i-1} (1/151), (b) Δc uniforme sur 1..28 et indépendant de c_{i-1},
  (c) des doublets indépendants du clair et de la position, (d) IoC 1,000, (e) des écarts géométriques,
  (f) un taux homogène entre les 9 sections ?

PARTIE A — théorie (preuves en clair dans la sortie).
  Lemme 1 : un chiffre séquentiel, de même longueur, sur 29 symboles, déchiffrable rune par rune, est à chaque
  pas une BIJECTION f_e : Z/29 → Z/29 (e = état : clé, chiffré passé, clair passé).
  Corollaire (E5) : le doublet survient ssi p_i = L(e_i) := f_e^{-1}(c_{i-1}) ; il révèle donc une lettre.
  Lemme 2 : si le doublet est indépendant du clair et que le chiffre est inversible, la rune doublée ne porte
  AUCUNE lettre : c'est une nulle (ou un échappement) ; et les pas « lettre » n'utilisent que 28 valeurs de Δc,
  donc le clair n'a que ≤ 28 lettres distinctes (ou deux lettres confondues).
PARTIE B — familles « sandwich » Δc = σ(τ(p) + k) (substitutions fixes quelconques, clé de loi π QUELCONQUE) :
  peut-on obtenir P(Δc = 0) = 1/151 avec Δc ≈ uniforme ailleurs ? Problème de déconvolution positive (NNLS).
PARTIE C — simulations sur de l'anglais (Guerre et Paix en runes) de 9 constructions : test d'inversibilité
  exact (injectivité du pas pour 3 000 états tirés) + aller-retour, et empreinte complète comparée au LP.
PARTIE D — le détecteur E5 (mélange bijectif contre nul) distingue-t-il « lettre rare » (K2) de « nulle » (K4) ?
PARTIE E — conséquence pour les attaques : si la nulle ne consomme pas de lettre de clé, le test par
  regroupement E17/E25 (alignement clé = position dans le chiffré) perd sa puissance ; correction simple.

Tout est simulé avec graine fixe ; un seul processus ; durée visée < 5 min.
"""
import os
import sys
import time

import numpy as np
from scipy import stats as st
from scipy.optimize import nnls, minimize

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ICI)

from lp import corpus as C  # noqa: E402
from lp.gematria import N, RUNES, LATIN, INDEX  # noqa: E402
from lp.stats import ioc  # noqa: E402
from lp.translit import text_to_indices  # noqa: E402

RNG = np.random.default_rng(40)
T0 = time.time()
LP_TAUX = 86 / 12947
TAILLES = [len(s) for s in C.unsolved()]      # tailles des 9 sections
NTOT = sum(TAILLES)
OE = INDEX['ᛟ']                                 # absente du clair résolu (0 sur 2 979 runes)


def titre(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100, flush=True)


# ============================================================================ données anglaises
REF = C.reference_english_words()
FLAT = np.fromiter((x for w in REF for x in w), dtype=np.int64)
WID = np.fromiter((j for j, w in enumerate(REF) for _ in w), dtype=np.int64)
Q29 = np.bincount(FLAT, minlength=N) / FLAT.size  # fréquences anglaises des runes


def tirer_clair(n=NTOT):
    """n runes consécutives (début de mot) avec numéro de mot ; ᛟ remplacée par ᚩᛖ (clair à 28 lettres)."""
    s = int(RNG.integers(0, FLAT.size - 2 * n))
    while s > 0 and WID[s] == WID[s - 1]:
        s += 1
    p, w = [], []
    for x, j in zip(FLAT[s:s + n + 200].tolist(), WID[s:s + n + 200].tolist()):
        if x == OE:
            p += [INDEX['ᚩ'], INDEX['ᛖ']]
            w += [j, j]
        else:
            p.append(x)
            w.append(j)
    return np.array(p[:n]), np.array(w[:n])


# alphabet du clair à 28 lettres (sans ᛟ) : rang 0..27
A28 = [x for x in range(N) if x != OE]
RANG28 = -np.ones(N, np.int64)
RANG28[A28] = np.arange(28)


# ============================================================================ constructions
# Chaque construction : enc(p, cle) -> (c, origine) où origine[j] = indice de la lettre de clair portée par
# c[j] (-1 pour une nulle) ; dec(c, cle) -> clair reconstruit (liste ; None = indéterminé) ;
# pas_injectif(cle_locale) -> booléen « le pas est injectif » pour un état tiré.
# La « clé » contient TOUT l'aléa du chiffreur (flux, événements, permutations) : c'est ce que sait le destinataire.

class V0:
    nom = 'V0 Vigenère additif mod 29 (témoin)'

    def cle(self, n):
        return dict(k=RNG.integers(0, N, n + 10))

    def enc(self, p, K):
        return (p + K['k'][:p.size]) % N, np.arange(p.size)

    def dec(self, c, K):
        return list((c - K['k'][:c.size]) % N)

    def injectif(self):
        k = RNG.integers(N)
        return len({(x + k) % N for x in range(N)}) == N


class K1:
    nom = 'K1 chaîne Δc = σ(p + k) mod 29, k uniforme'

    def __init__(self):
        self.s = RNG.permutation(N)
        self.si = np.argsort(self.s)

    def cle(self, n):
        return dict(k=RNG.integers(0, N, n + 10), c0=int(RNG.integers(N)))

    def enc(self, p, K):
        d = self.s[(p + K['k'][:p.size]) % N]
        return (K['c0'] + np.cumsum(d)) % N, np.arange(p.size)

    def dec(self, c, K):
        d = np.diff(np.concatenate([[K['c0']], c])) % N
        return list((self.si[d] - K['k'][:c.size]) % N)

    def injectif(self):
        k = RNG.integers(N)
        return len({int(self.s[(x + k) % N]) for x in range(N)}) == N


class K2:
    """Bijection aléatoire à chaque pas, dont la lettre « fixe » L (celle qui donne Δc = 0) est tirée
    surtout parmi les lettres rares, avec un mélange réglé pour donner 0,66 % de doublets (cf. E5)."""
    nom = 'K2 bijection par pas, L(état) concentrée sur lettres rares'
    RARES = [INDEX[r] for r in 'ᚫᛇᛄᛉᛡᛠ']

    def __init__(self):
        qr = Q29[self.RARES].mean()
        self.lam = (1 / 29 - LP_TAUX) / (1 / 29 - qr)  # poids du tirage « rare »

    def cle(self, n):
        rare = RNG.random(n + 10) < self.lam
        L = np.where(rare, RNG.choice(self.RARES, n + 10), RNG.integers(0, N, n + 10))
        perms = np.argsort(RNG.random((n + 10, 28)), axis=1) + 1   # valeurs 1..28 pour les autres lettres
        return dict(L=L, perms=perms, c0=int(RNG.integers(N)))

    @staticmethod
    def _f(L, perm, x):
        if x == L:
            return 0
        return int(perm[x if x < L else x - 1])

    def enc(self, p, K):
        c, prev = np.empty(p.size, np.int64), K['c0']
        for i, x in enumerate(p.tolist()):
            prev = (prev + self._f(K['L'][i], K['perms'][i], x)) % N
            c[i] = prev
        return c, np.arange(p.size)

    def dec(self, c, K):
        d = np.diff(np.concatenate([[K['c0']], c])) % N
        out = []
        for i, v in enumerate(d.tolist()):
            L = int(K['L'][i])
            if v == 0:
                out.append(L)
            else:
                j = int(np.nonzero(K['perms'][i] == v)[0][0])
                out.append(j if j < L else j + 1)
        return out

    def injectif(self):
        K = self.cle(1)
        return len({self._f(K['L'][0], K['perms'][0], x) for x in range(N)}) == N


class K3:
    """E3, modèle 4a : s = 1 + ((p + k) mod 28), et s = 0 sur un événement de clé de proba 1/151 (la lettre
    est consommée). C'est le modèle « compatible » d'E3 — mais il n'est PAS inversible."""
    nom = 'K3 chaîne E3-4a : s=1+((p+k) mod 28), s=0 sur événement'

    def cle(self, n):
        return dict(k=RNG.integers(0, N, n + 10), ev=RNG.random(n + 10) < 1 / 151, c0=int(RNG.integers(N)))

    def enc(self, p, K):
        s = 1 + (p + K['k'][:p.size]) % 28
        s[K['ev'][:p.size]] = 0
        return (K['c0'] + np.cumsum(s)) % N, np.arange(p.size)

    def dec(self, c, K):
        d = np.diff(np.concatenate([[K['c0']], c])) % N
        out = []
        for i, v in enumerate(d.tolist()):
            if v == 0:
                out.append(None)                     # lettre perdue
                continue
            cand = [x for x in range(N) if 1 + (x + K['k'][i]) % 28 == v]
            out.append(cand[0] if len(cand) == 1 else None)   # 2 candidats : ambigu
        return out

    def injectif(self):
        k, ev = int(RNG.integers(N)), RNG.random() < 1 / 151
        img = {0 if ev else 1 + (x + k) % 28 for x in range(N)}
        return len(img) == N


class K4:
    """Clair à 28 lettres (sans ᛟ ; « DOES » s'écrit D-O-E-S, comme dans le clair résolu) ;
    pas lettre : s = 1 + τ((σ(p) + k) mod 28) ∈ 1..28 ; avant chaque lettre, avec proba ε (événement de clé),
    une NULLE c = c_{i-1} est émise (s = 0), sans consommer de lettre. Inversible exactement."""
    nom = 'K4 clair 28 lettres, Δc=1+τ(σp+k mod 28), nulle s=0 (1/151)'
    invisibles = 0.0

    def __init__(self, invisibles=0.0, nom=None):
        self.s = RNG.permutation(28)
        self.t = RNG.permutation(28)
        self.si, self.ti = np.argsort(self.s), np.argsort(self.t)
        self.invisibles = invisibles
        if nom:
            self.nom = nom
        r = LP_TAUX
        # proportion de nulles visibles parmi les runes émises = r ⇒ ε par lettre = r(1+inv)/(1-r)
        self.eps = r * (1 + invisibles) / (1 - r)

    def cle(self, n):
        return dict(k=RNG.integers(0, 28, 2 * n), nul=RNG.random(n + 10) < self.eps,
                    inv=RNG.random(n + 10) < self.invisibles, sinv=RNG.integers(1, N, n + 10),
                    c0=int(RNG.integers(N)))

    def enc(self, p, K):
        out, org, prev, j = [], [], K['c0'], 0
        for i, x in enumerate(p.tolist()):
            if K['nul'][i]:
                out.append(prev)
                org.append(-1)
            if K['inv'][i]:                       # nulle invisible : Δc uniforme sur 1..28
                prev = (prev + int(K['sinv'][i])) % N
                out.append(prev)
                org.append(-1)
            prev = (prev + 1 + int(self.t[(self.s[RANG28[x]] + K['k'][j]) % 28])) % N
            j += 1
            out.append(prev)
            org.append(i)
        return np.array(out), np.array(org)

    def dec(self, c, K):
        prev, j, i, res = K['c0'], 0, 0, []
        pos = 0
        c = c.tolist()
        while pos < len(c):
            if K['nul'][i]:
                assert c[pos] == prev
                pos += 1
            if K['inv'][i]:
                prev = c[pos]
                pos += 1
            v = (c[pos] - prev) % N
            x28 = int(self.si[(self.ti[v - 1] - K['k'][j]) % 28])
            res.append(A28[x28])
            prev = c[pos]
            pos += 1
            j += 1
            i += 1
        return res

    def injectif(self):
        k, nul = int(RNG.integers(28)), RNG.random() < self.eps
        img = {((0,) if nul else ()) + (1 + int(self.t[(self.s[RANG28[x]] + k) % 28]),) for x in A28}
        return len(img) == 28                        # injectif sur les 28 lettres du clair


class K3b:
    """Variante « à perte » sur clair à 28 lettres : s = 1 + τ((σ(p) + k) mod 28) ; à l'événement de clé (1/151),
    s = 0 et la lettre est SACRIFIÉE (le destinataire voit un trou d'une lettre, qu'il comble au contexte)."""
    nom = 'K3b clair 28 lettres, lettre sacrifiée à l\'événement (à perte)'

    def __init__(self):
        self.s = RNG.permutation(28)
        self.t = RNG.permutation(28)
        self.si, self.ti = np.argsort(self.s), np.argsort(self.t)

    def cle(self, n):
        return dict(k=RNG.integers(0, 28, n + 10), ev=RNG.random(n + 10) < LP_TAUX, c0=int(RNG.integers(N)))

    def enc(self, p, K):
        d = 1 + self.t[(self.s[RANG28[p]] + K['k'][:p.size]) % 28]
        d[K['ev'][:p.size]] = 0
        return (K['c0'] + np.cumsum(d)) % N, np.arange(p.size)

    def dec(self, c, K):
        d = np.diff(np.concatenate([[K['c0']], c])) % N
        out = []
        for i, v in enumerate(d.tolist()):
            out.append(None if v == 0 else A28[int(self.si[(self.ti[v - 1] - K['k'][i]) % 28])])
        return out

    def injectif(self):
        return not (RNG.random() < LP_TAUX)          # à l'événement, le pas est constant


class K6:
    """Échappement : la lettre ᛠ (EA, fréquence ≈ 1/151 du clair) est codée par s = 0 (doublet) ; les 27 autres
    lettres par une bijection vers 1..28 (une valeur inutilisée). Inversible, mais le doublet = une lettre."""
    nom = 'K6 doublet = lettre ᛠ (échappement), autres lettres mod 28'
    L = INDEX['ᛠ']

    def cle(self, n):
        return dict(k=RNG.integers(0, 28, n + 10), c0=int(RNG.integers(N)))

    def enc(self, p, K):
        r = RANG28[p]
        r = np.where(r > RANG28[self.L], r - 1, r)     # 27 lettres → 0..26
        s = 1 + (r + K['k'][:p.size]) % 28
        s[p == self.L] = 0
        return (K['c0'] + np.cumsum(s)) % N, np.arange(p.size)

    def dec(self, c, K):
        d = np.diff(np.concatenate([[K['c0']], c])) % N
        out = []
        for i, v in enumerate(d.tolist()):
            if v == 0:
                out.append(self.L)
                continue
            r = (v - 1 - K['k'][i]) % 28
            if r == 27:
                out.append(None)
                continue
            r = r + 1 if r >= RANG28[self.L] else r
            out.append(A28[r])
        return out

    def injectif(self):
        k = int(RNG.integers(28))
        img = set()
        for x in A28:
            if x == self.L:
                img.add(0)
            else:
                r = RANG28[x] - (RANG28[x] > RANG28[self.L])
                img.add(1 + (r + k) % 28)
        return len(img) == 28


class K7:
    """E3-1a : Vigenère mod 29, on saute une lettre de clé si c_i = c_{i-1} (et on rechiffre une fois)."""
    nom = 'K7 Vigenère, saut de clé sur collision (E3-1a)'

    def cle(self, n):
        return dict(k=RNG.integers(0, N, 2 * n + 10))

    def enc(self, p, K):
        k, c, prev, j = K['k'], np.empty(p.size, np.int64), -1, 0
        K['saut'] = np.zeros(p.size, bool)            # trace du chiffreur (sert seulement à suivre le vrai chemin)
        for i, x in enumerate(p.tolist()):
            y = (x + k[j]) % N
            if y == prev:
                j += 1
                y = (x + k[j]) % N
                K['saut'][i] = True
            c[i], prev, j = y, y, j + 1
        return c, np.arange(p.size)

    def dec(self, c, K):
        """Déchiffreur glouton sur le vrai flux : à chaque pas il y a deux lectures possibles
        (A : pas de saut, B : saut) ; on compte comme indéterminée toute lettre où les deux sont cohérentes."""
        k, prev, j, out = K['k'], -1, 0, []
        for i, y in enumerate(c.tolist()):
            pA = (y - k[j]) % N
            pB = (y - k[j + 1]) % N
            okB = (pB + k[j]) % N == prev
            # lecture A toujours cohérente ; si B l'est aussi, le déchiffreur ne peut pas trancher
            out.append(None if okB else pA)
            j += 2 if K['saut'][i] else 1           # on suit le vrai chemin pour compter les bifurcations
            prev = y
        return out

    def injectif(self):
        k0, k1, prev = RNG.integers(N), RNG.integers(N), RNG.integers(N)
        img = set()
        for x in range(N):
            y = (x + k0) % N
            if y == prev:
                y = (x + k1) % N
            img.add(int(y))
        return len(img) == N


class K8:
    """Ré-émission : Δc = σ(p + k) mod 29 ; si cela donne 0, on émet le doublet comme ÉCHAPPEMENT puis on
    rechiffre la même lettre avec la lettre de clé suivante (jusqu'à Δc ≠ 0). Inversible."""
    nom = 'K8 ré-émission : doublet = échappement, on rechiffre'

    def __init__(self):
        self.s = RNG.permutation(N)
        self.si = np.argsort(self.s)

    def cle(self, n):
        return dict(k=RNG.integers(0, N, 3 * n + 10), c0=int(RNG.integers(N)))

    def enc(self, p, K):
        out, org, prev, j = [], [], K['c0'], 0
        for i, x in enumerate(p.tolist()):
            while True:
                d = int(self.s[(x + K['k'][j]) % N])
                j += 1
                if d == 0:
                    out.append(prev)
                    org.append(-1)
                else:
                    prev = (prev + d) % N
                    out.append(prev)
                    org.append(i)
                    break
        return np.array(out), np.array(org)

    def dec(self, c, K):
        prev, j, res = K['c0'], 0, []
        for y in c.tolist():
            d = (y - prev) % N
            if d != 0:
                res.append(int((self.si[d] - K['k'][j]) % N))
            j += 1
            prev = y
        return res

    def injectif(self):
        # sortie (suite d'échappements, valeur finale) : la valeur finale seule est injective par lettre à
        # nombre d'échappements fixé ; le nombre d'échappements est lisible ⇒ code préfixe injectif
        ks = RNG.integers(0, N, 5)
        img = set()
        for x in range(N):
            seq, t = [], 0
            while self.s[(x + ks[t]) % N] == 0:
                seq.append(0)
                t += 1
            seq.append(int(self.s[(x + ks[t]) % N]))
            img.add(tuple(seq))
        return len(img) == N


class K9:
    """Construction adverse de la Partie B : Δc = σ((τ(p) + k) mod 29), σ(0) = 0, clé k tirée selon π* (quelques
    valeurs). Bijective par pas ; le doublet survient ssi τ(p) + k ≡ 0, donc révèle la lettre τ^{-1}(-k)."""
    nom = 'K9 chaîne Δc = σ(τp + k), τ et loi de clé adverses (Part. B)'

    def __init__(self, best_t, pi):
        self.tau = np.argsort(best_t)
        self.taui = np.asarray(best_t)
        self.pi = pi / pi.sum()
        s = RNG.permutation(np.arange(1, N))
        self.s = np.concatenate([[0], s])
        self.si = np.argsort(self.s)

    def cle(self, n):
        return dict(k=RNG.choice(N, n + 10, p=self.pi), c0=int(RNG.integers(N)))

    def enc(self, p, K):
        d = self.s[(self.tau[p] + K['k'][:p.size]) % N]
        return (K['c0'] + np.cumsum(d)) % N, np.arange(p.size)

    def dec(self, c, K):
        d = np.diff(np.concatenate([[K['c0']], c])) % N
        return list(self.taui[(self.si[d] - K['k'][:c.size]) % N])

    def injectif(self):
        k = RNG.choice(N, p=self.pi)
        return len({int(self.s[(self.tau[x] + k) % N]) for x in range(N)}) == N


# ============================================================================ empreinte
def empreinte(c_secs, mots_secs):
    """c_secs : liste de 9 tableaux de chiffré ; mots_secs : numéro de mot par rune (pour la longueur moyenne)."""
    nd = sum(int((c[1:] == c[:-1]).sum()) for c in c_secs)
    npaires = sum(c.size - 1 for c in c_secs)
    taux = nd / npaires
    d = np.concatenate([np.diff(c) % N for c in c_secs])
    prevs = np.concatenate([c[:-1] for c in c_secs])
    nz = d != 0
    cnt = np.bincount(d[nz], minlength=N)[1:]
    chi2 = float(((cnt - cnt.mean()) ** 2 / cnt.mean()).sum())
    p_chi = float(st.chi2.sf(chi2, 27))
    tab = np.zeros((N, 28))
    np.add.at(tab, (prevs[nz], d[nz] - 1), 1)
    p_ind = float(st.chi2_contingency(tab)[1])
    call = np.concatenate(c_secs)
    ic = ioc(call)
    # écarts entre doublets (livre concaténé) vs géométrique
    pos = np.nonzero(np.concatenate([np.r_[False, c[1:] == c[:-1]] for c in c_secs]))[0]
    gaps = np.diff(pos)
    if gaps.size > 5:
        pr = 1 / gaps.mean()
        p_gap = float(st.kstest(gaps, lambda x: 1 - (1 - pr) ** np.floor(x)).pvalue)
    else:
        p_gap = float('nan')
    nds = np.array([int((c[1:] == c[:-1]).sum()) for c in c_secs])
    nps = np.array([c.size - 1 for c in c_secs])
    tabh = np.vstack([nds, nps - nds])
    p_hom = float(st.chi2_contingency(tabh)[1]) if nds.sum() > 0 else float('nan')
    lm = np.mean([np.bincount(np.unique(m, return_inverse=True)[1]).mean() for m in mots_secs])
    return dict(taux=taux, chi2=chi2, p_chi=p_chi, p_ind=p_ind, ioc=ic, p_gap=p_gap, p_hom=p_hom, lmot=lm,
                nd=nd)


def verdict(e):
    sd = np.sqrt(LP_TAUX * (1 - LP_TAUX) / NTOT)
    r = []
    if abs(e['taux'] - LP_TAUX) > 3 * sd:
        r.append(f"(a) taux {100 * e['taux']:.2f} %")
    if e['p_chi'] < 1e-3:
        r.append('(b) Δc non uniforme')
    if e['p_ind'] < 1e-3:
        r.append('(b) Δc dépend de c_{i-1}')
    if abs(e['ioc'] - 1) > 0.04:
        r.append(f"(d) IoC {e['ioc']:.3f}")
    if not (e['p_gap'] >= 1e-3):
        r.append('(e) écarts')
    if not (e['p_hom'] >= 1e-3):
        r.append('(f) hétérogène')
    return r


def lp_empreinte():
    secs = C.unsolved()
    return empreinte([np.array(s.runes) for s in secs], [np.array(s.word_id) for s in secs])


def chiffrer_par_sections(ctor, p, w):
    """Découpe le clair en 9 sections aux tailles du LP ; clé indépendante par section."""
    cs, ws, ok, tot = [], [], 0, 0
    a = 0
    for n in TAILLES:
        ps, wsec = p[a:a + n], w[a:a + n]
        a += n
        K = ctor.cle(n)
        c, org = ctor.enc(ps, K)
        cs.append(c)
        # numéro de mot de chaque rune émise : celui de la lettre portée, ou de la lettre suivante pour une nulle
        o2 = org.copy()
        for j in range(o2.size - 2, -1, -1):
            if o2[j] < 0:
                o2[j] = o2[j + 1] if o2[j + 1] >= 0 else 0
        o2[o2 < 0] = ps.size - 1
        ws.append(wsec[o2])
        rec = ctor.dec(c, K)
        ok += sum(1 for x, y in zip(rec, ps.tolist()) if x is not None and int(x) == y)
        tot += ps.size
    return cs, ws, ok / tot


# ============================================================================ PARTIE A
def partie_a():
    titre('PARTIE A — Théorie : ce que l\'inversibilité impose')
    print("""Lemme 1. Soit un chiffre séquentiel de même longueur sur Z/29 : c_i = F(e_i, p_i), où l'état e_i est connu
  du destinataire une fois c_{<i} déchiffré (clé, chiffré passé, clair passé). Il est déchiffrable sans ambiguïté
  ssi p ↦ F(e, p) est injective pour tout état atteignable, donc une BIJECTION de Z/29 (29 lettres → 29 runes).
  Preuve : si F(e,p) = F(e,p') avec p ≠ p', les deux clairs ...p... et ...p'... donnent le même chiffré. ∎
Corollaire (= Proposition 2 d'E5). Pour tout état, exactement une lettre L(e) = F(e,·)^{-1}(c_{i-1}) donne un
  doublet ; P(doublet) = E[q_{L(e)}]. Le doublet RÉVÈLE la lettre L(e) ; il ne peut être « indépendant du clair »
  que si L(e) suit une loi π telle que Σ π_L q_L ≈ 1/151, c.-à-d. concentrée sur des lettres rares (E5 : ᚫ 0,74).
Lemme 2. Si l'on exige un doublet indépendant du clair (P(doublet | clair) constant) ET l'inversibilité, alors
  à l'événement « doublet » le chiffre ne peut pas transmettre de lettre (toutes les lettres y donneraient la
  même rune) : la rune doublée est une NULLE (ou un échappement) dictée par la clé. Hors de cet événement,
  les pas « lettre » doivent éviter Δc = 0, donc injecter l'alphabet du clair dans les 28 valeurs Δc ∈ 1..28 :
  le clair a AU PLUS 28 lettres distinctes. Conséquence : le chiffré est plus long que le clair (≈ +0,66 %).
  Preuve : pas lettre injectif sur A dans {1..28} ⇒ |A| ≤ 28 ; à l'événement, si une lettre était transmise,
  il faudrait que F(e,·) soit constante = c_{i-1} sur A, non injective sauf |A| = 1. ∎
Remarque 1. Le modèle « compatible » d'E3 (s = 1 + ((p+k) mod 28), s = 0 sur événement) viole les deux points :
  il consomme une lettre à l'événement (perdue) et confond ᚠ (0) et ᛠ (28). Il n'est pas inversible (Partie C).
Remarque 2. Le clair résolu de Cicada (2 979 runes) ne contient AUCUN ᛟ (OE) ni ᛇ (EO) : un alphabet de clair à
  28 lettres (ou 27) est donc naturel pour Cicada ; le Lemme 2 ne demande rien d'exotique.""")


# ============================================================================ PARTIE B
def conv_mat(q):
    """M[x, k] = q[(x - k) mod 29] : (q ⊛ π)[x] = Σ_k π_k q[x - k]."""
    return np.asarray(q)[(np.arange(N)[:, None] - np.arange(N)[None, :]) % N]


def meilleur_pi(q, r, n=12947):
    """min_π≥0, Σπ=1 de λ(π) = n Σ_x (d_x - e_x)² / e_x, d = q ⊛ π, e = (r en x=0, (1-r)/28 ailleurs).
    λ est la non-centralité du χ² à 29 cases : c'est l'excès de χ² attendu sur n paires."""
    e = np.full(N, (1 - r) / 28)
    e[0] = r
    M = conv_mat(q)
    W = np.sqrt(n / e)
    A = np.vstack([M * W[:, None], 1e4 * np.ones((1, N))])
    b = np.concatenate([e * W, [1e4]])
    pi, _ = nnls(A, b)
    pi = pi / pi.sum()
    d = M @ pi
    return float(n * ((d - e) ** 2 / e).sum()), pi, d


def partie_b():
    titre('PARTIE B — Familles « sandwich » Δc = σ(τ(p) + k) avec clé de loi π quelconque (déconvolution positive)')
    print('Avec σ fixe, Δc = 0 ⇔ τ(p) + k = σ^{-1}(0) ; la loi de x = τ(p) + k est q_τ ⊛ π. On cherche π ≥ 0 tel que\n'
          'P(x = x0) = r et x uniforme ailleurs. λ = excès de χ² attendu sur 12 947 paires (29 cases). Le LP a χ²Δc = 41,2\n'
          'sur 27 ddl : λ ≲ 36 au plus (marge à 3σ). Les clés-livres, clés non uniformes, etc. sont toutes des cas de π.')
    sol = []
    for n in C.SOLVED:
        sol += C.load_plain(n).runes
    q_lp = (np.bincount(sol, minlength=N) + 0.5) / (len(sol) + 0.5 * N)
    # témoin positif : cible atteignable par construction
    pi0 = RNG.dirichlet(np.full(N, 0.3))
    d0 = conv_mat(Q29) @ pi0
    e0 = d0.copy()
    M = conv_mat(Q29)
    W = np.sqrt(12947 / e0)
    A = np.vstack([M * W[:, None], 1e4 * np.ones((1, N))])
    pi_hat, _ = nnls(A, np.concatenate([e0 * W, [1e4]]))
    lam0 = float(12947 * (((M @ (pi_hat / pi_hat.sum())) - e0) ** 2 / e0).sum())
    print(f'\nTémoin positif (cible = q ⊛ π0, π0 de Dirichlet(0,3) ; P(x0) = {d0[0]:.4f}) : λ retrouvé = {lam0:.2e} '
          f'(≈ 0 attendu) → le solveur trouve une loi de clé quand elle existe.')
    lam_u, _, _ = meilleur_pi(Q29, 1 / 29)
    print(f'Témoin r = 1/29 (Vigenère) : λ = {lam_u:.2e} (π uniforme, exact).')
    print(f'\n{"taux visé r":>12s} {"λ min (τ = id, Guerre et Paix)":>32s} {"λ min (τ = id, clair LP)":>26s} '
          f'{"λ min sur 300 τ aléatoires":>28s} {"λ min τ optimisé":>18s}')
    taux = [1 / 29, 1 / 40, 1 / 60, 1 / 100, 1 / 151, 1 / 300]
    res = {}
    for r in taux:
        l1, _, _ = meilleur_pi(Q29, r)
        l2, _, _ = meilleur_pi(q_lp, r)
        lr = min(meilleur_pi(Q29[RNG.permutation(N)], r)[0] for _ in range(300))
        # τ adverse : recherche locale par échanges (montée sur -λ)
        best_t = RNG.permutation(N)
        best = meilleur_pi(Q29[best_t], r)[0]
        for it in range(800):
            t = best_t.copy()
            a, b = RNG.integers(0, N, 2)
            t[a], t[b] = t[b], t[a]
            v = meilleur_pi(Q29[t], r)[0]
            if v < best:
                best, best_t = v, t
        res[r] = (l1, l2, lr, best)
        print(f'{r:12.4f} {l1:32.1f} {l2:26.1f} {lr:28.1f} {best:18.1f}', flush=True)
    # meilleure construction adverse à r = 1/151 : on la garde pour la simuler en Partie C (K9)
    r = 1 / 151
    best_t, best = None, np.inf
    for depart in range(3):
        t0 = RNG.permutation(N)
        v0 = meilleur_pi(Q29[t0], r)[0]
        for it in range(1500):
            t = t0.copy()
            a, b = RNG.integers(0, N, 2)
            t[a], t[b] = t[b], t[a]
            v = meilleur_pi(Q29[t], r)[0]
            if v < v0:
                v0, t0 = v, t
        if v0 < best:
            best, best_t = v0, t0
    lam, pi, d = meilleur_pi(Q29[best_t], r)
    tau = np.argsort(best_t)                       # τ(lettre) = valeur x ; q_τ[x] = q[best_t[x]]
    L_de_k = best_t[(0 - np.arange(N)) % N]       # lettre qui donne x = 0 pour la clé k
    print(f'\nConstruction adverse retenue (r = 1/151) : λ = {lam:.1f} ; support de la loi de clé π (poids > 1 %) :')
    sup = [k for k in np.argsort(-pi) if pi[k] > 0.01]
    print('  ' + ', '.join(f'k={k}:{pi[k]:.3f}' for k in sup) + f'  ({len(sup)} valeurs, entropie '
          f'{-(pi[pi > 0] * np.log2(pi[pi > 0])).sum():.2f} bits au lieu de {np.log2(N):.2f})')
    print('  lettre « doublée » L(k) pour ces clés : ' + ', '.join(f'{RUNES[L_de_k[k]]} {LATIN[L_de_k[k]]} '
          f'(q={100 * Q29[L_de_k[k]]:.2f} %)' for k in sup))
    print(f'  P(doublet) = Σ π_k q_L(k) = {float((pi * Q29[L_de_k]).sum()):.5f}')
    lam_id = res[1 / 151][0]
    print(f'\n→ Chaîne additive « naturelle » (τ = identité) : λ ≥ {lam_id:.0f} ≫ 36 : EXCLUE quelle que soit la loi de la clé'
          f'\n  (clé uniforme, clé-livre, clé biaisée…) ; avec τ aléatoire : λ ≥ {res[1 / 151][2]:.0f}, exclue aussi.'
          f'\n  MAIS une substitution τ choisie EXPRÈS et une clé restreinte à quelques valeurs atteignent λ = {lam:.0f} :'
          f'\n  indiscernable par Δc. Cette construction est bijective par pas (Lemme 1) : c\'est un cas de K2 (le doublet'
          f'\n  révèle une lettre rare), et la clé n\'a que {len(sup)} valeurs utiles — elle est simulée en Partie C (K9).')
    return res, best_t, pi


# ============================================================================ PARTIE C
def partie_c(best_t, pi):
    titre('PARTIE C — Simulations sur de l\'anglais : inversibilité et empreinte complète (6 tirages par construction)')
    e_lp = lp_empreinte()
    ctors = [V0(), K1(), K2(), K3(), K3b(), K4(), K4(invisibles=0.094, nom='K5 = K4 + nulles invisibles (0,094/rune, E6)'),
             K6(), K7(), K8(), K9(best_t, pi)]
    print(f'{"construction":58s} {"inj.":>6s} {"aller-ret.":>10s} {"doublets %":>10s} {"p(χ²Δc)":>8s} '
          f'{"p(ind)":>8s} {"IoC":>6s} {"p(gap)":>7s} {"p(hom)":>7s} {"L mot":>6s}')
    print(f'{"LIBER PRIMUS":58s} {"":>6s} {"":>10s} {100 * e_lp["taux"]:10.3f} {e_lp["p_chi"]:8.1e} '
          f'{e_lp["p_ind"]:8.1e} {e_lp["ioc"]:6.3f} {e_lp["p_gap"]:7.3f} {e_lp["p_hom"]:7.3f} {e_lp["lmot"]:6.2f}')
    bilan = {}
    for ct in ctors:
        inj = np.mean([ct.injectif() for _ in range(3000)])
        E, rt = [], []
        for _ in range(6):
            p, w = tirer_clair()
            cs, ws, ok = chiffrer_par_sections(ct, p, w)
            E.append(empreinte(cs, ws))
            rt.append(ok)
        med = {k: float(np.median([e[k] for e in E])) for k in E[0]}
        sd_taux = float(np.std([e['taux'] for e in E]))
        v = verdict(med)
        inv = 'OUI' if inj == 1.0 and min(rt) == 1.0 else 'NON'
        bilan[ct.nom] = (inv, v, med, inj, float(np.mean(rt)))
        print(f'{ct.nom:58s} {inj:6.3f} {np.mean(rt):10.4f} {100 * med["taux"]:6.3f}±{100 * sd_taux:4.2f}'
              f'{med["p_chi"]:8.1e} {med["p_ind"]:8.1e} {med["ioc"]:6.3f} {med["p_gap"]:7.3f} {med["p_hom"]:7.3f}'
              f' {med["lmot"]:6.2f}', flush=True)
    print('\n(inj. = part des 3 000 états tirés où le pas est injectif ; aller-ret. = part des lettres retrouvées exactement\n'
          ' par le destinataire qui connaît toute la clé ; L mot = longueur moyenne des mots chiffrés ; clair Guerre et\n'
          ' Paix : ≈ 4,1 ; critères de verdict : ceux d\'E3)')
    print(f'\n{"construction":58s} {"inversible":>10s}  verdict empreinte')
    for nom, (inv, v, med, inj, rt) in bilan.items():
        print(f'{nom:58s} {inv:>10s}  {"compatible" if not v else "EXCLU : " + "; ".join(v)}')
    # K3b est-il lisible en pratique ? Le destinataire voit un mot avec UNE lettre inconnue (position connue) :
    # on complète par le mot du vocabulaire le plus fréquent (vocabulaire = Guerre et Paix).
    from collections import Counter
    voc = Counter(tuple(w) for w in REF)
    idx = RNG.integers(0, len(REF), 4000)
    bon = uniq = 0
    for j in idx.tolist():
        w = list(REF[j])
        if OE in w:
            continue
        k = int(RNG.integers(len(w)))
        cands = []
        for x in A28:
            w2 = w.copy()
            w2[k] = x
            if tuple(w2) in voc:
                cands.append((voc[tuple(w2)], x))
        uniq += len(cands) == 1
        bon += max(cands)[1] == w[k]
    print(f'\nK3b lisible au contexte ? Une lettre inconnue (position connue) dans un mot : complétée correctement par le '
          f'mot\nle plus fréquent dans {100 * bon / len(idx):.1f} % des cas (complétion unique : {100 * uniq / len(idx):.1f} %),'
          f' sans même utiliser la phrase.\nAvec 1 trou pour 151 runes, le texte reste lisible : K3b est « inversible au contexte près ».')
    return bilan


# ============================================================================ PARTIE D
def sections_e5(ct, n=NTOT, source=None):
    """Faux chiffré au format attendu par E5 (runes, pos, wlen) ; source = liste de mots du clair
    (par défaut Guerre et Paix ; sinon mots tirés au hasard dans la liste, pour changer de registre)."""
    from lp.corpus import Section
    if source is None:
        p, w = tirer_clair(n)
    else:
        pl, wl, j = [], [], 0
        while len(pl) < n:
            mot = source[int(RNG.integers(len(source)))]
            mot = [y for x in mot for y in ((INDEX['ᚩ'], INDEX['ᛖ']) if x == OE else (x,))]
            pl += mot
            wl += [j] * len(mot)
            j += 1
        p, w = np.array(pl[:n]), np.array(wl[:n])
    K = ct.cle(n)
    c, org = ct.enc(p, K)
    o2 = org.copy()
    for j in range(o2.size - 2, -1, -1):
        if o2[j] < 0:
            o2[j] = o2[j + 1] if o2[j + 1] >= 0 else 0
    o2[o2 < 0] = p.size - 1
    wid = w[o2]
    s = Section('sim')
    s.runes = c.tolist()
    _, inv, cnts = np.unique(wid, return_inverse=True, return_counts=True)
    s.wlen = cnts[inv].tolist()
    pos, last, k = [], None, 0
    for x in wid.tolist():
        k = k + 1 if x == last else 0
        pos.append(k)
        last = x
    s.pos = pos
    return [s]


LMAXD = 9   # longueurs de mot chiffré ≥ 9 regroupées


def profil_longueur(secs):
    """(paires, doublets) par longueur du mot chiffré qui contient la 2e rune de la paire."""
    n, d = np.zeros(LMAXD + 1), np.zeros(LMAXD + 1)
    for s in secs:
        r = np.asarray(s.runes)
        l = np.minimum(np.asarray(s.wlen)[1:], LMAXD)
        np.add.at(n, l, 1)
        np.add.at(d, l, (r[1:] == r[:-1]).astype(float))
    return n, d


def stat_nulle(n, d, prof):
    """LLR « profil des nulles » (taux par longueur ∝ prof, mis à l'échelle du taux observé) contre taux constant."""
    r0 = d.sum() / n.sum()
    m = n > 0
    lam = d.sum() / (n[m] * prof[m]).sum()
    r1 = np.clip(lam * prof, 1e-6, 1 - 1e-6)
    ll1 = (d[m] * np.log(r1[m]) + (n[m] - d[m]) * np.log(1 - r1[m])).sum()
    ll0 = (d[m] * np.log(r0) + (n[m] - d[m]) * np.log(1 - r0)).sum()
    return float(ll1 - ll0)


def partie_d():
    titre('PARTIE D — Signature des NULLES : une rune nulle allonge forcément un mot ; le doublet doit donc éviter\n'
          '            les mots courts (un mot chiffré de 2 runes contenant une nulle vient d\'un mot clair d\'1 lettre)')
    from experiences.e2_lettre_fantome import profiles, observations
    from experiences import e5_dichotomie_bijection as e5
    secs_lp = C.unsolved()
    n_lp, d_lp = profil_longueur(secs_lp)
    sol_mots = [w for nm in C.SOLVED for w in C.load_plain(nm).words]
    emer = []
    from experiences.e17_cle_livre_regroupee import fetch
    from lp.translit import word_to_runes
    for tok in fetch(2944).split():
        rr = [INDEX[ch] for ch in word_to_runes(tok)] if any(c.isalpha() for c in tok) else []
        if rr:
            emer.append(rr)
    sources = {'Guerre et Paix': None, 'clair LP résolu': sol_mots, 'Emerson (registre soutenu)': emer}
    print('Taux de doublets (%) selon la longueur du mot chiffré (2e rune de la paire) ; colonne 9 : ≥ 9 ;'
          '\nL/rune = longueur moyenne du mot qui contient une rune (moyenne pondérée par les runes)')
    print(f'{"":44s}' + ''.join(f'{l:>7d}' for l in range(1, LMAXD + 1)) + f'{"L/rune":>8s}')
    print(f'{"LIBER PRIMUS":44s}' + ''.join(f'{100 * d_lp[l] / n_lp[l]:7.2f}' for l in range(1, LMAXD + 1)) +
          f'{np.mean([np.mean(s.wlen) for s in secs_lp]):8.2f}')
    print(f'{"   (doublets observés)":44s}' + ''.join(f'{int(d_lp[l]):7d}' for l in range(1, LMAXD + 1)))
    profils = {}
    for src_nom, src in sources.items():
        for ct in (K4(), K4(invisibles=0.094, nom='K5'), K2(), K3b()):
            nn, dd = np.zeros(LMAXD + 1), np.zeros(LMAXD + 1)
            lm = []
            for _ in range(12):
                ss = sections_e5(ct, source=src)
                a, b = profil_longueur(ss)
                nn += a
                dd += b
                lm.append(np.mean(ss[0].wlen))
            prof = dd / np.maximum(nn, 1)
            profils[(src_nom, ct.nom[:3].strip())] = prof
            print(f'{ct.nom[:3].strip() + " sur " + src_nom:44s}' + ''.join(f'{100 * prof[l]:7.2f}' for l in range(1, LMAXD + 1))
                  + f'{np.mean(lm):8.2f}', flush=True)
    # test : LLR « profil des nulles » contre taux constant, sur les cases de longueur du LP
    print('\nTest S = LLR(profil des nulles K4 ; constant). Calibration : S sur 200 placements aléatoires des 86 doublets'
          '\n(témoin négatif) et sur 40 faux chiffrés K4 / K2 (témoins) ; mêmes cases de longueur que le LP.')
    print(f'{"profil K4 estimé sur":30s} {"S(LP)":>7s} {"nul : moy ± σ":>15s} {"P_nul(S≥obs)":>13s} {"K4 : moy ± σ":>15s}'
          f' {"P_K4(S≤obs)":>12s} {"K2 : moy ± σ":>15s}')
    out = {}
    for src_nom, src in sources.items():
        prof = profils[(src_nom, 'K4')]
        prof = np.where(prof > 0, prof, 1e-5)
        S_lp = stat_nulle(n_lp, d_lp, prof)
        Sneg = np.array([stat_nulle(n_lp, RNG.binomial(n_lp.astype(int), d_lp.sum() / n_lp.sum()).astype(float), prof)
                         for _ in range(200)])
        S4, S2 = [], []
        for ct, L in ((K4(), S4), (K2(), S2)):
            for _ in range(40):
                a, b = profil_longueur(sections_e5(ct, source=src))
                # on ramène à la taille du LP : sous-échantillonnage binomial des cases du LP au taux simulé
                rr = b / np.maximum(a, 1)
                L.append(stat_nulle(n_lp, RNG.binomial(n_lp.astype(int), np.clip(rr, 0, 1)).astype(float), prof))
        S4, S2 = np.array(S4), np.array(S2)
        pn = (1 + (Sneg >= S_lp).sum()) / 201
        p4 = (1 + (S4 <= S_lp).sum()) / 41
        out[src_nom] = (S_lp, pn, p4)
        print(f'{src_nom:30s} {S_lp:7.2f} {Sneg.mean():+7.2f} ± {Sneg.std():4.2f} {pn:13.3f} {S4.mean():+7.2f} ± '
              f'{S4.std():4.2f} {p4:12.3f} {S2.mean():+7.2f} ± {S2.std():4.2f}', flush=True)
    # le doublet révèle-t-il UNE lettre ? détecteur E2 (LLR de forme de la meilleure lettre ; LP : −17,6, toutes < 0)
    q, qdd = profiles(REF)
    print('\nDétecteur E2 (doublet = une lettre fixe ?) — meilleure lettre et son LLR de forme (> 0 : lettre trahie) :')
    from experiences.e2_lettre_fantome import llr_table
    for ct in (K6(), K2(), K3b(), K4()):
        D, nobs, rows = llr_table(observations(sections_e5(ct)), q, qdd)
        nm, E, llr, _ = max(rows[:N], key=lambda t: t[2])
        print(f'  {ct.nom[:60]:60s} : {int(D)} doublets, meilleure lettre {nm:7s} LLR = {llr:+7.1f}')
    print('  LIBER PRIMUS (E2)                                            : 86 doublets, meilleure lettre ᛚ L     '
          'LLR =   -17.6')
    # vérification indépendante : le détecteur E5 (déjà publié) sur 3 faux chiffrés K4
    ds = []
    for _ in range(3):
        tot, dbl, Qm = e5.grouped(observations(sections_e5(K4())), q)
        ds.append(e5.delta(tot, dbl, Qm, starts=3)[0])
    print(f'\nContrôle croisé avec le détecteur E5 (mélange bijectif contre taux constant) : K4 donne Δ = '
          f'{np.mean(ds):+.1f} ± {np.std(ds):.1f} (3 faux chiffrés) ; le LP donne +6,1 (E5) et le taux constant'
          f'\n+6,8 ± 2,0 (E5) : le LP ressemble au taux constant, pas aux nulles.')
    return out


# ============================================================================ PARTIE E
def partie_e():
    titre('PARTIE E — Conséquence pour l\'attaque par clé-livre : la nulle consomme-t-elle une lettre de clé ?')
    print('Si la nulle est dictée par la clé SANS consommer de lettre de clé (ex. : clé = livre en 28 valeurs, nulle tirée\n'
          'à part), l\'alignement « lettre de clé n° o + i pour la rune n° i » utilisé par E17/E25 glisse d\'un cran à chaque\n'
          'doublet. Correction : retirer d\'abord les runes doublées, puis aligner (c\'est la variante V4 d\'E24, testée sur\n'
          '7 livres seulement ; le balayage Gutenberg E25 ne l\'utilise pas).')
    from experiences.e17_cle_livre_regroupee import grouped_scan, zmax, fetch
    cle_txt = np.array(text_to_indices(fetch(2944)))     # Emerson, déjà en cache
    cle28 = np.where(cle_txt == OE, INDEX['ᚩ'], cle_txt)
    cle28 = RANG28[cle28]                                 # lettres de clé à 28 valeurs
    W = 400
    res = []
    for essai in range(4):
        off = int(RNG.integers(1000, cle28.size - 5000))
        p, _ = tirer_clair(W + 50)
        sig, tau = RNG.permutation(28), RNG.permutation(28)
        # chiffrement K4 avec clé = livre : s = 1 + τ((σ(p) + k_j) mod 28), nulles indépendantes à 1/151 (ou 3/151)
        for eps in (1 / 151, 3 / 151):
            out, prev, j = [], 0, off
            for x in p.tolist():
                if RNG.random() < eps:
                    out.append(prev)
                prev = (prev + 1 + int(tau[(sig[RANG28[x]] + cle28[j]) % 28])) % N
                j += 1
                out.append(prev)
            c = np.array(out[:W + 1])
            d = np.diff(c, prepend=c[0]) % N
            u = (d - 1) % 28
            valid = d != 0
            valid[0] = False
            # (i) détecteur E17 tel quel : position de clé = position dans le chiffré
            z1, k1 = zmax(grouped_scan(u, valid, 28, cle28))
            # (ii) corrigé : on retire les doublets, la position de clé = rang parmi les runes restantes
            uu = u[valid]
            z2, k2 = zmax(grouped_scan(uu, np.ones(uu.size, bool), 28, cle28))
            res.append((eps, z1, k1 - off, z2, k2 - off, int((~valid[1:]).sum())))
    print(f'\n{"ε nulles":>9s} {"doublets/400":>12s} {"z E17 tel quel":>15s} {"écart décalage":>15s} '
          f'{"z corrigé":>10s} {"écart décalage":>15s}')
    for eps, z1, dk1, z2, dk2, nd in res:
        print(f'{eps:9.4f} {nd:12d} {z1:15.1f} {dk1:15d} {z2:10.1f} {dk2:15d}')
    # témoin négatif du détecteur corrigé
    cneg = RNG.integers(0, N, W + 1)
    d = np.diff(cneg, prepend=cneg[0]) % N
    uu = ((d - 1) % 28)[d != 0][1:]
    zn, _ = zmax(grouped_scan(uu, np.ones(uu.size, bool), 28, cle28))
    print(f'  témoin négatif (chiffré aléatoire, détecteur corrigé) : z max = {zn:.1f}')
    print('  (écart décalage = décalage trouvé − vrai ; détecteur corrigé : écart 1 attendu, la 1re rune ne sert que de\n'
          '   référence pour Δc ; détecteur tel quel : décalages quelconques = bruit, au niveau du témoin négatif)')
    return res


def main():
    print('E40 — Chiffres en chaîne inversibles et conformes à l\'empreinte du Liber Primus')
    print(f'{NTOT} runes, 9 sections ; taux de doublets du LP = {100 * LP_TAUX:.3f} % (1/{1 / LP_TAUX:.0f})')
    partie_a()
    _, best_t, pi = partie_b()
    partie_c(best_t, pi)
    partie_d()
    partie_e()
    print(f'\nDurée totale : {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
