"""E50 — VÉRIFICATION SCEPTIQUE de « L'écho à distance 5 résiste-t-il à une transcription indépendante ? ».

Ce script ne modifie aucun fichier d'E50. Il :
  1. recompte indépendamment (code réécrit) les échos intra-mot d = 5 sur relikd et vérifie que les sections non
     résolues de relikd sont des sous-chaînes exactes du master iddqd (runes, coupures de mots, fins de ligne) ;
  2. relance le nul de Metropolis d'E45 (même algorithme, copié du même dépôt ; graine 4501, B = 10 000) et
     reproduit E_in(5), z, p_adj et les signatures D3, D4 ;
  3. teste la SPÉCIFICITÉ de D3 et D4 : ces tests comparent le LP à un nul SANS écho excédentaire. Tout excès global
     d'échos gonfle donc mécaniquement D3 (X² par page) et D4 (échos enjambant une ligne). Témoin négatif décisif :
     on part d'échantillons du nul du LP (mêmes mots, mêmes lignes, mêmes pages) et on y plante ~31 échos intra-mot
     d = 5 placés UNIFORMÉMENT au hasard (aucun lien avec la transcription, les lignes ou les pages). Si D3/D4 « tels
     que définis par E50 » s'allument sur ce témoin, ils ne signent pas un artefact de transcription ;
  4. versions CONDITIONNELLES (fixées ici avant de les calculer sur le LP) : part des échos enjambant une ligne
     (D4c = E_span / E_tot) et X² par page recalculé avec des attendus remis à l'échelle du total observé (D3c).
     Témoin positif pour D4c : échos plantés uniquement sur des paires enjambant une ligne. Seuil : p ≤ 0,01.

Seuils fixés avant d'exécuter ce script sur le LP : D3c, D4c significatifs ssi p ≤ 0,01 ; D3/D4 « non spécifiques »
si le témoin d'excès uniforme les déclenche (p ≤ 0,01) dans ≥ 20 % des répliques.
Un seul processus, numpy.
"""
import os
import sys
import time

import numpy as np

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ICI)
from lp import corpus as C  # noqa: E402
from lp.gematria import N, RUNES, INDEX  # noqa: E402

T0 = time.time()
DS = list(range(2, 13))
ND = len(DS)
CHAUFFE, PAS = 300, 10
B_LP, GRAINE = 10000, 4501
MASTER = '/tmp/claude-0/s/118588345460/scratchpad/dl/iddqd/liber-primus__transcription--master/' \
         'liber-primus__transcription--master.txt'


def titre(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100, flush=True)


# ============================================================ structure et nul (copiés d'E45/E50, même dépôt)
class Jeu:
    def __init__(self, sections_mots):
        c, w, s = [], [], []
        wid = 0
        for k, mots in enumerate(sections_mots):
            for m in mots:
                for x in m:
                    c.append(x); w.append(wid); s.append(k)
                wid += 1
        self.c = np.array(c, dtype=np.int64)
        self.w = np.array(w, dtype=np.int64)
        self.s = np.array(s, dtype=np.int64)
        self.n = len(c)
        self.nsec = len(sections_mots)
        A, Bb, seg = [], [], [0]
        self.paires = {}
        for typ in ('in', 'out'):
            for d in DS:
                a = np.arange(self.n - d)
                b = a + d
                m = (self.w[a] == self.w[b]) if typ == 'in' else ((self.s[a] == self.s[b]) & (self.w[a] != self.w[b]))
                a, b = a[m], b[m]
                self.paires[(typ, d)] = (a, b)
                A.append(a); Bb.append(b); seg.append(seg[-1] + a.size)
        self.A = np.concatenate(A); self.B = np.concatenate(Bb)
        self.seg = np.array(seg[:-1])
        self.lien = np.zeros(self.n + 1, dtype=bool)
        self.lien[:self.n - 1] = self.s[:-1] == self.s[1:]
        self.classes = [np.arange(r, self.n, 3) for r in range(3)]

    def doublets_par_section(self, c):
        m = self.lien[:self.n - 1] & (c[:-1] == c[1:])
        return np.bincount(self.s[:-1][m], minlength=self.nsec)

    def stats(self, c):
        return np.add.reduceat((c[self.A] == c[self.B]).astype(np.int64), self.seg)


def iteration_metropolis(J, c, rng):
    P = J.classes[rng.integers(3)]
    cle = J.s[P] * 4.0 + rng.random(P.size)
    P = P[np.argsort(cle)]
    m = P.size // 2 * 2
    a, b = P[0:m:2], P[1:m:2]
    ok = J.s[a] == J.s[b]
    a, b = a[ok], b[ok]
    ca, cb = c[a], c[b]
    cpad = np.concatenate([c, [-1]])

    def loc(x, v):
        g = (x > 0) & J.lien[x - 1] & (cpad[x - 1] == v)
        dr = J.lien[x] & (cpad[x + 1] == v)
        return g.astype(np.int64) + dr

    acc = ((loc(a, ca) + loc(b, cb)) == (loc(a, cb) + loc(b, ca))) & (ca != cb)
    c[a[acc]], c[b[acc]] = cb[acc], ca[acc]


def nul(J, c0, B, rng, extra, garder=()):
    c = c0.copy()
    for _ in range(CHAUFFE):
        iteration_metropolis(J, c, rng)
    S = np.empty((B, 2 * ND), dtype=np.int64)
    X = None
    gard = {}
    for t in range(B):
        for _ in range(PAS):
            iteration_metropolis(J, c, rng)
        S[t] = J.stats(c)
        e = extra(c)
        if X is None:
            X = np.empty((B, e.size))
        X[t] = e
        if t in garder:
            gard[t] = c.copy()
    return S, X, gard


def max_t(obs, S):
    mu, sd = S.mean(0), S.std(0, ddof=1)
    sd[sd == 0] = 1
    z = (obs - mu) / sd
    mx = ((S - mu) / sd).max(1)
    return z, mu, np.array([(mx >= zj - 1e-12).mean() for zj in z])


# ============================================================ 1. recomptage indépendant
titre('1. Recomptage indépendant sur relikd et comparaison au master iddqd')
SECS = C.unsolved()
LPR = Jeu([s.words for s in SECS])
c = LPR.c
a5, b5 = LPR.paires[('in', 5)]
e5 = c[a5] == c[b5]
lb = np.concatenate([np.array(s.line_break, dtype=bool) for s in SECS])
cum = np.concatenate([[0], np.cumsum(lb)])
span = (cum[b5 + 1] - cum[a5 + 1]) > 0
print(f'runes {LPR.n}, paires intra d=5 {a5.size}, échos {e5.sum()}, paires enjambant une ligne {span.sum()}, '
      f'échos enjambant {(e5 & span).sum()}, fins de ligne {lb.sum()}')

# master : runes, '%' = page, '/' = ligne, autre non-rune non-espace = séparateur de mot
txt = open(MASTER, encoding='utf-8').read()
mr, mpg, msep, mnl = [], [], [], []
pg, sep, nl = 0, False, False
for ch in txt:
    if ch in INDEX:
        mr.append(ch); mpg.append(pg); msep.append(sep); mnl.append(nl); sep = nl = False
    elif ch == '%':
        pg += 1
    elif ch in '/\n':
        nl = True
    elif ch in ' \t\r':
        pass
    else:
        sep = True
MS = ''.join(mr)
PAGE = []
ok_r = ok_s = ok_l = True
for s in SECS:
    R = ''.join(RUNES[x] for x in s.runes)
    a = MS.find(R)
    if a < 0 or MS.find(R, a + 1) >= 0:
        ok_r = False; PAGE.append(np.zeros(len(R), dtype=int)); continue
    PAGE.append(np.array(mpg[a:a + len(R)]) - 16)
    sepR = [j > 0 and s.word_id[j] != s.word_id[j - 1] for j in range(len(R))]
    ok_s &= sepR[1:] == msep[a + 1:a + len(R)]
    nlm = list(mnl[a:a + len(R)]); nlm[0] = False
    ok_l &= list(s.line_break) == [bool(x) for x in nlm]
PAGE = np.concatenate(PAGE)
print(f'sections relikd sous-chaînes exactes et uniques du master : {ok_r} ; coupures de mots identiques : {ok_s} ; '
      f'fins de ligne identiques (hors frontières de page) : {ok_l}')

# ============================================================ 2. nul E45 + extras
titre('2. Nul de Metropolis d\'E45 (graine 4501, B = 10 000) et signatures D3, D4')
NPG = int(PAGE.max()) + 1
pa5 = PAGE[a5]
# extras : total échos d=5 intra, D4 (enjambant), pages ; + taux enjambant/non pour d = 3..7 intra
autres = {d: LPR.paires[('in', d)] for d in (3, 4, 6, 7)}
span_d = {d: (cum[b + 1] - cum[a + 1]) > 0 for d, (a, b) in autres.items()}


def extra(cc):
    e = cc[a5] == cc[b5]
    v = [e.sum(), (e & span).sum()]
    for d, (a, b) in autres.items():
        ed = cc[a] == cc[b]
        v += [ed.sum(), (ed & span_d[d]).sum()]
    return np.concatenate([v, np.bincount(pa5[e], minlength=NPG)]).astype(float)


# échantillons gardés pour le témoin (espacés, dans la seconde moitié)
GARDE = set(range(5000, 10000, 250))
t1 = time.time()
S, X, GARDES = nul(LPR, c, B_LP, np.random.default_rng(GRAINE), extra, GARDE)
J5 = DS.index(5)
z, mu, padj = max_t(LPR.stats(c), S)
print(f'[{time.time() - t1:.0f} s] E_in(5) = {LPR.stats(c)[J5]} / {mu[J5]:.1f}, z = {z[J5]:+.2f}, p_adj = {padj[J5]:.4f}')

ox = extra(c)


def zs(x, v):
    return (x - v.mean()) / v.std(ddof=1)


def d3_brut(O, Ep, Xp):
    g = Ep > 0
    x2o = (((O - Ep) ** 2)[g] / Ep[g]).sum()
    x2n = (((Xp - Ep) ** 2)[:, g] / Ep[g]).sum(1)
    return x2o, float((x2n >= x2o - 1e-9).mean())


def d3_cond(O, Ep, Xp):
    """X² avec attendus remis à l'échelle du total de chaque jeu (conditionnel au nombre d'échos)."""
    g = Ep > 0
    q = Ep[g] / Ep[g].sum()
    def x2(V):
        V = np.atleast_2d(V)[:, g]
        E = q[None, :] * np.maximum(V.sum(1, keepdims=True), 1)
        return (((V - E) ** 2) / E).sum(1)
    x2o = float(x2(O)[0])
    x2n = x2(Xp)
    return x2o, float((x2n >= x2o - 1e-9).mean())


def d4(o, Xn):
    return float((Xn[:, 1] >= o[1] - 1e-9).mean())


def d4c(o, Xn):
    r = Xn[:, 1] / np.maximum(Xn[:, 0], 1)
    return float((r >= o[1] / o[0] - 1e-12).mean())


Ep = X[:, 10:].mean(0)
x2b, pD3 = d3_brut(ox[10:], Ep, X[:, 10:])
x2c, pD3c = d3_cond(ox[10:], Ep, X[:, 10:])
pD4, pD4c = d4(ox, X), d4c(ox, X)
print(f'D4  (E50) : enjambant obs {ox[1]:.0f}, attendu {X[:, 1].mean():.1f}, z = {zs(ox[1], X[:, 1]):+.2f}, p = {pD4:.4f}')
print(f'D4c (cond.) : part enjambant obs {ox[1] / ox[0]:.3f} ({ox[1]:.0f}/{ox[0]:.0f}), nul moyenne '
      f'{(X[:, 1] / X[:, 0]).mean():.3f}, p = {pD4c:.4f}')
print(f'D3  (E50) : X² = {x2b:.1f}, p = {pD3:.4f}')
print(f'D3c (cond.) : X² = {x2c:.1f}, p = {pD3c:.4f}')
# contrôle : les autres distances intra (part des échos enjambant une ligne, conditionnelle)
for k, d in enumerate((3, 4, 6, 7)):
    tot, sp = X[:, 2 + 2 * k], X[:, 3 + 2 * k]
    r = sp / np.maximum(tot, 1)
    ro = ox[3 + 2 * k] / ox[2 + 2 * k]
    print(f'   (contrôle) d = {d} intra : échos {ox[2 + 2 * k]:.0f}, enjambant {ox[3 + 2 * k]:.0f}, part {ro:.3f} '
          f'(nul {r.mean():.3f}), p cond. = {(r >= ro - 1e-12).mean():.4f}')

# ============================================================ 3. témoins
titre('3. Témoins : échos plantés dans des échantillons du nul du LP (mêmes mots, lignes, pages)')
voisins_ok = LPR.lien


def planter(cc, k, rng, seulement=None):
    """Plante k échos intra-mot d=5 (c_b := c_a) sur des paires non-échos, sans changer les doublets."""
    cc = cc.copy()
    idx = np.arange(a5.size)
    if seulement is not None:
        idx = idx[seulement]
    rng.shuffle(idx)
    n = 0
    for i in idx:
        if n >= k:
            break
        a, b = a5[i], b5[i]
        if cc[a] == cc[b]:
            continue
        v = cc[a]
        avant = (b > 0 and voisins_ok[b - 1] and cc[b - 1] == cc[b]) + (voisins_ok[b] and cc[b + 1] == cc[b])
        apres = (b > 0 and voisins_ok[b - 1] and cc[b - 1] == v) + (voisins_ok[b] and cc[b + 1] == v)
        if avant or apres:
            continue
        # ne pas détruire d'autres échos d=5 déjà présents autour de b
        cc[b] = v; n += 1
    return cc


rng = np.random.default_rng(5051)
B_T = 1000
res = {'U': [], 'L': []}
for t, base in sorted(GARDES.items()):
    for typ in ('U', 'L'):
        if typ == 'U':
            cw = planter(base, 104 - int((base[a5] == base[b5]).sum()), rng)
        else:
            cw = planter(base, 104 - int((base[a5] == base[b5]).sum()), rng, seulement=span)
        if t % 1000 != 0:           # nul recalibré pour 1 réplique sur 4 ; sinon on réutilise le nul du LP
            Sn, Xn = S, X
        else:
            Sn, Xn, _ = nul(LPR, cw, B_T, rng, extra)
        o = extra(cw)
        Ept = Xn[:, 10:].mean(0)
        r = (o[0], d4(o, Xn), d4c(o, Xn), d3_brut(o[10:], Ept, Xn[:, 10:])[1], d3_cond(o[10:], Ept, Xn[:, 10:])[1])
        res[typ].append(r)
print(f'[{time.time() - T0:.0f} s] {len(res["U"])} répliques par témoin (5 avec nul recalibré B = {B_T})')
for typ, nom in (('U', 'U = excès UNIFORME (témoin négatif : aucun lien avec lignes/pages)'),
                 ('L', 'L = excès planté sur paires enjambant une ligne (témoin positif pour D4/D4c)')):
    A = np.array(res[typ])
    print(f'{nom}\n   E_in(5) médian {np.median(A[:, 0]):.0f} ; taux p ≤ 0,01 : D4 {np.mean(A[:, 1] <= 0.01):.2f}, '
          f'D4c {np.mean(A[:, 2] <= 0.01):.2f}, D3 {np.mean(A[:, 3] <= 0.01):.2f}, D3c {np.mean(A[:, 4] <= 0.01):.2f}'
          f' ; p médians D4 {np.median(A[:, 1]):.4f}, D4c {np.median(A[:, 2]):.4f}, D3 {np.median(A[:, 3]):.4f}, '
          f'D3c {np.median(A[:, 4]):.4f}')

titre('4. Bilan')
AU = np.array(res['U'])
print(f'D3 (E50) déclenché par un excès uniforme dans {np.mean(AU[:, 3] <= 0.01):.0%} des répliques ; '
      f'D4 (E50) dans {np.mean(AU[:, 1] <= 0.01):.0%}.')
print(f'Sur le LP, versions conditionnelles : D4c p = {pD4c:.4f}, D3c p = {pD3c:.4f} ; Holm (D1 = 0,4077 repris '
      f'd\'E50, D3c, D4c) :')
ps = np.array([0.4077, pD3c, pD4c]); o = np.argsort(ps); h = np.empty(3); cm = 0
for k, j in enumerate(o):
    cm = max(cm, min(1, (3 - k) * ps[j])); h[j] = cm
print(f'   {h[0]:.4f}, {h[1]:.4f}, {h[2]:.4f} → signature conditionnelle : {"OUI" if (h <= 0.01).any() else "NON"}')
print(f'Durée totale : {time.time() - T0:.0f} s')
