"""E47 — Familles restantes d'E40 (K3b, K2/K9) et angle mort p54-55.

Trois parties, toutes avec témoin positif réaliste, témoin négatif et seuils fixés AVANT de lire le Liber Primus
(constantes SEUIL_* ci-dessous ; dans chaque partie, le LP est traité en dernier).

PARTIE A — K3b (chaîne mod 28 « à perte » sur un clair de 28 lettres : à l'événement de clé, 1 fois sur 151,
  Δc = 0 et la lettre est sacrifiée). Les 86 doublets sont des TROUS : lettre inconnue, lettre de clé consommée.
  A1 test par regroupement E17 (fenêtre 400, modèle chaîne) : trous (= E17 M2, qui masquait déjà les doublets),
     u = 27 (doublet compté comme une valeur) et trous « sans consommation de clé » (alignement décalé d'un cran
     à chaque doublet). Témoins K3b à clé Emerson ; LP sur 4 textes prioritaires courts.
  A2 auto-synchronisant E7 refait sur u = Δc − 1 avec trous : contexte = m runes chiffrées précédentes (m = 1..3)
     ou m incréments précédents (u, le trou étant un symbole à part, m = 1..2). Témoins K3b auto-synchronisants.
PARTIE B — K2/K9 (bijection par pas ; le doublet révèle la lettre L(état), surtout rare : ᚫ ᛄ ᛇ ᛠ ᛉ ᛡ).
  B0 borne de taux : si le doublet ne pouvait révéler QUE des lettres rares, P(doublet) ≤ max q_L.
  B1 test de forme : les doublets tombent-ils dans les cases (longueur du mot, position) où ces lettres rares
     tombent en anglais ? Trois pondérations fixées d'avance (rares uniformes ; K2 d'E40 ; K9 d'E40), nul par
     permutation sur la structure de mots du LP, témoins simulés sur des textes anglais indépendants.
  B2 confrontation descriptive avec la paire ᛞᛄᚢ•ᛒᛖᛁ et cribs de lettre rare dans les mots courts.
PARTIE C — p54-55 à décalages FIXÉS D'AVANCE : la clé-livre démarrerait au DÉBUT D'UN PARAGRAPHE (ou au début du
  livre / d'une section du clair résolu). Les ≈ 70 000 décalages candidats viennent des livres seuls. Statistique :
  coïncidences regroupées (E17), modèles additif et chaîne (trous), maximum sur toute la famille ;
  seuil = 99e centile de ce maximum sous le nul (200 chiffrés aléatoires en chaîne).
    V1 (pré-enregistrée, premier passage) : z gaussien, préfixes 77, 154 et 308 runes ;
    V2 (révisée après V1, au vu du nul et des témoins SEULEMENT) : z de queue de Poisson, préfixe 308 seul
       (le z gaussien a une queue lourde sur les petits effectifs, qui gonflait le seuil de V1).
  Les deux sont calculées dans le même passage et rapportées.
  Puissance réelle mesurée : clé exacte, édition différente (0,5 % et 2 % d'insertions/suppressions), autre
  translittération. Vérification indépendante prévue d'avance : fenêtre suivante (sections longues) ; pour p54-55,
  ancrage par le crib ᛞᛄᚢ•ᛒᛖᛁ sur p27-32.

Un seul processus ; graine fixe ; durée visée < 10 min.
"""
import glob
import math
import os
import re
import sys
import time

import numpy as np
from scipy import stats as st

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ICI)

from lp import corpus as C  # noqa: E402
from lp.gematria import N, RUNES, LATIN, INDEX  # noqa: E402
from lp.translit import SINGLE, text_to_indices  # noqa: E402
from experiences.e17_cle_livre_regroupee import grouped_scan, zmax, grouped_ioc_at  # noqa: E402

T0 = time.time()
RNG = np.random.default_rng(4747)
TEXTES = os.path.join(ICI, 'sources', 'textes')

# ------------------------------------------------------------------ seuils fixés d'avance (avant toute lecture du LP)
ALPHA = 0.01
SEUIL_A1_Z = 6.0          # candidat E17 (comme E17) puis vérification fenêtre suivante IoC regroupé > 1,4
SEUIL_A1_IOC = 1.4
SEUIL_A2_Z = 3.0          # 5 tests unilatéraux, Bonferroni à 1 % : z > 2,88, arrondi à 3,0
N_PERM_B = 4000           # permutations pour le nul de B1 ; rejet si p < ALPHA / 3 (3 pondérations)
N_SIM_C = 200             # chiffrés nuls pour calibrer le maximum de la famille C
SEGS = (77, 154, 308)     # préfixes de p54-55 (308 runes)
N_TEMOINS_C = 40
TAUX = 86 / 12947
OE = INDEX['ᛟ']
A28 = [x for x in range(N) if x != OE]
RANG28 = -np.ones(N, np.int64)
RANG28[A28] = np.arange(28)
RARES = [INDEX[r] for r in 'ᚫᛄᛇᛠᛉᛡ']


def t():
    return f'[{time.time() - T0:.0f} s]'


def titre(s):
    print('\n' + '=' * 100 + '\n' + s + '\n' + '=' * 100, flush=True)


# ================================================================================================ données
SECS = C.unsolved()
REF = C.reference_english_words()
FLAT = np.fromiter((x for w in REF for x in w), dtype=np.int64)
WID = np.fromiter((j for j, w in enumerate(REF) for _ in w), dtype=np.int64)
WPOS = np.fromiter((k for w in REF for k in range(len(w))), dtype=np.int64)
WLEN = np.fromiter((len(w) for w in REF for _ in w), dtype=np.int64)
Q29 = np.bincount(FLAT, minlength=N) / FLAT.size


def nettoyer_gutenberg(txt):
    m1 = re.search(r'\*\*\* ?START OF.*?\*\*\*', txt)
    m2 = re.search(r'\*\*\* ?END OF', txt)
    return txt[m1.end() if m1 else 0: m2.start() if m2 else len(txt)]


def charger_livres():
    """Livres en cache (Projet Gutenberg) : clé translittérée + débuts de paragraphe (lignes vides).
    Les décalages candidats ne dépendent QUE des livres."""
    livres = []
    for f in sorted(glob.glob(os.path.join(TEXTES, 'pg[0-9]*.txt'))):
        txt = nettoyer_gutenberg(open(f, encoding='utf-8', errors='ignore').read())
        blocs, debuts, cle, L = [], [], [], 0
        for b in re.split(r'\n\s*\n', txt):
            k = text_to_indices(b)
            if k:
                blocs.append(b)
                debuts.append(L)
                cle.extend(k)
                L += len(k)
        livres.append(dict(nom=os.path.basename(f)[:-4], cle=np.array(cle, np.int64), debuts=np.array(debuts),
                           blocs=blocs))
    al = text_to_indices(open(os.path.join(TEXTES, 'liber_al.txt'), encoding='utf-8', errors='ignore').read())
    livres.append(dict(nom='liber_al', cle=np.array(al, np.int64), debuts=np.array([0]), blocs=None))
    cl, deb = [], []
    for n in C.SOLVED:
        deb.append(len(cl))
        cl.extend(C.load_plain(n).runes)
    livres.append(dict(nom='LP_clair_resolu', cle=np.array(cl, np.int64), debuts=np.array(deb), blocs=None))
    return livres


def tirer_clair(n, source='WP'):
    """n runes consécutives commençant en début de mot, avec (pos, wlen) ; clair à 28 lettres (ᛟ → ᚩᛖ)."""
    if source == 'WP':
        s = int(RNG.integers(0, FLAT.size - 3 * n))
        while s > 0 and WID[s] == WID[s - 1]:
            s += 1
        mots = []
        j = WID[s]
        while sum(len(w) for w in mots) < n + 10:
            mots.append(REF[j])
            j += 1
    else:
        mots = source
        s = int(RNG.integers(0, max(1, len(mots) - n)))
        mots = mots[s:]
    p, pos, wl = [], [], []
    for w in mots:
        w2 = []
        for x in w:
            w2 += [INDEX['ᚩ'], INDEX['ᛖ']] if x == OE else [x]
        for k, x in enumerate(w2):
            p.append(x)
            pos.append(k)
            wl.append(len(w2))
        if len(p) >= n:
            break
    return np.array(p[:n]), np.array(pos[:n]), np.array(wl[:n])


def k3b(p, k, sig, tau, ev):
    """K3b : d = 1 + τ28((σ28(p) + k) mod 28), d = 0 à l'événement (lettre perdue, clé consommée)."""
    d = 1 + tau[(sig[RANG28[p]] + k) % 28]
    d[ev] = 0
    return (int(RNG.integers(N)) + np.cumsum(d)) % N


def chaine_aleatoire(n):
    d = RNG.integers(1, N, n)
    d[RNG.random(n) < TAUX] = 0
    return (int(RNG.integers(N)) + np.cumsum(d)) % N


# ================================================================================================ PARTIE A
def series_trous(c, mode):
    """Série (valeurs, masque valide) pour le regroupement en chaîne.
    'trous'   : doublet = trou, clé consommée (identique à E17 M2) ;
    'u27'     : doublet compté comme u = 27 ;
    'nonconso': doublet = trou, clé NON consommée (on retire les doublets, puis on aligne)."""
    c = np.asarray(c)
    d = np.diff(c, prepend=c[0]) % N
    u = (d - 1) % 28
    if mode == 'trous':
        v = d != 0
        v[0] = False
        return u, v
    if mode == 'u27':
        v = np.ones(c.size, bool)
        v[0] = False
        return u, v
    keep = np.ones(c.size, bool)
    keep[1:] = d[1:] != 0
    u2 = u[keep]
    v = np.ones(u2.size, bool)
    v[0] = False
    return u2, v


def partie_a1(livres):
    titre('PARTIE A1 — Regroupement E17 sous K3b : doublets = trous (clé consommée), u = 27, trous sans consommation')
    emer = next(b for b in livres if b['nom'] == 'pg2944')['cle']
    W = 400
    print('Témoins : clair Guerre et Paix (28 lettres), clé = Emerson (Self-Reliance) à un décalage aléatoire,\n'
          'σ, τ aléatoires, événements 1/151 (taux ×3 dans la 2e moitié des témoins pour durcir). z au maximum du balayage.')
    print(f"{'témoin':38s} {'trous z / écart':>18s} {'u=27 z / écart':>18s} {'non-conso z / écart':>20s}")
    for it in range(8):
        taux = TAUX if it < 4 else 3 * TAUX
        conso = it % 2 == 0
        p, _, _ = tirer_clair(W + 1)
        off = int(RNG.integers(1000, emer.size - 3000))
        sig, tau, tk = RNG.permutation(28), RNG.permutation(28), RNG.permutation(N)
        ev = RNG.random(W + 1) < taux
        if conso:
            k = tk[emer[off:off + W + 1]] % 28
        else:   # la clé n'avance pas sur l'événement
            idx = off + np.cumsum(~ev) - (~ev).astype(int)
            k = tk[emer[idx]] % 28
        c = k3b(p, k, sig, tau, ev)
        res = []
        for mode in ('trous', 'u27', 'nonconso'):
            v, val = series_trous(c, mode)
            z, o = zmax(grouped_scan(v, val, 28, emer))
            res.append(f'{z:6.1f} / {o - off:+7d}')
        print(f"  K3b taux {taux * 100:.2f} %, clé {'consommée' if conso else 'non consommée':13s} "
              f"{res[0]:>18s} {res[1]:>18s} {res[2]:>20s}", flush=True)
    v, val = series_trous(chaine_aleatoire(W + 1), 'trous')
    z, _ = zmax(grouped_scan(v, val, 28, emer))
    print(f'  témoin négatif (chaîne aléatoire, doublets 1/151), trous : z max = {z:.1f}')
    print('  (écart = décalage trouvé − vrai ; 0 = retrouvé exactement)')

    print(f'\nLiber Primus : 9 sections, fenêtre des {W} premières runes, textes prioritaires courts ; seuil fixé '
          f'z > {SEUIL_A1_Z}, puis IoC regroupé > {SEUIL_A1_IOC} sur la fenêtre suivante.')
    noms = {'liber_al': 'Liber AL', 'pg2944': 'Emerson Self-Reliance', 'pg45315': 'Blake MHH', 'pg1934': 'Blake Songs'}
    cand = []
    for s in SECS:
        c = np.asarray(s.runes[:W + 1])
        ligne = []
        for mode in ('trous', 'nonconso'):
            best = (0, '')
            for b in livres:
                if b['nom'] not in noms:
                    continue
                v, val = series_trous(c, mode)
                z, o = zmax(grouped_scan(v, val, 28, b['cle']))
                if z > best[0]:
                    best = (z, noms[b['nom']])
                if z > SEUIL_A1_Z:
                    cand.append((s, mode, b, o, z))
            ligne.append(f'{mode}: z max {best[0]:.2f} ({best[1]})')
        print(f'  {s.name:7s} ' + ' | '.join(ligne), flush=True)
    print(f'  candidats z > {SEUIL_A1_Z} : {len(cand)}')
    for s, mode, b, o, z in cand:
        c2 = np.asarray(s.runes[W:2 * W + 1])
        if c2.size < 100:
            print(f'    {s.name} {mode} {b["nom"]} o={o} z={z:.2f} : section trop courte pour vérifier')
            continue
        v, val = series_trous(c2, mode)
        g = grouped_ioc_at(v, val, 28, b['cle'], o + W)
        print(f'    {s.name} {mode} {b["nom"]} o={o} z={z:.2f} → IoC fenêtre suivante {g:.3f} '
              f'({"CONFIRMÉ" if g > SEUIL_A1_IOC else "non reproduit"})')
    print(t())


def coinc_contexte(c_secs, m, kind):
    """Coïncidences de u entre positions de même contexte (cibles = positions non doublets).
    kind 'c' : contexte = (c_{i-m}..c_{i-1}) ; kind 'u' : contexte = (h_{i-m}..h_{i-1}), h = u ou 28 (trou)."""
    groupes = {}
    tous_u = []
    for c in c_secs:
        c = np.asarray(c)
        d = np.diff(c) % N
        h = np.where(d == 0, 28, (d - 1) % 28)       # h[j] concerne la rune j+1
        for i in range(m + 1, c.size):
            if d[i - 1] == 0:
                continue                             # trou : pas de cible
            ctx = tuple(c[i - m:i]) if kind == 'c' else tuple(h[i - 1 - m:i - 1])
            groupes.setdefault(ctx, []).append(h[i - 1])
            tous_u.append(h[i - 1])
    cnt = np.bincount(tous_u, minlength=28).astype(float)
    n = cnt.sum()
    s2 = (cnt * (cnt - 1)).sum() / (n * (n - 1))
    P = O = 0
    for v in groupes.values():
        if len(v) > 1:
            P += len(v) * (len(v) - 1) // 2
            b = np.bincount(v, minlength=28)
            O += int((b * (b - 1) // 2).sum())
    E = P * s2
    return P, O, E, (O - E) / math.sqrt(E * (1 - s2)) if P else float('nan')


def k3b_autosync(p, m, kind):
    """K3b auto-synchronisant : k_i = T[contexte] (table secrète), événements 1/151 (trous)."""
    sig, tau = RNG.permutation(28), RNG.permutation(28)
    T = {}
    c = [int(RNG.integers(N)) for _ in range(m + 1)]
    h = [int(RNG.integers(28)) for _ in range(m)]
    for x in p.tolist():
        ctx = tuple(c[-m:]) if kind == 'c' else tuple(h[-m:])
        if ctx not in T:
            T[ctx] = int(RNG.integers(28))
        if RNG.random() < TAUX:
            c.append(c[-1])
            h.append(28)
        else:
            u = int(tau[(sig[RANG28[x]] + T[ctx]) % 28])
            c.append((c[-1] + 1 + u) % N)
            h.append(u)
    return np.array(c[m + 1:])


def partie_a2():
    titre('PARTIE A2 — Auto-synchronisant (E7) refait sur u = Δc − 1, doublets = trous')
    tests = [('c', 1), ('c', 2), ('c', 3), ('u', 1), ('u', 2)]
    tailles = [len(s) for s in SECS]

    def par_sections(gen):
        out, flux = [], gen(sum(tailles) + 10)
        a = 0
        for n in tailles:
            out.append(flux[a:a + n])
            a += n
        return out

    print(f"{'données':55s} " + ' '.join(f'{k}{m:d}'.rjust(8) for k, m in tests) + '   (z ; seuil fixé z > '
          f'{SEUIL_A2_Z})')
    for kind, m in tests:
        p, _, _ = tirer_clair(sum(tailles) + 10)
        secs = par_sections(lambda n: k3b_autosync(p[:n], m, kind))
        zs = [coinc_contexte(secs, mm, kk)[3] for kk, mm in tests]
        print(f"{'TÉMOIN K3b auto-synchro, contexte ' + kind + str(m):55s} " + ' '.join(f'{z:8.2f}' for z in zs))
    for r in range(2):
        secs = par_sections(chaine_aleatoire)
        zs = [coinc_contexte(secs, mm, kk)[3] for kk, mm in tests]
        print(f"{'témoin négatif : chaîne aléatoire, doublets 1/151 #' + str(r + 1):55s} " +
              ' '.join(f'{z:8.2f}' for z in zs))
    res = [coinc_contexte([s.runes for s in SECS], mm, kk) for kk, mm in tests]
    print(f"{'LIBER PRIMUS (9 sections)':55s} " + ' '.join(f'{r[3]:8.2f}' for r in res))
    print('  détail LP (paires, coïncidences observées / attendues) : ' +
          '; '.join(f'{k}{m}: {r[0]} paires, {r[1]} / {r[2]:.1f}' for (k, m), r in zip(tests, res)))
    sig = [f'{k}{m}' for (k, m), r in zip(tests, res) if r[3] > SEUIL_A2_Z]
    print(f'  dépassements du seuil sur le LP : {sig if sig else "aucun"}')
    print(t())


# ================================================================================================ PARTIE B
def profils():
    """P(case | lettre) et P(case) en anglais (Guerre et Paix) ; case = (min(longueur,10), min(position,9))."""
    case = (np.minimum(WLEN, 10) - 1) * 10 + np.minimum(WPOS, 9)
    nc = 100
    tab = np.zeros((N, nc))
    np.add.at(tab, (FLAT, case), 1)
    PL = (tab + 0.5) / (tab + 0.5).sum(axis=1, keepdims=True)
    Pall = (tab.sum(axis=0) + 0.5) / (tab.sum() + 0.5 * nc)
    return PL, Pall


def poids():
    """Loi a posteriori de la lettre révélée par un doublet (w_L ∝ π_L q_L), trois pondérations fixées d'avance."""
    w = {}
    pr = np.zeros(N)
    pr[RARES] = 1
    w['W1 rares uniformes'] = pr * Q29
    lam = (1 / 29 - TAUX) / (1 / 29 - Q29[RARES].mean())
    w['W2 K2 d\'E40'] = (lam / 6 * pr + (1 - lam) / 29) * Q29
    # K9 : loi de clé π et lettre doublée L(k) imprimées par E40 (partie B), indépendantes des positions des doublets
    k9 = dict(zip('ᚫᛄᛇᛠᛉᛟᚷᛝᛗᛒᚣᚠᛡᚦᚹᚢᛈ', [.169, .138, .119, .111, .087, .080, .039, .038, .036, .033, .028, .027, .023,
                                          .021, .017, .011, .010]))
    pk = np.zeros(N)
    for r, v in k9.items():
        pk[INDEX[r]] = v
    w['W3 K9 d\'E40'] = pk * Q29
    return {k: v / v.sum() for k, v in w.items()}


def cases_struct(pos, wl):
    return (np.minimum(wl, 10) - 1) * 10 + np.minimum(pos, 9)


def stat_b(lr, idx):
    return lr[idx].sum(axis=-1)


def perm_tirages(elig_par_sec, nd_par_sec, nperm):
    """Indices des doublets replacés au hasard (même nombre par section), communs aux trois pondérations."""
    out = []
    for el, nd in zip(elig_par_sec, nd_par_sec):
        if nd == 0:
            continue
        r = RNG.random((nperm, el.size))
        out.append(el[np.argpartition(r, nd, axis=1)[:, :nd]])
    return np.concatenate(out, axis=1)


def partie_b(PL, Pall, W):
    titre('PARTIE B — K2/K9 : chaque doublet comme crib d\'une lettre rare (ᚫ ᛄ ᛇ ᛠ ᛉ ᛡ)')
    # B0 borne
    lpc = np.array([x for n in C.SOLVED for x in C.load_plain(n).runes])
    qlp = np.bincount(lpc, minlength=N) / lpc.size
    lo, hi = st.beta.ppf([0.025, 0.975], [86, 87], [12947 - 86 + 1, 12947 - 86])
    part_k2 = W["W2 K2 d'E40"][RARES].sum() * 100
    part_k9 = W["W3 K9 d'E40"][RARES].sum() * 100
    print('B0 — Fréquences des lettres rares dans le clair (% ; Guerre et Paix / clair résolu du LP) :')
    print('   ' + '  '.join(f'{RUNES[L]} {LATIN[L]}: {Q29[L] * 100:.2f}/{qlp[L] * 100:.2f}' for L in RARES))
    print(f'   taux de doublets du LP : {TAUX * 100:.3f} %, IC 95 % [{lo * 100:.3f} ; {hi * 100:.3f}] %')
    print(f'   Si le doublet ne révélait QUE des lettres rares : P(doublet) = Σ π_L q_L ≤ max q_L = '
          f'{Q29[RARES].max() * 100:.2f} % (ᛠ), atteint seulement si L(état) = ᛠ toujours, c.-à-d. le cas K6 que le\n'
          f'   détecteur E2 rejette (LLR(ᛠ) < 0). Avec π uniforme sur les 6 rares : {Q29[RARES].mean() * 100:.3f} % '
          f'(1/{1 / Q29[RARES].mean():.0f}), hors IC. Un K2 au bon taux DOIT donc révéler aussi des lettres courantes\n'
          f'   (K2 d\'E40 : part des doublets sur une lettre rare = {part_k2:.0f} % ; K9 : {part_k9:.0f} %).')

    # B1 test de forme
    lrs = {k: np.log((w @ PL) / Pall) for k, w in W.items()}
    print('\nB1 — Statistique S = Σ_doublets log P(case | lettre ~ w) / P(case) ; nul : 86 doublets replacés au hasard '
          f'(par section) sur la structure de mots ; {N_PERM_B} permutations ; rejet si p < {ALPHA}/3.')

    def evaluer(pos, wl, sec_id, didx, nperm):
        cs = cases_struct(pos, wl)
        el = [np.nonzero((sec_id == k) & (np.arange(pos.size) > np.flatnonzero(sec_id == k)[0]))[0]
              for k in range(sec_id.max() + 1)]
        nd = [int(np.isin(didx, e).sum()) for e in el]
        tir = perm_tirages(el, nd, nperm)
        out = {}
        for k, lr in lrs.items():
            lpos = lr[cs]
            obs = lpos[didx].sum()
            nul = lpos[tir].sum(axis=1)
            out[k] = (obs, (1 + (nul >= obs).sum()) / (1 + nperm))
        return out

    # témoins : clairs anglais indépendants (Guerre et Paix hors du début ; Emerson), 12 956 runes en 9 sections,
    # 86 doublets tirés selon la loi H1 de chaque pondération (lettre L ~ w, position uniforme parmi les p = L)
    emer_txt = nettoyer_gutenberg(open(os.path.join(TEXTES, 'pg2944.txt'), encoding='utf-8', errors='ignore').read())
    from lp.translit import word_to_runes
    emer_mots = [[INDEX[r] for r in word_to_runes(w)] for w in emer_txt.split()]
    emer_mots = [w for w in emer_mots if w]
    tailles = [len(s) for s in SECS]
    ntem = 12
    print(f"\n   {'témoin (loi des doublets / clair)':42s} " + ' '.join(f'{k[:2]:>14s}' for k in W) +
          '   rejet (Bonferroni)')
    for wnom, w in list(W.items()) + [('W0 nul (positions aléatoires)', None)]:
        for src in ('WP', 'Emerson'):
            rej = 0
            ps = {k: [] for k in W}
            for it in range(ntem):
                p, pos, wl = tirer_clair(sum(tailles), 'WP' if src == 'WP' else emer_mots)
                sec_id = np.repeat(np.arange(9), tailles)
                cand = np.ones(p.size, bool)
                for k in range(9):
                    cand[np.flatnonzero(sec_id == k)[0]] = False
                if w is None:
                    didx = RNG.choice(np.flatnonzero(cand), 86, replace=False)
                else:
                    Ls = RNG.choice(N, 86, p=w)
                    didx = []
                    for L in Ls:
                        pool = np.flatnonzero((p == L) & cand)
                        pool = pool[~np.isin(pool, didx)]
                        if pool.size:
                            didx.append(int(RNG.choice(pool)))
                    didx = np.array(didx)
                r = evaluer(pos, wl, sec_id, didx, 1000)
                for k in W:
                    ps[k].append(r[k][1])
                rej += any(r[k][1] < ALPHA / 3 for k in W)
            print(f"   {wnom + ' / ' + src:42s} " +
                  ' '.join(f'{"p méd " + format(np.median(ps[k]), ".3f"):>14s}' for k in W) +
                  f'   {rej}/{ntem}', flush=True)

    # LP
    pos = np.concatenate([np.asarray(s.pos) for s in SECS])
    wl = np.concatenate([np.asarray(s.wlen) for s in SECS])
    sec_id = np.concatenate([np.full(len(s), k) for k, s in enumerate(SECS)])
    cc = np.concatenate([np.asarray(s.runes) for s in SECS])
    didx = np.array([i for i in range(1, cc.size) if sec_id[i] == sec_id[i - 1] and cc[i] == cc[i - 1]])
    r = evaluer(pos, wl, sec_id, didx, N_PERM_B)
    print(f'\n   LIBER PRIMUS ({didx.size} doublets) : ' +
          ' ; '.join(f'{k} : S = {r[k][0]:+.2f}, p = {r[k][1]:.3f}' for k in W))
    print(f'   rejet du nul (p < {ALPHA / 3:.4f}) : {"OUI" if any(r[k][1] < ALPHA / 3 for k in W) else "non"}')
    return didx, cc, pos, wl, sec_id


def partie_b2(didx, cc, pos, wl, sec_id, PL, W):
    titre('PARTIE B2 — Cribs de lettre rare dans les mots courts et confrontation avec ᛞᛄᚢ•ᛒᛖᛁ (descriptif)')
    # vocabulaire anglais (orthographe LP) par (longueur, position, lettre rare)
    from collections import Counter
    voc = Counter(tuple(w) for w in REF)
    off = np.cumsum([0] + [len(s) for s in SECS])
    w1 = W['W1 rares uniformes']
    print('Doublets dans des mots chiffrés de 1 à 3 runes : sous K2, le clair de la rune doublée serait une lettre rare ;')
    print('P(L | case) selon W1 et mots anglais compatibles (les plus fréquents, orthographe LP) :')
    for i in didx:
        if wl[i] > 3:
            continue
        k = int(sec_id[i])
        j = i - off[k]
        s = SECS[k]
        wid = s.word_id[j]
        mot = ''.join(RUNES[x] for x in s.words[wid])
        cs = (min(wl[i], 10) - 1) * 10 + min(pos[i], 9)
        post = w1 * PL[:, cs]
        post = post / post.sum()
        top = sorted(((post[L], L) for L in RARES), reverse=True)[:3]
        compat = [(n, w) for w, n in voc.items() if len(w) == wl[i] and w[pos[i]] in RARES]
        compat = sorted(compat, reverse=True)[:5]
        print(f'  {s.name:7s} rune {j:5d} mot {mot:4s} (long. {wl[i]}, pos. {pos[i]}) : ' +
              ', '.join(f'{LATIN[L]} {pp:.2f}' for pp, L in top) + ' | ' +
              (', '.join('-'.join(LATIN[x] for x in w) for _, w in compat) if compat else 'aucun mot anglais'))
    crib = [INDEX[r] for r in 'ᛞᛄᚢᛒᛖᛁ']
    occ = [i for i in range(cc.size - 5) if list(cc[i:i + 6]) == crib and len(set(sec_id[i:i + 6])) == 1]
    print('\nOccurrences de ᛞᛄᚢ•ᛒᛖᛁ (indice global) et doublet le plus proche :')
    for g in occ:
        dd = didx[np.argmin(np.abs(didx - g))]
        print(f'  global {g} ({SECS[sec_id[g]].name}, rune {g - off[sec_id[g]]}) : doublet le plus proche à '
              f'{dd - g:+d} runes ({SECS[sec_id[dd]].name})')
    proches = sum(int((np.abs(didx - g - 2.5) <= 13).sum()) for g in occ)
    print(f'  Doublets à ±10 runes des deux occurrences (crib compris) : {proches}. Sous K2/K9, l\'absence de doublet\n'
          '  impose seulement p_i ≠ L(e_i) aux 12 positions (probabilité ≈ (1 − 1/151)^12 ≈ 0,92 sous toute hypothèse) : la confrontation n\'apporte\n'
          '  AUCUNE information discriminante. Le crib relie K2/K9 au doublet seulement si un état est partagé, ce que\n'
          '  la chaîne interdit en position 0 (Δc_0 = 23 contre 9, E36).')
    print(t())


# ================================================================================================ PARTIE C
def translit_alt(text, mode):
    """Autres translittérations plausibles de la clé (pour mesurer la robustesse) :
    'sans_rares'     : EO, OE, AE, IO, IA lus en deux lettres (TH, NG/ING, EA, QU gardés) ;
    'sans_digrammes' : une rune par lettre latine (TH → T, H)."""
    dg = [('ING', 'ᛝ'), ('QU', 'ᚳᚹ'), ('TH', 'ᚦ'), ('EA', 'ᛠ'), ('NG', 'ᛝ')] if mode == 'sans_rares' else []
    out = []
    for tok in text.split():
        w = ''.join(ch for ch in tok.upper() if 'A' <= ch <= 'Z')
        i = 0
        while i < len(w):
            for a, r in dg:
                if w.startswith(a, i):
                    out.extend(INDEX[x] for x in r)
                    i += len(a)
                    break
            else:
                out.append(INDEX[SINGLE[w[i]]])
                i += 1
    return out


def construire_famille(livres, L):
    """Matrice des lettres de clé (candidats × L) ; candidats = débuts de paragraphe avec ≥ L runes après."""
    rows, meta = [], []
    for bi, b in enumerate(livres):
        for d in b['debuts']:
            if d + L <= b['cle'].size:
                meta.append((bi, int(d)))
    K = np.empty((len(meta), L), np.int8)
    for a in range(0, len(meta), 5000):
        blk = meta[a:a + 5000]
        K[a:a + len(blk)] = np.stack([livres[bi]['cle'][d:d + L] for bi, d in blk])
    return K, meta


def valeurs(c, model):
    """Valeurs à regrouper (30 cases : 0..28 + 29 = poubelle). M1 : c ; M2 : u = Δc − 1, trous à la poubelle."""
    c = np.asarray(c)
    if model == 'M1':
        return c.copy()
    d = np.diff(c, prepend=c[0]) % N
    v = (d - 1) % 28
    v[d == 0] = 29
    v[0] = 29
    return v


def z_famille(K, v, segs=SEGS, bloc=2000):
    """Coïncidences regroupées (E17) pour chaque candidat et chaque préfixe.
    C = paires de positions valides de même lettre de clé ET même valeur ; P = paires de même lettre de clé ;
    sous le nul, C ≈ Poisson(λ = P·s2), s2 = probabilité de coïncidence des valeurs du chiffré.
    Renvoie (zg, zp) : zg = (C − λ)/√(λ(1 − s2)) (version V1, pré-enregistrée) ;
    zp = quantile normal de la queue de Poisson P(C' ≥ C) (version V2, mieux calibrée pour les petits effectifs)."""
    M, L = K.shape
    G = N * 30
    bornes = [0] + list(segs)
    zg = np.empty((M, len(segs)))
    zp = np.empty((M, len(segs)))
    prm = []
    for sgi in range(len(segs)):
        vv = v[:segs[sgi]]
        vv = vv[vv < 29]
        cnt = np.bincount(vv, minlength=29).astype(float)
        n = cnt.sum()
        prm.append(((cnt * (cnt - 1)).sum() / (n * (n - 1)), n))
    poub = v == 29
    v32 = v.astype(np.int32)
    for a in range(0, M, bloc):
        Kb = K[a:a + bloc].astype(np.int32)
        B = Kb.shape[0]
        r = (np.arange(B, dtype=np.int32) * G)[:, None]
        r29 = (np.arange(B, dtype=np.int32) * N)[:, None]
        cum = np.zeros(B * G, np.int64)
        cg = np.zeros(B * N, np.int64)
        for sgi in range(len(segs)):
            sl = slice(bornes[sgi], bornes[sgi + 1])
            cum += np.bincount((r + Kb[:, sl] * 30 + v32[None, sl]).ravel(), minlength=B * G)
            ks = Kb[:, sl][:, ~poub[sl]]
            cg += np.bincount((r29 + ks).ravel(), minlength=B * N)
            c3 = cum.reshape(B, N, 30)
            sq = (cum * cum).reshape(B, -1).sum(axis=1) - (c3[:, :, 29] ** 2).sum(axis=1)
            s2, n = prm[sgi]
            Cc = (sq - n) / 2
            P = ((cg * cg).reshape(B, N).sum(axis=1) - n) / 2
            lam = P * s2
            zg[a:a + B, sgi] = (Cc - lam) / np.sqrt(np.maximum(lam * (1 - s2), 1e-9))
            zp[a:a + B, sgi] = st.norm.isf(np.maximum(st.poisson.sf(Cc - 1, lam), 1e-300))
    return zg, zp


def z_un(key, v, segs=SEGS):
    zg, zp = z_famille(np.asarray(key)[None, :], v, segs)
    return zg[0], zp[0]


def cle_bruitee(b, d, L, eps):
    """Clé tirée du livre à partir de d, avec insertions/suppressions au taux eps (édition différente)."""
    src = b['cle']
    out, i = [], d
    while len(out) < L:
        r = RNG.random()
        if r < eps / 2:
            i += 1                              # suppression
        elif r < eps:
            out.append(int(RNG.integers(N)))    # insertion
            continue
        out.append(int(src[i]))
        i += 1
    return np.array(out)


def cle_alt(b, d, L, mode):
    j = int(np.searchsorted(b['debuts'], d))
    out = []
    while len(out) < L and j < len(b['blocs']):
        out.extend(translit_alt(b['blocs'][j], mode))
        j += 1
    return np.array(out[:L]) if len(out) >= L else None


def gumbel(T):
    beta = T.std() * math.sqrt(6) / math.pi
    return T.mean() - 0.5772 * beta, beta


def quant_gumbel(mu, beta, a, ratio=1.0):
    """Quantile 1 − a du maximum de `ratio` copies indépendantes d'un maximum de loi de Gumbel(mu, beta)."""
    return mu + beta * math.log(ratio) - beta * math.log(-math.log(1 - a))


def partie_c(livres):
    titre('PARTIE C — p54-55 (308 runes) à décalages FIXÉS D\'AVANCE (débuts de paragraphe), puissance réelle')
    L = 308
    K, meta = construire_famille(livres, L)
    ntot = sum(b['cle'].size for b in livres)
    print(f'Famille : {len(meta)} décalages candidats (débuts de paragraphe de {len(livres) - 2} livres Gutenberg en cache,'
          f'\n  début du Liber AL, débuts des 9 sections du clair résolu) sur {ntot} positions possibles '
          f'(réduction ×{ntot / len(meta):.0f}). Modèles M1 (additif) et M2 (chaîne, trous).')
    print('  V1 (pré-enregistrée) : z gaussien, max sur les préfixes 77/154/308 → '
          f'{len(meta) * 6} statistiques.\n  V2 (révisée APRÈS V1 au vu du nul et des témoins seulement : le z gaussien '
          'a une queue lourde sur les petits\n  effectifs) : z de queue de Poisson, préfixe 308 seul → '
          f'{len(meta) * 2} statistiques. Le LP n\'a joué aucun rôle dans ce choix (V1 y était à p = 0,68).')

    # --- calibration du nul (avant le LP)
    T1, T2 = [], []
    for it in range(N_SIM_C):
        c = chaine_aleatoire(L)
        g1, p1 = z_famille(K, valeurs(c, 'M1'))
        g2, p2 = z_famille(K, valeurs(c, 'M2'))
        T1.append(max(g1.max(), g2.max()))
        T2.append(max(p1[:, -1].max(), p2[:, -1].max()))
    T1, T2 = np.array(T1), np.array(T2)
    ratio = ntot / len(meta)
    seuils = {}
    for nom, T in (('V1', T1), ('V2', T2)):
        mu, beta = gumbel(T)
        seuils[nom] = dict(T=T, p54=float(np.quantile(T, 1 - ALPHA)), sec=quant_gumbel(mu, beta, ALPHA / 8),
                           full=quant_gumbel(mu, beta, ALPHA, ratio), gum=quant_gumbel(mu, beta, ALPHA))
        S = seuils[nom]
        print(f'\nNul {nom} ({N_SIM_C} chiffrés aléatoires en chaîne, doublets 1/151) : max famille {T.mean():.2f} ± '
              f'{T.std():.2f} ; 99e centile = {S["p54"]:.2f} (Gumbel {S["gum"]:.2f})')
        print(f'  SEUIL FIXÉ p54-55 : z ≥ {S["p54"]:.2f} ; sections longues (8 tests, Bonferroni, Gumbel) : z ≥ {S["sec"]:.2f} ;'
              f' balayage complet de toutes les positions (extrapolation) : ≈ {S["full"]:.2f}')
    print(t(), flush=True)

    # --- puissance réelle (témoins), z au vrai décalage comparé au seuil
    scen = [('S1 additif, clé exacte', 'M1', 0, None), ('S2 K3b chaîne, clé exacte', 'M2', 0, None),
            ('S3 K3b, édition ≠ (0,5 % ins./sup.)', 'M2', 0.005, None),
            ('S4 K3b, édition ≠ (2 % ins./sup.)', 'M2', 0.02, None),
            ('S5 K3b, translit. sans EO/OE/AE/IO/IA', 'M2', 0, 'sans_rares'),
            ('S6 K3b, translit. sans digrammes', 'M2', 0, 'sans_digrammes'),
            ('S7 additif, édition ≠ (0,5 %)', 'M1', 0.005, None)]
    gut = [bi for bi, b in enumerate(livres) if b['blocs'] is not None]
    meta_arr = np.array(meta)
    S1, S2 = seuils['V1'], seuils['V2']
    print(f"\n{'scénario (' + str(N_TEMOINS_C) + ' témoins, clair Guerre et Paix)':40s} {'V1 z méd':>9s} {'P(V1)':>6s} "
          f"{'V2 z méd':>9s} {'P(V2)':>6s} {'P(V2, balayage complet)':>24s}")
    puiss = {}
    for nom, model, eps, tr in scen:
        z1s, z2s = [], []
        while len(z1s) < N_TEMOINS_C:
            bi = int(RNG.choice(gut))
            b = livres[bi]
            ok = np.flatnonzero((meta_arr[:, 0] == bi))
            if ok.size == 0:
                continue
            d = int(meta_arr[RNG.choice(ok), 1])
            if tr:
                key = cle_alt(b, d, L, tr)
                if key is None:
                    continue
            else:
                if d + L + 50 > b['cle'].size:
                    continue
                key = cle_bruitee(b, d, L, eps)
            p, _, _ = tirer_clair(L)
            tk = RNG.permutation(N)
            if model == 'M1':
                c = (RNG.permutation(N)[p] + tk[key]) % N
            else:
                c = k3b(p, tk[key] % 28, RNG.permutation(28), RNG.permutation(28), RNG.random(L) < TAUX)
            zg, zp = z_un(b['cle'][d:d + L], valeurs(c, model))
            z1s.append(zg.max())
            z2s.append(zp[-1])
        z1s, z2s = np.array(z1s), np.array(z2s)
        puiss[nom] = ((z1s >= S1['p54']).mean(), (z2s >= S2['p54']).mean())
        print(f'{nom:40s} {np.median(z1s):9.2f} {puiss[nom][0]:6.2f} {np.median(z2s):9.2f} {puiss[nom][1]:6.2f} '
              f'{(z2s >= S2["full"]).mean():24.2f}', flush=True)
    # contrôle : sur 4 témoins S2, le vrai décalage est-il le maximum de toute la famille (V2) ?
    rangs = []
    for it in range(4):
        k = int(RNG.integers(len(meta)))
        bi, d = meta[k]
        key = livres[bi]['cle'][d:d + L]
        p, _, _ = tirer_clair(L)
        c = k3b(p, RNG.permutation(N)[key] % 28, RNG.permutation(28), RNG.permutation(28), RNG.random(L) < TAUX)
        zz = z_famille(K, valeurs(c, 'M2'))[1][:, -1]
        rangs.append(int((zz > zz[k]).sum()) + 1)
    print(f'  rang du vrai décalage dans la famille (4 témoins S2, V2) : {rangs}')
    print(t(), flush=True)

    # --- Liber Primus (dernier)
    print('\nLiber Primus (seuils : p54-55 = 99e centile ; autres sections = Bonferroni sur 8) :')
    hits = []
    for s in SECS:
        nom, cc = s.name, np.asarray(s.runes[:L])
        g1, p1 = z_famille(K, valeurs(cc, 'M1'))
        g2, p2 = z_famille(K, valeurs(cc, 'M2'))
        ligne = []
        for ver, z1, z2, T in (('V1', g1, g2, T1), ('V2', p1[:, -1:], p2[:, -1:], T2)):
            seuil = seuils[ver]['p54'] if nom == 'p54-55' else seuils[ver]['sec']
            m1, m2 = z1.max(), z2.max()
            model, zz = ('M1', z1) if m1 >= m2 else ('M2', z2)
            k = int(np.unravel_index(int(zz.argmax()), zz.shape)[0])
            m = max(m1, m2)
            pv = (1 + (T >= m).sum()) / (1 + N_SIM_C)
            if m >= seuil:
                hits.append((nom, model, k, m, ver))
            bi, d = meta[k]
            ligne.append(f'{ver} z max {m:5.2f} ({model}, {livres[bi]["nom"]}@{d}) p = {pv:.3f}')
        print(f'  {nom:7s} ' + ' | '.join(ligne), flush=True)
    print(f'  candidats au-dessus du seuil : {len(hits)}')
    for nom, model, k, z, ver in hits:
        verifier(livres, meta, nom, model, k, z, L)
    return seuils, puiss


def verifier(livres, meta, nom, model, k, z, L):
    """Vérification fixée d'avance : sections longues → fenêtre suivante (z V2 ≥ 4) ;
    p54-55 → ancrage du crib ᛞᛄᚢ•ᛒᛖᛁ sur p27-32 (z V2 sur toute la section, Bonferroni sur les ancrages)."""
    bi, d = meta[k]
    key = livres[bi]['cle']
    s = next(x for x in SECS if x.name == nom)
    if nom != 'p54-55':
        c2 = np.asarray(s.runes[L:2 * L])
        if d + 2 * L > key.size:
            print(f'    {nom} {model} {livres[bi]["nom"]}@{d} z={z:.2f} : livre trop court pour vérifier')
            return
        zz = z_un(key[d + L:d + 2 * L], valeurs(c2, model))[1][-1]
        print(f'    {nom} {model} {livres[bi]["nom"]}@{d} z={z:.2f} → fenêtre suivante z = {zz:.2f} '
              f'({"CONFIRMÉ" if zz >= 4 else "non reproduit"})')
        return
    a, n = (1, 5) if model == 'M2' else (0, 6)
    g = key[d + 302 + a:d + 302 + a + n]
    win = np.lib.stride_tricks.sliding_window_view(key, n)
    occ = np.flatnonzero((win == g).all(axis=1))
    o1s = [int(o) - 28 - a for o in occ if int(o) - 28 - a >= 0]
    c27 = np.asarray(next(x for x in SECS if x.name == 'p27-32').runes)
    best = max(((z_un(key[o:o + c27.size], valeurs(c27, model), (c27.size,))[1][0], o) for o in o1s
                if o + c27.size <= key.size), default=(float('nan'), -1))
    print(f'    p54-55 {model} {livres[bi]["nom"]}@{d} z={z:.2f} : {len(o1s)} ancrages sur p27-32, meilleur z = '
          f'{best[0]:.2f} (seuil Bonferroni {st.norm.isf(ALPHA / max(1, len(o1s))):.2f})')


def main():
    print('E47 — Familles K3b, K2/K9 d\'E40 et angle mort p54-55')
    print(f'{sum(len(s) for s in SECS)} runes non résolues, 9 sections ; taux de doublets {TAUX * 100:.3f} %')
    livres = charger_livres()
    print(f'{len(livres)} textes chargés {t()}')
    partie_a1(livres)
    partie_a2()
    PL, Pall = profils()
    W = poids()
    didx, cc, pos, wl, sec_id = partie_b(PL, Pall, W)
    partie_b2(didx, cc, pos, wl, sec_id, PL, W)
    partie_c(livres)
    print(f'\nDurée totale : {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
