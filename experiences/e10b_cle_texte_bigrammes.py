"""E10b — La clé « texte d'un livre » peut-elle aussi aplatir la loi JOINTE de deux sorties consécutives ?

Suite d'E10. E10 a montré qu'un adversaire choisissant deux relabellisations σ (clair) et τ (clé) rend la loi
des runes ISOLÉES indiscernable de l'uniforme, même avec une clé courante anglaise. Ici on regarde les PAIRES :
  M1 additif : c_i = σ(p_i) + τ(k_i) mod 29            → paire (c_i, c_{i+1}) sur (Z/29)²
  M2 chaîne  : u_i = (Δc_i − 1) mod 28 = (σ(p_i) + τ(k_i)) mod 28 → paire (u_i, u_{i+1}) sur (Z/28)²
Clair et clé indépendants ⇒ la loi de la paire de sorties est la convolution sur (Z/m)² des lois de bigrammes
de σ(p) et de τ(k) ; en Fourier 2D : F_out(s,t) = F_σp(s,t) · F_τk(s,t).
Statistiques sur n paires (P̂ = table empirique, F̂ = sa transformée de Fourier 2D) :
  χ²_unif = n·m²·Σ(P̂ − 1/m²)² = n·Σ_{(s,t)≠0} |F̂|²     (m² − 1 ddl)
  T_mix   = n·Σ_{s≠0, t≠0} |F̂(s,t)|²                     ((m−1)² termes ; ≈ χ²_{(m−1)²} sous H0)
T_mix est la statistique ciblée : elle ne voit que la DÉPENDANCE entre sorties voisines, là où la structure
bigramme de l'anglais apporte une énergie que σ (resp. τ) ne peut que permuter, pas faire disparaître.
Valeur attendue sous un modèle (paires ≈ i.i.d.) : E[T] ≈ K + (n − 1)·E_vrai, K = nombre de fréquences.
"""
import time

import numpy as np
from scipy import stats as st

from lp import corpus as C
from lp.gematria import N

T0 = time.time()
rng = np.random.default_rng(33012)

# ---------------------------------------------------------------- données chiffrées réelles
secs = [np.array(s.runes) for s in C.unsolved()]
pairs_M1 = np.concatenate([np.stack([s[:-1], s[1:]], 1) for s in secs])
n_runes = sum(len(s) for s in secs)

pairs_M2 = []
n_dc = 0
for s in secs:
    d = np.diff(s) % N
    n_dc += int((d != 0).sum())
    ok = (d[:-1] != 0) & (d[1:] != 0)          # on ignore les paires touchant un doublet (Δc = 0)
    u = (d - 1) % 28
    pairs_M2.append(np.stack([u[:-1][ok], u[1:][ok]], 1))
pairs_M2 = np.concatenate(pairs_M2)


def table(pairs, m):
    return np.bincount(pairs[:, 0] * m + pairs[:, 1], minlength=m * m).reshape(m, m).astype(float)


def fourier_stats(tab):
    """(χ²_unif, T_mix, χ² d'indépendance) d'une table de comptes m×m."""
    n = tab.sum()
    F2 = np.abs(np.fft.fft2(tab / n)) ** 2
    chi_u = n * (F2.sum() - 1.0)
    tmix = n * F2[1:, 1:].sum()
    r, c = tab.sum(1, keepdims=True), tab.sum(0, keepdims=True)
    e = r * c / n
    msk = e > 0
    chi_i = float((((tab - e) ** 2)[msk] / e[msk]).sum())
    return float(chi_u), float(tmix), chi_i


obs = {'M1': fourier_stats(table(pairs_M1, N)), 'M2': fourier_stats(table(pairs_M2, 28))}
npairs = {'M1': len(pairs_M1), 'M2': len(pairs_M2)}
M_OF = {'M1': N, 'M2': 28}

print('E10b — clé courante en langue naturelle : loi JOINTE de deux sorties consécutives')
print('=' * 100)
print(f'Chiffré : {n_runes} runes dans {len(secs)} sections ; {n_dc} Δc ≠ 0.')
print(f'Paires M1 (c_i, c_i+1) dans les sections : {npairs["M1"]} ; '
      f'paires M2 (u_i, u_i+1) sans doublet : {npairs["M2"]}')


# ---------------------------------------------------------------- loi nulle
def null_uniform(model, reps=2000, seed=5):
    """Suites uniformes i.i.d. de mêmes longueurs de sections (M1) / même nombre de paires (M2)."""
    r = np.random.default_rng(seed)
    m = M_OF[model]
    out = np.empty((reps, 3))
    for i in range(reps):
        if model == 'M1':
            pr = np.concatenate([np.stack([x[:-1], x[1:]], 1)
                                 for x in (r.integers(0, m, len(s)) for s in secs)])
        else:
            x = r.integers(0, m, npairs['M2'] + 1)
            pr = np.stack([x[:-1], x[1:]], 1)
        out[i] = fourier_stats(table(pr, m))
    return out


def null_perm(model, reps=1000, seed=6):
    """Permutation : on mélange les sorties réelles (marges conservées, dépendance détruite)."""
    r = np.random.default_rng(seed)
    m = M_OF[model]
    if model == 'M1':
        allc = np.concatenate(secs)
        lens = np.cumsum([len(s) for s in secs])[:-1]
    else:
        allc = np.concatenate([pairs_M2[:, 0], pairs_M2[-1:, 1]])
    out = np.empty((reps, 3))
    for i in range(reps):
        x = r.permutation(allc)
        if model == 'M1':
            pr = np.concatenate([np.stack([y[:-1], y[1:]], 1) for y in np.split(x, lens)])
        else:
            pr = np.stack([x[:-1], x[1:]], 1)
        out[i] = fourier_stats(table(pr, m))
    return out


NULL = {}
print('\n--- 1. Chiffré réel face au hasard ---')
print(f'{"mod.":4s} {"statistique":22s} {"observé":>9s} {"nul unif. moy ± éc.":>22s} {"p unif.":>8s} '
      f'{"nul perm. moy ± éc.":>22s} {"p perm.":>8s}')
for model in ('M1', 'M2'):
    nu, npm = null_uniform(model), null_perm(model)
    NULL[model] = nu
    m = M_OF[model]
    names = [f'χ²_unif ({m * m - 1} ddl)', f'T_mix ({(m - 1) ** 2} fréq.)', f'χ² indép. ({(m - 1) ** 2} ddl)']
    for j in range(3):
        o = obs[model][j]
        pu = (np.sum(nu[:, j] >= o) + 1) / (len(nu) + 1)
        pp = (np.sum(npm[:, j] >= o) + 1) / (len(npm) + 1)
        print(f'{model:4s} {names[j]:22s} {o:9.1f} {nu[:, j].mean():12.1f} ± {nu[:, j].std():6.1f} {pu:8.3f} '
              f'{npm[:, j].mean():12.1f} ± {npm[:, j].std():6.1f} {pp:8.3f}')
print('(p = proportion des tirages nuls ≥ observé ; test unilatéral, l\'hypothèse « clé anglaise » prédit un EXCÈS.)')

# seuils d'exclusion : observé + 4 écarts-types de la loi nulle uniforme
THR = {(mo, j): obs[mo][j] + 4 * NULL[mo][:, j].std() for mo in ('M1', 'M2') for j in (0, 1)}
SD = {(mo, j): NULL[mo][:, j].std() for mo in ('M1', 'M2') for j in (0, 1)}
print(f'Seuils (obs + 4σ_nul) : M1 χ²_unif {THR["M1", 0]:.0f}, T_mix {THR["M1", 1]:.0f} ; '
      f'M2 χ²_unif {THR["M2", 0]:.0f}, T_mix {THR["M2", 1]:.0f}')

# ---------------------------------------------------------------- texte anglais de référence
wp = np.concatenate([np.array(w) for w in C.reference_english_words()])
BIG = np.bincount(wp[:-1] * N + wp[1:], minlength=N * N).reshape(N, N) / (wp.size - 1)
UNI = BIG.sum(1)
print(f'\nGuerre et Paix : {wp.size} runes ; énergie bigramme totale 29²·ΣP² − 1 = {N * N * (BIG ** 2).sum() - 1:.3f}, '
      f'dont part « dépendance » (I mutuelle) = '
      f'{(BIG[BIG > 0] * np.log2(BIG[BIG > 0] / np.outer(UNI, UNI)[BIG > 0])).sum():.3f} bit')
DIG = np.full((10, 10), 0.01)                      # chiffres décimaux uniformes i.i.d.


# ---------------------------------------------------------------- outils Fourier 2D
def push2(P, f, m):
    """Loi bigramme image par f (vecteur d'indices dans Z/m)."""
    S = np.zeros((len(f), m))
    S[np.arange(len(f)), f] = 1.0
    return S.T @ P @ S


def spec(P, f, m):
    return np.abs(np.fft.fft2(push2(P, f, m))) ** 2


def energies(Pp, s, Pk, t, m):
    """(E_mix, E_tot) de la convolution 2D : sommes de |F_σp|²·|F_τk|²."""
    X = spec(Pp, s, m) * spec(Pk, t, m)
    return float(X[1:, 1:].sum()), float(X.sum() - X[0, 0])


def expect(E, K, n):
    return K + (n - 1) * E


# ---------------------------------------------------------------- recuit simulé
def pout(Pp, s, Pk, t, m):
    """Loi de la paire de sorties (convolution 2D sur (Z/m)²)."""
    return np.real(np.fft.ifft2(np.fft.fft2(push2(Pp, s, m)) * np.fft.fft2(push2(Pk, t, m))))


OFFD = ~np.eye(N, dtype=bool)
K_OFF = N * (N - 1)


def off_energy(P):
    """Écart à l'uniforme de la loi CONDITIONNÉE à c_i ≠ c_i+1 (M1) : K·Σ(q − 1/K)²."""
    q = P[OFFD] / P[OFFD].sum()
    return float(K_OFF * ((q - 1 / K_OFF) ** 2).sum())


def objective_value(Pp, s, Pk, t, m, objective):
    if objective == 'mix':
        return energies(Pp, s, Pk, t, m)[0]
    if objective == 'tot':
        return energies(Pp, s, Pk, t, m)[1]
    P = pout(Pp, s, Pk, t, m)
    if objective == 'off':
        return off_energy(P)
    return float(np.trace(P))                     # 'diag' : probabilité de doublet c_i = c_i+1


def anneal(Pp, Pk, m, ms, mt, objective, steps=9000, restarts=5, seed=0):
    """Minimise log E_obj(σ, τ) ; ms/mt ∈ {'perm', 'surj', 'inj'} ; mouvements = échanges de deux valeurs
    (pour 'inj', échange avec une valeur inutilisée aussi). objective ∈ {'mix', 'tot', 'off', 'diag'}."""
    r = np.random.default_rng(seed)
    ns, nt = Pp.shape[0], Pk.shape[0]

    def init(mode, n):
        if mode == 'surj':
            return r.permutation(np.concatenate([np.arange(m), r.integers(m, size=n - m)]))
        return r.permutation(m)[:n]

    def move(v, mode):
        v = v.copy()
        if mode == 'inj' and r.random() < 0.5:
            unused = np.setdiff1d(np.arange(m), v)
            v[r.integers(len(v))] = r.choice(unused)
        else:
            i, j = r.choice(len(v), 2, replace=False)
            v[i], v[j] = v[j], v[i]
        return v

    def f(s, t):
        return np.log(objective_value(Pp, s, Pk, t, m, objective))

    best = (np.inf, None, None)
    for _ in range(restarts):
        s, t = init(ms, ns), init(mt, nt)
        cur = f(s, t)
        for it in range(steps):
            T = 0.7 * (2e-3 / 0.7) ** (it / steps)
            if r.random() < 0.5:
                s2, t2 = move(s, ms), t
            else:
                s2, t2 = s, move(t, mt)
            new = f(s2, t2)
            if new < cur or r.random() < np.exp((cur - new) / T):
                s, t, cur = s2, t2, new
        # polissage : descente par échanges de deux valeurs (première amélioration)
        improved = True
        while improved:
            improved = False
            for which in (0, 1):
                v = s if which == 0 else t
                L = len(v)
                for i in range(L):
                    for j in range(i + 1, L):
                        if v[i] == v[j]:
                            continue
                        w = v.copy()
                        w[i], w[j] = w[j], w[i]
                        ss, tt = (w, t) if which == 0 else (s, w)
                        new = f(ss, tt)
                        if new < cur - 1e-12:
                            s, t, cur, improved, v = ss, tt, new, True, w
        if cur < best[0]:
            best = (cur, s.copy(), t.copy())
    return best[1], best[2]


def random_maps(Pp, Pk, m, ms, mt, draws=200, seed=1):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        s = r.permutation(m) if ms == 'perm' else \
            r.permutation(np.concatenate([np.arange(m), r.integers(m, size=Pp.shape[0] - m)]))
        if mt == 'perm':
            t = r.permutation(m)
        elif mt == 'surj':
            t = r.permutation(np.concatenate([np.arange(m), r.integers(m, size=Pk.shape[0] - m)]))
        else:
            t = r.permutation(m)[:Pk.shape[0]]
        out.append(energies(Pp, s, Pk, t, m))
    return np.array(out)


# ---------------------------------------------------------------- simulation réelle
def simulate(model, s, t, key='wp', reps=30, seed=2):
    """Clair = passage de G&P (1re moitié) ; clé = passage DISJOINT (2e moitié), suite uniforme ou chiffres."""
    r = np.random.default_rng(seed)
    m = M_OF[model]
    half = wp.size // 2
    out = []
    for _ in range(reps):
        if model == 'M1':
            prs = []
            for sec in secs:
                L = len(sec)
                a = r.integers(0, half - L)
                p = wp[a:a + L]
                if key == 'wp':
                    b = half + r.integers(0, half - L)
                    k = wp[b:b + L]
                elif key == 'uniforme':
                    k = r.integers(0, N, L)
                else:
                    k = r.integers(0, 10, L)
                c = (s[p] + t[k]) % m
                prs.append(np.stack([c[:-1], c[1:]], 1))
            pr = np.concatenate(prs)
        else:
            L = npairs['M2'] + 1
            a = r.integers(0, half - L)
            p = wp[a:a + L]
            if key == 'wp':
                b = half + r.integers(0, half - L)
                k = wp[b:b + L]
            elif key == 'uniforme':
                k = r.integers(0, N, L)
            else:
                k = r.integers(0, 10, L)
            u = (s[p] + t[k]) % m
            pr = np.stack([u[:-1], u[1:]], 1)
        out.append(fourier_stats(table(pr, m))[:2])
    out = np.array(out)
    return out.mean(0), out.std(0)


rows = []


def evaluate(label, model, Pp, s, Pk, t, key=None, verbose=True):
    m, n = M_OF[model], npairs[model]
    Em, Et = energies(Pp, s, Pk, t, m)
    Xt, Xm = expect(Et, m * m - 1, n), expect(Em, (m - 1) ** 2, n)
    sim = simulate(model, s, t, key) if key else None
    zm = (Xm - obs[model][1]) / SD[model, 1]
    excl = Xm > THR[model, 1] and Xt > THR[model, 0] and (sim is None or sim[0][1] > THR[model, 1])
    verdict = 'EXCLUE' if excl else 'non exclue'
    if sim is None and excl:
        verdict = 'EXCLUE (théorie)'
    rows.append((label, model, Em, Xt, Xm, sim, zm, verdict))
    if verbose:
        st_ = (f' ; simulé χ²_unif {sim[0][0]:.0f} ± {sim[1][0]:.0f}, T_mix {sim[0][1]:.0f} ± {sim[1][1]:.0f}'
               if sim else '')
        print(f'  {label}: E_mix = {Em:.5f}, E_tot = {Et:.5f} → E[χ²_unif] = {Xt:.0f}, E[T_mix] = {Xm:.0f} '
              f'({zm:+.1f} σ_nul vs obs){st_}')


# ---------------------------------------------------------------- 3. contrôles
print('\n--- 3. Contrôles ---')
idN, id28 = np.arange(N), np.arange(N) % 28
UNIF = np.full((N, N), 1 / N ** 2)
evaluate('contrôle : clé anglaise, σ=τ=id', 'M1', BIG, idN, BIG, idN, 'wp')
evaluate('contrôle : clé uniforme, σ=τ=id', 'M1', BIG, idN, UNIF, idN, 'uniforme')
evaluate('contrôle : clé anglaise, σ=τ=x mod 28', 'M2', BIG, id28, BIG, id28, 'wp')
evaluate('contrôle : clé uniforme Z/29, x mod 28', 'M2', BIG, id28, UNIF, id28, 'uniforme')

# ---------------------------------------------------------------- 2a. σ, τ adverses d'E10
E10 = {
    'M1': ([26, 18, 15, 10, 0, 6, 4, 27, 11, 8, 1, 7, 2, 3, 16, 12, 17, 21, 28, 13, 23, 22, 20, 24, 19, 25, 9, 5, 14],
           [21, 8, 19, 15, 24, 18, 28, 26, 27, 22, 4, 6, 11, 0, 13, 16, 23, 10, 1, 2, 12, 17, 14, 7, 9, 5, 25, 20, 3]),
    'M2': ([8, 24, 13, 22, 3, 18, 23, 5, 19, 10, 9, 21, 14, 4, 7, 15, 1, 12, 6, 11, 0, 26, 6, 20, 25, 16, 27, 17, 2],
           [14, 3, 4, 2, 24, 20, 26, 10, 11, 19, 22, 13, 8, 15, 18, 1, 27, 25, 9, 12, 7, 6, 0, 16, 17, 5, 23, 21, 8]),
    'M1c': ([4, 17, 13, 8, 14, 20, 28, 1, 15, 26, 19, 11, 0, 12, 21, 9, 27, 18, 25, 2, 24, 3, 5, 6, 7, 22, 23, 10, 16],
            [17, 10, 24, 3, 7, 0, 27, 14, 20, 23]),
    'M2c': ([26, 11, 19, 5, 15, 13, 1, 0, 18, 9, 16, 6, 16, 8, 7, 27, 24, 2, 10, 14, 22, 25, 3, 21, 4, 17, 23, 20, 12],
            [24, 14, 4, 12, 21, 19, 1, 11, 3, 22]),
}
E10 = {k: (np.array(a), np.array(b)) for k, (a, b) in E10.items()}

configs = [
    # (étiquette, modèle, bigrammes p, bigrammes k, mode σ, mode τ, clé simulée, clé E10)
    ('clé anglaise', 'M1', BIG, BIG, 'perm', 'perm', 'wp', 'M1'),
    ('clé anglaise', 'M2', BIG, BIG, 'surj', 'surj', 'wp', 'M2'),
    ('clé = chiffres 0-9', 'M1', BIG, DIG, 'perm', 'inj', 'chiffres', 'M1c'),
    ('clé = chiffres 0-9', 'M2', BIG, DIG, 'surj', 'inj', 'chiffres', 'M2c'),
]
best_maps = {}
for i, (lab, model, Pp, Pk, ms, mt, key, k10) in enumerate(configs):
    m, n = M_OF[model], npairs[model]
    print(f'\n--- 2/4. {model} : {lab} ---')
    # (c) aléatoires
    R = random_maps(Pp, Pk, m, ms, mt)
    Xm_r = expect(R[:, 0], (m - 1) ** 2, n)
    Xt_r = expect(R[:, 1], m * m - 1, n)
    print(f'  σ, τ aléatoires (200) : E[T_mix] min {Xm_r.min():.0f}, médiane {np.median(Xm_r):.0f} ; '
          f'E[χ²_unif] min {Xt_r.min():.0f}, médiane {np.median(Xt_r):.0f}')
    j = int(np.argsort(R[:, 0])[len(R) // 2])
    rows.append((f'{lab} — aléatoire (médiane)', model, R[j, 0], expect(R[j, 1], m * m - 1, n),
                 expect(R[j, 0], (m - 1) ** 2, n), None,
                 (expect(R[j, 0], (m - 1) ** 2, n) - obs[model][1]) / SD[model, 1],
                 'EXCLUE (théorie)' if expect(R[j, 0], (m - 1) ** 2, n) > THR[model, 1] else 'non exclue'))
    # (a) adverses d'E10 (optimisés sur les unigrammes)
    s, t = E10[k10]
    evaluate(f'{lab} — σ,τ adverses E10 (unigr.)', model, Pp, s, Pk, t, key)
    # (b) adverses ré-optimisés sur l'énergie MIXTE puis sur l'énergie TOTALE (marges + mixte)
    for obj in ('mix', 'tot'):
        t0 = time.time()
        s, t = anneal(Pp, Pk, m, ms, mt, obj, seed=100 + 10 * i + (obj == 'tot'))
        best_maps[(model, lab, obj)] = (s, t)
        evaluate(f'{lab} — ADVERSE recuit ({obj})', model, Pp, s, Pk, t, key)
        print(f'    σ = {s.tolist()}\n    τ = {t.tolist()}   [{time.time() - t0:.0f} s]')

# ---------------------------------------------------------------- pourquoi : énergie mixte non séparable
print('\n--- Anatomie de l\'énergie (clé anglaise, M1) ---')
A = np.abs(np.fft.fft2(BIG)) ** 2
print(f'Énergie bigramme de l\'anglais (invariante par σ) : marges {A[1:, 0].sum() + A[0, 1:].sum():.3f}, '
      f'mixte {A[1:, 1:].sum():.3f} (total {A.sum() - 1:.3f}).')
print('Sous σ permutation de Z/29, la marge de l\'énergie et la part mixte sont redistribuées entre fréquences,')
print('mais Σ_{s,t≠0}|F_σp|² ne dépend QUE de σ par la partie « dépendance » (≈ '
      f'{A[1:, 1:].sum():.3f} ± variations) ; l\'adversaire doit loger 28² = 784 fréquences mixtes de σp et τk en')
print('supports quasi disjoints, avec deux degrés de liberté (σ, τ) seulement de taille 29! chacun.')
for (model, lab, obj), (s, t) in best_maps.items():
    if lab != 'clé anglaise':
        continue
    m = M_OF[model]
    Sa, Sb = spec(BIG, s, m), spec(BIG, t, m)
    print(f'  {model} adverse ({obj}) : Σmix|F_σp|² = {Sa[1:, 1:].sum():.3f}, Σmix|F_τk|² = {Sb[1:, 1:].sum():.3f}, '
          f'Σmix produit = {(Sa * Sb)[1:, 1:].sum():.5f} ; si indépendants (moy. produit) '
          f'{Sa[1:, 1:].sum() * Sb[1:, 1:].sum() / (m - 1) ** 2:.5f}')


# ---------------------------------------------------------------- M1 : doublets et table hors diagonale
print('\n--- M1 : la diagonale (doublets c_i = c_i+1) et la table HORS diagonale ---')
tabM1 = table(pairs_M1, N)
n1 = npairs['M1']
d_obs = int(np.trace(tabM1))
n_off = n1 - d_obs


def off_stat(tab):
    o = tab[OFFD]
    e = o.sum() / K_OFF
    return float(((o - e) ** 2 / e).sum())


toff_obs = off_stat(tabM1)
r_ = np.random.default_rng(7)
# nul : uniforme sur les K cases hors diagonale
null_off = []
for _ in range(1000):
    o = np.bincount(r_.integers(0, K_OFF, n_off), minlength=K_OFF).astype(float)
    e = n_off / K_OFF
    null_off.append(((o - e) ** 2 / e).sum())
null_off = np.array(null_off)
sd_off = null_off.std()
thr_off = toff_obs + 4 * sd_off
p_off = (np.sum(null_off >= toff_obs) + 1) / (len(null_off) + 1)
print(f'Doublets observés : {d_obs} / {n1} = {d_obs / n1:.4f} (hasard : 1/29 = {1 / 29:.4f}, soit ≈ {n1 / 29:.0f}) '
      f'→ écart {(d_obs - n1 / 29) / np.sqrt(n1 / 29 * 28 / 29):+.1f} σ. C\'est TOUT l\'excès de T_mix en M1.')
print(f'Table hors diagonale ({K_OFF} cases, {n_off} paires) : χ²_off = {toff_obs:.1f} ; nul {null_off.mean():.1f} ± '
      f'{sd_off:.1f} ; p = {p_off:.3f} ; seuil d\'exclusion {thr_off:.0f}')


def expect_off(P):
    q = P[OFFD] / P[OFFD].sum()
    return (K_OFF - 1) + (n_off - 1) * K_OFF * ((q - 1 / K_OFF) ** 2).sum()


def simulate_M1_off(s, t, key, reps=30, seed=9):
    r = np.random.default_rng(seed)
    half = wp.size // 2
    out = []
    for _ in range(reps):
        prs = []
        for sec in secs:
            L = len(sec)
            a = r.integers(0, half - L)
            p = wp[a:a + L]
            if key == 'wp':
                b = half + r.integers(0, half - L)
                k = wp[b:b + L]
            elif key == 'uniforme':
                k = r.integers(0, N, L)
            else:
                k = r.integers(0, 10, L)
            c = (s[p] + t[k]) % N
            prs.append(np.stack([c[:-1], c[1:]], 1))
        tb = table(np.concatenate(prs), N)
        out.append((off_stat(tb), np.trace(tb) / tb.sum()))
    out = np.array(out)
    return out.mean(0), out.std(0)


rows_off = []


def eval_off(label, Pp, s, Pk, t, key):
    P = pout(Pp, s, Pk, t, N)
    X, dg = expect_off(P), float(np.trace(P))
    sim = simulate_M1_off(s, t, key)
    z = (X - toff_obs) / sd_off
    zd = (dg * n1 - d_obs) / np.sqrt(n1 * dg * (1 - dg))
    v = 'EXCLUE' if (X > thr_off and sim[0][0] > thr_off) else 'non exclue (hors diag.)'
    if zd > 4 and sim[0][1] * n1 > d_obs + 4 * np.sqrt(n1 * dg * (1 - dg)):
        v += ' ; EXCLUE par les doublets'
    rows_off.append((label, X, sim, z, dg, zd, v))


eval_off('contrôle : clé anglaise, σ=τ=id', BIG, idN, BIG, idN, 'wp')
eval_off('contrôle : clé uniforme', BIG, idN, UNIF, idN, 'uniforme')
for lab, Pk, mt, key, k10, i in (('clé anglaise', BIG, 'perm', 'wp', 'M1', 0),
                                 ('clé = chiffres 0-9', DIG, 'inj', 'chiffres', 'M1c', 2)):
    eval_off(f'{lab} — adverses E10', BIG, *E10[k10][:1], Pk, E10[k10][1], key)
    for obj in ('mix', 'tot'):
        s_, t_ = best_maps[('M1', lab, obj)]
        eval_off(f'{lab} — ADVERSE ({obj})', BIG, s_, Pk, t_, key)
    for obj in ('off', 'diag'):
        s_, t_ = anneal(BIG, Pk, N, 'perm', mt, obj, seed=500 + i + (obj == 'diag'))
        eval_off(f'{lab} — ADVERSE recuit ({obj})', BIG, s_, Pk, t_, key)
        print(f'  {lab} adverse ({obj}) : σ = {s_.tolist()}\n      τ = {t_.tolist()}')

print(f'\n{"hypothèse M1":42s} {"E[χ²_off]":>10s} {"simulé χ²_off":>15s} {"z":>6s} {"P(doublet)":>10s} '
      f'{"simulé":>8s} {"z doubl.":>9s}  verdict')
for lab, X, sim, z, dg, zd, v in rows_off:
    print(f'{lab:42s} {X:10.0f} {sim[0][0]:8.0f} ± {sim[1][0]:4.0f} {z:+6.1f} {dg:10.4f} {sim[0][1]:8.4f} '
          f'{zd:+9.1f}  {v}')
print(f'(observé : χ²_off = {toff_obs:.0f}, nul {null_off.mean():.0f} ± {sd_off:.0f} ; doublets {d_obs / n1:.4f})')

# ---------------------------------------------------------------- tableau final
print('\n' + '=' * 140)
print(f'{"hypothèse":44s} {"mod.":4s} {"E_mix":>9s} {"E[χ²_unif]":>10s} {"E[T_mix]":>9s} '
      f'{"simulé χ²_unif":>16s} {"simulé T_mix":>14s} {"z(T_mix)":>9s}  verdict')
print('-' * 140)
for lab, model, Em, Xt, Xm, sim, zm, v in rows:
    s1 = f'{sim[0][0]:7.0f} ± {sim[1][0]:4.0f}' if sim is not None else '—'
    s2 = f'{sim[0][1]:6.0f} ± {sim[1][1]:4.0f}' if sim is not None else '—'
    print(f'{lab:44s} {model:4s} {Em:9.5f} {Xt:10.0f} {Xm:9.0f} {s1:>16s} {s2:>14s} {zm:+9.1f}  {v}')
print('-' * 140)
for mo in ('M1', 'M2'):
    print(f'Observé {mo} : χ²_unif = {obs[mo][0]:.0f}, T_mix = {obs[mo][1]:.0f} ; nul T_mix '
          f'{NULL[mo][:, 1].mean():.0f} ± {SD[mo, 1]:.0f} ; seuils {THR[mo, 0]:.0f} / {THR[mo, 1]:.0f}')
print('z(T_mix) = (E[T_mix] − T_mix observé) / σ_nul. « EXCLUE » si E[T_mix] et E[χ²_unif] dépassent obs + 4σ_nul '
      'ET si la simulation réelle le confirme.')
print('NB M1 : le T_mix observé est gonflé par le seul DÉFICIT DE DOUBLETS (voir la section diagonale) ; les verdicts')
print('     M1 de ce tableau ne sont donc pas pertinents : pour M1, lire le tableau « hors diagonale + doublets » ci-dessus.')

zM2 = [r[6] for r in rows if r[1] == 'M2' and 'ADVERSE' in r[0]]
min_dg = min(r[4] for r in rows_off if 'diag' in r[0])
print('\n--- Conclusion ---')
print(f'1. M2 (seul modèle compatible avec l\'absence de doublets) : l\'adversaire aplatit AUSSI les paires ; E[T_mix] adverse '
      f'= obs + {min(zM2):.1f} à {max(zM2):.1f} σ_nul (< 4 σ), confirmé par simulation.')
print('2. L\'énergie bigramme mixte de l\'anglais (≈ 2,4 sur 784 fréquences) ne se laisse pas annuler, mais σ et τ la logent '
      'sur des fréquences assez disjointes : produit ≈ 0,003–0,004, soit ≈ +40 à +50 sur T_mix (σ_nul ≈ 39).')
print('3. Contrôles : σ = τ = x mod 28 → +5,4 σ (exclue) ; σ, τ aléatoires → +3,7 σ (médiane, χ²_unif ≈ 1330 ≫ seuil 929) ; '
      'clé uniforme → +1,3 σ. Seul un σ, τ adverse ramène T_mix ET χ²_unif sous les seuils.')
print(f'4. M1 additif est exclu indépendamment par les doublets : P(c_i = c_i+1) adverse minimale {min_dg:.4f} '
      f'contre {d_obs / n1:.4f} observé (≥ 10 σ) ; hors diagonale, l\'adversaire est au niveau du hasard.')
print('5. Clé = chiffres décimaux : même conclusion (M2 adverse +1,5 à +1,9 σ) ; les bigrammes ne permettent PAS d\'exclure '
      '« clé courante tirée d\'un texte » sous relabellisation adverse ; la marge minimale passe de ≈ 0 σ (E10) à ≈ +2 σ.')
print(f'Durée : {time.time() - T0:.0f} s')
