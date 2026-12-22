"""E10 — Peut-on exclure « la clé est le texte d'un livre » sans connaître le livre ?

Idée : une clé courante tirée d'un texte en langue naturelle n'est pas uniforme. Si p (clair) et k (clé)
sont indépendants, la loi de la sortie est la CONVOLUTION circulaire des lois de σ(p) et τ(k) ; elle n'est
uniforme que si l'une des deux l'est. Le chiffré observé est, lui, presque parfaitement uniforme.
Question : quelle que soit la façon dont le chiffreur relabellise les runes (σ, τ quelconques, choisis
de la façon la PLUS favorable pour lui), le χ² attendu reste-t-il incompatible avec l'observé ?

Modèles (adversaire maximal) :
  M1 additif : c_i = σ(p_i) + τ(k_i) mod 29, σ, τ permutations de Z/29. Statistique : χ² de c sur 29 classes.
  M2 chaîne  : c_i = c_{i-1} + s_i, s_i = 1 + ((σ(p_i) + τ(k_i)) mod 28), σ, τ : Z/29 → Z/28.
               Statistique : χ² de Δc sur 1..28 (Δc = s_i).
Outil : sur Z/m, la transformée de Fourier rend la convolution multiplicative,
  |F_out(t)| = |F_σp(t)| · |F_τk(t)|, et Σ_k (P_out(k) − 1/m)² = (1/m) Σ_{t≠0} |F_out(t)|².
Pour n tirages i.i.d. : E[χ²] = (m−1) − m·S + n·m·S, avec S = Σ (P_out − 1/m)².
"""
import numpy as np
from scipy import stats as st

from lp import corpus as C
from lp.gematria import N
from lp.stats import ioc

rng = np.random.default_rng(3301)


# ---------------------------------------------------------------- données
def chi2_uniform(x, m, offset=0):
    cnt = np.bincount(np.asarray(x) - offset, minlength=m)[:m].astype(float)
    e = cnt.sum() / m
    return float(((cnt - e) ** 2 / e).sum())


secs = C.unsolved()
c_all = np.concatenate([np.array(s.runes) for s in secs])
n_c = c_all.size
dc = np.concatenate([(np.diff(np.array(s.runes)) % N) for s in secs])
dc_nz = dc[dc != 0]
n_dc = dc_nz.size
obs_c = chi2_uniform(c_all, N)
obs_dc = chi2_uniform(dc_nz, 28, offset=1)

wp = np.concatenate([np.array(w) for w in C.reference_english_words()])
lp_plain = np.concatenate([np.array(C.load_plain(n).runes) for n in C.SOLVED])
P_WP = np.bincount(wp, minlength=N) / wp.size
P_LP = np.bincount(lp_plain, minlength=N) / lp_plain.size

print('E10 — clé courante tirée d\'un texte en langue naturelle')
print('=' * 78)
print(f'Chiffré : {n_c} runes ; IoC(c) = {ioc(c_all):.3f} ; χ²(c, 28 ddl) = {obs_c:.1f} '
      f'(p = {st.chi2.sf(obs_c, 28):.2f})')
print(f'          Δc ≠ 0 dans les sections : {n_dc} valeurs ; χ²(Δc, 27 ddl) = {obs_dc:.1f} '
      f'(p = {st.chi2.sf(obs_dc, 27):.3f})')
print(f'Guerre et Paix : {wp.size} runes, IoC = {N * (P_WP ** 2).sum():.3f} ; '
      f'clair LP résolu : {lp_plain.size} runes, IoC = {N * (P_LP ** 2).sum():.3f}')

# seuil d'exclusion « honnête » demandé : obs + 4 écarts-types du χ² nul
THR = {'M1': obs_c + 4 * np.sqrt(2 * 28), 'M2': obs_dc + 4 * np.sqrt(2 * 27)}
print(f'Seuils d\'exclusion (obs + 4·√(2·ddl)) : M1 {THR["M1"]:.1f}, M2 {THR["M2"]:.1f}')


# ---------------------------------------------------------------- outils Fourier
def push(probs, mapping, m):
    """Loi image de probs par mapping (valeurs dans Z/m)."""
    return np.bincount(mapping, weights=probs, minlength=m)


def energy(a, b):
    """Σ_{t≠0} |A(t)|² |B(t)|²  =  m · Σ (P_out − 1/m)²."""
    A = np.abs(np.fft.fft(a)) ** 2
    B = np.abs(np.fft.fft(b)) ** 2
    return float((A[1:] * B[1:]).sum())


def expected_chi2(E, m, n):
    S = E / m
    return (m - 1) - m * S + n * m * S


# ---------------------------------------------------------------- recuit simulé
def anneal(pp, pk, m, mode_s, mode_t, steps=12000, restarts=8, seed=0):
    """Minimise energy(σ(p), τ(k)).  mode : 'perm' (échanges), 'surj' (échanges sur une surjection),
    'free' (application quelconque), 'inj' (injection d'un petit alphabet dans Z/m)."""
    r = np.random.default_rng(seed)
    ns, nt = len(pp), len(pk)

    def init(mode, n):
        if mode == 'perm':
            return r.permutation(m)[:n]
        if mode == 'surj':  # n = m+1 lettres vers m valeurs, une valeur doublée
            return r.permutation(np.concatenate([np.arange(m), r.integers(m, size=n - m)]))
        if mode == 'inj':
            return r.permutation(m)[:n]
        return r.integers(m, size=n)

    def move(v, mode):
        v = v.copy()
        if mode in ('perm', 'surj') or (mode == 'inj' and r.random() < 0.0):
            i, j = r.choice(len(v), 2, replace=False)
            v[i], v[j] = v[j], v[i]
        elif mode == 'inj':
            unused = np.setdiff1d(np.arange(m), v)
            v[r.integers(len(v))] = r.choice(unused)
        else:
            v[r.integers(len(v))] = r.integers(m)
        return v

    best = (np.inf, None, None)
    for _ in range(restarts):
        s, t = init(mode_s, ns), init(mode_t, nt)
        f = np.log(energy(push(pp, s, m), push(pk, t, m)))
        for it in range(steps):
            T = 1.0 * (1e-3 / 1.0) ** (it / steps)
            if r.random() < 0.5:
                s2, t2 = move(s, mode_s), t
            else:
                s2, t2 = s, move(t, mode_t)
            f2 = np.log(energy(push(pp, s2, m), push(pk, t2, m)))
            if f2 < f or r.random() < np.exp((f - f2) / T):
                s, t, f = s2, t2, f2
        # polissage : descente exhaustive par échanges / réaffectations
        improved = True
        while improved:
            improved = False
            for which in (0, 1):
                v, mode = (s, mode_s) if which == 0 else (t, mode_t)
                cands = []
                L = len(v)
                if mode in ('perm', 'surj'):
                    cands = [(i, j) for i in range(L) for j in range(i + 1, L)]
                else:
                    cands = [(i, -1 - x) for i in range(L) for x in range(m)]
                for i, j in cands:
                    w = v.copy()
                    if j >= 0:
                        w[i], w[j] = w[j], w[i]
                    else:
                        x = -1 - j
                        if mode == 'inj' and x in w:
                            continue
                        w[i] = x
                    ss, tt = (w, t) if which == 0 else (s, w)
                    f2 = np.log(energy(push(pp, ss, m), push(pk, tt, m)))
                    if f2 < f - 1e-12:
                        s, t, f, improved = ss, tt, f2, True
                        v = w
        if np.exp(f) < best[0]:
            best = (float(np.exp(f)), s.copy(), t.copy())
    return best


def random_maps(pp, pk, m, mode_s, mode_t, draws=200, seed=1):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        if mode_s == 'perm':
            s = r.permutation(m)
        else:
            s = r.permutation(np.concatenate([np.arange(m), r.integers(m, size=len(pp) - m)]))
        if mode_t == 'perm':
            t = r.permutation(m)
        elif mode_t == 'surj':
            t = r.permutation(np.concatenate([np.arange(m), r.integers(m, size=len(pk) - m)]))
        else:  # inj
            t = r.permutation(m)[:len(pk)]
        out.append(energy(push(pp, s, m), push(pk, t, m)))
    return np.array(out)


# ---------------------------------------------------------------- simulation réelle
def simulate(model, s, t, key='wp', reps=30, seed=2):
    """Clair = passage de Guerre et Paix ; clé = passage DISJOINT (ou suite uniforme)."""
    r = np.random.default_rng(seed)
    half = wp.size // 2
    out = []
    for _ in range(reps):
        a = r.integers(0, half - n_c)
        p = wp[a:a + n_c]
        if key == 'wp':
            b = half + r.integers(0, half - n_c)
            k = wp[b:b + n_c]
        elif key == 'uniforme':
            k = r.integers(0, N, size=n_c)
        else:  # chiffres décimaux uniformes
            k = r.integers(0, 10, size=n_c)
        if model == 'M1':
            c = (s[p] + t[k]) % N
            out.append(chi2_uniform(c, N))
        else:
            sx = 1 + (s[p] + t[k]) % 28
            out.append(chi2_uniform(sx, 28, offset=1))
    return float(np.mean(out)), float(np.std(out))


def pval_hyp(Echi2, ddl):
    """P(χ² ≤ observé) sous l'hypothèse (χ² non central, λ = E − ddl)."""
    lam = max(Echi2 - ddl, 1e-9)
    obs = obs_c if ddl == 28 else obs_dc
    return float(st.ncx2.cdf(obs, ddl, lam))


rows = []


def report(label, model, Echi2, sim=None):
    ddl = 28 if model == 'M1' else 27
    p = pval_hyp(Echi2, ddl)
    verdict = 'EXCLUE' if (Echi2 > THR[model] and p < 1e-4) else 'non exclue'
    simtxt = f'{sim[0]:9.1f} ± {sim[1]:6.1f}' if sim else '        —        '
    rows.append((label, model, Echi2, simtxt, p, verdict))


# ---------------------------------------------------------------- contrôles
print('\n--- Contrôles ---')
ident = np.arange(N)
E_id = energy(P_WP, P_WP)
sim = simulate('M1', ident, ident, 'wp')
print(f'M1, clé anglaise, σ = τ = identité : E[χ²] = {expected_chi2(E_id, N, n_c):.0f} ; simulé {sim[0]:.0f} ± {sim[1]:.0f}')
report('contrôle : clé anglaise, σ=τ=id', 'M1', expected_chi2(E_id, N, n_c), sim)
sim = simulate('M1', ident, ident, 'uniforme')
print(f'M1, clé UNIFORME : E[χ²] = 28 ; simulé {sim[0]:.1f} ± {sim[1]:.1f}')
report('contrôle : clé uniforme', 'M1', 28.0, sim)
id28 = np.arange(N) % 28
E_id2 = energy(push(P_WP, id28, 28), push(P_WP, id28, 28))
sim = simulate('M2', id28, id28, 'wp')
print(f'M2, clé anglaise, σ = τ = x mod 28 : E[χ²] = {expected_chi2(E_id2, 28, n_dc):.0f} ; simulé {sim[0]:.0f} ± {sim[1]:.0f}')
report('contrôle : clé anglaise, σ=τ=x mod 28', 'M2', expected_chi2(E_id2, 28, n_dc), sim)
sim = simulate('M2', id28, id28, 'uniforme')
print(f'M2, clé UNIFORME sur Z/29 : E[χ²] ≈ 27 (+ biais du repli 29→28) ; simulé {sim[0]:.1f} ± {sim[1]:.1f}')
E_u = energy(push(P_WP, id28, 28), push(np.full(N, 1 / N), id28, 28))
report('contrôle : clé uniforme (Z/29 → mod 28)', 'M2', expected_chi2(E_u, 28, n_dc), sim)

# ---------------------------------------------------------------- hypothèses
configs = [
    # (étiquette, modèle, loi de p, loi de k, mode σ, mode τ, clé simulée)
    ('clé anglaise (p : G&P)', 'M1', P_WP, P_WP, 'perm', 'perm', 'wp'),
    ('clé anglaise (p : clair LP)', 'M1', P_LP, P_WP, 'perm', 'perm', None),
    ('clé anglaise (p : G&P)', 'M2', P_WP, P_WP, 'surj', 'surj', 'wp'),
    ('clé anglaise (p : clair LP)', 'M2', P_LP, P_WP, 'surj', 'surj', None),
    ('clé anglaise, σ,τ quelconques', 'M2', P_WP, P_WP, 'free', 'free', 'wp'),
    ('clé = chiffres 0-9 uniformes', 'M1', P_WP, np.full(10, 0.1), 'perm', 'inj', 'chiffres'),
    ('clé = chiffres 0-9 uniformes', 'M2', P_WP, np.full(10, 0.1), 'surj', 'inj', 'chiffres'),
]

adverse = {}
for i, (lab, model, pp, pk, ms, mt, keysim) in enumerate(configs):
    m = N if model == 'M1' else 28
    n = n_c if model == 'M1' else n_dc
    print(f'\n--- {model} : {lab} ---')
    if ms != 'free':
        Er = random_maps(pp, pk, m, ms, mt)
        Xr = expected_chi2(Er, m, n)
        print(f'σ, τ aléatoires (200 tirages) : E[χ²] min {Xr.min():.0f}, médiane {np.median(Xr):.0f}, max {Xr.max():.0f}')
        report(f'{lab} — aléatoire (médiane)', model, float(np.median(Xr)))
        report(f'{lab} — aléatoire (meilleur des 200)', model, float(Xr.min()))
    Ebest, s, t = anneal(pp, pk, m, ms, mt, seed=10 + i)
    Xa = expected_chi2(Ebest, m, n)
    A = np.abs(np.fft.fft(push(pp, s, m))) ** 2
    B = np.abs(np.fft.fft(push(pk, t, m))) ** 2
    print(f'σ, τ ADVERSES (recuit, 8 redémarrages + polissage) : E[χ²] = {Xa:.1f}')
    print(f'  σ = {s.tolist()}')
    print(f'  τ = {t.tolist()}')
    print(f'  énergie de Fourier hors t=0 : Σ|A|² = {A[1:].sum():.3f}, Σ|B|² = {B[1:].sum():.3f}, '
          f'Σ|A|²|B|² = {Ebest:.5f} ; max_t |A|²|B|² = {(A[1:] * B[1:]).max():.5f}')
    sim = None
    if keysim:
        sim = simulate(model, s, t, keysim)
        print(f'  simulation réelle (30 paires de passages disjoints de G&P) : χ² = {sim[0]:.1f} ± {sim[1]:.1f}')
    report(f'{lab} — ADVERSE', model, Xa, sim)
    adverse[(model, lab)] = Xa

# ---------------------------------------------------------------- borne analytique
print('\n--- Borne inférieure (Fourier) ---')
print('Pour m premier (M1, m = 29) : si la loi image a(·) est rationnelle et non uniforme, A(t) ≠ 0 pour tout t ≠ 0')
print('(les A(t), t = 1..28, sont des conjugués galoisiens dans Q(ζ29) ; Σ a_j ζ^j = 0 ⇒ a constant).')
print('Donc aucun σ, τ ne rend la convolution exactement uniforme ; mais la borne quantitative qui en découle')
print('(norme ≥ 1 pour les comptes entiers) est astronomiquement faible : seul le minimum numérique ci-dessus compte.')
print('Pour m = 28 (M2) cet argument tombe : A(t) peut s\'annuler (ex. t = 14 si les masses paires = impaires).')
P_sorted = np.sort(P_WP)[::-1]
e_wp = (N * (P_WP ** 2).sum() - 1)
print(f'Énergie totale (invariante par σ) : Σ_t≠0 |A(t)|² = 29·Σp² − 1 = {e_wp:.3f} pour l\'anglais ; '
      f'{29 / 10 - 1:.3f} pour 10 chiffres uniformes.')
print(f'Si cette énergie était répartie uniformément sur les 28 fréquences : Σ|A|²|B|² = {e_wp ** 2 / 28:.4f} '
      f'→ E[χ²] ≈ {expected_chi2(e_wp ** 2 / 28, N, n_c):.0f} ; l\'adversaire gagne en concentrant A et B sur des fréquences disjointes.')

# ---------------------------------------------------------------- tableau
print('\n' + '=' * 118)
print(f'{"hypothèse":58s} {"mod.":4s} {"E[χ²]":>9s} {"χ² simulé (moy ± éc.)":>22s} {"P(χ²≤obs)":>10s}  verdict')
print('-' * 118)
for lab, model, E, simtxt, p, v in rows:
    print(f'{lab:58s} {model:4s} {E:9.1f} {simtxt:>22s} {p:10.2e}  {v}')
print('-' * 118)
print(f'Observé : χ²(c) = {obs_c:.1f} (28 ddl), χ²(Δc) = {obs_dc:.1f} (27 ddl). '
      f'Verdict « EXCLUE » si E[χ²] > seuil (M1 {THR["M1"]:.0f}, M2 {THR["M2"]:.0f}) et P(χ² ≤ obs) < 1e-4.')
