"""E10c — Clé « texte d'un livre » en modèle chaîne M2 : une statistique plus puissante que les bigrammes.

Suite d'E10 (unigrammes) et d'E10b (paires). Modèle M2 :
    c_i = c_{i−1} + 1 + ((σ(p_i) + τ(k_i)) mod 28),   u_i = (Δc_i − 1) mod 28 = (σ(p_i) + τ(k_i)) mod 28,
σ, τ : {0..28} → Z/28 choisies par le chiffreur (éventuellement de façon ADVERSE), p = clair anglais,
k = clé courante anglaise (texte d'un livre). E10b : un adversaire aplatit uni- et bigrammes (+1,9 à +2,6 σ).

Choix des pistes (justification) :
 (c) ATTAQUE DE VRAISEMBLANCE — c'est la piste principale, car le lemme de Neyman-Pearson dit que le rapport
     de vraisemblance est le test le plus puissant. Deux versions :
     • S3 : vraisemblance de Markov d'ordre 2 de u, avec la loi EXACTE des trigrammes de u sous l'hypothèse
       (convolution 3D sur (Z/28)³ des lois de trigrammes de σ(p) et de τ(k), estimées sur Guerre et Paix) :
           S3 = Σ_i [log P(u_i | u_{i−2}, u_{i−1}) + log 28]   (en nats ; > 0 attendu sous H1, < 0 sous H0).
       Elle contient (a) (les trigrammes) ET les uni/bigrammes d'E10/E10b, de façon pondérée optimalement.
       Elle ne dépend des données que par la table 28³ des trigrammes observés ⇒ ≈ 1 ms par évaluation, ce qui
       permet (i) d'optimiser un adversaire σ, τ CONTRE elle et (ii) d'en faire un test du rapport de
       vraisemblance GÉNÉRALISÉ (GLRT) : maximum de S3 sur σ, τ par recuit, puisque l'analyste ne connaît pas σ, τ.
     • FWD : log-vraisemblance exacte d'un modèle de Markov caché à états (p_i, k_i) ∈ 29×29 (ordre 1 pour p
       et pour k), calculée par l'algorithme avant (forward), moins n·log(1/28).
 (b) COÏNCIDENCES À DÉCALAGE d = 1..10 : énergie de Fourier « mixte » T_d de la table (u_i, u_{i+d}),
     somme pondérée W (poids ∝ rapport signal/bruit attendu, approximation du rapport de vraisemblance).
     Complément peu coûteux : la portée d ≥ 3 est là où la structure des mots devrait se voir.
 (a) n'est pas codée séparément : S3 l'englobe (énergie de Fourier 3D = développement au 2e ordre de S3).

Protocole : modèles estimés sur les 70 premiers % de Guerre et Paix ; simulations H1 sur des passages
DISJOINTS des 30 % restants (clair et clé dans deux moitiés différentes), découpés exactement comme le vrai
chiffré (segments de u entre doublets, internes aux sections). H0 = u uniforme i.i.d. ; contrôle négatif =
clé uniforme sur 29 lettres avec les mêmes σ, τ.
"""
import time

import numpy as np

from lp import corpus as C
from lp.gematria import N

T0 = time.time()
M = 28
LOG28 = np.log(M)

# ---------------------------------------------------------------- vrai chiffré : segments de u
secs = [np.array(s.runes) for s in C.unsolved()]
SEGS = []
n_dbl = 0
for s in secs:
    d = np.diff(s) % N
    n_dbl += int((d == 0).sum())
    u = (d - 1) % M
    cut = np.flatnonzero(d == 0)
    for part in np.split(np.arange(len(d)), cut):
        part = part[d[part] != 0]
        if len(part):
            SEGS.append(u[part])
LENS = [len(x) for x in SEGS]
NU = sum(LENS)


def ngram_counts(segs, k, lag=None):
    """Table des k-grammes (ou des paires à décalage `lag`) internes aux segments."""
    if lag is not None:
        idx = np.concatenate([x[:-lag] * M + x[lag:] for x in segs if len(x) > lag])
        return np.bincount(idx, minlength=M * M).reshape(M, M).astype(float)
    idx = []
    for x in segs:
        if len(x) >= k:
            v = np.zeros(len(x) - k + 1, dtype=np.int64)
            for j in range(k):
                v = v * M + x[j:len(x) - k + 1 + j]
            idx.append(v)
    return np.bincount(np.concatenate(idx), minlength=M ** k).reshape((M,) * k).astype(float)


def segment(u):
    return np.split(u, np.cumsum(LENS)[:-1])


print('E10c — clé courante anglaise en modèle chaîne M2 : vraisemblance d\'ordre 2, algorithme avant, décalages')
print('=' * 110)
print('Restriction ou refus rencontré : aucune.')
print(f'Chiffré : {sum(map(len, secs))} runes, {len(secs)} sections, {n_dbl} doublets (Δc = 0) ; '
      f'{NU} valeurs u en {len(SEGS)} segments ; {int(ngram_counts(SEGS, 3).sum())} trigrammes internes.')

# ---------------------------------------------------------------- Guerre et Paix : modèle / simulation
wp = np.concatenate([np.array(w) for w in C.reference_english_words()])
cut70 = int(0.7 * wp.size)
tr, te = wp[:cut70], wp[cut70:]
half = te.size // 2
TE_P, TE_K = te[:half], te[half:]          # clair et clé tirés de deux zones disjointes
BLOCK = 12900
NBLK = half // BLOCK
print(f'Guerre et Paix : {wp.size} runes ; modèle sur {tr.size} ; simulation sur 2 × {NBLK} blocs disjoints '
      f'de {BLOCK} runes (≥ {NU} nécessaires).')

c3 = np.bincount((tr[:-2] * N + tr[1:-1]) * N + tr[2:], minlength=N ** 3).reshape(N, N, N) + 0.01
P3 = c3 / c3.sum()                                  # loi des trigrammes de l'anglais (29³)
P2 = P3.sum(2)
P1 = P2.sum(1)
TR1 = P2 / P2.sum(1, keepdims=True)                 # transitions d'ordre 1 (pour l'algorithme avant)
LAGP = {}
for d in range(1, 11):
    t = np.bincount(tr[:-d] * N + tr[d:], minlength=N * N).reshape(N, N) + 0.01
    LAGP[d] = t / t.sum()
UNIK = {'uniforme': (np.full(N, 1 / N), np.full((N, N, N), 1 / N ** 3))}


def onehot(f):
    S = np.zeros((len(f), M))
    S[np.arange(len(f)), f] = 1.0
    return S


def push3(P, f):
    S = onehot(f)
    return np.einsum('abc,ai,bj,ck->ijk', P, S, S, S, optimize=True)


class Model:
    """Loi des trigrammes de u = σ(p) + τ(k) mod 28, clair et clé anglais indépendants."""

    def __init__(self, s, t, Pk=P3):
        self.s, self.t, self.Pk = np.asarray(s), np.asarray(t), Pk
        self.Fs = np.fft.fftn(push3(P3, self.s))
        self.Ft = np.fft.fftn(push3(Pk, self.t))
        self._update()

    def _update(self):
        Q = np.maximum(np.fft.ifftn(self.Fs * self.Ft).real, 1e-15)
        self.Q = Q / Q.sum()
        self.L = np.log(self.Q) - np.log(self.Q.sum(2, keepdims=True)) + LOG28   # log P(c|ab) + log 28

    def kl3(self):
        """Gain moyen attendu de S3 par trigramme sous H1 (nats) = déficit d'entropie d'ordre 2."""
        return float((self.Q * self.L).sum())

    def kl12(self):
        q1 = self.Q.sum((1, 2))
        q2 = self.Q.sum(2)
        k1 = float((q1 * np.log(q1 * M)).sum())
        k2 = float((q2 * (np.log(q2) - np.log(q2.sum(1, keepdims=True)) + LOG28)).sum())
        return k1, k2

    def s3(self, N3):
        return float((N3 * self.L).sum())


# ---------------------------------------------------------------- statistiques
def fwd(segs, s, t, Tk=TR1, pk=P1):
    """Log-vraisemblance (HMM 29×29, ordre 1 pour p et k) − n·log(1/28), en nats."""
    s, t = np.asarray(s), np.asarray(t)
    MSK = np.stack([((s[:, None] + t[None, :]) % M == x).astype(float) for x in range(M)])
    TpT = TR1.T.copy()
    ll, n = 0.0, 0
    for x in segs:
        a = np.outer(P1, pk) * MSK[x[0]]
        c = a.sum()
        a /= c
        ll += np.log(c)
        for y in x[1:]:
            a = TpT @ a @ Tk * MSK[y]
            c = a.sum()
            a /= c
            ll += np.log(c)
        n += len(x)
    return ll + n * LOG28


def lag_T(segs):
    """T_d = n·Σ_{s,t≠0}|F̂_d|² pour d = 1..10 (≈ χ²_{729} sous H0)."""
    out = []
    for d in range(1, 11):
        tab = ngram_counts(segs, 2, lag=d)
        n = tab.sum()
        out.append(n * (np.abs(np.fft.fft2(tab / n)) ** 2)[1:, 1:].sum())
    return np.array(out)


KMIX = (M - 1) ** 2


def lag_weights(s, t, Pk_lag=None):
    """Énergie mixte attendue par décalage : E_d = Σ_{s,t≠0} |F_σp,d|²·|F_τk,d|² ; poids w_d ∝ n·E_d / (2K)."""
    E = []
    for d in range(1, 11):
        Sa, Sb = onehot(s), onehot(t)
        Fa = np.abs(np.fft.fft2(Sa.T @ LAGP[d] @ Sa)) ** 2
        Fb = np.abs(np.fft.fft2(Sb.T @ (LAGP[d] if Pk_lag is None else Pk_lag) @ Sb)) ** 2
        E.append((Fa * Fb)[1:, 1:].sum())
    return np.array(E)


def lag_W(T, w):
    z = (T - KMIX) / np.sqrt(2 * KMIX)
    return float((w * z).sum() / np.sqrt((w ** 2).sum()))


# ---------------------------------------------------------------- recuit (adversaire et GLRT)
def anneal(score, s, t, steps, rng, T_hi, T_lo, maximize):
    """Recuit sur σ, τ : applications quelconques {0..28} → Z/28 ; mouvements = échange de deux images
    ou réaffectation d'une image. `score(model)` est maximisé (GLRT) ou minimisé (adversaire)."""
    sign = 1.0 if maximize else -1.0
    mod = Model(s, t)
    cur = sign * score(mod)
    best = (cur, mod.s.copy(), mod.t.copy())
    for it in range(steps):
        T = T_hi * (T_lo / T_hi) ** (it / steps)
        which = rng.random() < 0.5
        v = (mod.s if which else mod.t).copy()
        if rng.random() < 0.5:
            i, j = rng.choice(N, 2, replace=False)
            v[i], v[j] = v[j], v[i]
        else:
            v[rng.integers(N)] = rng.integers(M)
        old = (mod.s, mod.Fs) if which else (mod.t, mod.Ft)
        if which:
            mod.s, mod.Fs = v, np.fft.fftn(push3(P3, v))
        else:
            mod.t, mod.Ft = v, np.fft.fftn(push3(mod.Pk, v))
        oldQ, oldL = mod.Q, mod.L
        mod._update()
        new = sign * score(mod)
        if new >= cur or rng.random() < np.exp((new - cur) / T):
            cur = new
            if cur > best[0]:
                best = (cur, mod.s.copy(), mod.t.copy())
        else:
            if which:
                mod.s, mod.Fs = old
            else:
                mod.t, mod.Ft = old
            mod.Q, mod.L = oldQ, oldL
    return sign * best[0], best[1], best[2]


def glrt(segs, rng, restarts=3, steps=4000):
    """max_{σ,τ} S3 par recuit depuis des σ, τ aléatoires (l'analyste ignore σ, τ)."""
    N3 = ngram_counts(segs, 3)
    best = (-np.inf, None, None)
    for _ in range(restarts):
        r = anneal(lambda m: m.s3(N3), rng.integers(0, M, N), rng.integers(0, M, N), steps, rng,
                   T_hi=8.0, T_lo=0.05, maximize=True)
        if r[0] > best[0]:
            best = r
    return best


# ---------------------------------------------------------------- hypothèses σ, τ adverses
H = {
    'E10 adverse (unigr.)': ([0, 10, 2, 21, 6, 22, 13, 19, 10, 7, 5, 15, 15, 14, 15, 20, 16, 14, 27, 24, 4, 19,
                              11, 26, 13, 11, 0, 19, 13],
                             [0, 3, 8, 20, 25, 7, 8, 2, 11, 1, 21, 3, 3, 9, 17, 18, 5, 3, 16, 7, 26, 8, 15, 24,
                              6, 15, 26, 17, 15]),
    'E10b adverse (mix)': ([2, 8, 1, 23, 13, 7, 21, 14, 25, 20, 5, 4, 24, 11, 18, 3, 19, 15, 17, 10, 27, 26, 0, 9,
                            1, 22, 6, 12, 16],
                           [19, 4, 12, 16, 17, 7, 24, 11, 20, 22, 0, 8, 23, 1, 15, 2, 9, 26, 3, 27, 25, 10, 25, 14,
                            13, 5, 21, 18, 6]),
    'E10b adverse (tot)': ([17, 4, 13, 26, 19, 27, 5, 21, 7, 15, 14, 1, 10, 12, 0, 9, 25, 24, 3, 23, 11, 18, 13, 8,
                            20, 6, 2, 22, 16],
                           [24, 23, 14, 9, 6, 17, 3, 26, 21, 13, 12, 2, 2, 11, 1, 15, 18, 27, 16, 8, 25, 10, 5, 22,
                            19, 4, 20, 0, 7]),
}
rng = np.random.default_rng(301233)

print('\n--- 1. Adversaire ré-optimisé CONTRE S3 (minimise le déficit d\'entropie d\'ordre 2, KL3) ---')
best_adv = (np.inf, None, None)
starts = [(np.array(H[nm][0]), np.array(H[nm][1])) for nm in ('E10b adverse (tot)', 'E10b adverse (mix)',
                                                                'E10 adverse (unigr.)')]
starts += [(rng.integers(0, M, N), rng.integers(0, M, N)) for _ in range(2)]   # + 2 départs aléatoires
for i, (s0, t0) in enumerate(starts):
    # départs chauds (adverses connus) : recuit froid ; départs aléatoires : recuit complet, plus long
    r = anneal(lambda m: np.log(m.kl3()), s0, t0, 3000 if i < 3 else 6000, rng,
               T_hi=0.01 if i < 3 else 0.5, T_lo=1e-4, maximize=False)
    r = (np.exp(r[0]), r[1], r[2])
    print(f'  départ {i + 1} ({"adverse connu" if i < 3 else "aléatoire"}) : KL3·n = {r[0] * 12671:.1f}')
    if r[0] < best_adv[0]:
        best_adv = r
H['ADVERSE contre S3'] = (best_adv[1], best_adv[2])
print(f'  σ = {list(map(int, best_adv[1]))}')
print(f'  τ = {list(map(int, best_adv[2]))}   [{time.time() - T0:.0f} s]')
ntri = int(ngram_counts(SEGS, 3).sum())
print(f'\n{"hypothèse σ, τ":24s} {"KL1·n":>7s} {"KL2·n":>7s} {"KL3·n":>7s}   (gain attendu de S3 sous H1, en nats, '
      f'n = {ntri} trigrammes ; KL1 ⊂ KL2 ⊂ KL3)')
MODELS = {}
for name, (s, t) in H.items():
    MODELS[name] = Model(s, t)
    k1, k2 = MODELS[name].kl12()
    print(f'{name:24s} {k1 * ntri:7.1f} {k2 * ntri:7.1f} {MODELS[name].kl3() * ntri:7.1f}')


# ---------------------------------------------------------------- 2. puissance, σ, τ connus (oracle)
def sim_u(rng, s, t, key='wp', blk=None):
    s, t = np.asarray(s), np.asarray(t)
    b = rng.integers(NBLK) if blk is None else blk
    p = TE_P[b * BLOCK: b * BLOCK + NU] if NU <= BLOCK else None
    if key == 'wp':
        b2 = rng.integers(NBLK)
        k = TE_K[b2 * BLOCK: b2 * BLOCK + NU]
    else:
        k = rng.integers(0, N, NU)
    return segment((s[p] + t[k]) % M)


def sim_h0(rng):
    return segment(rng.integers(0, M, NU))


assert NU <= BLOCK
NS = 20
print(f'\n--- 2. Puissance avec σ, τ CONNUS (oracle) : {NS} simulations par cas ---')
print('    S3 et FWD en nats (total) ; W = somme pondérée des décalages d = 1..10 (en σ) ; '
      'détection = stat > moyenne H0 + 3 σ_H0')
h0_sims = [sim_h0(rng) for _ in range(NS)]
h0_lag = np.array([lag_T(x) for x in h0_sims])
obs_lag = lag_T(SEGS)
N3_obs = ngram_counts(SEGS, 3)
ORA = {}
hdr = (f'{"hypothèse":24s} {"cas":14s} {"S3 moy ± éc.":>15s} {"FWD moy ± éc.":>15s} {"W moy ± éc.":>13s}')
print(hdr)
for name, (s, t) in H.items():
    mod = MODELS[name]
    w = lag_weights(np.asarray(s), np.asarray(t))
    res = {}
    for case in ('H1 clé anglaise', 'clé uniforme', 'H0 u uniforme'):
        vals = []
        for i in range(NS):
            if case == 'H1 clé anglaise':
                sg = sim_u(rng, s, t, 'wp', blk=i % NBLK)
                T = lag_T(sg)
            elif case == 'clé uniforme':
                sg = sim_u(rng, s, t, 'unif', blk=i % NBLK)
                T = lag_T(sg)
            else:
                sg = h0_sims[i]
                T = h0_lag[i]
            vals.append((mod.s3(ngram_counts(sg, 3)), fwd(sg, s, t), lag_W(T, w)))
        res[case] = np.array(vals)
        v = res[case]
        print(f'{name:24s} {case:14s} {v[:, 0].mean():8.1f} ± {v[:, 0].std():5.1f} '
              f'{v[:, 1].mean():8.1f} ± {v[:, 1].std():5.1f} {v[:, 2].mean():6.2f} ± {v[:, 2].std():4.2f}')
    real = np.array([mod.s3(N3_obs), fwd(SEGS, s, t), lag_W(obs_lag, w)])
    print(f'{name:24s} {"VRAI chiffré":14s} {real[0]:8.1f}         {real[1]:8.1f}         {real[2]:6.2f}')
    pw = []
    for j in range(3):
        thr = res['H0 u uniforme'][:, j].mean() + 3 * res['H0 u uniforme'][:, j].std()
        pw.append((res['H1 clé anglaise'][:, j] > thr).mean())
    print(f'{"":24s} puissance (taux de détection H1) : S3 {pw[0]:.0%}, FWD {pw[1]:.0%}, W {pw[2]:.0%}'
          f'   [{time.time() - T0:.0f} s]')
    ORA[name] = (res, real, pw)

print('\nDécalages, sans σ, τ : T_d observé vs H0 (χ² de 729 ddl, moyenne ≈ 729, σ ≈ 38) :')
print('   d   : ' + ' '.join(f'{d:6d}' for d in range(1, 11)))
print('  obs  : ' + ' '.join(f'{x:6.0f}' for x in obs_lag))
print('  z H0 : ' + ' '.join(f'{z:+6.1f}' for z in (obs_lag - h0_lag.mean(0)) / h0_lag.std(0)))
zsum = ((obs_lag - KMIX) / np.sqrt(2 * KMIX)).sum() / np.sqrt(10)
print(f'  somme non pondérée (sans σ, τ) : {zsum:+.2f} σ')

# ---------------------------------------------------------------- 3. GLRT : σ, τ inconnus
print('\n--- 3. Test du rapport de vraisemblance GÉNÉRALISÉ : max_{σ,τ} S3 par recuit (3 × 4000 pas, départ '
      'aléatoire), même procédure partout ---')
G = {}
real_g = glrt(SEGS, rng)
real_rep = [glrt(SEGS, rng)[0]]
print(f'  VRAI chiffré : max S3 = {real_g[0]:.1f} (répétition indépendante de la recherche : {real_rep[0]:.1f}) ; '
      f'FWD au (σ, τ) trouvé = {fwd(SEGS, real_g[1], real_g[2]):.1f}   [{time.time() - T0:.0f} s]')
NG = 5
g0 = []
for i in range(2 * NG):
    sg = h0_sims[i]
    r = glrt(sg, rng)
    g0.append((r[0], fwd(sg, r[1], r[2])))
g0 = np.array(g0)
print(f'  H0 u uniforme ({2 * NG}) : max S3 = {g0[:, 0].mean():.1f} ± {g0[:, 0].std():.1f} '
      f'[{", ".join(f"{x:.0f}" for x in g0[:, 0])}] ; FWD = {g0[:, 1].mean():.1f} ± {g0[:, 1].std():.1f}'
      f'   [{time.time() - T0:.0f} s]')
for name in ('E10b adverse (tot)', 'ADVERSE contre S3'):
    s, t = H[name]
    g1 = []
    for i in range(NG):
        sg = sim_u(rng, s, t, 'wp', blk=(7 + i) % NBLK)
        r = glrt(sg, rng)
        g1.append((r[0], fwd(sg, r[1], r[2]), MODELS[name].s3(ngram_counts(sg, 3))))
    g1 = np.array(g1)
    G[name] = g1
    print(f'  H1 {name} ({NG}) : max S3 = {g1[:, 0].mean():.1f} ± {g1[:, 0].std():.1f} '
          f'[{", ".join(f"{x:.0f}" for x in g1[:, 0])}] ; S3 au vrai (σ, τ) = {g1[:, 2].mean():.1f} ; '
          f'FWD = {g1[:, 1].mean():.1f}   [{time.time() - T0:.0f} s]')

print('\n  GLRT LOCAL : recuit (1500 pas, froid) DÉPARTANT du (σ, τ) adverse — teste « clé-livre avec σ, τ voisins '
      'de l\'adverse » :')
LOC = {}
for name in ('E10b adverse (tot)', 'ADVERSE contre S3'):
    s, t = H[name]

    def loc(sg):
        N3 = ngram_counts(sg, 3)
        return anneal(lambda m: m.s3(N3), np.asarray(s), np.asarray(t), 1500, rng, T_hi=1.0, T_lo=0.05,
                      maximize=True)[0]
    l1 = np.array([loc(sim_u(rng, s, t, 'wp', blk=(14 + i) % NBLK)) for i in range(NG)])
    l0 = np.array([loc(h0_sims[i]) for i in range(NG)])
    lr = loc(SEGS)
    LOC[name] = (l1, l0, lr)
    print(f'    {name:22s} : H1 {l1.mean():6.1f} ± {l1.std():4.1f} ; H0 {l0.mean():6.1f} ± {l0.std():4.1f} ; '
          f'VRAI {lr:6.1f}   [{time.time() - T0:.0f} s]')

# ---------------------------------------------------------------- tableau final
print('\n' + '=' * 118)
print(f'{"hypothèse (M2, clé anglaise)":26s} {"stat.":6s} {"H1 simulé":>15s} {"H0 / clé unif.":>17s} '
      f'{"puiss.":>6s} {"vrai":>8s} {"z vs H1":>8s}  verdict')
print('-' * 118)
verdicts = []
for name in H:
    res, real, pw = ORA[name]
    for j, lab in enumerate(('S3', 'FWD', 'W')):
        m1, s1 = res['H1 clé anglaise'][:, j].mean(), res['H1 clé anglaise'][:, j].std()
        m0, mu = res['H0 u uniforme'][:, j].mean(), res['clé uniforme'][:, j].mean()
        z = (real[j] - m1) / s1
        excl = z < -4 and pw[j] >= 0.9
        verdicts.append((name, lab, excl))
        print(f'{name:26s} {lab:6s} {m1:8.1f} ± {s1:5.1f} {m0:8.1f} / {mu:6.1f} {pw[j]:6.0%} {real[j]:8.1f} '
              f'{z:+8.1f}  {"EXCLUE (σ, τ fixés)" if excl else "non exclue"}')
print('-' * 118)
for name, g1 in G.items():
    m1, s1 = g1[:, 0].mean(), g1[:, 0].std()
    thr0 = g0[:, 0].mean() + 3 * g0[:, 0].std()
    pw = (g1[:, 0] > thr0).mean()
    z = (real_g[0] - m1) / s1
    pemp = (np.sum(g0[:, 0] >= real_g[0]) + 1) / (len(g0) + 1)
    print(f'{"GLRT " + name:26s} {"maxS3":6s} {m1:8.1f} ± {s1:5.1f} {g0[:, 0].mean():8.1f} / {"—":>6s} {pw:6.0%} '
          f'{real_g[0]:8.1f} {z:+8.1f}  {"EXCLUE" if (z < -4 and pw >= 0.9) else "non exclue"}'
          f' (p H0 empirique du vrai = {pemp:.2f})')
for name, (l1, l0, lr) in LOC.items():
    m1, s1 = l1.mean(), l1.std()
    pw = (l1 > l0.mean() + 3 * l0.std()).mean()
    z = (lr - m1) / s1
    print(f'{"GLRT local " + name[:15]:26s} {"maxS3":6s} {m1:8.1f} ± {s1:5.1f} {l0.mean():8.1f} / {"—":>6s} '
          f'{pw:6.0%} {lr:8.1f} {z:+8.1f}  {"EXCLUE (voisinage)" if (z < -4 and pw >= 0.9) else "non exclue"}')
print('-' * 118)
print('« EXCLUE » si vrai < moyenne H1 − 4 σ_H1 ET puissance ≥ 90 % (détection = stat > moy. H0 + 3 σ_H0).')
print('Lignes oracle : n\'excluent que le (σ, τ) indiqué ; seule la ligne GLRT teste « clé-livre, σ, τ quelconques ».')
print(f'Durée : {time.time() - T0:.0f} s')
