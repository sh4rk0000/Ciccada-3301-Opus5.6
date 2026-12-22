"""E3 — Saut de clé sur collision : quels mécanismes reproduisent à la fois (a)–(e) ?

Faits observés sur les 12 956 runes chiffrées des pages non résolues :
 (a) doublets c_i = c_{i-1} : 86/12 947 = 0,66 % (aléatoire : 3,45 %), homogène entre sections ;
 (b) Δc = c_i − c_{i-1} mod 29 uniforme sur 1..28 et indépendant de c_{i-1} ;
 (c) E2 : la position dans le mot des doublets est indifférente (LLR de forme < 0 pour toute lettre
     et pour « lettre doublée ») ;
 (d) aucune périodicité (kappa à décalage plat jusqu'à 300), IoC global 1,000 ;
 (e) écarts entre doublets géométriques.

On chiffre du clair anglais réel (Guerre et Paix en runes, 12 956 runes consécutives, plusieurs tirages)
avec divers mécanismes, et on mesure pour chacun les mêmes statistiques que sur le Liber Primus.
Convention : c = p + k (mod 29) ; le sens (+/−) ne change aucune statistique mesurée ici.
Modèle « saut une fois » : si c_i == c_{i-1}, on avance la clé d'un cran et on rechiffre une seule fois
(le cran consommé est perdu : la lettre suivante utilise le cran d'après).
Modèle « saut jusqu'à » : on avance tant qu'il y a collision.
"""
import time
import warnings

import numpy as np
from scipy import stats as st

from lp import corpus as C
from lp.gematria import N, RUNES, nth_primes
from lp.stats import ioc
from experiences.e2_lettre_fantome import profiles, observations, llr_table

warnings.filterwarnings('ignore', category=RuntimeWarning)
NRUNES = 12956
TIRAGES = 8
RATE_LP = 86 / 12947
RNG = np.random.default_rng(3301)


class Seg:
    """Objet minimal compatible avec e2.observations (runes, pos, wlen, len)."""

    def __init__(self, runes, pos, wlen):
        self.runes, self.pos, self.wlen = list(runes), list(pos), list(wlen)

    def __len__(self):
        return len(self.runes)


# ---------------------------------------------------------------- clair anglais
REF = C.reference_english_words()
FLAT = np.fromiter((x for w in REF for x in w), dtype=np.int64)
POS = np.fromiter((k for w in REF for k in range(len(w))), dtype=np.int64)
WLEN = np.fromiter((len(w) for w in REF for _ in w), dtype=np.int64)


def tirer_clair(rng):
    """12 956 runes consécutives commençant en début de mot."""
    while True:
        s = int(rng.integers(0, FLAT.size - NRUNES - 1))
        if POS[s] == 0:
            break
    sl = slice(s, s + NRUNES)
    pos, wlen = POS[sl].copy(), WLEN[sl].copy()
    # le dernier mot peut être tronqué : on garde la longueur d'origine (effet négligeable)
    return FLAT[sl].copy(), pos, wlen, s


# ---------------------------------------------------------------- flux de clés
PRIMES = np.array(nth_primes(40000), dtype=np.int64)


def cle_uniforme(rng, L, s0=None):
    return rng.integers(0, N, L)


def cle_totient(rng, L, s0=None):
    o = int(rng.integers(0, PRIMES.size - L))
    return (PRIMES[o:o + L] - 1) % N


def cle_premiers(rng, L, s0=None):
    o = int(rng.integers(0, PRIMES.size - L))
    return PRIMES[o:o + L] % N


def cle_anglais(rng, L, s0=0):
    """Autre passage du corpus, loin du clair."""
    while True:
        o = int(rng.integers(0, FLAT.size - L))
        if abs(o - s0) > 3 * L:
            return FLAT[o:o + L].copy()


def cle_periodique(P):
    def f(rng, L, s0=None):
        base = rng.integers(0, N, P)
        return np.resize(base, L)
    f.__name__ = f'periodique{P}'
    return f


def cle_markov(rho):
    """k_{j+1} = k_j avec probabilité rho, sinon uniforme parmi les 28 autres valeurs."""
    def f(rng, L, s0=None):
        k = np.empty(L, np.int64)
        k[0] = rng.integers(N)
        rep = rng.random(L) < rho
        sh = rng.integers(1, N, L)
        for j in range(1, L):
            k[j] = k[j - 1] if rep[j] else (k[j - 1] + sh[j]) % N
        return k
    return f


# ---------------------------------------------------------------- chiffrements
def vigenere_saut(p, k, mode, omission=0.0, rng=None):
    """mode : 'aucun' | 'une' | 'jusqua'. omission : proba d'omettre le saut (événement de clé)."""
    n = p.size
    c = np.empty(n, np.int64)
    pl, kl = p.tolist(), k.tolist()
    om = (rng.random(n) < omission).tolist() if omission else [False] * n
    j = 0
    prev = -1
    for i in range(n):
        x = (pl[i] + kl[j]) % N
        if x == prev and mode != 'aucun' and not om[i]:
            if mode == 'une':
                j += 1
                x = (pl[i] + kl[j]) % N
            else:
                t = 0
                while x == prev and t < 60:
                    j += 1
                    t += 1
                    x = (pl[i] + kl[j]) % N
        c[i] = x
        prev = x
        j += 1
    return c


def chaine_evenement(p, rng, q=1 / 151, kmod=N):
    """c_i = c_{i-1} + s_i, s_i = 1 + ((p_i + k_i) mod 28), sauf s_i = 0 si événement de clé (proba q)."""
    n = p.size
    k = rng.integers(0, kmod, n)
    s = 1 + (p + k) % 28
    s[rng.random(n) < q] = 0
    s[0] = int(rng.integers(N))
    return np.cumsum(s) % N


def chaine_lettre(p, rng, L):
    """Contrôle positif E2 : s_i = 0 ssi p_i = L, sinon uniforme 1..28."""
    s = rng.integers(1, N, p.size)
    s[p == L] = 0
    return np.cumsum(s) % N


# ---------------------------------------------------------------- mesures
Q_EN, QDD_EN = profiles(REF)


def mesures(segs):
    """segs : liste de Seg. Renvoie un dict de statistiques (paires à l'intérieur des segments)."""
    dc, prevc, allc = [], [], []
    for s in segs:
        r = np.asarray(s.runes)
        dc.append((r[1:] - r[:-1]) % N)
        prevc.append(r[:-1])
        allc.append(r)
    dc, prevc, allc = np.concatenate(dc), np.concatenate(prevc), np.concatenate(allc)
    npairs = dc.size
    D = int((dc == 0).sum())
    nz = dc[dc != 0]
    cnt = np.bincount(nz, minlength=N)[1:]
    chi2 = float(((cnt - cnt.mean()) ** 2 / cnt.mean()).sum())
    p_chi2 = float(st.chi2.sf(chi2, 27))
    # indépendance Δc (1..28) / c_{i-1}
    tab = np.zeros((N, 28))
    np.add.at(tab, (prevc[dc != 0], nz - 1), 1)
    p_ind = float(st.chi2_contingency(tab)[1])
    # kappa à décalage 2..300 sur le flux concaténé
    zmax, dmax = 0.0, 0
    nn = allc.size
    for d in range(2, 301):
        m = int((allc[d:] == allc[:-d]).sum())
        n_ = nn - d
        z = (m - n_ / N) / np.sqrt(n_ * (1 / N) * (1 - 1 / N))
        if abs(z) > abs(zmax):
            zmax, dmax = z, d
    # E2
    obs = observations(segs)
    if D >= 3:
        _, _, rows = llr_table(obs, Q_EN, QDD_EN)
        best = max(rows[:N], key=lambda t: t[2])
        llr_best, nom_best, llr_dd = best[2], best[0], rows[N][2]
    else:
        llr_best, nom_best, llr_dd = np.nan, '-', np.nan
    # écarts entre doublets
    idx = np.flatnonzero(np.concatenate([np.r_[False, np.asarray(s.runes)[1:] == np.asarray(s.runes)[:-1]]
                                         for s in segs]))
    if idx.size >= 5:
        gaps = np.diff(idx)
        pr = D / npairs
        p_gap = float(st.kstest(gaps, lambda x: 1 - (1 - pr) ** np.floor(x)).pvalue)
    else:
        p_gap = np.nan
    return dict(D=D, taux=D / npairs, chi2=chi2, p_chi2=p_chi2, p_ind=p_ind, ioc_dc=ioc(dc), ioc_c=ioc(allc),
                kz=zmax, kd=dmax, llr_best=llr_best, nom_best=nom_best, llr_dd=llr_dd, p_gap=p_gap)


def simuler(nom, chiffre, tirages=TIRAGES):
    """chiffre(p, s0, rng) -> c. Agrège les mesures sur plusieurs tirages."""
    res, segs = [], []
    for _ in range(tirages):
        p, pos, wlen, s0 = tirer_clair(RNG)
        c = chiffre(p, s0, RNG)
        segs.append(Seg(c, pos, wlen))
        res.append(mesures([segs[-1]]))
    # le test E2 est fait sur l'ensemble des tirages regroupés (plus de doublets → plus de puissance)
    pool = mesures(segs)
    for r in res:
        r.update(llr_best=pool['llr_best'], llr_dd=pool['llr_dd'], nom_best=pool['nom_best'], D_pool=pool['D'])
    return nom, res


def agg(res, key, f=np.nanmedian):
    return f(np.array([r[key] for r in res], float))


def verdict(res):
    raisons = []
    t = agg(res, 'taux', np.mean)
    if abs(t - RATE_LP) > 3 * np.sqrt(RATE_LP * (1 - RATE_LP) / 12947):
        raisons.append(f'(a) taux {100 * t:.2f} %')
    if agg(res, 'p_chi2') < 1e-3:
        raisons.append('(b) Δc non uniforme')
    if agg(res, 'p_ind') < 1e-3:
        raisons.append('(b) Δc dépend de c_{i-1}')
    if abs(agg(res, 'ioc_c', np.mean) - 1.0) > 0.04:
        raisons.append(f"(d) IoC {agg(res, 'ioc_c', np.mean):.3f}")
    if agg(res, 'kz', lambda a: np.median(np.abs(a))) > 4.5:
        raisons.append('(d) pic de kappa')
    if agg(res, 'llr_best') > 0 or agg(res, 'llr_dd') > 0:
        raisons.append('(c) doublets liés au clair (E2)')
    if agg(res, 'p_gap') < 1e-3:
        raisons.append('(e) écarts non géométriques')
    return ('compatible' if not raisons else 'EXCLU'), '; '.join(raisons) if raisons else '—'


ENTETE = (f"{'modèle':44s} {'doublets %':>13s} {'χ²Δc':>6s} {'p(χ²)':>8s} {'p(ind)':>8s} {'IoC Δc':>7s} "
          f"{'IoC c':>6s} {'κ max z@d':>11s} {'LLR best':>9s} {'LLR dd':>7s} {'p(gap)':>7s}")


def ligne(nom, res):
    t = np.array([r['taux'] for r in res]) * 100
    kz = np.array([r['kz'] for r in res])
    i = int(np.argmax(np.abs(kz)))
    return (f"{nom:44s} {t.mean():6.3f}±{t.std():5.3f} {agg(res, 'chi2'):6.1f} {agg(res, 'p_chi2'):8.1e} "
            f"{agg(res, 'p_ind'):8.1e} {agg(res, 'ioc_dc', np.mean):7.3f} {agg(res, 'ioc_c', np.mean):6.3f} "
            f"{np.median(np.abs(kz)):5.1f}@{res[i]['kd']:<4d} {agg(res, 'llr_best'):9.2f} {agg(res, 'llr_dd'):7.2f} "
            f"{agg(res, 'p_gap'):7.3f}  [E2 : {res[0].get('D_pool', res[0]['D'])} doublets, {res[0]['nom_best']}]")


def vig(keyfun, mode, omission=0.0):
    def f(p, s0, rng):
        return vigenere_saut(p, keyfun(rng, 3 * p.size, s0), mode, omission, rng)
    return f


def main():
    t0 = time.time()
    print('E3 — saut de clé sur collision : simulations sur du clair anglais réel')
    print(f'{NRUNES} runes par tirage, {TIRAGES} tirages par modèle ; colonnes = médianes sur les tirages '
          f'(doublets : moyenne ± écart-type ; κ : médiane de |z| max sur d = 2..300 et décalage du pire tirage)')
    print('LLR best = LLR de forme E2 de la meilleure lettre ; LLR dd = « lettre doublée » ; > 0 ⇒ position liée au clair')
    print("(E2 calculé sur tous les tirages d'un modèle regroupés ; le LP n'a que 86 doublets, donc ses LLR sont moins négatifs)")

    lp = mesures(C.unsolved())
    print('\nRéférence LIBER PRIMUS :')
    print(ENTETE)
    print(ligne('Liber Primus (pages non résolues)', [lp]))

    resultats = []

    def run(nom, f, tirages=TIRAGES, section=None):
        r = simuler(nom, f, tirages)
        resultats.append(r)
        print(ligne(*r), flush=True)
        return r

    print('\n== 0. Témoins')
    print(ENTETE)
    run('Vigenère clé uniforme, sans saut', vig(cle_uniforme, 'aucun'))
    run('Contrôle + : chaîne, s=0 ssi p=ᛠ (E2)', lambda p, s0, rng: chaine_lettre(p, rng, RUNES.index('ᛠ')))

    print('\n== 1. Vigenère, clé apériodique uniforme')
    print(ENTETE)
    run('1a uniforme, saut une fois', vig(cle_uniforme, 'une'))
    run('1b uniforme, saut jusqu\'à', vig(cle_uniforme, 'jusqua'))
    run('1c uniforme, saut jusqu\'à, omis p=0,19', vig(cle_uniforme, 'jusqua', 0.19))

    print('\n== 2. Autres flux de clé (saut une fois / jusqu\'à)')
    print(ENTETE)
    for nomk, kf in [('totient q−1', cle_totient), ('premiers q', cle_premiers), ('anglais courant', cle_anglais),
                     ('périodique 8', cle_periodique(8)), ('périodique 13', cle_periodique(13)),
                     ('périodique 29', cle_periodique(29))]:
        run(f'2 {nomk}, sans saut', vig(kf, 'aucun'), tirages=4)
        run(f'2 {nomk}, saut une fois', vig(kf, 'une'), tirages=4)
        run(f'2 {nomk}, saut jusqu\'à', vig(kf, 'jusqua'), tirages=4)

    print('\n== 3. Clé markovienne P(k_{j+1}=k_j)=ρ, saut une fois')
    print(ENTETE)
    rhos = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
    taux = []
    for rho in rhos:
        nom, res = run(f'3 ρ = {rho:.2f}', vig(cle_markov(rho), 'une'), tirages=3)
        taux.append(np.mean([r['taux'] for r in res]))
    print('ρ    : ' + ' '.join(f'{r:6.2f}' for r in rhos))
    print('taux : ' + ' '.join(f'{100 * t:5.2f}%' for t in taux))
    print('ρ/29 : ' + ' '.join(f'{100 * r / 29:5.2f}%' for r in rhos))
    rho_star = float(np.interp(RATE_LP, taux, rhos))
    print(f'→ ρ* donnant 0,66 % (interpolation) : {rho_star:.3f}  (ρ/29 naïf donnerait {29 * RATE_LP:.3f})')
    run(f'3* ρ* = {rho_star:.3f}, saut une fois', vig(cle_markov(rho_star), 'une'), tirages=TIRAGES)
    # le test E2 sur un seul tirage a peu de puissance avec ~86 doublets : on regroupe 8 tirages
    segs = []
    for _ in range(8):
        p, pos, wlen, s0 = tirer_clair(RNG)
        segs.append(Seg(vig(cle_markov(rho_star), 'une')(p, s0, RNG), pos, wlen))
    m = mesures(segs)
    print(f"   8 tirages regroupés ({m['D']} doublets) : LLR best = {m['llr_best']:.2f} ({m['nom_best']}), "
          f"LLR dd = {m['llr_dd']:.2f}, χ²Δc = {m['chi2']:.0f}")

    print('\n== 4. Chaîne c_i = c_{i-1} + s_i, s_i = 1 + ((p_i + k_i) mod 28), s_i = 0 sur événement de clé 1/151')
    print(ENTETE)
    run('4a k uniforme 0..28', lambda p, s0, rng: chaine_evenement(p, rng, 1 / 151, N))
    run('4b k uniforme 0..27', lambda p, s0, rng: chaine_evenement(p, rng, 1 / 151, 28))
    segs = []
    for _ in range(8):
        p, pos, wlen, s0 = tirer_clair(RNG)
        segs.append(Seg(chaine_evenement(p, RNG, 1 / 151, N), pos, wlen))
    m = mesures(segs)
    print(f"   8 tirages regroupés ({m['D']} doublets) : LLR best = {m['llr_best']:.2f} ({m['nom_best']}), "
          f"LLR dd = {m['llr_dd']:.2f}")

    print('\n== Tableau final : compatible / exclu (critères : taux à ±3σ de 0,66 % ; p(χ²Δc), p(ind) ≥ 1e-3 ;')
    print('   |IoC c − 1| ≤ 0,04 ; |z| kappa ≤ 4,5 ; LLR E2 ≤ 0 ; p(écarts géom.) ≥ 1e-3)')
    print(f"{'modèle':44s} {'verdict':11s} raisons")
    for nom, res in resultats:
        v, why = verdict(res)
        print(f'{nom:44s} {v:11s} {why}')
    print(f'\nTemps total : {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
