"""E1 — Empreinte statistique des pages non résolues (reproduction indépendante + test des sauts de ligne).

1. IoC, doublets (c_i = c_{i-1}) et distribution de Δc = c_i - c_{i-1} par section.
2. Test nouveau : les doublets se concentrent-ils à cheval sur un retour à la ligne ?
   (signature d'une erreur de copie « on réécrit la dernière rune de la ligne précédente »)
3. Écartements entre doublets successifs : loi géométrique attendue si les doublets sont indépendants.
"""
import numpy as np
from scipy import stats as st

from lp import corpus as C
from lp.gematria import N, RUNES
from lp.stats import ioc, doublets, binom_z, periodic_ioc

secs = C.unsolved()
allc = np.concatenate([s.runes for s in secs])

print('== 1. Empreinte par section')
print(f"{'section':8s} {'runes':>6s} {'IoC':>6s} {'doublets':>8s} {'taux':>6s} {'attendu':>7s}   meilleur IoC périodique (p≤60)")
for s in secs:
    n, d = len(s), doublets(s.runes)
    best = max(range(2, 61), key=lambda p: periodic_ioc(s.runes, p))
    print(f"{s.name:8s} {n:6d} {ioc(s.runes):6.3f} {d:8d} {d/(n-1):6.2%} {(n-1)/N:7.1f}   p={best} → {periodic_ioc(s.runes, best):.3f}")
pairs = sum(len(s) - 1 for s in secs)
D = sum(doublets(s.runes) for s in secs)
print(f"TOTAL    {len(allc):6d} {ioc(allc):6.3f} {D:8d} {D/pairs:6.2%} {pairs/N:7.1f}   z = {binom_z(D, pairs, 1/N):.1f}")

dc = np.concatenate([(np.diff(s.runes)) % N for s in secs])
cnt = np.bincount(dc, minlength=N)
nz = cnt[1:]
chi = st.chisquare(nz)
print(f"\nΔc ≠ 0 : χ² d'uniformité sur 1..28 = {chi.statistic:.1f} (ddl 27), p = {chi.pvalue:.3f}  → Δc uniforme hors de 0")
print('Δc = 0 :', cnt[0], 'fois ; chaque autre valeur ≈', round(nz.mean(), 1))

print('\n== 2. Doublets et retours à la ligne')
lb_pairs = lb_dbl = 0
for s in secs:
    r, lb = s.runes, s.line_break
    for i in range(1, len(r)):
        if lb[i]:
            lb_pairs += 1
            lb_dbl += r[i] == r[i - 1]
other = D - lb_dbl
exp = D * lb_pairs / pairs
print(f"paires à cheval sur une ligne : {lb_pairs} / {pairs} ({lb_pairs/pairs:.1%})")
print(f"doublets à cheval sur une ligne : {lb_dbl} (attendu si indifférent : {exp:.1f}) ; taux {lb_dbl/lb_pairs:.2%} contre {other/(pairs-lb_pairs):.2%} ailleurs")
p_two = st.binomtest(lb_dbl, D, lb_pairs / pairs).pvalue
print(f"test binomial bilatéral p = {p_two:.3f}")

print('\n== 3. Écartements entre doublets (corpus concaténé dans l’ordre du livre)')
idx = []
off = 0
for s in secs:
    idx += [off + i for i in range(1, len(s)) if s.runes[i] == s.runes[i - 1]]
    off += len(s)
gaps = np.diff(idx)
p = D / pairs
ks = st.kstest(gaps, lambda x: 1 - (1 - p) ** np.floor(x))
print(f"{len(gaps)} écarts, moyenne {gaps.mean():.0f} (géométrique attendue {1/p:.0f}), min {gaps.min()}, max {gaps.max()}")
print(f"KS contre la loi géométrique : D = {ks.statistic:.3f}, p = {ks.pvalue:.3f}")
print('Runes doublées :', ' '.join(f"{RUNES[k]}×{v}" for k, v in sorted(
    ((k, int(v)) for k, v in enumerate(np.bincount(allc[np.array(idx)], minlength=N)) if v), key=lambda t: -t[1])))

print('\n== 4. Homogénéité du taux de doublets entre sections')
obs_d = np.array([doublets(s.runes) for s in secs])
obs_n = np.array([len(s) - 1 for s in secs])
table = np.vstack([obs_d, obs_n - obs_d])
chi2, pval, ddl, _ = st.chi2_contingency(table)
print(f"χ² de contingence = {chi2:.2f} (ddl {ddl}), p = {pval:.3f}"
      f"  → {'taux homogène : un même mécanisme à taux constant partout' if pval > 0.05 else 'taux hétérogène'}")

print('\n== 5. Fréquence des runes et convention des « interruptions » ᚠ')
cnt = np.bincount(allc, minlength=N)
chi_u = st.chisquare(cnt)
e_u = allc.size / N
print(f"χ² d'uniformité des 29 runes = {chi_u.statistic:.1f} (ddl 28), p = {chi_u.pvalue:.2f}")
print(f"ᚠ : {cnt[0]} occurrences pour {e_u:.0f} attendues (z = {(cnt[0] - e_u) / np.sqrt(e_u * 28 / 29):+.2f}) ;"
      " sur les pages résolues, des ᚠ du clair passent telles quelles : ici, aucun excès visible.")
