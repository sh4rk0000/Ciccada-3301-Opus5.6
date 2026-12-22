"""E6 — Longueur des mots des pages non résolues : insertion de runes (H_ins) ou registre (H_reg) ?

Constat de départ : sur les pages non résolues, les mots sont plus longs (moyenne ≈ 4,47 runes)
que dans le clair des pages résolues (≈ 4,03), avec moins de mots de 2 runes et plus de mots de 8+.

  H_ins : le chiffre insère des runes (nulles / remplissage) → les mots s'allongent.
          variantes : (a) chaque rune est suivie d'une insertion avec probabilité r (Binomiale) ;
                      (b) chaque mot reçoit +K runes, K ~ Poisson(λ) ;
                      (c) insertion uniquement là où le chiffre produirait un doublet (r = 1/29 par paire interne).
  H_reg : simple différence de registre (texte plus soutenu).

Plan :
  0. contrôle : sur les pages résolues, chiffré et clair ont la même suite de longueurs de mots ;
  1. distributions de longueurs (chiffré non résolu, clair LP, Guerre et Paix + tranches de 3 000 mots) ;
  2. ajustement de H_ins par maximum de vraisemblance, χ² et p-valeur (p-valeurs par bootstrap
     paramétrique, car la base « clair LP » ne compte que ~730 mots et son bruit doit être propagé) ;
  3. contrôles positif (r = 0,10) et négatif (r = 0) ;
  4. test croisé avec le déficit de doublets ;
  5. répétitions de mots entiers dans le chiffré.
"""
import numpy as np
from scipy import stats as st
from scipy.optimize import minimize_scalar

from lp import corpus as C
from lp.gematria import N, LATIN

rng = np.random.default_rng(3301)
LMAX = 15          # classes 1..14 et « 15+ »
RAW = 60           # longueur maximale suivie en interne avant regroupement
CHUNK = 3000


def to_lat(w):
    return '-'.join(LATIN[i] for i in w)


def lengths(words):
    return np.array([len(w) for w in words], dtype=int)


def raw_dist(lens):
    """Fréquences relatives sur 0..RAW (indice = longueur)."""
    c = np.bincount(np.minimum(lens, RAW), minlength=RAW + 1).astype(float)
    return c / c.sum()


def binned_counts(lens):
    """Effectifs dans les classes 1..14, 15+ (vecteur de 15 cases)."""
    l = np.minimum(np.asarray(lens), LMAX)
    return np.bincount(l, minlength=LMAX + 1)[1:].astype(float)


def bin_probs(p_raw):
    """Probabilités brutes (0..RAW) → classes 1..14, 15+."""
    b = np.zeros(LMAX)
    b[:LMAX - 1] = p_raw[1:LMAX]
    b[LMAX - 1] = p_raw[LMAX:].sum()
    return b / b.sum()


# ---------- modèles d'insertion ----------
_binom_cache = {}


def ins_binomial(p_raw, r, internal=False):
    """Chaque mot de longueur L reçoit K ~ Binom(L, r) runes (ou Binom(L-1, r) si internal=True)."""
    out = np.zeros(RAW + 1)
    for L in range(1, RAW + 1):
        if p_raw[L] == 0:
            continue
        n = L - 1 if internal else L
        k = np.arange(n + 1)
        pk = st.binom.pmf(k, n, r)
        m = np.minimum(L + k, RAW)
        np.add.at(out, m, p_raw[L] * pk)
    return out


def ins_poisson(p_raw, lam):
    out = np.zeros(RAW + 1)
    k = np.arange(RAW + 1)
    pk = st.poisson.pmf(k, lam)
    pk[-1] += 1 - pk.sum()
    for L in range(1, RAW + 1):
        if p_raw[L] == 0:
            continue
        m = np.minimum(L + k, RAW)
        np.add.at(out, m, p_raw[L] * pk)
    return out


def smooth(p_raw, eps=1e-4):
    """Lissage léger pour éviter les probabilités nulles (log-vraisemblance finie)."""
    q = p_raw.copy()
    q[1:] += eps
    q[0] = 0
    return q / q.sum()


def loglik(counts, probs):
    probs = np.maximum(probs, 1e-12)
    return float((counts * np.log(probs)).sum())


def chi2_fit(counts, probs, nparams):
    """χ² de Pearson après fusion des classes d'effectif attendu < 5 (depuis la queue)."""
    n = counts.sum()
    e = probs * n
    o = counts.copy()
    oo, ee = [], []
    acc_o = acc_e = 0.0
    for i in range(len(e) - 1, -1, -1):
        acc_o += o[i]
        acc_e += e[i]
        if acc_e >= 5:
            oo.append(acc_o)
            ee.append(acc_e)
            acc_o = acc_e = 0.0
    if acc_e > 0 and ee:
        oo[-1] += acc_o
        ee[-1] += acc_e
    oo, ee = np.array(oo), np.array(ee)
    x2 = float(((oo - ee) ** 2 / ee).sum())
    ddl = len(oo) - 1 - nparams
    return x2, ddl, float(st.chi2.sf(x2, max(ddl, 1)))


def fit(counts, base_raw, kind):
    """Ajuste r (binomial) ou λ (Poisson) par maximum de vraisemblance sur les classes 1..15+."""
    if kind == 'binom':
        f = lambda r: -loglik(counts, bin_probs(smooth(ins_binomial(base_raw, r))))
        res = minimize_scalar(f, bounds=(0.0, 0.6), method='bounded', options={'xatol': 1e-4})
    elif kind == 'binom_int':
        f = lambda r: -loglik(counts, bin_probs(smooth(ins_binomial(base_raw, r, internal=True))))
        res = minimize_scalar(f, bounds=(0.0, 0.6), method='bounded', options={'xatol': 1e-4})
    else:
        f = lambda lam: -loglik(counts, bin_probs(smooth(ins_poisson(base_raw, lam))))
        res = minimize_scalar(f, bounds=(0.0, 3.0), method='bounded', options={'xatol': 1e-4})
    return float(res.x), -float(res.fun)


def model_probs(base_raw, kind, par):
    if kind == 'binom':
        return bin_probs(smooth(ins_binomial(base_raw, par)))
    if kind == 'binom_int':
        return bin_probs(smooth(ins_binomial(base_raw, par, internal=True)))
    if kind == 'poisson':
        return bin_probs(smooth(ins_poisson(base_raw, par)))
    return bin_probs(smooth(base_raw))   # 'tel quel'


def simulate_insert(lens, r, rng):
    return lens + rng.binomial(lens, r)


def fmt_dist(c):
    p = c / c.sum()
    return ' '.join(f'{100 * x:5.1f}' for x in p)


# ======================================================================
secs = C.unsolved()
cip_words = [w for s in secs for w in s.words]
cip_len = lengths(cip_words)
plain_words = [w for n in C.SOLVED for w in C.load_plain(n).words]
plain_len = lengths(plain_words)
wp_words = C.reference_english_words()
wp_len = lengths(wp_words)
n_chunks = len(wp_len) // CHUNK
chunks = [wp_len[i * CHUNK:(i + 1) * CHUNK] for i in range(n_chunks)]

print('== 0. Contrôle : les séparateurs de mots sont conservés par le chiffre (pages résolues)')
ok = 0
for n in C.SOLVED:
    a, b = lengths(C.load(n).words), lengths(C.load_plain(n).words)
    same = len(a) == len(b) and (a == b).all()
    ok += same
    print(f'  {n:20s} {len(a):4d} mots chiffrés / {len(b):4d} mots clairs → suites de longueurs identiques : {same}')
print(f'  → {ok}/{len(C.SOLVED)} sections identiques : la longueur des mots chiffrés = longueur des mots clairs '
      f'(sur les pages résolues, aucune insertion).')

# ----------------------------------------------------------------------
print('\n== 1. Distributions des longueurs de mots (en %, classes 1..14, 15+)')
hdr = ' '.join(f'{i:>5d}' for i in range(1, LMAX)) + '   15+'
print(f"{'corpus':22s} {'mots':>6s} {'moy':>5s}  {hdr}")


def row(name, lens):
    print(f'{name:22s} {len(lens):6d} {lens.mean():5.2f}  {fmt_dist(binned_counts(lens))}')


row('chiffré non résolu', cip_len)
for s in secs:
    row('  ' + s.name, lengths(s.words))
row('clair LP résolu', plain_len)
row('Guerre et Paix', wp_len)
cm = np.array([c.mean() for c in chunks])
f2 = np.array([(c == 2).mean() for c in chunks])
f8 = np.array([(c >= 8).mean() for c in chunks])
f1 = np.array([(c == 1).mean() for c in chunks])
print(f'\nGuerre et Paix, {n_chunks} tranches de {CHUNK} mots (variabilité naturelle d\'un même texte) :')
print(f'  moyenne     : min {cm.min():.2f}  médiane {np.median(cm):.2f}  max {cm.max():.2f}  (σ = {cm.std():.3f})')
print(f'  % 1 rune    : min {100*f1.min():.1f}  médiane {100*np.median(f1):.1f}  max {100*f1.max():.1f}')
print(f'  % 2 runes   : min {100*f2.min():.1f}  médiane {100*np.median(f2):.1f}  max {100*f2.max():.1f}')
print(f'  % 8+ runes  : min {100*f8.min():.1f}  médiane {100*np.median(f8):.1f}  max {100*f8.max():.1f}')
print(f'  chiffré     : moyenne {cip_len.mean():.2f}, 1 rune {100*(cip_len==1).mean():.1f} %, '
      f'2 runes {100*(cip_len==2).mean():.1f} %, 8+ {100*(cip_len>=8).mean():.1f} %')
print(f'  clair LP    : moyenne {plain_len.mean():.2f}, 1 rune {100*(plain_len==1).mean():.1f} %, '
      f'2 runes {100*(plain_len==2).mean():.1f} %, 8+ {100*(plain_len>=8).mean():.1f} %')
print(f'  tranches de G&P avec moyenne ≥ {cip_len.mean():.2f} : {(cm >= cip_len.mean()).sum()}/{n_chunks}')
# écart du chiffré à la distribution des moyennes de tranches (σ ramené à la taille du chiffré)
sig_c = cm.std() * np.sqrt(CHUNK / len(cip_len))
print(f'  écart du chiffré à la moyenne G&P : {(cip_len.mean() - wp_len.mean()) / sig_c:+.1f} σ_tranche '
      f'(σ ramené à {len(cip_len)} mots = {sig_c:.3f})')

# hétérogénéité entre sections du chiffré, comparée à celle entre tranches G&P de même taille
tab = np.array([binned_counts(lengths(s.words)) for s in secs])
merged = np.column_stack([tab[:, :8], tab[:, 8:].sum(1)])        # classes 1..8, 9+
x2s, pval, ddl, _ = st.chi2_contingency(merged)
print(f'\nHétérogénéité des longueurs entre les 9 sections non résolues : χ² = {x2s:.1f} (ddl {ddl}), p = {pval:.3f}')
# même test pour 9 blocs de G&P de tailles identiques aux sections
sizes = [len(s.words) for s in secs]
x2_wp = []
for t in range(200):
    start = rng.integers(0, len(wp_len) - sum(sizes))
    pos, rows = start, []
    for sz in sizes:
        b = binned_counts(wp_len[pos:pos + sz])
        rows.append(np.concatenate([b[:8], [b[8:].sum()]]))
        pos += sz
    rows = np.array(rows)
    rows = rows[:, rows.sum(0) > 0]
    x2_wp.append(st.chi2_contingency(rows)[0])
x2_wp = np.array(x2_wp)
print(f'  même χ² pour 9 blocs consécutifs de G&P de mêmes tailles (200 tirages) : médiane {np.median(x2_wp):.1f}, '
      f'95e centile {np.percentile(x2_wp, 95):.1f} ; fraction ≥ chiffré : {(x2_wp >= x2s).mean():.2f}')

# ----------------------------------------------------------------------
print('\n== 2. Ajustement des modèles sur la distribution du chiffré (2 896 mots, classes 1..15+)')
obs = binned_counts(cip_len)
base_lp = raw_dist(plain_len)
base_wp = raw_dist(wp_len)
results = []


def boot_p(base_lens, kind, par, x2_obs, nboot=300, refit=True):
    """p-valeur par bootstrap paramétrique : on rééchantillonne la base (incertitude sur la distribution
    du clair) ET le chiffré sous le modèle ajusté, on réajuste, on recalcule le χ²."""
    n_c = int(obs.sum())
    nparams = 0 if kind == 'asis' else 1
    cnt = 0
    for _ in range(nboot):
        b = rng.choice(base_lens, size=len(base_lens), replace=True)
        # « vrai » chiffré simulé à partir d'une base indépendante tirée de la même population
        b_true = rng.choice(base_lens, size=n_c, replace=True)
        if kind == 'binom':
            sim = b_true + rng.binomial(b_true, par)
        elif kind == 'binom_int':
            sim = b_true + rng.binomial(np.maximum(b_true - 1, 0), par)
        elif kind == 'poisson':
            sim = b_true + rng.poisson(par, size=n_c)
        else:
            sim = b_true
        c = binned_counts(sim)
        braw = raw_dist(b)
        if kind != 'asis' and refit:
            pp, _ = fit(c, braw, kind)
        else:
            pp = par
        x2, _, _ = chi2_fit(c, model_probs(braw, kind, pp), nparams)
        cnt += x2 >= x2_obs
    return (cnt + 1) / (nboot + 1)


def evaluate(label, base_lens, base_raw, kind, fixed=None, nboot=300):
    if kind == 'asis':
        par, ll = None, loglik(obs, model_probs(base_raw, 'asis', None))
    elif fixed is not None:
        par = fixed
        ll = loglik(obs, model_probs(base_raw, kind, par))
    else:
        par, ll = fit(obs, base_raw, kind)
    nparams = 0 if (kind == 'asis' or fixed is not None) else 1
    probs = model_probs(base_raw, kind, par)
    x2, ddl, p = chi2_fit(obs, probs, nparams)
    pb = boot_p(base_lens, kind, par if par is not None else 0, x2, nboot=nboot, refit=fixed is None) \
        if base_lens is not None else float('nan')
    exp1 = probs[0] * obs.sum()
    results.append((label, par, ll, x2, ddl, p, pb, exp1))
    return par, probs


par_lp_b, pr_lp_b = evaluate('clair LP tel quel (H_reg)', plain_len, base_lp, 'asis')
evaluate('clair LP + ins. binomiale r', plain_len, base_lp, 'binom')
evaluate('clair LP + ins. Poisson λ', plain_len, base_lp, 'poisson')
evaluate('clair LP + ins. doublet r=1/29', plain_len, base_lp, 'binom_int', fixed=1 / 29)
evaluate('clair LP + ins. interne r libre', plain_len, base_lp, 'binom_int')
evaluate('G&P global tel quel', wp_len, base_wp, 'asis', nboot=100)
evaluate('G&P global + ins. binomiale r', wp_len, base_wp, 'binom', nboot=100)
evaluate('G&P global + ins. Poisson λ', wp_len, base_wp, 'poisson', nboot=100)
# meilleure tranche de G&P « telle quelle » (H_reg)
lls = []
for c in chunks:
    lls.append(loglik(obs, model_probs(raw_dist(c), 'asis', None)))
lls = np.array(lls)
best = int(np.argmax(lls))
evaluate(f'G&P meilleure tranche #{best} telle quelle', chunks[best], raw_dist(chunks[best]), 'asis', nboot=300)
evaluate(f'G&P tranche #{best} + ins. binomiale', chunks[best], raw_dist(chunks[best]), 'binom', nboot=300)
print(f'  (la meilleure tranche est choisie parmi {n_chunks} : sa p-valeur est optimiste — effet de sélection ; '
      f'moyenne de cette tranche = {chunks[best].mean():.2f})')

# r ajusté sur chaque tranche de G&P vue comme « chiffré », base = clair LP → ce que produit le seul registre
r_chunks = np.array([fit(binned_counts(c), base_lp, 'binom')[0] for c in chunks])
r_cip = [x for x in results if x[0] == 'clair LP + ins. binomiale r'][0][1]
print(f'\n  r̂ obtenu en ajustant chaque tranche de G&P (texte non chiffré !) sur la base « clair LP » :')
print(f'    min {r_chunks.min():.3f}  médiane {np.median(r_chunks):.3f}  95e centile {np.percentile(r_chunks, 95):.3f}  '
      f'max {r_chunks.max():.3f} ; r̂ du chiffré = {r_cip:.3f} ; tranches avec r̂ ≥ chiffré : '
      f'{(r_chunks >= r_cip).sum()}/{n_chunks}')

print('\n  Mots de 1 rune :')
n1 = int((cip_len == 1).sum())
p1 = int((plain_len == 1).sum())
print(f'    clair LP : {p1}/{len(plain_len)} = {100*p1/len(plain_len):.1f} % ; runes : '
      + ', '.join(f'{LATIN[k]}×{v}' for k, v in sorted(
          {w[0]: sum(1 for x in plain_words if len(x) == 1 and x[0] == w[0]) for w in plain_words if len(w) == 1}.items(),
          key=lambda kv: -kv[1])))
print(f'    chiffré  : {n1}/{len(cip_len)} = {100*n1/len(cip_len):.1f} % ; G&P : {100*(wp_len==1).mean():.1f} %')
ones = {}
for s in secs:
    for j, w in enumerate(s.words):
        if len(w) == 1:
            ones.setdefault(LATIN[w[0]], []).append(f'{s.name}:{j}')
print('    runes des mots d\'une rune dans le chiffré : '
      + ', '.join(f'{k}×{len(v)}' for k, v in sorted(ones.items(), key=lambda kv: -len(kv[1]))))
print(f'    nombre de runes distinctes : {len(ones)} (attendu si clé ~uniforme sur {n1} mots : '
      f'{N * (1 - (1 - 1/N) ** n1):.1f})')
for label, par, ll, x2, ddl, p, pb, e1 in results:
    if label.startswith('clair LP'):
        print(f'    attendu sous « {label} » : {e1:6.1f}')

# ----------------------------------------------------------------------
print('\n== Tableau des modèles (observé : chiffré non résolu, 2 896 mots)')
print(f"{'modèle':40s} {'param':>7s} {'log-vrais.':>10s} {'χ²':>8s} {'ddl':>4s} {'p (χ² asympt.)':>14s} {'p (bootstrap)':>13s}")
for label, par, ll, x2, ddl, p, pb, e1 in results:
    ps = '   —   ' if par is None else f'{par:7.4f}'
    print(f'{label:40s} {ps} {ll:10.1f} {x2:8.1f} {ddl:4d} {p:14.2e} {pb:13.3f}')
print('  (p asymptotique : la base est traitée comme exacte ; p bootstrap : l\'incertitude d\'échantillonnage de la base '
      'est propagée — c\'est la plus honnête pour la base « clair LP » de 728 mots. Résolution bootstrap ≈ 1/301.)')

# ----------------------------------------------------------------------
print('\n== 3. Contrôles positif (r = 0,10) et négatif (r = 0)')
for src_name, src in (('clair LP', plain_len), ('G&P', wp_len)):
    for r_true in (0.10, 0.0):
        est = []
        for t in range(40):
            if src_name == 'clair LP':
                # faux chiffré de 3 000 mots tirés du clair ; base = clair LP complet
                sample = rng.choice(src, size=3000, replace=True)
                base = raw_dist(src)
            else:
                st0 = rng.integers(0, len(src) - 3000)
                sample = src[st0:st0 + 3000]
                base = raw_dist(np.concatenate([src[:st0], src[st0 + 3000:]]))  # base disjointe
            fake = simulate_insert(sample, r_true, rng)
            est.append(fit(binned_counts(fake), base, 'binom')[0])
        est = np.array(est)
        print(f'  source {src_name:8s} r vrai = {r_true:.2f} → r̂ moyen {est.mean():.3f}  (σ {est.std():.3f}, '
              f'min {est.min():.3f}, max {est.max():.3f}, 40 essais)')
# contrôle « de registre » : base clair LP, faux chiffré = tranche de G&P sans insertion → déjà vu ci-dessus
print(f'  contrôle de registre : tranche de G&P SANS insertion, base clair LP → r̂ médian {np.median(r_chunks):.3f} '
      f'(le modèle « voit » des insertions qui n\'existent pas dès que le registre change)')

# ----------------------------------------------------------------------
print('\n== 4. Test croisé avec le déficit de doublets')
in_pairs = sum(len(w) - 1 for w in cip_words)
in_dbl = sum(sum(1 for i in range(1, len(w)) if w[i] == w[i - 1]) for w in cip_words)
all_pairs = sum(len(s) - 1 for s in secs)
all_dbl = sum(sum(1 for i in range(1, len(s.runes)) if s.runes[i] == s.runes[i - 1]) for s in secs)
print(f'  doublets internes aux mots : {in_dbl} observés sur {in_pairs} paires (attendu au hasard {in_pairs/N:.1f})')
print(f'  doublets dans le flux complet : {all_dbl} sur {all_pairs} paires (attendu {all_pairs/N:.1f})')
missing = all_pairs / N - all_dbl
excess = cip_len.sum() - len(cip_len) * plain_len.mean()
print(f'  doublets « manquants » (flux complet) ≈ {missing:.0f}')
print(f'  runes « en trop » si la base est le clair LP (moyenne {plain_len.mean():.2f}) : '
      f'{cip_len.sum()} - {len(cip_len)}×{plain_len.mean():.2f} ≈ {excess:.0f}')
print(f'  → si chaque doublet évité coûtait une rune insérée, l\'insertion expliquerait {missing:.0f}/{excess:.0f} '
      f'= {100*missing/excess:.0f} % de l\'allongement ; allongement prédit = {missing/len(cip_len):.3f} rune/mot '
      f'(observé {cip_len.mean()-plain_len.mean():.3f}).')
# prédiction 1 : les mots d'une rune n'ont pas de paire interne → pas d'insertion « anti-doublet » possible
# (si on n'insère que DANS les mots) ; leur fréquence devrait rester celle du clair
print(f'  prédiction « mots d\'une rune » : anti-doublet interne → inchangés ({100*p1/len(plain_len):.1f} % attendus) ; '
      f'insertion générale r̂={r_cip:.3f} → {100*p1/len(plain_len)*(1-r_cip):.1f} % ; observé {100*n1/len(cip_len):.1f} %')
# prédiction 2 : sous l'insertion anti-doublet, la probabilité qu'un mot de longueur ℓ du chiffré contienne
# une insertion croît avec ℓ ; les doublets internes, eux, seraient totalement absents (taux 0) et non réduits.
print(f'  prédiction « absence totale » : une insertion systématique anti-doublet laisserait 0 doublet ; '
      f'il en reste {all_dbl} ({all_dbl/(all_pairs/N):.0%} du hasard) → au mieux mécanisme partiel/probabiliste.')
# taux de doublets internes par longueur de mot (sous insertion anti-doublet : pas de dépendance particulière ;
# sous chiffre « normal » : 1/29 partout)
print('  taux de doublets internes par longueur de mot (chiffré) :')
for lo, hi in ((2, 3), (4, 5), (6, 7), (8, 30)):
    ws = [w for w in cip_words if lo <= len(w) <= hi]
    pr = sum(len(w) - 1 for w in ws)
    d = sum(sum(1 for i in range(1, len(w)) if w[i] == w[i - 1]) for w in ws)
    print(f'    longueur {lo}-{hi:2d} : {d:3d} doublets / {pr:5d} paires = {d/pr:.4f} (hasard {1/N:.4f})')

# ----------------------------------------------------------------------
print('\n== 5. Répétitions de mots entiers dans le chiffré (même suite de runes, longueur ≥ 3)')
freq = np.bincount(np.concatenate([s.runes for s in secs]), minlength=N) / sum(len(s) for s in secs)
s2 = float((freq ** 2).sum())
print(f'  Σp² des runes du chiffré = {s2:.5f} (1/29 = {1/N:.5f})')
print(f"  {'ℓ':>3s} {'mots':>5s} {'paires obs.':>11s} {'attendu':>9s}   répétitions")
pos_of = {}
for s in secs:
    for j, w in enumerate(s.words):
        pos_of.setdefault(tuple(w), []).append(f'{s.name}:{j}')
tot_o = tot_e = 0.0
for l in range(3, 14):
    nl = int((cip_len == l).sum())
    if nl == 0:
        continue
    exp = nl * (nl - 1) / 2 * s2 ** l
    reps = {k: v for k, v in pos_of.items() if len(k) == l and len(v) > 1}
    obs_pairs = sum(len(v) * (len(v) - 1) // 2 for v in reps.values())
    tot_o += obs_pairs
    tot_e += exp
    desc = '; '.join(f'{to_lat(k)} @ {", ".join(v)}' for k, v in reps.items())
    print(f'  {l:3d} {nl:5d} {obs_pairs:11d} {exp:9.3f}   {desc}')
print(f'  total ℓ≥3 : {tot_o:.0f} paires observées, {tot_e:.2f} attendues (Poisson : p(X ≥ obs) = '
      f'{st.poisson.sf(tot_o - 1, tot_e):.3f})')
# même calcul sur le clair LP pour référence
pp = {}
for w in plain_words:
    if len(w) >= 3:
        pp[tuple(w)] = pp.get(tuple(w), 0) + 1
print(f'  référence : le clair LP résolu (728 mots) contient {sum(v*(v-1)//2 for v in pp.values())} paires de mots '
      f'≥ 3 runes identiques (langue naturelle) ; un chiffre à clé apériodique les détruit.')

# ----------------------------------------------------------------------
print('\n== 5b. Répétitions de PAIRES de mots consécutifs (même runes, même découpage)')
big = {}
for s in secs:
    offs = np.cumsum([0] + [len(w) for w in s.words])
    for j in range(len(s.words) - 1):
        key = (tuple(s.words[j]), tuple(s.words[j + 1]))
        big.setdefault(key, []).append((s.name, j, int(offs[j]), len(s)))
# attendu par hasard : pour chaque couple de longueurs (a, b), C(n_ab, 2) · (Σp²)^(a+b)
from collections import Counter
ab = Counter()
for s in secs:
    for j in range(len(s.words) - 1):
        ab[(len(s.words[j]), len(s.words[j + 1]))] += 1
exp_big = sum(n * (n - 1) / 2 * s2 ** (a + b) for (a, b), n in ab.items())
found = {k: v for k, v in big.items() if len(v) > 1}
print(f'  paires de mots consécutifs répétées : {len(found)} ; attendu par hasard : {exp_big:.2e}')
for k, v in found.items():
    print(f'    « {to_lat(k[0])} • {to_lat(k[1])} » ({len(k[0]) + len(k[1])} runes) :')
    for name, j, off, tot in v:
        print(f'       {name} mots {j}-{j+1}, rune {off} de la section (longueur {tot})')
if found:
    e33 = ab[(3, 3)] * (ab[(3, 3)] - 1) / 2 * s2 ** 6
    print(f'  → P(au moins une paire répétée | hasard) ≈ {1 - np.exp(-exp_big):.3f} toutes longueurs confondues ; '
          f'pour le seul couple (3,3) : {ab[(3, 3)]} paires, attendu {e33:.1e}.')
    print('     Suggestif (p ≈ 1 %, test a posteriori) : même clair + même portion de clé, ou bloc recopié ;'
          ' piste à creuser, pas une preuve.')
