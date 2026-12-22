"""E4 — Sources de clé « mathématiques » non encore testées, par balayage de décalage et IoC.

Pour une suite de clé candidate k et un décalage de départ t (0..2000), on déchiffre chaque section
non résolue et on mesure l'IoC normalisé de la sortie (anglais en runes ≈ 1,7–1,8 ; aléatoire ≈ 1,0).

Modèles (pour chaque section) :
  M1±  (additif)      sortie_i = (c_i ∓ k_{t+i}) mod 29.
       Remarque : la variante sur atbash(c) = 28 − c est REDONDANTE pour l'IoC :
       atbash(c) − k = 28 − (c + k) et atbash(c) + k = 28 − (c − k) sont des bijections de c ± k,
       donc même IoC. On ne la calcule pas deux fois (on le vérifie numériquement au contrôle).
  M2A± (chaîne, clé avance sur les doublets)
       u_i = (c_i − c_{i−1} − 1) mod 28 pour les i ≥ 1 tels que c_i ≠ c_{i−1} ;
       sortie = (u_i ∓ k_{t+i}) mod 28, l'indice i continuant d'avancer sur les doublets.
  M2B± (chaîne, clé n'avance PAS sur les doublets) : même chose avec k_{t+j}, j = rang de la paire
       non doublée. Une bijection inconnue sortie → lettre ne change pas l'IoC.

Contrôle positif : on chiffre le vrai clair des pages résolues avec chaque modèle et une clé de chaque
famille au décalage t = 777 (M2 : bijection aléatoire + 1 % de doublets insérés) et on vérifie que le
détecteur retrouve t = 777 avec IoC > 1,5.
Seuil de bruit : maximum (sur les 2001 décalages) de l'IoC obtenu avec des clés ALÉATOIRES, mesuré
par section et par modèle, puis maximum sur toutes les répétitions.

Usage : PYTHONIOENCODING=utf-8 python3 -m experiences.e4_sources_de_cle
"""
import time

import numpy as np

from lp import corpus as C
from lp.gematria import N, PRIMES
from lp.stats import ioc

T_MAX = 2001          # décalages 0..2000
NDIG = 5200           # chiffres calculés pour les constantes
RNG = np.random.default_rng(3301)
N_BRUIT = 12          # clés aléatoires par (section, modèle) pour le seuil de bruit
MODELES = ['M1+', 'M1-', 'M2A+', 'M2A-', 'M2B+', 'M2B-']


# ----------------------------------------------------------------------------------------------
# 1. Constantes en arithmétique entière : floor(x · b^D) puis chiffres en base b
# ----------------------------------------------------------------------------------------------
def _atan_inv(x, S):
    """S · arctan(1/x) (série entière)."""
    total, term, k, sign = 0, S // x, 1, 1
    x2 = x * x
    while term:
        total += sign * (term // k)
        term //= x2
        k += 2
        sign = -sign
    return total


def constante_fixe(nom, S):
    """Renvoie floor(x · S) pour x ∈ {pi, e, phi, sqrt2, sqrt3, ln2}."""
    from math import isqrt
    if nom == 'pi':
        return 4 * (4 * _atan_inv(5, S) - _atan_inv(239, S))
    if nom == 'e':
        total, term, k = 0, S, 0
        while term:
            total += term
            k += 1
            term //= k
        return total
    if nom == 'phi':
        return (S + isqrt(5 * S * S)) // 2
    if nom == 'sqrt2':
        return isqrt(2 * S * S)
    if nom == 'sqrt3':
        return isqrt(3 * S * S)
    if nom == 'ln2':
        # ln 2 = 2 · atanh(1/3) = 2 Σ 1/((2k+1) 3^(2k+1))
        total, term, k = 0, S // 3, 1
        while term:
            total += term // k
            term //= 9
            k += 2
        return 2 * total
    raise ValueError(nom)


def chiffres(nom, base, nd=NDIG):
    """Partie entière (chiffres en base b) suivie de nd chiffres fractionnaires en base b."""
    garde = 12
    S = base ** (nd + garde)
    X = constante_fixe(nom, S) // base ** garde       # floor(x · b^nd) (à l'erreur de troncature près)
    ent, frac = divmod(X, base ** nd)
    out = []
    # chiffres fractionnaires : conversion en base b par divisions successives (découpage récursif)
    def to_base(v, ndig):
        if ndig <= 64:
            d = []
            for _ in range(ndig):
                v, r = divmod(v, base)
                d.append(r)
            return d[::-1]
        h = ndig // 2
        hi, lo = divmod(v, base ** (ndig - h))
        return to_base(hi, h) + to_base(lo, ndig - h)
    ent_d = []
    while True:
        ent, r = divmod(ent, base)
        ent_d.append(r)
        if ent == 0:
            break
    out = ent_d[::-1] + to_base(frac, nd)
    return np.array(out[:nd - 5], dtype=np.int64)   # on jette les derniers chiffres (troncature)


# ----------------------------------------------------------------------------------------------
# 2. Premiers et suites arithmétiques
# ----------------------------------------------------------------------------------------------
def crible(lim):
    s = np.ones(lim + 1, dtype=bool)
    s[:2] = False
    for p in range(2, int(lim ** 0.5) + 1):
        if s[p]:
            s[p * p::p] = False
    return s


EST_PREMIER = crible(3_000_000)
PREM = np.nonzero(EST_PREMIER)[0].astype(np.int64)


def familles_de_cles():
    """Liste de (famille, nom de la clé, suite d'entiers ≥ 0 non réduite)."""
    fam = []
    # --- constantes
    for nom in ['e', 'phi', 'sqrt2', 'sqrt3', 'ln2', 'pi']:
        for b in (10, 29, 28):
            fam.append((f'{nom} base {b}', f'{nom}_b{b}', chiffres(nom, b)))
    # --- clair LP résolu
    plain = [C.load_plain(n) for n in C.SOLVED]
    P = np.array([r for s in plain for r in s.runes], dtype=np.int64)
    pr = np.array(PRIMES, dtype=np.int64)[P]
    fam.append(('clé courante = premiers des runes du clair', 'prem_clair', pr))
    fam.append(('clé courante = premiers des runes du clair', 'cumsum_prem_clair', np.cumsum(pr)))
    words = [w for s in plain for w in s.words]
    wsum = np.array([sum(PRIMES[r] for r in w) for w in words], dtype=np.int64)
    rep = np.concatenate([np.full(len(w), v) for w, v in zip(words, wsum)])
    fam.append(('sommes gématriques des mots du clair', 'somme_mot_par_rune', rep))
    fam.append(('sommes gématriques des mots du clair', 'somme_mot_une_par_position', wsum))
    fam.append(('sommes gématriques des mots du clair', 'cumsum_somme_mot', np.cumsum(wsum)))
    # --- premiers
    L = 8000
    fam.append(('premiers d\'indice 3301+n', 'q_(3301+n)', PREM[3300:3300 + L]))   # q_3301 = PREM[3300]
    i3301 = int(np.searchsorted(PREM, 3301))
    fam.append(('premiers à partir de 3301', 'q>=3301', PREM[i3301:i3301 + L]))
    rev = np.array([int(str(p)[::-1]) for p in PREM[:300000]], dtype=np.int64)
    emirp = PREM[:300000][(rev <= 3_000_000) & EST_PREMIER[np.minimum(rev, 3_000_000)] & (rev != PREM[:300000])]
    fam.append(('émirps', 'emirps', emirp[:L]))
    fam.append(('φ(q_n) = q_n − 1 (décalé)', 'q_n-1', PREM[:L] - 1))
    fam.append(('écarts entre premiers', 'gaps', np.diff(PREM[:L + 1])))
    # --- π(n) et sommes cumulées
    pi_n = np.cumsum(EST_PREMIER[1:L + 1]).astype(np.int64)       # π(1), π(2), ...
    fam.append(('π(n) (nombre de premiers ≤ n)', 'pi(n)', pi_n))
    fam.append(('sommes cumulées de premiers', 'cumsum_q', np.cumsum(PREM[:L])))
    fam.append(('sommes cumulées de premiers', 'cumsum_q-1', np.cumsum(PREM[:L] - 1)))
    return fam, P


# ----------------------------------------------------------------------------------------------
# 3. Détecteur vectorisé
# ----------------------------------------------------------------------------------------------
def preparer(c):
    """Pour une section c : vecteurs (valeurs, indices de clé, module) de chaque modèle."""
    c = np.asarray(c, dtype=np.int64)
    pos = np.arange(len(c))
    i = np.nonzero(c[1:] != c[:-1])[0] + 1
    u = (c[i] - c[i - 1]) % N - 1                       # dans 0..27
    return {
        'M1': (c, pos, N),
        'M2A': (u, i, 28),
        'M2B': (u, np.arange(len(u)), 28),
    }


def ioc_matrice(vals, kidx, kred, signe, m, T):
    """IoC de chaque décalage t < T : sortie = (vals − signe·kred[t + kidx]) mod m."""
    n = len(vals)
    idx = np.arange(T)[:, None] + kidx[None, :]
    out = (vals[None, :] - signe * kred[idx]) % m
    out += (np.arange(T) * m)[:, None]
    cnt = np.bincount(out.ravel(), minlength=T * m).reshape(T, m).astype(np.float64)
    return m * (cnt * (cnt - 1)).sum(axis=1) / (n * (n - 1))


def geometrie(prep, base, keylen, tmax=T_MAX, nmin=200):
    """(valeurs, indices de clé, module, nb de décalages) ; si la clé est trop courte pour tout
    balayer, on tronque la section (le bruit est alors mesuré avec la même troncature)."""
    vals, kidx, m = prep[base]
    if kidx[-1] + tmax <= keylen:
        return vals, kidx, m, tmax
    ncut = max(keylen // 2, keylen - tmax)
    keep = kidx < ncut
    v, ki = vals[keep], kidx[keep]
    if len(v) < nmin:
        return None
    return v, ki, m, min(tmax, keylen - int(ki[-1]))


def balayer(prep, key, tmax=T_MAX):
    """Renvoie {modèle: (ioc par décalage, nb de symboles utilisés)} pour une clé (non réduite)."""
    res = {}
    for base in ('M1', 'M2A', 'M2B'):
        g = geometrie(prep, base, len(key), tmax)
        if g is None:
            continue
        v, ki, m, T = g
        kred = np.asarray(key) % m
        for s, sg in (('+', 1), ('-', -1)):
            # « M1+ » = c + k, « M1- » = c − k (déchiffrement Vigenère)
            res[base + s] = (ioc_matrice(v, ki, kred, -sg, m, T), len(v))
    return res


def sortie(prep, key, modele, t):
    """Sortie déchiffrée (même troncature que balayer) pour un modèle et un décalage donnés."""
    v, ki, m, T = geometrie(prep, modele[:-1], len(key))
    sg = 1 if modele[-1] == '+' else -1
    return (v + sg * (np.asarray(key) % m)[t + ki]) % m, m


# ----------------------------------------------------------------------------------------------
# 4. Contrôle positif
# ----------------------------------------------------------------------------------------------
def chiffrer(P, key, modele, t, rng, taux_doublet=0.01):
    """Chiffre le clair P selon le modèle, la clé k et le décalage t ; renvoie le chiffré."""
    base, s = modele[:-1], (1 if modele[-1] == '+' else -1)
    if base == 'M1':
        k = np.asarray(key[t:t + len(P)]) % N
        # le détecteur calcule c + s·k ; pour retrouver p il faut c = p − s·k
        return (P - s * k) % N
    # M2 : application aléatoire 29 → 28 (bijection sur 28 lettres, deux runes confondues)
    perm = rng.permutation(28)
    f = np.concatenate([perm, [perm[rng.integers(28)]]])
    rng_bij = f[rng.permutation(29)]
    c = [int(rng.integers(N))]
    j = 0                         # rang de paire non doublée (M2B)
    i = 1                         # position dans le chiffré (M2A)
    kk = np.asarray(key) % 28
    pi = 0
    while pi < len(P):
        if rng.random() < taux_doublet:
            c.append(c[-1])       # doublet inséré (consomme une position mais pas de clair)
            i += 1
            continue
        kv = kk[t + i] if base == 'M2A' else kk[t + j]
        u = (rng_bij[P[pi]] - s * kv) % 28        # détecteur : u + s·k = f(p)
        c.append((c[-1] + u + 1) % N)
        i += 1
        j += 1
        pi += 1
    return np.array(c, dtype=np.int64)


def controle_positif(fam, P):
    print('=' * 100)
    print('CONTRÔLE POSITIF — clair des 9 sections résolues chiffré au décalage t = 777')
    print('=' * 100)
    rng = np.random.default_rng(777)
    vus, ok_all, lignes = set(), True, []
    for famille, nom, key in fam:
        if famille in vus:
            continue
        vus.add(famille)
        for modele in MODELES:
            for L in (300, None):
                need = 777 + 2 * len(P) + 10
                Ptxt = P if len(key) >= need else P[:max(300, (len(key) - 777) // 2 - 10)]
                if L:
                    Ptxt = Ptxt[:L]
                c = chiffrer(Ptxt, key, modele, 777, rng)
                r = balayer(preparer(c), key)
                if modele not in r:
                    lignes.append(f'  {nom:28s} {modele:5s} n={len(Ptxt):5d}  (clé trop courte)')
                    continue
                io = r[modele][0]
                t = int(np.argmax(io))
                ok = (t == 777) and io[t] > 1.5
                ok_all &= ok
                lignes.append(f'  {"OK " if ok else "ÉCHEC"} {nom:24s} {modele:5s} n={len(Ptxt):5d}  '
                              f't_trouvé={t:4d}  IoC={io[t]:.3f}  (2e meilleur hors 777 : '
                              f'{np.max(np.delete(io, 777)):.3f})')
    print('\n'.join(lignes))
    # vérification : atbash redondant
    c = chiffrer(P[:500], fam[0][2], 'M1-', 777, rng)
    a = balayer(preparer(c), fam[0][2])
    b = balayer(preparer(28 - c), fam[0][2])
    same = np.allclose(a['M1-'][0], b['M1+'][0]) and np.allclose(a['M1+'][0], b['M1-'][0])
    print(f'\n  atbash(c) ∓ k donne exactement les mêmes IoC que c ± k : {"oui" if same else "NON"}')
    print(f'\nCONTRÔLE POSITIF : {"RÉUSSI" if ok_all else "ÉCHEC partiel (voir lignes)"}')
    return ok_all


# ----------------------------------------------------------------------------------------------
# 5. Seuil de bruit
# ----------------------------------------------------------------------------------------------
def bruit_case(prep, keylen=None):
    """Statistiques de bruit pour une section et une longueur de clé (None = clé assez longue)."""
    L = keylen or (len(prep['M1'][0]) + T_MAX + 5)
    allio = {m: [] for m in MODELES}
    maxes = {m: [] for m in MODELES}
    for _ in range(N_BRUIT):
        r = balayer(prep, RNG.integers(0, 29 * 28, size=L))
        for m, (io, n) in r.items():
            maxes[m].append(io.max())
            allio[m].append(io)
    row = {}
    for m in MODELES:
        if maxes[m]:
            a = np.concatenate(allio[m])
            row[m] = dict(max=max(maxes[m]), med_max=float(np.median(maxes[m])), mu=a.mean(), sd=a.std())
    return row


def seuil_bruit(preps):
    print('\n' + '=' * 100)
    print(f'SEUIL DE BRUIT — max sur 2001 décalages de l\'IoC avec {N_BRUIT} clés aléatoires par modèle')
    print('=' * 100)
    bruit = {}
    print(f'  {"section":10s} {"n":>5s}  ' + '  '.join(f'{m:>14s}' for m in MODELES))
    for name, prep in preps.items():
        row = bruit_case(prep)
        bruit[(name, None)] = row
        print(f'  {name:10s} {len(prep["M1"][0]):5d}  ' +
              '  '.join(f'{row[m]["med_max"]:.3f}/{row[m]["max"]:.3f}' for m in MODELES))
    print('  (chaque case : médiane des max / max des max, sur les clés aléatoires)')
    print('  Pour les clés courtes (dérivées du clair résolu : 2979 runes ou 728 mots) la section est tronquée')
    print('  et le bruit est remesuré avec la même troncature et le même nombre de décalages.')
    return bruit


# ----------------------------------------------------------------------------------------------
# 6. Balayage principal
# ----------------------------------------------------------------------------------------------
def main():
    t0 = time.time()
    fam, P = familles_de_cles()
    print(f'{len(fam)} suites de clé dans {len(set(f for f, _, _ in fam))} familles ; clair résolu : {len(P)} runes.')
    print('Vérification des constantes : π =', ''.join(map(str, chiffres('pi', 10)[:12])),
          ' e =', ''.join(map(str, chiffres('e', 10)[:12])),
          ' φ =', ''.join(map(str, chiffres('phi', 10)[:12])),
          ' ln2 =', ''.join(map(str, chiffres('ln2', 10)[:12])))
    print('  π en base 29 :', chiffres('pi', 29)[:10].tolist(), '  e en base 28 :', chiffres('e', 28)[:10].tolist())
    print('  émirps :', [int(x) for x in fam[[n for _, n, _ in fam].index('emirps')][2][:10]])

    controle_positif(fam, P)
    print(f'[{time.time() - t0:.0f} s]')

    secs = C.unsolved()
    preps = {s.name: preparer(s.runes) for s in secs}
    bruit = seuil_bruit(preps)
    print(f'[{time.time() - t0:.0f} s]')

    print('\n' + '=' * 100)
    print('BALAYAGE DES PAGES NON RÉSOLUES')
    print('=' * 100)
    resultats = []      # (famille, clé, section, modèle, t, ioc, ratio, z, n)
    for famille, nom, key in fam:
        for name, prep in preps.items():
            r = balayer(prep, key)
            court = geometrie(prep, 'M1', len(key)) is None or len(geometrie(prep, 'M1', len(key))[0]) < len(prep['M1'][0])
            cle_b = (name, len(key) if court else None)
            if cle_b not in bruit:
                bruit[cle_b] = bruit_case(prep, len(key))
            for m, (io, n) in r.items():
                t = int(np.argmax(io))
                b = bruit[cle_b][m]
                resultats.append((famille, nom, name, m, t, float(io[t]), float(io[t] / b['max']),
                                  float((io[t] - b['mu']) / b['sd']), n))
    print(f'[{time.time() - t0:.0f} s]  {len(resultats)} couples (clé, section, modèle) balayés')

    print('\nMeilleur score par famille (classé par rapport IoC / max du bruit de la même section et du même modèle)')
    print(f'  {"famille":44s} {"clé":26s} {"section":8s} {"modèle":6s} {"t":>5s} {"n":>5s} {"IoC":>6s} '
          f'{"/bruit":>7s} {"z":>6s}')
    best_par_fam = {}
    for r in resultats:
        if r[0] not in best_par_fam or r[6] > best_par_fam[r[0]][6]:
            best_par_fam[r[0]] = r
    for r in sorted(best_par_fam.values(), key=lambda r: -r[6]):
        print(f'  {r[0]:44s} {r[1]:26s} {r[2]:8s} {r[3]:6s} {r[4]:5d} {r[8]:5d} {r[5]:6.3f} {r[6]:7.3f} {r[7]:6.2f}')

    print('\nTop 10 global (toutes clés) :')
    for r in sorted(resultats, key=lambda r: -r[6])[:10]:
        print(f'  {r[1]:26s} {r[2]:8s} {r[3]:6s} t={r[4]:5d} n={r[8]:5d} IoC={r[5]:.3f} /bruit={r[6]:.3f} z={r[7]:.2f}')

    # tests multiples : nombre total de (clé, section, modèle) et comparaison au max empirique du bruit
    nb = len(resultats)
    ratios = np.array([r[6] for r in resultats])
    print(f'\nTests multiples : {nb} balayages × ≤ 2001 décalages. Le « max du bruit » par case vient de '
          f'{N_BRUIT} balayages aléatoires ; sous H0, environ {nb / (N_BRUIT + 1):.0f} cases sur {nb} '
          f'devraient dépasser leur max de bruit par hasard. Observé : {(ratios > 1).sum()}.')
    print(f'  Rapport max observé : {ratios.max():.3f} (un vrai déchiffrement donnerait IoC ≈ 1,7, '
          f'soit un rapport ≫ 1,2 même pour la plus courte section).')

    # reproductibilité : pour les candidats qui dépassent le bruit, IoC sur chaque moitié
    cands = [r for r in resultats if r[6] > 1.0]
    cands.sort(key=lambda r: -r[6])
    if cands:
        print('\nReproductibilité des candidats au-dessus du bruit (IoC de chaque moitié au même décalage) :')
        keys = {n: k for _, n, k in fam}
        for r in cands[:15]:
            out, m = sortie(preps[r[2]], keys[r[1]], r[3], r[4])
            h = len(out) // 2
            print(f'  {r[1]:26s} {r[2]:8s} {r[3]:6s} t={r[4]:5d}  IoC total={r[5]:.3f}  '
                  f'moitié1={ioc(out[:h], m):.3f}  moitié2={ioc(out[h:], m):.3f}  (n/2={h})')
    print(f'\nDurée totale : {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
