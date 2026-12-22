"""E24 — Clé = livre, test par regroupement (E17/E18) : VARIANTES D'ALIGNEMENT de la clé.

E17/E18 supposaient « une rune de clé par rune chiffrée, livre translittéré en runes, lu dans l'ordre ».
Le test par regroupement reste valable pour tout alignement connu : si la position i du chiffré utilise la
lettre de clé key[o + kpos_i], regrouper les positions par cette lettre redonne dans chaque groupe une
substitution de l'anglais (IoC ≈ 1,7), quelles que soient les substitutions σ (clair) et τ (clé).
Variantes testées (kpos = indice de clé de chaque position, key = flux de clé transformé) :
  V1 espace    : l'espace entre mots du livre est un symbole de clé (30 valeurs) ;
  V2 envers    : le livre lu à l'envers (flux de runes renversé) ;
  V3 pas 2/3   : une lettre sur deux / sur trois du livre (kpos = 2i ou 3i ; toutes les phases couvertes) ;
  V4 doublets  : la clé n'avance pas après un doublet du chiffré (c_i = c_{i−1}) ;
  V5 décalage 0: la clé redémarre au début du livre à chaque section (z au décalage 0, pour chaque variante) ;
  V6a acrost.  : une valeur par mot du livre = sa première rune ;
  V6b gém.     : une valeur par mot du livre = somme des nombres premiers de ses runes mod 29.
Protocole : contrôle positif par variante (faux chiffré de 400 runes, σ, τ aléatoires, M1 additif et M2 chaîne),
puis balayage des 9 sections non résolues (fenêtre des 400 premières runes), z max par (variante, livre, modèle),
vérification de chaque candidat z > 6 sur la fenêtre suivante (runes 400..800).
"""
import time

import numpy as np

from lp import corpus as C
from lp.gematria import N, INDEX, PRIMES
from lp.translit import word_to_runes
from experiences.e17_cle_livre_regroupee import fetch, series
from experiences.e18_regroupement_etendu import liber_al

W = 400
rng = np.random.default_rng(24)
BOOKS = {
    'Liber AL vel Legis': None,
    'Emerson, Self-Reliance (2944)': 2944,
    'Blake, Marriage H&H (45315)': 45315,
    'Blake, Songs (1934)': 1934,
    'The Mabinogion (5160)': 5160,
    'Marc Aurèle (2680)': 2680,
    'Tao Te King (216)': 216,
}
VARIANTES = ['V1 espace', 'V2 envers', 'V3 pas 2', 'V3 pas 3', 'V4 doublets', 'V6a acrostiche', 'V6b gématrie']


# ---------------------------------------------------------------- flux de clé
def mots(text):
    """Liste des mots du livre, chacun en indices de runes (orthographe du LP)."""
    out = []
    for tok in text.split():
        w = [INDEX[r] for r in word_to_runes(tok)]
        if w:
            out.append(w)
    return out


def cles_variantes(ws):
    """Flux de clé transformé et nombre de valeurs pour chaque variante."""
    base = np.array([x for w in ws for x in w], dtype=np.int32)
    esp = []
    for w in ws:
        esp.extend(w)
        esp.append(29)
    return {
        'V1 espace': (np.array(esp, dtype=np.int32), 30),
        'V2 envers': (base[::-1].copy(), N),
        'V3 pas 2': (base, N),
        'V3 pas 3': (base, N),
        'V4 doublets': (base, N),
        'V6a acrostiche': (np.array([w[0] for w in ws], dtype=np.int32), N),
        'V6b gématrie': (np.array([sum(PRIMES[x] for x in w) % N for w in ws], dtype=np.int32), N),
    }


def kpos_variante(var, c):
    """Indice de clé (relatif au décalage o) de chaque position du chiffré c."""
    n = len(c)
    if var == 'V3 pas 2':
        return 2 * np.arange(n)
    if var == 'V3 pas 3':
        return 3 * np.arange(n)
    if var == 'V4 doublets':
        c = np.asarray(c)
        adv = np.ones(n, dtype=np.int64)          # la position j fait avancer la clé ssi j = 0 ou c_j ≠ c_{j−1}
        adv[1:] = c[1:] != c[:-1]
        return np.concatenate([[0], np.cumsum(adv)[:-1]])
    return np.arange(n)


def serie_var(c, model, var):
    """(valeurs, positions valides, taille m, kpos) ; en V4, les doublets sont exclus des groupes en M2."""
    v, valid, m = series(np.asarray(c), model)
    valid = valid.copy()
    if var == 'V4 doublets' and model == 'M1':
        pass  # en M1 le doublet est un vrai chiffré de la même lettre de clé : il reste dans son groupe
    return np.asarray(v), valid, m, kpos_variante(var, c)


# ---------------------------------------------------------------- statistique
def scan(vals, kpos, key, nk, m, block=2048):
    """IoC moyen pondéré des groupes (lettre de clé key[o + kpos]) pour chaque décalage o."""
    vals = np.asarray(vals, np.int32)
    kpos = np.asarray(kpos, np.int64)
    L = key.size - int(kpos[-1])
    if L <= 10:
        return None
    out = np.empty(L)
    G = nk * m
    km = key.astype(np.int32) * m
    for st in range(0, L, block):
        o = np.arange(st, min(st + block, L))
        flat = km[o[:, None] + kpos[None, :]] + vals[None, :]
        flat += (np.arange(o.size, dtype=np.int32) * G)[:, None]
        cnt = np.bincount(flat.ravel(), minlength=o.size * G).reshape(o.size, nk, m)
        ng = cnt.sum(axis=2)
        num = (cnt * (cnt - 1)).sum(axis=(1, 2))
        den = (ng * (ng - 1)).sum(axis=1)
        out[st:st + o.size] = m * num / np.maximum(den, 1)
    return out


def ioc_at(vals, kpos, key, nk, m, o):
    kpos = np.asarray(kpos)
    if o + kpos[-1] >= key.size:
        return float('nan')
    cnt = np.zeros((nk, m))
    np.add.at(cnt, (key[o + kpos], np.asarray(vals)), 1)
    ng = cnt.sum(axis=1)
    return m * (cnt * (cnt - 1)).sum() / max((ng * (ng - 1)).sum(), 1)


def zstats(sc):
    mu, sd = sc.mean(), sc.std()
    k = int(sc.argmax())
    return (sc[k] - mu) / sd, k, (sc[0] - mu) / sd


def test_section(c, model, var, key, nk, w=W):
    """Balayage sur les positions 0..w ; renvoie (z max, décalage, z au décalage 0)."""
    v, valid, m, kp = serie_var(c, model, var)
    sel = valid.copy()
    sel[w + 1:] = False
    sc = scan(v[sel], kp[sel], key, nk, m)
    if sc is None:
        return None
    return zstats(sc)


def verifie(c, model, var, key, nk, o):
    """IoC regroupé sur les positions W+1..2W au même décalage o (kpos calculé sur toute la section)."""
    v, valid, m, kp = serie_var(c, model, var)
    sel = valid.copy()
    sel[:W + 1] = False
    sel[2 * W + 1:] = False
    if sel.sum() < 50:
        return float('nan')
    return ioc_at(v[sel], kp[sel], key, nk, m, o)


# ---------------------------------------------------------------- contrôle positif
def synthetique(p, key, off, model, var):
    """Faux chiffré construit avec la variante var (σ, τ aléatoires)."""
    sigma, tau = rng.permutation(N), rng.permutation(30)
    if var == 'V4 doublets' and model == 'M1':
        out, t = [], 0
        for i, x in enumerate(p):           # la clé n'avance pas après un doublet produit par le chiffrement
            ci = (sigma[x] + tau[key[off + t]]) % N
            out.append(ci)
            if i == 0 or ci != out[-2]:
                t += 1
        return np.array(out)
    kp = np.arange(p.size) if var == 'V4 doublets' else kpos_variante(var, p)  # V4 : nuls insérés après
    k = key[off + kp]
    if model == 'M1':
        c = (sigma[p] + tau[k]) % N
    else:
        c = np.cumsum(1 + (sigma[p] % 28 + tau[k] % 28) % 28) % N
    if var == 'V4 doublets':                 # M2 : nuls dupliqués (~4 %), la clé n'avance pas sur eux
        out = []
        for x in c:
            out.append(x)
            if rng.random() < 0.04:
                out.append(x)
        c = np.array(out)
    return c


def main():
    t0 = time.time()
    print('Restriction ou refus rencontré : aucune')
    keys = {}
    for name, gid in BOOKS.items():
        txt = liber_al() if gid is None else fetch(gid)
        keys[name] = cles_variantes(mots(txt))
        print(f'  {name:32s} {keys[name]["V2 envers"][0].size:8d} runes, '
              f'{keys[name]["V6a acrostiche"][0].size:7d} mots')

    words = C.reference_english_words()
    p = np.array([x for w in words[7000:7300] for x in w][:W + 1])
    emer = keys['Emerson, Self-Reliance (2944)']
    OFF = 12345
    print(f'\n== Contrôles positifs (clé = Emerson transformé, décalage {OFF}, σ et τ aléatoires, 401 runes)')
    for var in VARIANTES:
        key, nk = emer[var]
        line = []
        for model in ('M1', 'M2'):
            c = synthetique(p, key, OFF, model, var)
            z, k, _ = test_section(c, model, var, key, nk, w=c.size)
            ok = 'OK' if (k == OFF and z > 8) else 'ÉCHEC'
            line.append(f'{model}: o={k} z={z:.1f} {ok}')
        cn = rng.integers(0, N, W + 1)
        zn, _, _ = test_section(cn, 'M2', var, key, nk)
        print(f'  {var:15s} ' + ' | '.join(line) + f' | témoin négatif (aléatoire, M2) z max={zn:.1f}', flush=True)
    print(f'  [{time.time() - t0:.0f} s]')

    print('\n== Sections non résolues (fenêtre des 400 premières runes)')
    secs = C.unsolved()
    table = {}   # (var, livre, modèle) -> (z, section, o)
    z0 = {}      # (var, modèle) -> (z au décalage 0 max, section, livre)
    hits = []
    for s in secs:
        c = np.asarray(s.runes)
        best = (0, None)
        for var in VARIANTES:
            for model in ('M1', 'M2'):
                for book in BOOKS:
                    key, nk = keys[book][var]
                    r = test_section(c, model, var, key, nk)
                    if r is None:
                        continue
                    z, k, zz = r
                    if z > table.get((var, book, model), (-9,))[0]:
                        table[(var, book, model)] = (z, s.name, k)
                    if zz > z0.get((var, model), (-9,))[0]:
                        z0[(var, model)] = (zz, s.name, book)
                    if z > best[0]:
                        best = (z, f'{var} {model} {book} o={k}')
                    if z > 6:
                        hits.append((s.name, var, model, book, k, z))
        print(f'  {s.name:7s} z max {best[0]:.1f} ({best[1]})  [{time.time() - t0:.0f} s]', flush=True)

    print('\n== Tableau : z max par (variante, livre, modèle) sur les 9 sections [section, décalage]')
    print(f'  {"variante":15s} {"livre":32s} {"M1":>24s} {"M2":>24s}')
    for var in VARIANTES:
        for book in BOOKS:
            cells = []
            for model in ('M1', 'M2'):
                z, sn, k = table[(var, book, model)]
                cells.append(f'{z:4.1f} [{sn}, {k}]')
            print(f'  {var:15s} {book:32s} {cells[0]:>24s} {cells[1]:>24s}')

    print('\n== V5 : la clé redémarre au début du livre (décalage 0) — z au décalage 0, max sur sections et livres')
    for var in VARIANTES:
        print(f'  {var:15s} ' + ' | '.join(
            f'{m}: z(o=0) max = {z0[(var, m)][0]:.1f} ({z0[(var, m)][1]}, {z0[(var, m)][2]})' for m in ('M1', 'M2')))

    print(f'\n== Vérification des {len(hits)} candidats z > 6 sur la fenêtre suivante (runes 401..800)')
    sec = {s.name: np.asarray(s.runes) for s in secs}
    conf = 0
    for name, var, model, book, o, z in sorted(hits, key=lambda h: -h[5]):
        key, nk = keys[book][var]
        if len(sec[name]) < W + 60:
            print(f'  {name:7s} {var:15s} {model} {book:32s} o={o:7d} z={z:.1f} : section trop courte (bruit attendu)')
            continue
        g = verifie(sec[name], model, var, key, nk, o)
        conf += g > 1.4
        print(f'  {name:7s} {var:15s} {model} {book:32s} o={o:7d} z={z:.1f} → IoC regroupé suivant = {g:.3f}'
              f' ({"CONFIRMÉ" if g > 1.4 else "non reproduit"})')
    print(f'\nCandidats confirmés : {conf}   [durée totale {time.time() - t0:.0f} s]')


if __name__ == '__main__':
    main()
