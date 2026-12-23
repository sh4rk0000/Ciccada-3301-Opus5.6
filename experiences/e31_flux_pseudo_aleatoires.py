"""E31 — Clé = flux pseudo-aléatoire reproductible (Mersenne Twister, PCG64, torch, hachages) : test par REGROUPEMENT.

Hypothèse : la clé k_i est produite par un générateur reproductible à partir d'une graine « à la Cicada »
(3301, 1033, 2014, 1123, 761, 29, nombres premiers, dates ; mots du LP ; hachage SHA-512 de la page 56…).
Si l'on dispose du bon flux correctement aligné, on regroupe les positions du chiffré par valeur de clé ;
dans chaque groupe τ(k) est constant, donc
    modèle additif M1 : c = σ(p) + const            modèle chaîne M2 : u = Δc − 1 = σ(p) + const (mod 28)
est une simple substitution de l'anglais → IoC regroupé ≈ 1,7, QUELLES QUE SOIENT σ et τ (cf. E17).

Remarque importante : regrouper par OCTET BRUT (256 groupes) couvre d'un coup toutes les réductions qui sont
une fonction de l'octet (octet mod 29, mod 28, octet haut/bas, τ(octet)…), car la partition par octet est plus
fine que toute partition par f(octet). De même pour les quartets (chiffres hexadécimaux). Seules les réductions
qui changent l'alignement (rejet) demandent un flux à part.

Générateurs :
  - Python random.Random(graine) : randrange(29), randrange(28), int(random()·29), getrandbits(8) (octet brut),
    getrandbits(32) >> 24 (octet haut), getrandbits(32) mod 29 ;
  - numpy RandomState (MT19937 historique) : randint(0,29), randint(0,28), int(rand()·29), bytes() (octet brut) ;
  - numpy default_rng (PCG64) : integers(0,29), integers(0,28) ; torch.Generator : randint(0,29) ;
  - hachages MD5, SHA-1, SHA-256, SHA-512 : chaîne binaire h = H(h), chaîne hexadécimale h = H(hex(h)),
    compteur H(graine‖i) ; réductions : octet brut, quartet brut, rejet des octets ≥ 232 puis mod 29,
    chiffres en base 29 de chaque condensé, condensé entier mod 29 (une valeur par appel).
Graines entières : 3301, 1033, 2014, 1123, 761, 29, …, les 46 premiers < 200, des dates et horodatages.
Graines textuelles (hachages et random.seed(str)) : mots du LP, en majuscules et minuscules, le condensé
SHA-512 de la page 56 (en hexadécimal ASCII et en octets).

Pour chaque flux : décalages 0..63, modèles M1 et M2, clé qui redémarre à chaque section (statistique par
section et regroupée sur les 9 sections) ou qui court sur tout le livre (sections non résolues à la suite).
Le z de chaque cellule est calculé par rapport à un étalonnage sur le MÊME chiffré avec des clés uniformes
aléatoires de même alphabet (16, 28, 29, 256).

Témoins positifs (clair = Guerre et Paix en runes, σ, τ aléatoires, doublets autorisés 1 fois sur 151) :
  livre A : chaîne, clé random.Random(3301).randrange(29) courant sur tout le livre, décalage 17 ;
  livre B : sections 1-3 chaîne, SHA-256 chaîne("DIVINITY") octet mod 29, redémarrage, décalage 0 ;
            sections 4-6 additif, RandomState(1033).randint(0,29), décalage 3 ;
            sections 7-9 chaîne, MD5 compteur(condensé p56) quartet, décalage 40.
Témoin négatif : chaîne avec incréments uniformes (même longueur de sections).
Vérification d'un éventuel signal : il doit se reproduire sur les deux moitiés de la section.
"""
import datetime
import hashlib
import os
import random
import re
import time

import numpy as np

from lp import corpus as C
from lp.gematria import N

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFS = 64
rng = np.random.default_rng(31)
SECS = C.unsolved()
LENS = [len(s) for s in SECS]
TOTAL = sum(LENS)
NEED = TOTAL + OFFS + 8            # longueur de flux nécessaire
NS = len(SECS)

# ---------------------------------------------------------------- graines
P56 = open(os.path.join(C.PAGES, 'p56_an_end.txt'), encoding='utf-8').read()
P56_HEX = ''.join(re.findall(r'[0-9a-f]+', ''.join(l for l in P56.splitlines() if re.fullmatch(r'[0-9a-f⁘]+', l.strip()))))


def premiers(n):
    return [p for p in range(2, n) if all(p % q for q in range(2, int(p ** .5) + 1))]


def epoch(y, m, d):
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp())


INT_SEEDS = sorted(set([3301, 1033, 2014, 1123, 761, 29, 0, 1, 7, 13, 42, 3301 * 2, 33013301, 1033 * 3301,
                        2012, 2013, 107, 109, 167, 229, 1595, 3299, 3307, 4, 5, 2014 * 3301,
                        20120104, 20120105, 20130104, 20130105, 20140104, 20140105, 4012012, 4012013, 5012014,
                        1042012, 1042013, 1052014, 1012014, 20140101,
                        epoch(2012, 1, 4), epoch(2013, 1, 4), epoch(2014, 1, 4), epoch(2014, 1, 5)]
                       + premiers(200)))
MOTS = ['DIVINITY', 'FIRFUMFERENFE', 'CIRCUMFERENCE', 'INSTAR', 'PRIMUS', 'LIBER PRIMUS', 'LIBERPRIMUS', 'AN END',
        'PARABLE', 'WELCOME', 'KOAN', 'CICADA', 'CICADA 3301', 'CICADA3301', '3301', '1033', '2014', '1123', '761',
        'WISDOM', 'WARNING', 'A WARNING', 'EMERGE', 'INSTAR EMERGENCE', 'THE LOSS OF DIVINITY', 'LOSS OF DIVINITY',
        'SELF RELIANCE', 'LIBER AL', 'PILGRIM', 'TOTIENT', 'PRIMES', 'SACRED', 'THE PRIMES ARE SACRED',
        'ENLIGHTENMENT', 'CONSUMPTION', 'PRESERVATION', 'ADHERENCE', 'MOBIUS', 'INTUS', 'SHADOWS', 'CIRCUMFERENCES',
        'THE INSTAR', 'SOME WISDOM', 'A KOAN', 'AN INSTRUCTION', 'DIVINITY WITHIN', 'GOOD LUCK', 'HELLO']
STR_SEEDS = []
for w in MOTS:
    for v in (w, w.lower()):
        if v not in STR_SEEDS:
            STR_SEEDS.append(v)


# ---------------------------------------------------------------- générateurs
def py_flux(seed):
    """Variantes Python random.Random(graine) ; renvoie {nom: (flux, alphabet)}."""
    out = {}
    r = random.Random(seed); out['py.randrange29'] = (np.array([r.randrange(29) for _ in range(NEED)]), 29)
    r = random.Random(seed); out['py.randrange28'] = (np.array([r.randrange(28) for _ in range(NEED)]), 28)
    r = random.Random(seed); out['py.random*29'] = (np.array([int(r.random() * 29) for _ in range(NEED)]), 29)
    r = random.Random(seed); out['py.octet'] = (np.array([r.getrandbits(8) for _ in range(NEED)]), 256)
    out['py.octet%29'] = (out['py.octet'][0] % 29, 29)
    r = random.Random(seed); g = np.array([r.getrandbits(32) for _ in range(NEED)], dtype=np.uint64)
    out['py.octet_haut32'] = ((g >> 24).astype(np.int64), 256)
    out['py.u32mod29'] = ((g % 29).astype(np.int64), 29)
    return out


def np_flux(seed):
    out = {}
    s = seed % (2 ** 32)
    out['npMT.randint29'] = (np.random.RandomState(s).randint(0, 29, NEED), 29)
    out['npMT.randint28'] = (np.random.RandomState(s).randint(0, 28, NEED), 28)
    out['npMT.rand*29'] = ((np.random.RandomState(s).rand(NEED) * 29).astype(np.int64), 29)
    out['npMT.octet'] = (np.frombuffer(np.random.RandomState(s).bytes(NEED), dtype=np.uint8).astype(np.int64), 256)
    out['npMT.octet%29'] = (out['npMT.octet'][0] % 29, 29)
    out['npPCG.int29'] = (np.random.default_rng(seed).integers(0, 29, NEED), 29)
    out['npPCG.int28'] = (np.random.default_rng(seed).integers(0, 28, NEED), 28)
    try:
        import torch
        g = torch.Generator().manual_seed(seed)
        out['torch.randint29'] = (torch.randint(0, 29, (NEED,), generator=g).numpy().astype(np.int64), 29)
    except Exception:
        pass
    return out


HASHES = {'md5': hashlib.md5, 'sha1': hashlib.sha1, 'sha256': hashlib.sha256, 'sha512': hashlib.sha512}


def hash_digests(H, seed_bytes, mode, nbytes_min, ncalls_min=0):
    ds = []
    tot = 0
    if mode == 'chaine':
        h = H(seed_bytes).digest()
        while tot < nbytes_min or len(ds) < ncalls_min:
            ds.append(h); tot += len(h); h = H(h).digest()
    elif mode == 'chaine_hex':
        h = H(seed_bytes).hexdigest()
        while tot < nbytes_min or len(ds) < ncalls_min:
            b = bytes.fromhex(h); ds.append(b); tot += len(b); h = H(h.encode()).hexdigest()
    else:  # compteur
        i = 0
        while tot < nbytes_min or len(ds) < ncalls_min:
            b = H(seed_bytes + str(i).encode()).digest(); ds.append(b); tot += len(b); i += 1
    return ds


def base29(d):
    x = int.from_bytes(d, 'big')
    nd = int(len(d) * 8 / np.log2(29))   # chiffres « pleins » seulement
    out = []
    for _ in range(nd):
        x, r = divmod(x, 29); out.append(r)
    return out


def hash_flux(seed_bytes):
    out = {}
    for hn, H in HASHES.items():
        for mode in ('chaine', 'chaine_hex', 'compteur'):
            ds = hash_digests(H, seed_bytes, mode, int(NEED * 1.25) + 64)
            raw = np.frombuffer(b''.join(ds), dtype=np.uint8).astype(np.int64)
            out[f'{hn}.{mode}.octet'] = (raw[:NEED], 256)
            out[f'{hn}.{mode}.octet%29'] = (raw[:NEED] % 29, 29)   # cas particulier, plus puissant que 256 groupes
            nyb = np.empty(raw.size * 2, np.int64); nyb[0::2] = raw >> 4; nyb[1::2] = raw & 15
            out[f'{hn}.{mode}.quartet'] = (nyb[:NEED], 16)
            rej = raw[raw < 232] % 29
            out[f'{hn}.{mode}.rejet232'] = (rej[:NEED], 29)
            b29 = np.array([v for d in ds for v in base29(d)])
            if b29.size < NEED:
                ds2 = hash_digests(H, seed_bytes, mode, 0, ncalls_min=len(ds) * 2 + 400)
                b29 = np.array([v for d in ds2 for v in base29(d)])
            out[f'{hn}.{mode}.base29'] = (b29[:NEED], 29)
            ds3 = hash_digests(H, seed_bytes, mode, 0, ncalls_min=NEED)
            out[f'{hn}.{mode}.entier%29'] = (np.array([int.from_bytes(d, 'big') % 29 for d in ds3[:NEED]]), 29)
    return out


def tous_les_flux():
    """Générateur de (nom, flux, alphabet)."""
    for s in INT_SEEDS:
        for k, v in py_flux(s).items():
            yield f'{k}({s})', *v
        for k, v in np_flux(s).items():
            yield f'{k}({s})', *v
    for s in STR_SEEDS:
        for k, v in py_flux(s).items():
            yield f'{k}("{s}")', *v
    hseeds = [(f'"{s}"', s.encode()) for s in STR_SEEDS + [str(i) for i in (3301, 1033, 2014, 1123, 761, 29)]]
    hseeds += [('p56hex', P56_HEX.encode()), ('p56HEX', P56_HEX.upper().encode()), ('p56octets', bytes.fromhex(P56_HEX))]
    seen = set()
    for lab, b in hseeds:
        if b in seen:
            continue
        seen.add(b)
        for k, v in hash_flux(b).items():
            yield f'{k}({lab})', *v


# ---------------------------------------------------------------- détecteur
class Livre:
    """Prépare les séries M1/M2 d'un ensemble de sections (positions locales et globales)."""

    def __init__(self, sections):
        self.secs = [np.asarray(s) for s in sections]
        self.prep = {}
        starts = np.cumsum([0] + [s.size for s in self.secs])
        for model in ('M1', 'M2'):
            V, S, PL, PG = [], [], [], []
            for j, c in enumerate(self.secs):
                if model == 'M1':
                    v = c; valid = np.ones(c.size, bool); m = N
                else:
                    d = np.diff(c, prepend=c[0]) % N
                    v = (d - 1) % 28; valid = d != 0; valid[0] = False; m = 28
                pos = np.arange(c.size)[valid]
                V.append(v[valid]); S.append(np.full(pos.size, j)); PL.append(pos); PG.append(pos + starts[j])
            self.prep[model] = (np.concatenate(V), np.concatenate(S), np.concatenate(PL), np.concatenate(PG), m)

    def scan(self, K, A):
        """Renvoie {(model,'sec'): (OFFS,NS), (model,'pool'): (OFFS,), (model,'livre'): (OFFS,)} d'IoC regroupés."""
        res = {}
        o = np.arange(OFFS)[:, None]
        for model, (V, S, PL, PG, m) in self.prep.items():
            # redémarrage à chaque section
            Kr = K[o + PL[None, :]]
            flat = (((np.arange(OFFS)[:, None] * NS + S[None, :]) * A + Kr) * m + V[None, :]).ravel()
            cnt = np.bincount(flat, minlength=OFFS * NS * A * m).reshape(OFFS, NS, A, m)
            num = (cnt * (cnt - 1)).sum(axis=(2, 3))
            ng = cnt.sum(axis=3)
            den = (ng * (ng - 1)).sum(axis=2)
            res[(model, 'sec')] = m * num / np.maximum(den, 1)
            res[(model, 'pool')] = m * num.sum(1) / np.maximum(den.sum(1), 1)
            # clé courant sur tout le livre
            Kg = K[o + PG[None, :]]
            flat = ((np.arange(OFFS)[:, None] * A + Kg) * m + V[None, :]).ravel()
            cnt = np.bincount(flat, minlength=OFFS * A * m).reshape(OFFS, A, m)
            num = (cnt * (cnt - 1)).sum(axis=(1, 2))
            ng = cnt.sum(axis=2)
            den = (ng * (ng - 1)).sum(axis=1)
            res[(model, 'livre')] = m * num / np.maximum(den, 1)
        return res

    def etalonner(self, n=40):
        """Moyenne et écart-type de chaque cellule sous clés uniformes, par alphabet."""
        self.cal = {}
        for A in (16, 28, 29, 256):
            acc = {}
            for _ in range(n):
                r = self.scan(rng.integers(0, A, NEED), A)
                for k, v in r.items():
                    acc.setdefault(k, []).append(v)
            self.cal[A] = {k: (np.mean(np.array(v), axis=(0, 1)), np.std(np.array(v), axis=(0, 1)))
                           for k, v in acc.items()}

    def z(self, r, A):
        """z de chaque cellule ; renvoie liste de (z, model, mode, section, décalage) du meilleur par cellule-type."""
        out = []
        for (model, mode), v in r.items():
            mu, sd = self.cal[A][(model, mode)]
            zz = (v - mu) / sd
            k = np.unravel_index(int(np.argmax(zz)), zz.shape)
            out.append((float(zz[k]), model, mode, int(k[1]) if mode == 'sec' else -1, int(k[0]), float(v[k])))
        return out


def chiffrer(p, K, off, model, sigma, tau):
    k = K[off:off + p.size]
    if model == 'M1':
        return (sigma[p] + tau[k % tau.size]) % N
    s = 1 + (sigma[p] % 28 + tau[k % tau.size] % 28) % 28
    s[rng.random(s.size) < 1 / 151] = 0
    return np.cumsum(s) % N


def clair(n, words=[]):
    if not words:
        words.extend(C.reference_english_words())
    i = int(rng.integers(0, len(words) - n))
    return np.array([x for w in words[i:i + n] for x in w][:n])


def balayer(livre, flux_iter, label, garder=15):
    t0 = time.time()
    best = []
    nflux = 0
    for nom, K, A in flux_iter:
        nflux += 1
        for t in livre.z(livre.scan(K, A), A):
            best.append((t[0], nom, *t[1:]))
        if len(best) > 4000:
            best.sort(key=lambda x: -x[0]); best = best[:garder * 4]
    best.sort(key=lambda x: -x[0])
    print(f'  [{label}] {nflux} flux balayés en {time.time() - t0:.0f} s')
    return best[:garder], nflux


def fmt(b):
    z, nom, model, mode, sec, off, ioc = b
    where = f'section {SECS[sec].name}' if mode == 'sec' else ('9 sections regroupées' if mode == 'pool' else 'livre entier')
    return f'z = {z:6.2f}  IoC = {ioc:.3f}  {model} {mode:5s} décalage {off:2d}  {nom}  ({where})'


def verifier(secs_runes, b, tous, idx):
    """Vérification indépendante : la cellule doit ressortir sur CHAQUE moitié de la (des) section(s)."""
    z, nom, model, mode, sec, off, ioc = b
    K, A = tous[idx[nom]][1], tous[idx[nom]][2]
    js = [sec] if mode == 'sec' else list(range(NS))
    starts = np.cumsum([0] + LENS)
    h1, h2 = [], []
    for j in js:
        c = np.asarray(secs_runes[j]); L = c.size
        base = off if mode != 'livre' else starts[j] + off
        for (a, bnd), acc in (((0, L // 2), h1), ((L // 2, L), h2)):
            cc = c[a:bnd]
            if model == 'M1':
                v = cc; valid = np.ones(cc.size, bool); m = N
            else:
                d = np.diff(cc, prepend=cc[0]) % N; v = (d - 1) % 28; valid = d != 0; valid[0] = False; m = 28
            pos = np.arange(cc.size)[valid] + a + base
            acc.append((K[pos], v[valid], m, j))
    def gioc(acc, Kfun):
        num = den = 0
        for Kk, v, m, j in acc:
            Kk = Kfun(Kk)
            cnt = np.zeros((A, m)); np.add.at(cnt, (Kk, v), 1)
            num += (cnt * (cnt - 1)).sum(); ng = cnt.sum(1); den += (ng * (ng - 1)).sum()
        return m * num / max(den, 1)
    res = []
    for acc in (h1, h2):
        obs = gioc(acc, lambda k: k)
        nul = np.array([gioc(acc, lambda k: rng.integers(0, A, k.size)) for _ in range(200)])
        res.append((obs, (obs - nul.mean()) / nul.std(), float((nul >= obs).mean())))
    ok = all(r[1] > 3 for r in res)
    print(f'    z = {z:.2f} {nom} {model} {mode} déc. {off} : moitié 1 IoC = {res[0][0]:.3f} (z {res[0][1]:+.1f}), '
          f'moitié 2 IoC = {res[1][0]:.3f} (z {res[1][1]:+.1f}) → {"REPRODUIT" if ok else "non reproduit"}')
    return ok


def main():
    t0 = time.time()
    print(f'E31 — flux pseudo-aléatoires. {NS} sections, {TOTAL} runes ; condensé page 56 = {P56_HEX[:24]}… ({len(P56_HEX)} hex)')
    tous = [(n, np.asarray(K, dtype=np.int16), A) for n, K, A in tous_les_flux()]
    assert all(K.size >= NEED for _, K, _ in tous)
    print(f'{len(tous)} flux générés ({len(INT_SEEDS)} graines entières, {len(STR_SEEDS)} graines textuelles) '
          f'[{time.time() - t0:.0f} s]')
    idx = {n: i for i, (n, _, _) in enumerate(tous)}
    nb_tests = len(tous) * 2 * OFFS * (NS + 2)
    print(f'Nombre de cellules testées ≈ {nb_tests:,} (flux × 2 modèles × {OFFS} décalages × (9 sections + regroupé + livre))')

    # ------------------------------------------------ témoins
    sig = lambda: (rng.permutation(N), rng.permutation(N))
    sous = [tous[i] for i in rng.choice(len(tous), 500, replace=False)]

    print('\n== Témoin positif A : chaîne, clé random.Random(3301).randrange(29) sur tout le livre, décalage 17')
    nomA = 'py.randrange29(3301)'
    KA = tous[idx[nomA]][1]
    p = clair(TOTAL); s_, t_ = sig()
    cA = chiffrer(p, KA, 17, 'M2', s_, t_)
    secA = np.split(cA, np.cumsum(LENS)[:-1])
    LA = Livre(secA); LA.etalonner()
    bA, _ = balayer(LA, sous + [tous[idx[nomA]]], 'témoin A (500 flux au hasard + le bon)')
    for b in bA[:5]:
        print('   ', fmt(b))

    print('  vérification par moitiés du meilleur :')
    verifier(secA, bA[0], tous, idx)

    print('\n== Témoin positif B : redémarrage à chaque section, trois générateurs')
    plan = [('sha256.chaine.octet("DIVINITY")', 0, 'M2', 29),      # τ(octet mod 29)
            ('npMT.randint29(1033)', 3, 'M1', 29),
            ('md5.compteur.quartet(p56hex)', 40, 'M2', 16)]
    secB = []
    for j, L in enumerate(LENS):
        nom, off, model, a = plan[j // 3]
        K = tous[idx[nom]][1]
        Kred = K % 29 if a == 29 and nom.endswith('octet("DIVINITY")') else K
        s_, t_ = sig()
        secB.append(chiffrer(clair(L), Kred, off, model, s_, t_))
    LB = Livre(secB); LB.etalonner()
    plan_aff = plan + [('sha256.chaine.octet%29("DIVINITY")', 0, 'M2', 29)]
    plantes = [tous[idx[n]] for n, *_ in plan_aff]
    bB, _ = balayer(LB, sous + plantes, 'témoin B (500 flux au hasard + les 3 bons)')
    for nom, off, model, _ in plan_aff:
        zsec = (LB.scan(*tous[idx[nom]][1:])[(model, 'sec')][off] - LB.cal[tous[idx[nom]][2]][(model, 'sec')][0]) / \
            LB.cal[tous[idx[nom]][2]][(model, 'sec')][1]
        print(f'    {nom} au décalage {off} ({model}) : z par section = ' + ' '.join(f'{x:.1f}' for x in zsec))
    for b in bB[:6]:
        print('   ', fmt(b))

    print('  vérification par moitiés des 3 meilleurs :')
    for b in bB[:3]:
        verifier(secB, b, tous, idx)

    print('\n== Témoin négatif : chaîne à incréments uniformes')
    secN = []
    for L in LENS:
        s = rng.integers(1, 29, L); s[rng.random(L) < 1 / 151] = 0
        secN.append(np.cumsum(s) % N)
    LN = Livre(secN); LN.etalonner()
    bN, nN = balayer(LN, sous, 'témoin négatif (500 flux)')
    for b in bN[:3]:
        print('   ', fmt(b))
    print('  vérification par moitiés des 3 meilleurs du bruit :')
    for b in bN[:3]:
        verifier(secN, b, tous, idx)
    print(f'  z max sur bruit : {bN[0][0]:.2f} pour {nN} flux (≈ {nN * 2 * OFFS * (NS + 2):,} cellules) ; '
          f'pour {len(tous)} flux on attend un maximum de bruit vers 5,5-6 (queue un peu plus lourde que la gaussienne).')
    print(f'  [{time.time() - t0:.0f} s]', flush=True)

    # ------------------------------------------------ vrai livre
    print('\n== Liber Primus (12 956 runes non résolues), tous les flux')
    LP = Livre([s.runes for s in SECS]); LP.etalonner()
    bLP, nLP = balayer(LP, tous, 'Liber Primus', garder=25)
    for b in bLP[:20]:
        print('   ', fmt(b))
    seuil = 6.5
    print(f'\n  Seuil de signal : z > {seuil} (le maximum sur bruit pur est ≈ {bN[0][0]:.1f} pour {nN} flux ;'
          f' une cellule réelle donne z de l\'ordre de 15 à 60, cf. témoins).')
    cand = [b for b in bLP if b[0] > seuil]
    print(f'  Candidats au-dessus du seuil : {len(cand)}')

    # ------------------------------------------------ vérification indépendante (moitiés)
    print('\n== Vérification par moitiés des 8 meilleures cellules (z de chaque moitié contre 200 clés aléatoires de même alphabet ; reproduit si z > 3 sur les deux)')
    for b in bLP[:8]:
        verifier([sec.runes for sec in SECS], b, tous, idx)
    print(f'\nDurée totale : {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
