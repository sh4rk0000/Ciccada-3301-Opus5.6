"""E72 — Clé-texte ADDITIVE avec RETIRAGE sur collision (piste ouverte d'E59), combinaison standard de Cicada.

Modèle (RETSAM3301, §33) : c_i = p_i + k_j (mod 29) ; si c_i = c_{i−1}, la lettre de clé est retirée (≈ 81 % du
temps) : j avance d'une lettre de plus. Cela reproduit le déficit de doublets (86 au lieu de 447). Avec une clé-texte,
la clé saute une lettre ≈ 2,8 % du temps, en avant seulement. E59 : aucun détecteur à coïncidences ne le voit, parce
que la combinaison (σ, τ) est inconnue et que les sauts noient le signal.

Ici on suppose la combinaison de Cicada dans les pages résolues (Gematria Primus, addition ou soustraction mod 29,
éventuellement avec Atbash). Alors le clair se calcule directement, et chaque lettre alignée rapporte ≈ 0,3 nat de
vraisemblance anglaise (unigrammes) : ≈ 3 000 nats sur le livre, contre un bruit négatif.
Combinaisons (clair p en fonction de c et de la lettre de clé k) :
  c−k   p = c − k (Vigenère de Cicada)      k−c   p = k − c      c+k   p = c + k
  A(c−k), A(k−c), A(c+k) : les mêmes suivies d'Atbash (p → 28 − p)
Détecteur : fenêtres de W = 48 runes dans l'ordre du livre ; pour chaque fenêtre et chaque décalage o de la clé,
score S_w(o) = Σ log P_anglais(p_i) + log 29 ; programmation dynamique sur les fenêtres, o avançant de 0 à D = 6 par
fenêtre (les retirages ; reculs de 1-2 permis pour les différences d'édition), saut libre permis à chaque frontière de section (pénalité log L). Score = meilleur chemin.
Usage : python3 -m experiences.e72_additif_retirage temoins | corpus [NPROC] | gutenberg DEBUT FIN [NPROC]
"""
import os
import re
import sys
import time
from multiprocessing import Pool

import numpy as np

import experiences.e52_cle_continue_sections as E52
import experiences.e43_cle_livre_tolerante as E
from experiences.e17_cle_livre_regroupee import CACHE, HERE, fetch
from experiences.e43_cle_livre_tolerante import translits
from experiences.e49_balayage_tolerant import corpus_files, clean

N = 29
W, D = 48, 6
OUT = os.path.join(HERE, 'resultats', 'e72_additif_retirage.tsv')
COMBOS = ['c-k', 'k-c', 'c+k', 'A(c-k)', 'A(k-c)', 'A(c+k)']
C = np.concatenate([E52.SECS[n] for n in E52.ORDRE]).astype(np.int64)
NTOT = C.size
DEBUTS = set(E52.STARTS.values())
RNG = np.random.default_rng(72)


def tables():
    f = np.bincount(E.plaintext(300_000), minlength=N).astype(float) + 1
    T = np.log(f / f.sum()) + np.log(N)                       # gain par lettre vs uniforme
    a, k = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    ps = [(a - k) % N, (k - a) % N, (a + k) % N]
    ps += [(N - 1 - p) % N for p in ps]
    return np.stack([T[p] for p in ps], axis=-1).astype(np.float32)   # R[c, k, combo]


R = tables()


def fenetres(c_len=NTOT):
    bornes = sorted(DEBUTS) + [c_len]
    out = []
    for a, b in zip(bornes[:-1], bornes[1:]):
        cuts = list(range(a, b, W))
        if len(cuts) > 1 and b - cuts[-1] < W // 2:
            cuts.pop()
        for j, x in enumerate(cuts):
            out.append((x, cuts[j + 1] if j + 1 < len(cuts) else b, j == 0))
    return out


FEN = fenetres()


R8 = np.ascontiguousarray(np.round(R * 4).transpose(0, 2, 1)).astype(np.int8)   # [c, combo, k], quart de nat


def detecte(c, key):
    """Meilleur chemin (par combinaison) pour le chiffré c (ordre du livre) et la clé `key` (entiers < 29).
    Scores entiers au quart de nat (int8 → int16 par fenêtre) : ≈ 3× plus rapide qu'en float32, erreur ≤ 0,125 nat/lettre."""
    key = np.asarray(key, dtype=np.intp)
    Lr = key.size - NTOT - 8 * D * len(FEN) // 10 - 50
    if Lr < 100:
        return None
    pen = np.float32(np.log(Lr))
    nc = len(COMBOS)
    V = None
    S = np.empty((nc, Lr), np.int16)
    for a, b, debut in FEN:
        S.fill(0)
        for i in range(a, b):
            r = R8[c[i]]
            kk = key[i:i + Lr]
            for j in range(nc):
                S[j] += r[j].take(kk)
        Sf = S.astype(np.float32) / 4
        if V is None:
            V = Sf
            continue
        best = V.copy()
        for d in range(1, D + 1):
            np.maximum(best[:, d:], V[:, :-d], out=best[:, d:])
        for d in (1, 2):   # petits reculs : lettres absentes de NOTRE édition (pénalité 3 nats)
            np.maximum(best[:, :-d], V[:, d:] - 3, out=best[:, :-d])
        if debut:
            np.maximum(best, V.max(axis=1, keepdims=True) - pen, out=best)
        V = Sf + best
    return V.max(axis=1), V.argmax(axis=1)


def faux(key_stream, combo, retirage=0.81):
    """Faux LP : clair anglais, clé = key_stream depuis un départ aléatoire, retirage sur collision."""
    p = E.plaintext(NTOT)
    j = int(RNG.integers(1000, key_stream.size - 2 * NTOT))
    j0 = j
    c = np.zeros(NTOT, np.int64)
    inv = {'c-k': lambda p, k: (p + k) % N, 'k-c': lambda p, k: (k - p) % N, 'c+k': lambda p, k: (p - k) % N}
    base = combo.strip('A()')
    for i in range(NTOT):
        pp = (N - 1 - p[i]) if combo.startswith('A') else p[i]
        while True:
            x = inv[base](pp, int(key_stream[j]))
            j += 1
            if i and x == c[i - 1] and RNG.random() < retirage:
                continue
            break
        c[i] = x
    return c, j0


def temoins():
    t0 = time.time()
    k = translits(fetch(2944))['LP']
    autre = translits(fetch(10))['LP'][:400_000]
    k = k[:400_000]
    print(f'clé pg2944 : {k.size} lettres (tronquée) ; fenêtres {len(FEN)}', flush=True)
    for combo in (() if os.environ.get('E72_SANS_LP') else ('c-k', 'A(k-c)')):
        c, j0 = faux(k, combo)
        nd = int((c[1:] == c[:-1]).sum())
        sc, arg = detecte(c, k)
        print(f'[{time.time() - t0:5.0f}s] témoin {combo:7s} départ {j0} doublets {nd} | ' +
              ' '.join(f'{n} {s:8.1f}' for n, s in zip(COMBOS, sc)), flush=True)
        sc, _ = detecte(c, autre)
        print(f'[{time.time() - t0:5.0f}s]   même faux, mauvaise clé (pg10) | ' +
              ' '.join(f'{n} {s:8.1f}' for n, s in zip(COMBOS, sc)), flush=True)
    from experiences.e69_variantes_edition import transforme
    brut = fetch(2944)
    for var in ('mots-0.02', 'omis-0.02', 'moderne'):
        kv = translits(transforme(brut, var))['LP'][:400_000]
        c, j0 = faux(kv, 'c-k')
        sc, _ = detecte(c, k)
        print(f'[{time.time() - t0:5.0f}s] témoin édition {var:9s} (clé de Cicada transformée, détection avec la nôtre) | ' +
              ' '.join(f'{n} {s:8.1f}' for n, s in zip(COMBOS, sc)), flush=True)
    if os.environ.get('E72_SANS_LP'):
        return
    for nom, kk in (('pg2944', k), ('pg10', autre)):
        sc, _ = detecte(C, kk)
        print(f'[{time.time() - t0:5.0f}s] LIBER PRIMUS, clé {nom} | ' +
              ' '.join(f'{n} {s:8.1f}' for n, s in zip(COMBOS, sc)), flush=True)


MORCEAU = 1_500_000


def scores(t):
    if len(re.findall('[A-Za-z]', t)) < NTOT + 5000:
        return None
    tr = translits(t)
    parts = []
    for x in ('LP', 'LATIN26'):
        k = tr[x]
        best = np.full(len(COMBOS), -np.inf)
        for a0 in range(0, max(1, k.size - NTOT - 2000), MORCEAU - NTOT - 2000):
            r = detecte(C, k[a0:a0 + MORCEAU])
            if r is not None:
                best = np.maximum(best, r[0])
        parts.append(f'{x}: ' + ' '.join(f'{s:.0f}' for s in best))
    return ' | '.join(parts)


def teste(path):
    r = scores(clean(open(path, encoding='utf-8', errors='ignore').read()))
    return f'{os.path.relpath(path, CACHE)}\t{r}\n' if r else None


OUT_G = os.path.join(HERE, 'resultats', 'e72_gutenberg.tsv')


def teste_g(args):
    rang, gid, title, txt = args
    r = scores(txt)
    return f'{rang}\t{gid}\t{title}\t{r or "clé trop courte"}\n'


def gutenberg(debut, fin, nproc):
    """Catalogue Gutenberg prioritaire d'E56/E62 (même ordre), rangs [debut, fin), reprise par numéro."""
    import threading
    from experiences.e62_pipeline_unifie import catalogue, telecharge
    fait = set()
    if os.path.exists(OUT_G):
        fait = {l.split('\t')[1] for l in open(OUT_G, encoding='utf-8') if l.count('\t') > 2}
    todo = [(debut + i, g, ti.replace('\t', ' ').replace('\n', ' ')) for i, (_, g, ti) in enumerate(catalogue()[debut:fin])
            if str(g) not in fait]
    print(f'E72 Gutenberg [{debut}, {fin}) : {len(todo)} livres', flush=True)
    sem = threading.BoundedSemaphore(2 * nproc)
    fh = open(OUT_G, 'a', encoding='utf-8')
    t0 = time.time()

    def gen():
        for rang, g, ti in todo:
            sem.acquire()
            txt = telecharge(g)
            if not txt:
                fh.write(f'{rang}\t{g}\t{ti}\téchec téléchargement\n')
                fh.flush()
                sem.release()
                continue
            yield rang, g, ti, clean(txt)

    n = 0
    with Pool(nproc) as pool:
        for ligne in pool.imap_unordered(teste_g, gen()):
            sem.release()
            fh.write(ligne)
            fh.flush()
            n += 1
            if n % 25 == 0:
                print(f'{n} livres, {time.time() - t0:.0f} s', flush=True)
    print(f'fini : {n} livres, {time.time() - t0:.0f} s', flush=True)


def corpus(nproc):
    fait = set()
    if os.path.exists(OUT):
        fait = {l.split('\t')[0] for l in open(OUT, encoding='utf-8') if not l.startswith('#')}
    fs = [p for p in corpus_files() if os.path.relpath(p, CACHE) not in fait]
    t0 = time.time()
    with open(OUT, 'a', encoding='utf-8') as fh, Pool(nproc) as pool:
        fh.write(f'# E72 : {len(fs)} fichiers restants ; scores par combinaison {" ".join(COMBOS)}\n')
        for r in pool.imap_unordered(teste, fs):
            if r:
                fh.write(r)
                fh.flush()
        fh.write(f'# fini en {time.time() - t0:.0f} s\n')


if __name__ == '__main__':
    if sys.argv[1] == 'temoins':
        temoins()
    elif sys.argv[1] == 'gutenberg':
        gutenberg(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    else:
        corpus(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
