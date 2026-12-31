"""E68 — Les octets des fichiers du Liber Primus comme flux de clé.

Hypothèse : la clé des pages non résolues est lue dans les OCTETS d'un fichier de Cicada (les images
JPG des pages elles-mêmes, par exemple), réduits mod 29, et appliquée comme dans les pages résolues :
décalage de l'indice de la Gematria Primus.

Flux de clé testés pour chaque fichier :
  - octets mod 29 ;
  - demi-octets (chiffres hexadécimaux, poids fort puis poids faible), valeurs 0..15.
Modèles de chiffrement (x = suite chiffrée, k = clé au décalage o) :
  - x = runes de la section, ou x = différences d_i = c_i − c_{i−1} (modèle en chaîne c_i = c_{i−1} + p_i + k_i) ;
  - clair = x − k, k − x ou x + k (mod 29).
Statistique : log-vraisemblance unigramme anglaise (runes, corpus de référence de relikd) des N premières
runes déchiffrées, pour TOUS les décalages o du fichier à la fois (corrélation par FFT, une par valeur
de clé). z = (score − moyenne) / écart-type sur les décalages. Témoin positif : un clair résolu chiffré
avec un flux de fichier à un décalage tiré au hasard ; témoin négatif : flux d'octets mélangés.

Limite : les images de la transcription de relikd ne sont peut-être pas les fichiers d'origine octet pour
octet (réenregistrement possible) ; le MP3 « 761 » n'est pas disponible localement.
"""
import glob
import os
import sys
import time

import numpy as np
from scipy import fft as sfft

from lp import corpus as C
from lp.gematria import INDEX, N

T0 = time.time()
NMAX = 400
OUT = os.path.join('resultats', 'e68_octets_fichiers.tsv')
rng = np.random.default_rng(68)


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def poids():
    txt = open(os.path.join(C.ROOT, 'data', 'baseline-rune-stream.txt'), encoding='utf-8').read()
    cnt = np.zeros(N)
    for ch in txt:
        i = INDEX.get(ch)
        if i is not None:
            cnt[i] += 1
    p = (cnt + 1) / (cnt.sum() + N)
    lp = np.log(p)
    return lp - lp.mean()


W = poids()


def suites(runes):
    c = np.array(runes[:NMAX + 1], dtype=np.int64)
    return {'c': c[:NMAX], 'd': (c[1:] - c[:-1]) % N}


OPS = {'x-k': lambda x, r: (x - r) % N, 'k-x': lambda x, r: (r - x) % N, 'x+k': lambda x, r: (x + r) % N}


def flux(path):
    b = np.frombuffer(open(path, 'rb').read(), dtype=np.uint8).astype(np.int64)
    nib = np.empty(2 * len(b), dtype=np.int64)
    nib[0::2] = b >> 4
    nib[1::2] = b & 15
    return {'octet%29': b % N, 'hexa': nib}


def balaye(K, cibles):
    """K : flux de clé (valeurs 0..28). cibles : liste de (nom, x). Renvoie, pour chaque cible et chaque
    opération, (z max, décalage)."""
    L = len(K)
    M = sfft.next_fast_len(L + NMAX, real=True)
    vals = np.unique(K)
    FI = {r: sfft.rfft((K == r).astype(np.float32), M) for r in vals}
    res = {}
    for nom, x in cibles:
        n = len(x)
        nval = L - n + 1
        if nval < 100:
            continue
        for op, f in OPS.items():
            acc = None
            for r in vals:
                wr = np.zeros(M, dtype=np.float32)
                wr[:n] = W[f(x, r)]
                t = FI[r] * np.conj(sfft.rfft(wr))
                acc = t if acc is None else acc + t
            s = sfft.irfft(acc, M)[:nval]
            z = (s - s.mean()) / s.std()
            o = int(np.argmax(z))
            res[(nom, op)] = (float(z[o]), o)
    return res


def temoins():
    """Témoin positif (clair résolu chiffré avec un flux d'image) et négatif (octets mélangés)."""
    plain = []
    for name in C.SOLVED:
        plain += C.load_plain(name).runes if hasattr(C, 'load_plain') else []
    plain = np.array(plain[:NMAX + 1], dtype=np.int64)
    f = sorted(glob.glob(os.path.join(C.PAGES, '*.jpg')))[0]
    K = flux(f)['octet%29']
    o = int(rng.integers(0, len(K) - NMAX - 2))
    k = K[o:o + NMAX + 1]
    c_add = (plain + k) % N                       # x − k
    c_chain = np.cumsum((plain + k) % N) % N      # chaîne : d = p + k
    cib = [('pos_add', c_add[:NMAX]), ('pos_chain', ((c_chain[1:] - c_chain[:-1]) % N)[:NMAX])]
    r = balaye(K, cib)
    log('témoin positif, décalage vrai', o, '->', {k2: v for k2, v in r.items() if k2[1] == 'x-k'})
    Kneg = rng.permutation(K)
    sec = [(s, suites(C.load(s).runes)['c']) for s in C.UNSOLVED[:3]]
    rn = balaye(Kneg, sec)
    log('témoin négatif (octets mélangés), z max :', round(max(v[0] for v in rn.values()), 2))


def fichiers():
    fs = sorted(glob.glob(os.path.join(C.PAGES, '*.jpg')))
    fs += sorted(glob.glob(os.path.join(C.ROOT, 'img', '*')))
    return fs


def main():
    if 'temoins' in sys.argv:
        temoins()
        return
    cibles = []
    for s in C.UNSOLVED:
        for kind, x in suites(C.load(s).runes).items():
            cibles.append((f'{s}/{kind}', x))
    deja = set()
    if os.path.exists(OUT):
        deja = {l.split('\t')[0] for l in open(OUT, encoding='utf-8')}
    with open(OUT, 'a', encoding='utf-8') as out:
        for f in fichiers():
            nomf = os.path.relpath(f, C.ROOT)
            if nomf in deja:
                continue
            for nomflux, K in flux(f).items():
                r = balaye(K, cibles)
                best = max(r.items(), key=lambda kv: kv[1][0])
                for (cible, op), (z, o) in sorted(r.items()):
                    out.write(f'{nomf}\t{nomflux}\t{cible}\t{op}\t{z:.2f}\t{o}\n')
                out.flush()
                log(nomf, nomflux, 'meilleur', best[0], round(best[1][0], 2), 'décalage', best[1][1])


if __name__ == '__main__':
    main()
