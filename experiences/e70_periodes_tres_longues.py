"""E70 — Clé courte répétée en boucle, période 2 000 < P ≤ 12 000 (poème, court texte, bloc de clé réutilisé).

E12 a exclu les périodes P ≤ 2 000. Un texte court (poème, prière, court essai) lu en boucle donne une période de
quelques milliers de runes, non couverte. Les 1 453 textes « trop courts » d'E63 sont de ce type.

Test (indépendant du texte, de σ et de τ) : si la clé a la période P, deux positions distantes de P ont la même
lettre de clé, donc
  M1 additif   c_i − c_{i+P} = σ(p_i) − σ(p_{i+P}) : coïncidence c_i = c_{i+P} ssi p_i = p_{i+P} ;
  M2 chaîne    u = Δc − 1 : u_i = u_{i+P} ssi p_i = p_{i+P}.
Taux de coïncidence attendu ≈ IoC de l'anglais en runes (≈ 0,06) contre Σ f² global (≈ 1/29) sinon. z exact sous
l'hypothèse nulle binomiale avec p0 = Σ f² de la suite testée. Le livre est pris dans l'ordre des sections
(clé continue d'une section à l'autre) ; les paires qui touchent une frontière de section en M2 sont retirées.
Témoins positifs : faux LP en chaîne (σ, τ aléatoires, doublets 1/151) dont la clé est un extrait de texte bouclé
de période 3 000, 6 000, 9 000 et 11 000 ; témoin négatif : bruit en chaîne.
"""
import sys
import time

import numpy as np

import experiences.e52_cle_continue_sections as E52
from experiences.e17_cle_livre_regroupee import fetch
from experiences.e43_cle_livre_tolerante import translits
from lp import corpus as C
from lp.gematria import N

T0 = time.time()
RNG = np.random.default_rng(70)
PMIN, PMAX = 1, 12000


def livre():
    secs = [np.array(C.load(s).runes, dtype=np.int64) for s in C.UNSOLVED]
    c = np.concatenate(secs)
    bord = np.zeros(c.size, dtype=bool)
    pos = 0
    for s in secs:
        bord[pos] = True
        pos += s.size
    return c, bord


def scan(c, bord):
    """z pour chaque P, modèles M1 (c) et M2 (u)."""
    u = (c[1:] - c[:-1] - 1) % N
    ub = bord[1:]                     # u_i mal défini si la rune i+1 commence une section
    out = {}
    for nom, x, bad in (('M1', c, np.zeros(c.size, bool)), ('M2', u, ub)):
        f = np.bincount(x, minlength=N) / x.size
        p0 = float((f ** 2).sum())
        zs = np.full(PMAX + 1, np.nan)
        for P in range(PMIN, min(PMAX, x.size - 200) + 1):
            ok = ~(bad[:-P] | bad[P:])
            n = int(ok.sum())
            k = int(((x[:-P] == x[P:]) & ok).sum())
            zs[P] = (k - n * p0) / np.sqrt(n * p0 * (1 - p0))
        out[nom] = zs
    return out


def faux_boucle(stream, P):
    o = int(RNG.integers(0, stream.size - P))
    bloc = stream[o:o + P]
    key = np.resize(bloc, E52.NTOT)
    p = E52.E.plaintext(E52.NTOT)
    c = E52.chiffre(p, key)
    return c


def bilan(nom, out, Pvrai=None):
    for m, zs in out.items():
        big = np.nanargmax(zs[2001:]) + 2001
        txt = f'{nom} {m} : z max (P > 2000) {zs[big]:.2f} à P = {big}'
        if Pvrai:
            txt += f' ; z au vrai P {zs[Pvrai]:.2f}'
        lo = np.nanargmax(zs[:2001])
        txt += f' ; z max (P ≤ 2000) {zs[lo]:.2f} à P = {lo}'
        print(f'[{time.time() - T0:5.0f}s] ' + txt, flush=True)


def main():
    c_lp, bord = livre()
    assert c_lp.size == E52.NTOT, (c_lp.size, E52.NTOT)
    if 'temoins' in sys.argv or len(sys.argv) == 1:
        k = translits(fetch(2944))['LP']
        for P in (3000, 6000, 9000, 11000):
            bilan(f'témoin P={P}', scan(faux_boucle(k, P), bord), P)
        for r in range(3):
            s = RNG.integers(1, N, E52.NTOT)
            s[RNG.random(E52.NTOT) < 1 / 151] = 0
            bilan(f'bruit {r}', scan(np.cumsum(s) % N, bord))
    out = scan(c_lp, bord)
    bilan('LIBER PRIMUS', out)
    for m, zs in out.items():
        top = np.argsort(np.nan_to_num(zs, nan=-9))[::-1][:8]
        print(f'  {m} meilleurs P :', ', '.join(f'{P} ({zs[P]:.2f})' for P in top), flush=True)


if __name__ == '__main__':
    main()
