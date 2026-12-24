"""E58 — Les notes insérées dans le texte-clé ([Footnote …], [Illustration …], [Sidenote …]) cassent-elles le détecteur ?

Pourquoi. Le détecteur continu tolérant d'E52 tolère ≈ 0,2 % d'insertions/suppressions et des sauts ≤ 64 lettres à
l'intérieur d'une section (≤ 128 aux frontières). Or 122 des 286 livres d'E55 contiennent des notes, illustrations ou
manchettes insérées en ligne par Gutenberg, souvent longues de plusieurs centaines de lettres. Si le chiffreur a tapé la
clé depuis un livre imprimé, il a sauté ces notes (ou elles étaient ailleurs) : le texte testé contient alors des blocs
que la vraie clé n'a pas. Les balayages E53, E55, E56 donnent la version BRUTE au détecteur.

Témoin (avant tout regard au LP) : pour des livres riches en notes, clé du chiffreur = texte NETTOYÉ (notes retirées),
0,2 % d'erreurs, faux LP découpé comme le vrai (générateur d'E52). On mesure z_AB et z_S max quand le détecteur reçoit
(a) le texte nettoyé (référence) et (b) le texte brut (situation des balayages). Si (b) perd beaucoup de puissance, les
balayages doivent être refaits avec la variante nettoyée pour les livres à notes.
  python3 -m experiences.e58_notes_inserees temoin > resultats/e58_notes_inserees_temoin.txt
"""
import os
import re
import sys
import time

import numpy as np

import experiences.e52_cle_continue_sections as E52
from experiences.e43_cle_livre_tolerante import translits, Cle

NOTE = re.compile(r'\[(?:Footnote|Illustration|Sidenote|Transcriber|Note)[^\]]*\]', re.S | re.I)
DOSSIER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sources', 'textes', 'e55')


def nettoie(txt):
    return NOTE.sub(' ', txt)


def part_notes(txt):
    return sum(len(m) for m in NOTE.findall(txt)) / max(1, len(txt))


def resume(res):
    if not res:
        return 'clé trop courte'
    zab = max(d['zab'] for d in res)
    zs = max(z for d in res for z, _, _ in d['zs'].values())
    return f'zAB {zab:.2f} zS {zs:.2f}'


def temoin():
    livres = ['pg67116.txt', 'pg65478.txt', 'pg14596.txt', 'pg34125.txt', 'pg12956.txt', 'pg21533.txt']
    LP_secs = None
    print('E58 témoin : clé du chiffreur = texte nettoyé, 0,2 % d\'erreurs ; détecteur sur nettoyé vs brut', flush=True)
    t0 = time.time()
    for f in livres:
        brut = open(os.path.join(DOSSIER, f), encoding='utf-8', errors='ignore').read()
        net = nettoie(brut)
        kb, kn = translits(brut)['LP'], translits(net)['LP']
        for essai in range(3):
            secs, _ = E52.faux_lp(kn, 0.002)
            rn = resume(E52.analyse(secs, Cle(kn), saut=False))
            rb = resume(E52.analyse(secs, Cle(kb), saut=False))
            print(f'{f}\tnotes {part_notes(brut):.3f}\tessai {essai}\tnettoyé: {rn}\tbrut: {rb}\t[{time.time() - t0:.0f} s]',
                  flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'temoin':
        temoin()
