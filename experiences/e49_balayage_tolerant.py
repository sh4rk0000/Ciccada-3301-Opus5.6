"""E49 — Balayage des 477 textes locaux avec le détecteur de clé-livre TOLÉRANT d'E43.

E43 a construit un détecteur robuste aux petites différences d'édition (insertions/suppressions ≈ 0,2 %) et de
translittération, validé par témoins (le détecteur rigide d'E17 en rate 15 sur 16). E43 ne l'a appliqué qu'à 5 livres.
Ici : tous les textes de sources/textes (Gutenberg déjà téléchargés, 89 textes hors Gutenberg d'E37, langues d'E41,
Liber AL, messages de Cicada), sur les 4 sections assez longues pour la coupe en deux moitiés (p8-14, p15-22, p33-39,
p40-53 ; ≤ 1 800 runes chacune), translittérations LP et LATIN26, seuil z_AB ≥ 5,5 fixé d'avance par E43.
Usage (en parallèle) : python3 -m experiences.e49_balayage_tolerant PART NPARTS
"""
import os
import re
import sys
import time

import numpy as np

from lp import corpus as C
from experiences.e17_cle_livre_regroupee import CACHE, HERE
from experiences.e43_cle_livre_tolerante import detect, translits, Cle, T_AB

SECTIONS = ['p8-14', 'p15-22', 'p33-39', 'p40-53']
TRS = ('LP', 'LATIN26')


def corpus_files():
    out = []
    for root, _, files in os.walk(CACHE):
        for f in files:
            if f.endswith(('.txt', '.md')) and not f.startswith('g25_') and f != 'pg_catalog.csv':
                out.append(os.path.join(root, f))
    return sorted(out)


def clean(txt):
    m1 = re.search(r'\*\*\* ?START OF.*?\*\*\*', txt)
    m2 = re.search(r'\*\*\* ?END OF', txt)
    return txt[m1.end() if m1 else 0: m2.start() if m2 else len(txt)]


def main():
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    files = corpus_files()[part::nparts]
    secs = {s.name: np.asarray(s.runes) for s in C.unsolved() if s.name in SECTIONS}
    out = os.path.join(HERE, 'resultats', f'e49_balayage_tolerant_part{part}.txt')
    t0 = time.time()
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write(f'E49 partie {part}/{nparts} : {len(files)} textes, sections {SECTIONS}, translittérations {TRS}, '
                 f'seuil z_AB ≥ {T_AB}\n')
        for i, path in enumerate(files):
            txt = clean(open(path, encoding='utf-8', errors='ignore').read())
            tr = translits(txt)
            name = os.path.relpath(path, CACHE)
            best = []
            for t in TRS:
                k = tr[t]
                if k.size < 4200:  # il faut au moins ~2 × 1 800 runes de clé pour balayer une section
                    continue
                cle = Cle(k)
                for s, c in secs.items():
                    cands = detect(c, cle)
                    if cands:
                        z = cands[0][0]
                        best.append((z, s, t, cands[0][2]))
            if not best:
                fh.write(f'{name}\ttrop court\n')
                continue
            best.sort(reverse=True)
            z, s, t, o = best[0]
            flag = '  <<< AU-DESSUS DU SEUIL' if z >= T_AB else ''
            fh.write(f'{name}\t{z:.2f}\t{s}\t{t}\to={o}\t[{time.time() - t0:.0f} s]{flag}\n')
            fh.flush()
        fh.write(f'fini en {time.time() - t0:.0f} s\n')


if __name__ == '__main__':
    main()
