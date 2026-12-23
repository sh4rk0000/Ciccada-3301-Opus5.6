"""E53 — Balayage du corpus local avec le détecteur de clé-livre CONTINUE entre sections (E52).

E52 est le détecteur le plus complet : tolérant aux petites différences d'édition (≈ 0,2 %) et de translittération,
clé continue sur les 9 sections dans l'ordre du livre, sauts tolérés aux frontières, et il vérifie les sections COURTES
(p0-2, p3-7, p23-26, p54-55) à des décalages prédits d'avance par les sections longues. Témoins d'E52 : z_AB ≈ 11 à 13,
z_S ≈ 15 à 50 (p54-55 ≈ 18) ; Liber Primus sur 5 livres : z_AB max 3,80, z_S max 4,19. E52 n'avait testé que 5 livres.
Ici : tous les textes de sources/textes assez longs pour couvrir les 12 956 runes, translittérations LP et LATIN26,
seuils d'E52 fixés d'avance (z_AB ≥ 5,5 ; z_S contigu ≥ 6,0 ; z_S saut ≥ 6,5).
Usage (en parallèle) : python3 -m experiences.e53_balayage_continu PART NPARTS
"""
import os
import sys
import time

from experiences.e17_cle_livre_regroupee import CACHE, HERE
from experiences.e43_cle_livre_tolerante import translits, Cle
from experiences.e49_balayage_tolerant import corpus_files, clean
import experiences.e52_cle_continue_sections as E52

TRS = ('LP', 'LATIN26')


def main():
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    files = corpus_files()[part::nparts]
    LP = dict(E52.SECS)
    out = os.path.join(HERE, 'resultats', f'e53_balayage_continu_part{part}.txt')
    t0 = time.time()
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write(f'E53 partie {part}/{nparts} : {len(files)} fichiers ; seuils z_AB ≥ {E52.T_AB}, z_S ≥ {E52.T_S}, '
                 f'z_S saut ≥ {E52.T_SAUT}\n')
        for path in files:
            name = os.path.relpath(path, CACHE)
            tr = translits(clean(open(path, encoding='utf-8', errors='ignore').read()))
            line = []
            hits = []
            for t in TRS:
                res = E52.analyse(LP, Cle(tr[t]))
                if not res:
                    continue
                zab = max(d['zab'] for d in res)
                zs = max(z for d in res for z, _, _ in d['zs'].values())
                zsaut = max((z for d in res for z, _, _ in d['zsaut'].values()), default=float('nan'))
                line.append(f'{t}: zAB {zab:.2f} zS {zs:.2f} saut {zsaut:.2f}')
                for d in res:
                    if d['zab'] >= E52.T_AB:
                        hits.append(f'{t} z_AB {d["zab"]:.2f} départ {d["start"]}')
                    for n, (z, _, _) in d['zs'].items():
                        if z >= E52.T_S:
                            hits.append(f'{t} z_S {n} {z:.2f} départ {d["start"]}')
                    for n, (z, _, _) in d['zsaut'].items():
                        if z >= E52.T_SAUT:
                            hits.append(f'{t} z_S saut {n} {z:.2f} départ {d["start"]}')
            if not line:
                fh.write(f'{name}\tclé trop courte\n')
                continue
            flag = ('  <<< DÉPASSEMENT : ' + ' ; '.join(hits)) if hits else ''
            fh.write(f'{name}\t' + ' | '.join(line) + f'\t[{time.time() - t0:.0f} s]{flag}\n')
            fh.flush()
        fh.write(f'fini en {time.time() - t0:.0f} s\n')


if __name__ == '__main__':
    main()
