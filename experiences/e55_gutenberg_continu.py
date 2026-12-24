"""E55 — Détecteur de clé-livre CONTINUE et TOLÉRANT (E52) sur les livres prioritaires du catalogue Gutenberg.

Le balayage E25 (PC) utilisait le test rigide d'E17, valable seulement pour l'édition exacte (RAPPORT §26). Ici, on
applique aux ≈ 300 premiers livres du classement d'E25 (occultisme, mystique, gnosticisme… en tête) le détecteur
d'E52 : tolérant à ≈ 0,2 % d'erreurs d'édition et aux translittérations, clé continue sur les 9 sections, sections
courtes (dont p54-55) vérifiées à des décalages prédits d'avance. Seuils d'E52 fixés d'avance.
Deux temps :
  python3 -m experiences.e55_gutenberg_continu telecharger 300   # un livre à la fois, miroir pglaf, 1,5 s d'écart
  python3 -m experiences.e55_gutenberg_continu balayer PART NPARTS
"""
import os
import sys
import time

from experiences.e17_cle_livre_regroupee import CACHE, HERE
from experiences.e25_balayage_gutenberg import catalog, download
from experiences.e43_cle_livre_tolerante import translits, Cle
import experiences.e52_cle_continue_sections as E52

DOSSIER = os.path.join(CACHE, 'e55')
TRS = ('LP', 'LATIN26')


def telecharger(n):
    os.makedirs(DOSSIER, exist_ok=True)
    deja = {f for f in os.listdir(DOSSIER)}
    for _, gid, title in catalog()[:n]:
        f = f'pg{gid}.txt'
        if f in deja or os.path.exists(os.path.join(CACHE, f)):
            continue
        txt = download(gid)  # nettoie déjà en-tête et pied Gutenberg ; espacement poli inclus
        if txt:
            open(os.path.join(DOSSIER, f), 'w', encoding='utf-8').write(txt)
    print('téléchargement fini :', len(os.listdir(DOSSIER)), 'livres dans', DOSSIER)


def fichiers():
    """Les n livres prioritaires : ceux de e55/ plus ceux déjà présents à la racine du cache."""
    out = [os.path.join(DOSSIER, f) for f in sorted(os.listdir(DOSSIER))]
    return out


def balayer(part, nparts):
    files = fichiers()[part::nparts]
    LP = dict(E52.SECS)
    out = os.path.join(HERE, 'resultats', f'e55_gutenberg_continu_part{part}.txt')
    t0 = time.time()
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write(f'E55 partie {part}/{nparts} : {len(files)} livres ; seuils z_AB ≥ {E52.T_AB}, z_S ≥ {E52.T_S}, '
                 f'z_S saut ≥ {E52.T_SAUT}\n')
        for path in files:
            tr = translits(open(path, encoding='utf-8', errors='ignore').read())
            line, hits = [], []
            for t in TRS:
                res = E52.analyse(LP, Cle(tr[t]))
                if not res:
                    continue
                zab = max(d['zab'] for d in res)
                zs = max(z for d in res for z, _, _ in d['zs'].values())
                line.append(f'{t}: zAB {zab:.2f} zS {zs:.2f}')
                for d in res:
                    if d['zab'] >= E52.T_AB:
                        hits.append(f'{t} z_AB {d["zab"]:.2f} départ {d["start"]}')
                    for n, (z, _, _) in d['zs'].items():
                        if z >= E52.T_S:
                            hits.append(f'{t} z_S {n} {z:.2f} (z_AB du chemin {d["zab"]:.2f}) départ {d["start"]}')
            name = os.path.basename(path)
            if not line:
                fh.write(f'{name}\tclé trop courte\n')
                continue
            flag = ('  <<< DÉPASSEMENT : ' + ' ; '.join(hits)) if hits else ''
            fh.write(f'{name}\t' + ' | '.join(line) + f'\t[{time.time() - t0:.0f} s]{flag}\n')
            fh.flush()
        fh.write(f'fini en {time.time() - t0:.0f} s\n')


if __name__ == '__main__':
    if sys.argv[1] == 'telecharger':
        telecharger(int(sys.argv[2]))
    else:
        balayer(int(sys.argv[2]), int(sys.argv[3]))
