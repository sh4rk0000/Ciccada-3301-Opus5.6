"""E56 — Détecteur de clé-livre continu et tolérant (E52) sur TOUT le catalogue Gutenberg prioritaire, en flux.

Suite d'E55 (les 300 premiers livres du classement d'E25). Le balayage rigide du PC (E25) ne vaut que pour l'édition
exacte (RAPPORT §26). Ici, chaque livre est téléchargé (miroir pglaf, un à la fois, 1,5 s d'écart), testé par
E52.analyse avec les translittérations LP et LATIN26, puis supprimé. Seuils d'E52 fixés d'avance, inchangés.
Depuis le rang 700, chaque livre passe aussi le test E60 (doublets = lettre rare de la clé).
Reprise possible : les livres déjà présents dans le fichier de résultats, ou déjà testés en E53/E55, sont sautés.
  python3 -m experiences.e56_gutenberg_flux DEBUT FIN [NPROC]   # rangs [DEBUT, FIN) du classement d'E25
"""
import os
import sys
import threading
import time
from multiprocessing import Pool

from experiences.e17_cle_livre_regroupee import CACHE, HERE
from experiences.e25_balayage_gutenberg import catalog, download
from experiences.e43_cle_livre_tolerante import translits, Cle
import experiences.e52_cle_continue_sections as E52
import experiences.e60_doublets_lettre_rare as E60

OUT = os.path.join(HERE, 'resultats', 'e56_gutenberg_flux.tsv')
TRS = ('LP', 'LATIN26')
LP = None


def init():
    global LP
    LP = dict(E52.SECS)


def teste(args):
    rang, gid, title, txt = args
    tr = translits(txt)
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
    # E60 (ajouté à partir du rang 700) : doublets = positions d'une lettre rare de la clé
    for t in TRS:
        k = tr[t].astype('int64')
        if k.size < E60.NTOT + 10:
            continue
        res = E60.analyse(E60.D_LP, k)
        if res:
            line.append(f'E60 {t}: {E60.resume(res)}')
            v, ecartes = E60.verdict(res, E60.D_LP, k)
            hits += [f'E60 {t} {h}' for h in v]
            line += [f'E60 {t} {h}' for h in ecartes]
    corps = ' | '.join(line) if line else 'clé trop courte'
    flag = ('\t<<< DÉPASSEMENT : ' + ' ; '.join(hits)) if hits else ''
    return f'{rang}\t{gid}\t{title}\t{corps}{flag}\n'


def deja_faits():
    faits = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding='utf-8'):
            p = l.split('\t')
            if len(p) > 2 and p[1].isdigit():
                faits.add(int(p[1]))
    for d in (CACHE, os.path.join(CACHE, 'e55')):
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.startswith('pg') and f.endswith('.txt') and f[2:-4].isdigit():
                    faits.add(int(f[2:-4]))
    return faits


def main(debut, fin, nproc=3):
    cat = catalog()[debut:fin]
    faits = deja_faits()
    todo = [(debut + i, gid, title.replace('\t', ' ').replace('\n', ' '))
            for i, (_, gid, title) in enumerate(cat) if gid not in faits]
    print(f'E56 rangs [{debut}, {fin}) : {len(todo)} livres à tester', flush=True)
    sem = threading.BoundedSemaphore(2 * nproc)  # borne la mémoire : le téléchargement ne prend pas trop d'avance
    fh = open(OUT, 'a', encoding='utf-8')
    t0, n, ok = time.time(), 0, 0

    def gen():
        for rang, gid, title in todo:
            sem.acquire()
            txt = download(gid)
            if not txt:
                fh.write(f'{rang}\t{gid}\t{title}\téchec téléchargement\n')
                fh.flush()
                sem.release()
                continue
            yield rang, gid, title, txt

    with Pool(nproc, initializer=init) as pool:
        for ligne in pool.imap_unordered(teste, gen()):
            sem.release()
            fh.write(ligne)
            fh.flush()
            n += 1
            ok += 'DÉPASSEMENT' in ligne
            if n % 50 == 0:
                print(f'{n} livres, {ok} dépassement(s), {time.time() - t0:.0f} s', flush=True)
    print(f'fini : {n} livres testés, {ok} dépassement(s), en {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3)
