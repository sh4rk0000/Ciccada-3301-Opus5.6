"""E25 — Balayage systématique du Projet Gutenberg avec le test par regroupement (E17), par lots reprenables.

Corpus : livres anglais du catalogue Gutenberg dont les sujets ou étagères évoquent philosophie, religion,
mystique, occultisme, spiritualité, éthique, mythologie, poésie… (≈ 12 600), classés par pertinence
(plus de mots-clés d'abord ; ceux qui évoquent l'occultisme, la mystique ou le gnosticisme en tête).
Modèle testé : en chaîne (M2), le seul compatible avec la rareté des doublets (le modèle additif est exclu
indépendamment, E10b). Pour chaque livre : clé translittérée en runes (lp/translit.py), fenêtre des 400
premières runes de chaque section, z max sur tous les décalages ; tout candidat z > 6 est aussitôt vérifié
sur la fenêtre suivante (IoC regroupé ≈ 1,7 attendu pour un vrai alignement).
Politesse envers Gutenberg : miroir gutenberg.pglaf.org, un téléchargement à la fois espacé de 1,5 s,
texte effacé après traitement. État conservé dans resultats/e25_etat.json (reprise automatique).

Usage : python3 -m experiences.e25_balayage_gutenberg --lot 150 --processus 3 --duree 6000
"""
import argparse
import csv
import json
import os
import re
import subprocess
import time
from multiprocessing import Pool

import numpy as np

from lp import corpus as C
from lp.translit import text_to_indices
from experiences.e17_cle_livre_regroupee import grouped_scan, series, zmax, grouped_ioc_at, W, CACHE, HERE

STATE = os.path.join(HERE, 'resultats', 'e25_etat.json')
LOG = os.path.join(HERE, 'resultats', 'e25_balayage_gutenberg.txt')
CATALOG = os.path.join(CACHE, 'pg_catalog.csv')
KW = ('philosoph', 'religio', 'mystic', 'occult', 'spiritual', 'ethic', 'theolog', 'meditation', 'buddh', 'hindu',
      'tao', 'gnostic', 'magic', 'alchemy', 'kabbal', 'hermetic', 'poetry', 'metaphys', 'soul', 'self-', 'yoga',
      'sufi', 'mythology', 'esoteric', 'theosoph')
TOP = ('occult', 'mystic', 'gnostic', 'hermetic', 'esoteric', 'kabbal', 'theosoph', 'alchemy', 'magic')


def catalog():
    os.makedirs(CACHE, exist_ok=True)  # absent sur une copie fraîche du dépôt (signalé par la session de l'ordinateur)
    if not os.path.exists(CATALOG):
        subprocess.run(['curl', '-sS', '-L', '--max-time', '300', '-o', CATALOG,
                        'https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv'], check=True)
    rows = []
    for r in csv.DictReader(open(CATALOG, encoding='utf-8')):
        if r['Type'] != 'Text' or r['Language'] != 'en':
            continue
        text = (r['Subjects'] + ' ' + r['Bookshelves'] + ' ' + r['Title']).lower()
        score = sum(k in text for k in KW) + 3 * sum(k in text for k in TOP)
        if score:
            rows.append((score, int(r['Text#']), r['Title'][:60]))
    rows.sort(key=lambda t: (-t[0], t[1]))
    return rows


def mirror_urls(gid):
    """Adresses à essayer, dans l'ordre : le cache epub, puis l'arborescence classique du miroir
    (1271 → 1/2/7/1271/1271-0.txt), où se trouvent des livres absents du cache (404 constatés)."""
    d = str(gid)
    tree = '/'.join(d[:-1]) if len(d) > 1 else '0'
    base = f'https://gutenberg.pglaf.org/{tree}/{d}'
    return [f'https://gutenberg.pglaf.org/cache/epub/{gid}/pg{gid}.txt',
            f'{base}/{d}-0.txt', f'{base}/{d}.txt', f'{base}/{d}-8.txt']


def download(gid):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f'g25_{gid}.txt')
    txt = None
    for url in mirror_urls(gid):
        r = subprocess.run(['curl', '-sS', '-L', '-f', '--max-time', '120', '-o', path, url], capture_output=True)
        time.sleep(1.5)
        if r.returncode == 0 and os.path.exists(path):
            txt = open(path, encoding='utf-8', errors='ignore').read()
            os.remove(path)
            break
    if txt is None:
        return None
    m1 = re.search(r'\*\*\* ?START OF.*?\*\*\*', txt)
    m2 = re.search(r'\*\*\* ?END OF', txt)
    return txt[m1.end() if m1 else 0: m2.start() if m2 else len(txt)]


SECS = None


def init():
    global SECS
    SECS = [(s.name, np.asarray(s.runes)) for s in C.unsolved()]


def scan_book(args):
    gid, title, text = args
    key = np.array(text_to_indices(text))
    if key.size < 2 * W + 50:
        return gid, title, key.size, [], []
    best, hits = [], []
    for name, c in SECS:
        v, valid, m = series(c[:W + 1], 'M2')
        z, o = zmax(grouped_scan(v, valid, m, key))
        best.append(round(float(z), 2))
        if z > 6:
            nxt = c[W:2 * W + 1]
            if nxt.size >= 50 and o + W + nxt.size < key.size:
                v2, valid2, m2 = series(nxt, 'M2')
                g = grouped_ioc_at(v2, valid2, m2, key, o + W)
                hits.append((name, int(o), round(float(z), 2), round(float(g), 3)))
            else:
                hits.append((name, int(o), round(float(z), 2), None))
    return gid, title, key.size, best, hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lot', type=int, default=150)
    ap.add_argument('--processus', type=int, default=3)
    ap.add_argument('--duree', type=int, default=6000, help='durée maximale en secondes')
    a = ap.parse_args()
    t0 = time.time()
    state = json.load(open(STATE)) if os.path.exists(STATE) else {'faits': [], 'confirmes': []}
    done = set(state['faits'])
    todo = [(g, t) for _, g, t in catalog() if g not in done][:a.lot]
    print(f'{len(done)} livres déjà faits ; lot de {len(todo)}', flush=True)
    with Pool(a.processus, initializer=init) as pool, open(LOG, 'a', encoding='utf-8') as log:
        pending = []
        for gid, title in todo:
            if time.time() - t0 > a.duree:
                break
            text = download(gid)
            if text is None:
                state['faits'].append(gid)
                continue
            pending.append(pool.apply_async(scan_book, ((gid, title, text),)))
            while len(pending) >= 2 * a.processus:
                res = pending.pop(0).get()
                record(res, state, log)
        for p in pending:
            record(p.get(), state, log)
    json.dump(state, open(STATE, 'w'))
    print(f'fini : {len(state["faits"])} livres au total, confirmés : {state["confirmes"]} [{time.time() - t0:.0f} s]')


def record(res, state, log):
    gid, title, n, best, hits = res
    state['faits'].append(gid)
    conf = [h for h in hits if h[3] is not None and h[3] > 1.4]
    if conf:
        state['confirmes'].append([gid, title, conf])
    log.write(f'{gid}\t{n}\t{max(best) if best else 0:.2f}\t{title}\t{hits}{"  <<< CONFIRMÉ" if conf else ""}\n')
    log.flush()
    json.dump(state, open(STATE, 'w'))


if __name__ == '__main__':
    main()
