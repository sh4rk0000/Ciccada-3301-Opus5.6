"""E71 — Rebalayage du corpus local prioritaire avec des variantes STRUCTURELLES d'édition.

E69 a montré que le détecteur E52 rapide tient face aux variantes diffuses (orthographe, modernisation, ≤ 5 % de mots
changés). Il rate en revanche une édition où les nombres sont écrits en lettres, quand le texte en contient beaucoup
(KJV avec numéros de versets : 11,7 % de lettres en plus, z_S 3–4, « manqué »). Nos balayages retirent les chiffres ;
si l'édition de Cicada écrivait les nombres en toutes lettres (ou l'inverse pour les chiffres romains), la clé diffère.

Variantes, appliquées au texte AVANT translittération :
  nombres     chiffres arabes écrits en lettres (12 → twelve)
  sansromains chiffres romains isolés (II, XIV, lxxx…) supprimés : l'édition de Cicada les aurait en chiffres arabes
Seuls les textes que la variante change de plus de 2 % (en nombre de lettres) sont rebalayés : en dessous, E69 montre
que la clé d'origine suffit déjà. Détecteur et critère « candidat » identiques à E62/E63 (E52 rapide, LP et LATIN26).
Usage : python3 -m experiences.e71_variantes_structurelles [NPROC]
"""
import os
import re
import sys
import time
from multiprocessing import Pool

import experiences.e52_cle_continue_sections as E52
from experiences.e17_cle_livre_regroupee import CACHE, HERE
from experiences.e43_cle_livre_tolerante import translits, Cle
from experiences.e49_balayage_tolerant import corpus_files, clean
from experiences.e62_pipeline_unifie import regle_rapide, e52_resume, MORCEAU
from experiences.e69_variantes_edition import transforme

OUT = os.path.join(HERE, 'resultats', 'e71_variantes_structurelles.tsv')
TRS = ('LP', 'LATIN26')
ROM = re.compile(r'\b(?=[MDCLXVI]{1,8}\b)M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})\b\.?')   # majuscules seulement : « mix », « dix » ne sont pas touchés
SEUIL = 0.02


def sans_romains(t):
    # « I » seul est presque toujours le pronom : on ne retire que les chiffres romains de 2 lettres ou plus
    return ROM.sub(lambda m: m.group(0) if len(m.group(0).rstrip('.')) < 2 else ' ', t)


def variante(t, nom):
    return transforme(t, 'nombres') if nom == 'nombres' else sans_romains(t)


def nlet(t):
    return len(re.findall('[A-Za-z]', t))


def init():
    regle_rapide()


def teste(args):
    path, nom = args
    t = clean(open(path, encoding='utf-8', errors='ignore').read())
    a = nlet(t)
    if a < E52.NTOT + 2000:
        return None
    tv = variante(t, nom)
    d = abs(nlet(tv) - a) / a
    if d < SEUIL:
        return None
    tr = translits(tv)
    LP = dict(E52.SECS)
    line, serieux, classer = [], [], []
    for x in TRS:
        k = tr[x]
        if k.size < E52.NTOT + 200:
            continue
        res, pas = [], MORCEAU - E52.NTOT - 5000   # clés énormes découpées comme en E62 (mémoire J × L)
        for a0 in range(0, max(1, k.size - E52.NTOT - 5000), pas):
            for dd in E52.analyse(LP, Cle(k[a0:a0 + MORCEAU]), saut=False):
                dd['start'] += a0
                res.append(dd)
        if res:
            s, se, cl = e52_resume(res)
            line.append(f'{x}: {s}')
            serieux += [f'{x} {y}' for y in se]
            classer += [f'{x} {y}' for y in cl]
    flag = ('\t<<< CANDIDAT : ' + ' ; '.join(serieux)) if serieux else ''
    flag += ('\tà classer : ' + ' ; '.join(classer)) if classer else ''
    return f'{nom}\t{100 * d:.1f}%\t{os.path.relpath(path, CACHE)}\t{" | ".join(line) or "clé trop courte"}{flag}\n'


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    fait = set()
    if os.path.exists(OUT):   # reprise : (variante, fichier) déjà écrits
        for l in open(OUT, encoding='utf-8'):
            c = l.split('\t')
            if len(c) > 2 and not l.startswith('#'):
                fait.add((c[0], c[2]))
    taches = [(p, n) for n in ('nombres', 'sansromains') for p in corpus_files()
              if (n, os.path.relpath(p, CACHE)) not in fait]
    t0 = time.time()
    n = ncand = 0
    with open(OUT, 'a', encoding='utf-8') as fh, Pool(nproc, initializer=init) as pool:
        fh.write(f'# E71 : {len(taches)} (texte, variante) restants ; seuil de changement {100 * SEUIL:.0f} %\n')
        for r in pool.imap_unordered(teste, taches, chunksize=2):
            if r is None:
                continue
            n += 1
            ncand += 'CANDIDAT' in r
            fh.write(r)
            fh.flush()
        fh.write(f'# fini : {n} rebalayés, {ncand} lignes CANDIDAT, {time.time() - t0:.0f} s\n')
    print(f'E71 : {n} rebalayés, {ncand} CANDIDAT, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
