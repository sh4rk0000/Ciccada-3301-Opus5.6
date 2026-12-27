"""E62 — Pipeline UNIFIÉ : chaque livre est téléchargé une fois et passe TOUS les tests d'un coup.

Tests par livre (translittérations LP et LATIN26) :
  - E52 (clé-livre continue tolérante, modèle en chaîne), en configuration RAPIDE validée par témoins (mode temoin) ;
  - E60 (doublets = lettre rare de la clé, v2 densité locale), sur les 4 translittérations depuis le rang 3200 ;
  - E61 (doublets = bigramme ou lettre doublée de la clé).
Critère « candidat sérieux » (E56, justifié par les témoins d'E58) : E52 z_S ≥ 10, ou z_S ≥ 6 avec z_AB ≥ 3, ou
z_AB ≥ 5,5 ; E60/E61 : seuils d'E60. Les autres dépassements de seuil sont listés (colonne « à classer »).
  python3 -m experiences.e62_pipeline_unifie temoin            # rapide contre standard, puissance et temps
  python3 -m experiences.e62_pipeline_unifie DEBUT FIN [NPROC]  # rangs du classement d'E25
Options par variables d'environnement : E62_TESTS=E61 (sous-ensemble de E52,E60,E61, ex. rattrapage d'E61 sur des
rangs déjà balayés) et E62_OUT=chemin (fichier de résultats distinct, avec sa propre reprise).
E62_CATALOGUE=etendu : les livres anglais du catalogue Gutenberg ABSENTS du classement prioritaire d'E25 (≈ 49 000),
par numéro croissant (les classiques ont les petits numéros) ; les rangs se rapportent alors à cette liste.
"""
import os
import sys
import threading
import time
from multiprocessing import Pool

import numpy as np

from experiences.e17_cle_livre_regroupee import HERE, fetch
from experiences.e25_balayage_gutenberg import catalog, download
from experiences.e43_cle_livre_tolerante import translits, Cle
import experiences.e52_cle_continue_sections as E52
import experiences.e60_doublets_lettre_rare as E60
import experiences.e61_doublets_evenement_cle as E61

OUT = os.environ.get('E62_OUT') or os.path.join(HERE, 'resultats', 'e62_pipeline.tsv')
TESTS = set(os.environ.get('E62_TESTS', 'E52,E60,E61').split(','))
TRS = ('LP', 'LATIN26')
TRS_E60 = ('TH_NG', 'SANS_DIGR')   # translittérations supplémentaires pour E60 seul (≈ 1 s chacune, depuis le rang 3200)
RAPIDE = dict(K_PATHS=20, NPERM_S=50)
MORCEAU = 2_000_000   # longueur max. de clé passée d'un coup à E52 (≈ 0,8 Go par tableau J × L en float32)


def regle_rapide():
    E52.K_PATHS = RAPIDE['K_PATHS']
    E52.NPERM_S = RAPIDE['NPERM_S']
    E52.PERMS_S = E52.PERMS_S[:RAPIDE['NPERM_S']]


def init():
    regle_rapide()


def e52_resume(res):
    zab = max(d['zab'] for d in res)
    zs = max(z for d in res for z, _, _ in d['zs'].values())
    serieux, classer = [], []
    for d in res:
        for n, (z, _, _) in d['zs'].items():
            if z >= 10 or (z >= 6 and d['zab'] >= 3):
                serieux.append(f'z_S {n} {z:.2f} (z_AB {d["zab"]:.2f}) départ {d["start"]}')
            elif z >= E52.T_S:
                classer.append(f'z_S {n} {z:.2f} (z_AB {d["zab"]:.2f})')
        if d['zab'] >= E52.T_AB:
            serieux.append(f'z_AB {d["zab"]:.2f} départ {d["start"]}')
    return f'zAB {zab:.2f} zS {zs:.2f}', serieux, classer


def teste(args):
    rang, gid, title, txt = args
    tr = translits(txt)
    line, serieux, classer = [], [], []
    LP = dict(E52.SECS)
    for t in TRS:
        k = tr[t]
        if k.size < E52.NTOT + 200:
            continue
        res = None
        if 'E52' in TESTS:   # saut inexploité par E56 ; clés énormes découpées (mémoire J × L), chevauchement NTOT + 5000
            res = []
            pas = MORCEAU - E52.NTOT - 5000
            for a in range(0, max(1, k.size - E52.NTOT - 5000), pas):
                for d in E52.analyse(LP, Cle(k[a:a + MORCEAU]), saut=False):
                    d['start'] += a
                    res.append(d)
        if res:
            s, se, cl = e52_resume(res)
            line.append(f'E52 {t}: {s}')
            serieux += [f'E52 {t} {x}' for x in se]
            classer += [f'E52 {t} {x}' for x in cl]
        k64 = k.astype(np.int64)
        r60 = E60.analyse(E60.D_LP, k64) if 'E60' in TESTS else None
        if r60:
            line.append(f'E60 {t}: {E60.resume(r60)}')
            serieux += [f'E60 {t} {h}' for h in E60.verdict(r60)[0]]
        r61 = E61.analyse(E60.D_LP, k64) if 'E61' in TESTS else None
        if r61:
            line.append(f'E61 {t}: {E61.resume(r61)}')
            serieux += [f'E61 {t} {h}' for h in E61.verdict(r61)]
    if 'E60' in TESTS:
        for t in TRS_E60:
            k = tr[t]
            if k.size < E52.NTOT + 200:
                continue
            r60 = E60.analyse(E60.D_LP, k.astype(np.int64))
            if r60:
                line.append(f'E60 {t}: {E60.resume(r60)}')
                serieux += [f'E60 {t} {h}' for h in E60.verdict(r60)[0]]
    corps = ' | '.join(line) if line else 'clé trop courte'
    flag = ('\t<<< CANDIDAT : ' + ' ; '.join(serieux)) if serieux else ''
    flag += ('\tà classer : ' + ' ; '.join(classer)) if classer else ''
    return f'{rang}\t{gid}\t{title}\t{corps}{flag}\n'


def catalogue():
    if os.environ.get('E62_CATALOGUE') == 'archive':
        import experiences.e65_archive_thematique as E65
        return E65.catalogue()
    if os.environ.get('E62_CATALOGUE') == 'langues':
        return catalogue_langues()
    if os.environ.get('E62_CATALOGUE') != 'etendu':
        return catalog()
    import csv
    from experiences.e25_balayage_gutenberg import CATALOG
    prio = {g for _, g, _ in catalog()}
    rows = [(0, int(r['Text#']), r['Title'][:60]) for r in csv.DictReader(open(CATALOG, encoding='utf-8'))
            if r['Type'] == 'Text' and r['Language'] == 'en' and int(r['Text#']) not in prio]
    rows.sort(key=lambda t: t[1])
    return rows


# E67 : la clé n'est peut-être pas un livre ANGLAIS. Le clair est en anglais, mais rien n'oblige la clé à l'être.
# Livres Gutenberg dans d'autres langues, classés par proximité avec Cicada (latin, gallois, islandais, irlandais en tête),
# puis les livres bilingues « en; xx » qu'E63 (Language == 'en' strict) n'a pas vus.
LANGUES_PRIO = ['la', 'en; la', 'fr; la', 'cy', 'is', 'ga', 'el', 'de', 'de; en', 'fr', 'en; fr', 'nl', 'it', 'es', 'en; es',
                'pt', 'sv', 'da', 'no', 'eo', 'en; eo', 'ca', 'fy', 'af', 'pl', 'cs', 'fi', 'hu', 'tl']


def catalogue_langues():
    import csv
    from experiences.e25_balayage_gutenberg import CATALOG
    rang = {l: i for i, l in enumerate(LANGUES_PRIO)}
    rows = [(rang[r['Language']], int(r['Text#']), (r['Language'] + ' ' + r['Title'])[:60])
            for r in csv.DictReader(open(CATALOG, encoding='utf-8'))
            if r['Type'] == 'Text' and r['Language'] in rang]
    rows.sort(key=lambda t: (t[0], t[1]))
    return [(0, g, t) for _, g, t in rows]


GREC = dict(zip('αβγδεζηθικλμνξοπρσςτυφχψω', ['A', 'B', 'G', 'D', 'E', 'Z', 'E', 'TH', 'I', 'K', 'L', 'M', 'N', 'X', 'O',
                                                  'P', 'R', 'S', 'S', 'T', 'Y', 'PH', 'CH', 'PS', 'O']))
LIGAT = {'ß': 'SS', 'æ': 'AE', 'Æ': 'AE', 'œ': 'OE', 'Œ': 'OE', 'ø': 'O', 'Ø': 'O', 'þ': 'TH', 'Þ': 'TH', 'ð': 'D',
         'Ð': 'D', 'ł': 'L', 'Ł': 'L', 'ĳ': 'IJ'}


def latinise(t):
    """Accents retirés (é → E) plutôt que lettres perdues : une lettre supprimée décale la clé, ce que le détecteur
    tolère mal à haute fréquence. Ligatures et lettres nordiques développées ; grec romanisé lettre à lettre."""
    import unicodedata
    t = ''.join(LIGAT.get(ch, ch) for ch in t)
    t = ''.join(ch for ch in unicodedata.normalize('NFKD', t) if not unicodedata.combining(ch))
    return ''.join(GREC.get(ch, ch) for ch in t.lower())


def telecharge(gid):
    if os.environ.get('E62_CATALOGUE') == 'archive':
        import experiences.e65_archive_thematique as E65
        return E65.download(gid)
    if os.environ.get('E62_CATALOGUE') == 'langues':
        t = download(gid)
        return latinise(t) if t else t
    return download(gid)


def deja_faits():
    faits = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding='utf-8'):
            p = l.split('\t')
            if len(p) > 2:
                faits.add(p[1])
    return faits


def main(debut, fin, nproc=4):
    faits = deja_faits()
    todo = [(debut + i, gid, title.replace('\t', ' ').replace('\n', ' '))
            for i, (_, gid, title) in enumerate(catalogue()[debut:fin]) if str(gid) not in faits]
    print(f'E62 rangs [{debut}, {fin}) : {len(todo)} livres, tests {sorted(TESTS)} -> {OUT}', flush=True)
    sem = threading.BoundedSemaphore(2 * nproc)
    fh = open(OUT, 'a', encoding='utf-8')
    t0, n, ns = time.time(), 0, 0

    def gen():
        for rang, gid, title in todo:
            sem.acquire()
            txt = telecharge(gid)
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
            ns += 'CANDIDAT' in ligne
            if n % 50 == 0:
                print(f'{n} livres, {ns} candidat(s), {time.time() - t0:.0f} s', flush=True)
    print(f'fini : {n} livres, {ns} candidat(s), {time.time() - t0:.0f} s', flush=True)


def temoin():
    """Configuration rapide contre standard : faux LP réalistes (clé = texte NETTOYÉ, détecteur sur texte BRUT annoté,
    le cas le plus dur d'E58), et bruit. Mesure z_AB, z_S et le temps."""
    import experiences.e58_notes_inserees as E58
    std = dict(K_PATHS=E52.K_PATHS, NPERM_S=E52.NPERM_S, PERMS=E52.PERMS_S.copy())
    cas = []
    for f in ['pg67116.txt', 'pg65478.txt', 'pg12956.txt']:
        brut = open(os.path.join(E58.DOSSIER, f), encoding='utf-8', errors='ignore').read()
        kn, kb = translits(E58.nettoie(brut))['LP'], translits(brut)['LP']
        for _ in range(2):
            secs, _ = E52.faux_lp(kn, 0.002)
            cas.append((f'vraie clé {f}', secs, kb))
    em = translits(fetch(2944))['LP']
    for r in range(4):
        cas.append((f'bruit {r}', E52.bruit_lp(), em))
    for nom, secs, k in cas:
        out = []
        for mode in ('standard', 'rapide'):
            if mode == 'rapide':
                regle_rapide()
            else:
                E52.K_PATHS, E52.NPERM_S, E52.PERMS_S = std['K_PATHS'], std['NPERM_S'], std['PERMS']
            t0 = time.time()
            res = E52.analyse(secs, Cle(k), saut=False)
            s, se, cl = e52_resume(res)
            out.append(f'{mode}: {s} candidat={"oui" if se else "non"} ({time.time() - t0:.1f} s)')
        print(f'{nom:28s} ' + ' | '.join(out), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'temoin':
        temoin()
    else:
        main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
