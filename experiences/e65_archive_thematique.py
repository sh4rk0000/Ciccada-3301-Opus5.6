"""E65 : clés-livres hors Gutenberg, tirées d'archive.org (textes OCR anglais sur les thèmes de Cicada).

Les éditions d'archive.org ne sont pas celles de Gutenberg : ce sont des scans d'éditions anciennes, de traductions
concurrentes, et des livres absents de Gutenberg (occultisme, gnose, kabbale, hermétisme, bouddhisme, taoïsme,
mythologie celtique, Thelema, cryptographie…).
On cherche par sujet, avec l'API publique advancedsearch, puis on télécharge le fichier *_djvu.txt de chaque document.
Une requête à la fois, au moins 1,5 s d'écart, avec un User-Agent générique. Les textes ne sont pas gardés.
Les tests sont ceux du pipeline E62 (E52, E60, E61) :
  python3 -m experiences.e65_archive_thematique liste            -> resultats/e65_catalogue.tsv
  E62_CATALOGUE=archive E62_OUT=resultats/e65_archive.tsv python3 -m experiences.e62_pipeline_unifie 0 500 4
L'OCR ajoute des erreurs (≈ 0,5 à 2 %). À 1 %, E52 ne retrouve la bonne clé qu'une fois sur deux.
"""
import json
import os
import subprocess
import sys
import time
import urllib.parse

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT = os.path.join(HERE, 'resultats', 'e65_catalogue.tsv')
UA = 'Mozilla/5.0 (research script)'
TAILLE_MAX = 15_000_000
SUJETS = ['occultism', 'mysticism', 'hermetism', 'gnosticism', 'cabala', 'kabbalah', 'theosophy', 'alchemy', 'magic',
          'rosicrucians', 'freemasonry', 'neoplatonism', 'thelema', 'crowley', 'buddhism', 'zen buddhism', 'taoism',
          'hinduism', 'vedanta', 'yoga', 'sufism', 'mythology, celtic', 'welsh literature', 'arthurian romances',
          'mythology, norse', 'runes', 'stoics', 'philosophy, ancient', 'cryptography', 'ciphers', 'symbolism',
          'esoteric', 'spiritualism', 'astrology', 'tarot', 'apocryphal books', 'gospel of thomas', 'blake, william',
          'emerson, ralph waldo', 'nietzsche', 'meditation', 'enlightenment (buddhism)', 'consciousness']
PAR_SUJET = 250


def _get(url, out=None):
    cmd = ['curl', '-sS', '-L', '-f', '--max-time', '180', '-A', UA, url]
    if out:
        cmd += ['-o', out]
    r = subprocess.run(cmd, capture_output=True)
    time.sleep(1.5)
    return r.stdout if r.returncode == 0 else None


def liste():
    vus, rows = set(), []
    deja = ' '.join(os.listdir(os.path.join(HERE, 'sources', 'e57_brut'))) if os.path.isdir(
        os.path.join(HERE, 'sources', 'e57_brut')) else ''
    for s in SUJETS:
        q = f'subject:("{s}") AND mediatype:texts AND language:(English OR eng)'
        url = ('https://archive.org/advancedsearch.php?q=' + urllib.parse.quote(q) +
               '&fl[]=identifier&fl[]=title&fl[]=downloads&sort[]=downloads+desc&rows=%d&output=json' % PAR_SUJET)
        b = _get(url)
        if not b:
            print('échec', s, flush=True)
            continue
        docs = json.loads(b)['response']['docs']
        n = 0
        for d in docs:
            i = d['identifier']
            if i in vus or ('_' + i + '_') in deja:
                continue
            vus.add(i)
            t = d.get('title', '')
            t = (t[0] if isinstance(t, list) else t).replace('\t', ' ').replace('\n', ' ')[:80]
            rows.append((d.get('downloads', 0) or 0, i, t, s))
            n += 1
        print(f'{s}: {len(docs)} trouvés, {n} nouveaux', flush=True)
    rows.sort(key=lambda r: -r[0])
    with open(CAT, 'w', encoding='utf-8') as fh:
        for dl, i, t, s in rows:
            fh.write(f'{i}\t{t}\t{dl}\t{s}\n')
    print(len(rows), 'documents ->', CAT)


def catalogue():
    return [(0, l.split('\t')[0], l.split('\t')[1]) for l in open(CAT, encoding='utf-8')]


def nettoie_ocr(t):
    """Retire ce que l'OCR ajoute au texte du livre : numéros de page, titres courants répétés en haut de page et
    coupures de mots en fin de ligne (« acquir-\\ned » devient « acquired »)."""
    import re
    from collections import Counter
    t = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', t)
    lignes = [l.strip() for l in t.split('\n')]
    norm = [re.sub(r'[\d\W_]+', ' ', l).strip().lower() for l in lignes]
    freq = Counter(n for n, l in zip(norm, lignes) if 0 < len(l) < 60)
    garde = []
    for l, n in zip(lignes, norm):
        if not n:
            continue                     # ligne sans lettres (numéro de page, ponctuation)
        if len(l) < 60 and freq[n] >= 3 and len(n.split()) <= 6:
            continue                     # titre courant répété
        if re.fullmatch(r'[ivxlcdm]+', n) and len(l) < 10:
            continue                     # numéro de page en chiffres romains
        garde.append(l)
    return '\n'.join(garde)


def download(ident):
    b = _get(f'https://archive.org/metadata/{ident}/files')
    if not b:
        return None
    try:
        files = json.loads(b).get('result', [])
    except ValueError:
        return None
    txt = [f for f in files if f['name'].endswith('_djvu.txt')] or [f for f in files if f['name'].endswith('.txt')]
    if not txt:
        return None
    f = max(txt, key=lambda f: int(f.get('size', 0) or 0))
    if int(f.get('size', 0) or 0) > TAILLE_MAX:
        return None
    b = _get(f'https://archive.org/download/{ident}/' + urllib.parse.quote(f['name']))
    return nettoie_ocr(b.decode('utf-8', errors='ignore')) if b else None


if __name__ == '__main__' and sys.argv[1:2] == ['liste']:
    liste()
