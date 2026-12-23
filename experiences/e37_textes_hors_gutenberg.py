"""E37 — Clés-livres HORS Gutenberg : test par regroupement (méthode E17) sur des textes absents du Projet Gutenberg.

Hypothèse : la clé des pages non résolues est la suite des lettres d'un texte lié à l'univers de Cicada,
mais absent de Gutenberg (donc non couvert par E17, E18, E20, E25) :
  - William Gibson, « Agrippa (a book of the dead) » (livre-code de Cicada 2012) ;
  - Aleister Crowley : tous les « Libri » de l'archive Thelema de sacred-texts (dont The Book of Lies,
    Liber LXV, Liber VII, Liber Chanokh = les clés énochiennes de Crowley…), Magick in Theory and Practice,
    The Vision and the Voice, Liber Aleph, Liber 777 et The Book of Thoth (OCR archive.org) ;
    le Liber AL (déjà exclu en E18) est écarté ;
  - les clés énochiennes de Dee (« The Calls of Enoch », anglais et énochien entremêlés) ;
  - l'Évangile de Thomas, trois traductions (sacred-texts, Lambdin, Layton) ;
  - le Kalevala (traduction Kirby, OCR archive.org, 2 volumes ; la traduction Crawford est sur Gutenberg, n° 5186) ;
  - le zen (le LP résolu contient un koan) : Zen Flesh, Zen Bones (Reps & Senzaki, OCR archive.org ; une autre
    copie OCR, « Penguin 1972 », est illisible — reconnue comme du devanagari — et a été écartée),
    The Gateless Gate, Zen for Americans, Manual of Zen Buddhism ;
  - l'hermétisme et la gnose : Pistis Sophia (Mead), Corpus Hermeticum (Mead), Divine Pymander (Everard),
    Oracles chaldéens ;
  - la culture cypherpunk/hacker : The Cyphernomicon (T. May), Principia Discordia, T.A.Z. (Hakim Bey).
Les copies texte publiques viennent de raw.githubusercontent.com (dépôts publics, utilisés comme DONNÉES) et
d'archive.org ; elles sont mises en cache dans sources/textes/e37/ (dossier non suivi par git).

Méthode (E17, indépendante des substitutions inconnues σ, τ) : pour chaque décalage o du texte-clé, on regroupe
les positions du chiffré par lettre de clé alignée ; dans chaque groupe, c (modèle additif M1) ou u = Δc − 1 mod 28
(modèle chaîne M2) est une simple substitution de l'anglais, d'où IoC ≈ 1,7. Fenêtre de W = 400 runes au début de
chaque section ; z par rapport à la distribution sur tous les o d'un même texte ; tout z > 6 est vérifié sur la
fenêtre suivante (runes 400..800, décalage o + 400) : CONFIRMÉ si IoC regroupé > 1,4 (bruit ≈ 1,0 ± 0,1).
Témoin positif : clair anglais (Guerre et Paix en runes) chiffré avec un des textes trouvés (The Book of Lies),
σ et τ aléatoires, en M1 et M2, puis passage par la même chaîne de vérification.
Témoin négatif : chiffré uniforme aléatoire (M1 et M2, et avec la contrainte « chaîne » sur les doublets)
balayé sur TOUS les textes, pour connaître le nombre de z > 6 attendu par hasard.
"""
import html
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

from lp import corpus as C
from lp.gematria import N
from lp.translit import text_to_indices
from experiences.e17_cle_livre_regroupee import grouped_scan, series, zmax, synthetic, grouped_ioc_at, W, CACHE

CACHE37 = os.path.join(CACHE, 'e37')
GH = 'https://raw.githubusercontent.com/'
ST = GH + 'jonnyg23/mahabrain/HEAD/sacred_obsidian_vault/'   # miroir public de sacred-texts.com
IA = 'https://archive.org/download/'
rng = np.random.default_rng(3737)

# (nom, type, spécification, aussi sur Gutenberg ?)
#   'url'  : un seul fichier ;  'urls' : liste de fichiers concaténés ;
#   'st'   : une page du miroir sacred-texts ;  'stc' : page d'index sacred-texts + toutes ses pages du même dossier
SOURCES = [
    ('Gibson, Agrippa (a book of the dead)', 'url', GH + 'jbarke/textfiles.com/HEAD/textfiles.com/etext/MODERN/agrippa.txt', False),
    ('Crowley, Magick in Theory and Practice', 'stc', 'oto/aba/aba', False),
    ('Crowley, The Vision and the Voice', 'stc', 'oto/418/418', False),
    ('Crowley, Liber Aleph', 'stc', 'oto/aleph_index', False),
    ('Crowley, Liber 777 (OCR)', 'url', IA + 'aleister-crowley-liber-777/Aleister%20Crowley%20-%20Liber%20777_djvu.txt', False),
    ('Crowley, The Book of Thoth (OCR)', 'url', IA + 'aleister-crowley-book-of-thoth/Aleister%20Crowley%20-%20Book%20of%20Thoth_djvu.txt', False),
    ('Dee, The Calls of Enoch (angl.+énoch.)', 'st', 'eso/enoch/callench', False),
    ('Évangile de Thomas (sacred-texts)', 'st', 'chr/thomas', False),
    ('Évangile de Thomas (Lambdin)', 'url', GH + 'goldmonkey21/doxer/HEAD/christiantexts/thomas-gospel/thomas-lambdin_christian.txt', False),
    ('Évangile de Thomas (Layton)', 'url', GH + 'goldmonkey21/doxer/HEAD/christiantexts/thomas-gospel/thomas-layton_christian.txt', False),
    ('Kalevala, Kirby vol. 1 (OCR)', 'url', IA + 'kalevalalandofhe01kirbiala/kalevalalandofhe01kirbiala_djvu.txt', False),
    ('Kalevala, Kirby vol. 2 (OCR)', 'url', IA + 'in.ernet.dli.2015.93357/2015.93357.Kalevala-The-Land-Of-Heroes--Vol-2_djvu.txt', False),
    ('Zen Flesh, Zen Bones (OCR archive.org)', 'url', IA + 'aaqp-zen-flesh-zen-bones-paul-reps-and-nyogen-senzaki/Zen%20Flesh%20Zen%20Bones%20-%20Paul%20Reps%20and%20Nyogen%20Senzaki_djvu.txt', False),
    ('The Gateless Gate (Mumonkan)', 'stc', 'bud/glg/index', False),
    ('Soyen Shaku, Zen for Americans', 'stc', 'bud/zfa/index', False),
    ('Suzuki, Manual of Zen Buddhism', 'stc', 'bud/mzb/index', False),
    ('Pistis Sophia (Mead)', 'stc', 'chr/ps/index', False),
    ('Corpus Hermeticum (Mead)', 'stc', 'chr/herm/index', False),
    ('The Divine Pymander (Everard)', 'stc', 'eso/pym/index', False),
    ('Oracles chaldéens (Westcott)', 'stc', 'eso/coz/index', False),
    ('Principia Discordia', 'st', 'eso/pridisc', False),
    ('Hakim Bey, T.A.Z.', 'st', 'eso/taz', False),
    ('T. May, The Cyphernomicon', 'urls', [GH + 'drwasho/Cyphernomicon/HEAD/' + p for p in (
        '01-Introduction/01-Introduction.md', '02-MFAQ/02-MFAQ.md', '03-Cypherpunks/03-Cypherpunks.md',
        '04-Goals-and-Ideology/04-Goals-and-Ideology.md', '05-Cryptology/05-Cryptology.md',
        '06-The-Need-For-Strong-Crypto/06-The-Need-For-Strong-Crypto.md', '07-Summary-PGP/07-Summary-PGP.md',
        '08-Anonymity/08-Anonymity.md', '09-Policy/09-Policy.md', '10-Legal-Issues/10-Legal-Issues.md',
        '11-Surveillance/11-Surveillance.md', '12-Digital-Cash/12-Digital-Cash.md',
        '13-Activism-and-Projects/13-Activism-and-Projects.md',
        '14-Other-Advanced-Crypto-Applications/14-Other-Advanced-Crypto-Applications.md',
        '15-Reputations-and-Credentials/15-Reputations-and-Credentials.md', '16-Crypto-Anarchy/16-Crypto-Anarchy.md',
        '17-The-Future/17-The-Future.md', '18-Loose-Ends/18-Loose-Ends.md', '19-Appendices/19-Appendices.md')], False),
]
MIN_KEY = 2 * W + 50          # un texte plus court ne permet ni balayage ni vérification
NAV = re.compile(r'^(sacred texts|next:|previous|index|contents|buy |start reading|page index|sacred-texts)', re.I)


def fetch(url):
    """Téléchargement avec cache ; renvoie '' en cas d'échec (noté dans la sortie)."""
    os.makedirs(CACHE37, exist_ok=True)
    path = os.path.join(CACHE37, re.sub(r'[^A-Za-z0-9._-]', '_', url.split('//', 1)[1])[-180:])
    if not os.path.exists(path):
        r = subprocess.run(['curl', '-sS', '-L', '--max-time', '90', '-f', '-o', path, url], capture_output=True)
        if r.returncode != 0:
            if os.path.exists(path):
                os.remove(path)
            return ''
    return open(path, encoding='utf-8', errors='ignore').read()


def html_to_text(t):
    """Texte d'une page sacred-texts : balises retirées, navigation et marques de page « p. 12 » supprimées."""
    if '<' not in t:
        return t
    t = re.sub(r'(?is)<(script|style|head)\b.*?</\1>', ' ', t)
    t = re.sub(r'(?is)<(br|p|div|tr|h\d|li|hr)\b[^>]*>', '\n', t)
    t = html.unescape(re.sub(r'<[^>]+>', ' ', t))
    lines = []
    for ln in t.split('\n'):
        ln = re.sub(r'\bp\. [ivxlc\d]+\b', ' ', ln.strip())
        if not ln or NAV.match(ln):
            continue
        lines.append(ln)
    return '\n'.join(lines)


def st_page(path):
    return fetch(ST + path + '.md')


def st_crawl(path):
    """Page d'index + pages liées du même dossier (liens relatifs simples), dans l'ordre d'apparition."""
    idx = st_page(path)
    d = path.rsplit('/', 1)[0]
    out, seen = [html_to_text(idx)], set()
    for href in re.findall(r'href="([A-Za-z0-9_\-]+)\.htm"', idx):
        if href in seen or href == 'index':
            continue
        seen.add(href)
        out.append(html_to_text(st_page(d + '/' + href)))
    return '\n'.join(out), len(seen)


def crowley_libri():
    """Chaque Liber de l'index Thelema (sauf le Liber AL, exclu en E18)."""
    idx = st_page('oto/index')
    out = []
    for href, title in re.findall(r'href="(lib[0-9a-z]*|libero|gulf)\.htm"[^>]*>([^<]{0,70})', idx):
        out.append((href, html.unescape(title).strip()))
    seen, res = set(), []
    for href, title in out:
        if href in seen:
            continue
        seen.add(href)
        res.append((f'Crowley, {title or href} ({href})', html_to_text(st_page('oto/' + href))))
    return res


def load_keys():
    keys, notes = {}, []
    for name, kind, spec, on_pg in SOURCES:
        if kind == 'url':
            txt = fetch(spec)
        elif kind == 'urls':
            txt = '\n'.join(fetch(u) for u in spec)
        elif kind == 'st':
            txt = html_to_text(st_page(spec))
        else:
            txt, npages = st_crawl(spec)
        k = np.array(text_to_indices(txt), dtype=np.int64)
        tag = ' [aussi sur Gutenberg]' if on_pg else ''
        if k.size < MIN_KEY:
            notes.append(f'  {name}: {k.size} runes — trop court ou téléchargement échoué, ignoré')
            continue
        keys[name + tag] = k
    short = []
    for name, txt in crowley_libri():
        k = np.array(text_to_indices(txt), dtype=np.int64)
        if k.size >= 3000:
            keys[name] = k
        elif k.size > 0:
            short.append(k)
    if short:
        # les Libri courts sont concaténés (la jonction ne gêne qu'une fenêtre sur des milliers)
        keys[f'Crowley, {len(short)} Libri courts concaténés'] = np.concatenate(short)
    return keys, notes


def fast_scan(vals, valid, m, key, block=2048):
    """Même statistique que grouped_scan (E17), ≈ 3 fois plus rapide : indices int32, sommes de carrés par einsum
    (Σ n(n−1) = Σ n² − n). L'égalité exacte avec grouped_scan est vérifiée au lancement."""
    vals = np.asarray(vals)[valid].astype(np.int32)
    cols = np.arange(valid.size, dtype=np.int32)[valid]
    L = key.size - valid.size
    G = N * m
    keym = key.astype(np.int32) * m
    out = np.empty(L)
    base = (np.arange(block, dtype=np.int32) * G)[:, None]
    for start in range(0, L, block):
        b = min(block, L - start)
        flat = keym[start + cols[None, :] + np.arange(b, dtype=np.int32)[:, None]]
        flat += vals
        flat += base[:b]
        cnt = np.bincount(flat.ravel(), minlength=b * G).reshape(b, G)
        num = np.einsum('ij,ij->i', cnt, cnt) - cols.size
        ng = cnt.reshape(b, N, m).sum(axis=2)
        den = np.einsum('ij,ij->i', ng, ng) - cols.size
        out[start:start + b] = m * num / np.maximum(den, 1)
    return out


def scan_all(c, keys, model):
    v, valid, m = series(np.asarray(c), model)
    res = []
    for name, key in keys.items():
        if key.size <= valid.size + 10:
            continue
        z, k = zmax(fast_scan(v, valid, m, key))
        res.append((z, name, k))
    return res


def chain_noise(n):
    """Chiffré aléatoire avec la statistique de doublets du LP (≈ 1/151) : chaîne à incréments non nuls."""
    s = rng.integers(1, N, n)
    s[rng.random(n) < 1 / 151] = 0
    return np.cumsum(s) % N


def main():
    t0 = time.time()
    # contrôle d'implémentation : fast_scan == grouped_scan (E17) sur un cas aléatoire, dans les deux modèles
    kk = rng.integers(0, N, 20000)
    for model in ('M1', 'M2'):
        v, valid, m = series(rng.integers(0, N, W + 1), model)
        assert np.allclose(fast_scan(v, valid, m, kk), grouped_scan(v, valid, m, kk))
    keys, notes = load_keys()
    tot = sum(k.size for k in keys.values())
    print(f'== {len(keys)} textes-clés, {tot} runes au total (= nombre de décalages par fenêtre et par modèle)')
    for name, k in sorted(keys.items(), key=lambda x: -x[1].size):
        print(f'  {name[:70]:70s} {k.size:8d}')
    for n in notes:
        print(n)
    print(f'[{time.time() - t0:.0f} s]', flush=True)

    # --- Témoin positif : clé = The Book of Lies (texte trouvé), σ et τ aléatoires
    words = C.reference_english_words()
    lies = [n for n in keys if '(lib333)' in n][0]
    agr = [n for n in keys if 'Agrippa' in n][0]
    p = np.array([x for w in words[7000:7600] for x in w][:2 * W + 1])
    for name, off0 in ((lies, 23456), (agr, 3301)):
        key = keys[name]
        off = off0 % (key.size - 2 * W - 5)
        print(f'\n== Témoin positif : clé = « {name} » au décalage {off}, σ et τ aléatoires, clair = Guerre et Paix')
        for model in ('M1', 'M2'):
            c = synthetic(p, key, off, model)
            v, valid, m = series(c[:W + 1], model)
            z, k = zmax(fast_scan(v, valid, m, key))
            v2, valid2, m2 = series(c[W:2 * W + 1], model)
            g = grouped_ioc_at(v2, valid2, m2, key, k + W)
            print(f'  {model} : meilleur décalage {k} (attendu {off}), z = {z:.1f} ; '
                  f'vérification fenêtre suivante IoC = {g:.3f}'
                  f' ({"CONFIRMÉ" if g > 1.4 else "non reproduit"})', flush=True)

    # --- Témoins négatifs : chiffrés aléatoires, mêmes textes
    print('\n== Témoins négatifs (chiffrés aléatoires de 401 runes, tous les textes)')
    neg_hits = 0
    for lab, c in (('uniforme', rng.integers(0, N, W + 1)), ('chaîne 1/151', chain_noise(W + 1))):
        for model in ('M1', 'M2'):
            r = scan_all(c, keys, model)
            h = sum(1 for x in r if x[0] > 6)
            neg_hits += h
            b = max(r)
            print(f'  {lab:13s} {model} : z max {b[0]:.1f} ({b[1][:40]}), {h} textes à z > 6', flush=True)
    print(f'  → {neg_hits} dépassements z > 6 sur 4 balayages de bruit (≈ {neg_hits / 4:.1f} par fenêtre et par modèle)')
    print(f'[{time.time() - t0:.0f} s]', flush=True)

    # --- Liber Primus
    print(f'\n== Pages non résolues : fenêtre des {W} premières runes de chaque section')
    hits, maxima = [], []
    for s in C.unsolved():
        c = np.asarray(s.runes[:W + 1])
        line = []
        for model in ('M1', 'M2'):
            r = scan_all(c, keys, model)
            b = max(r)
            maxima.append(b[0])
            hits += [(s.name, model, name, k, z) for z, name, k in r if z > 6]
            line.append(f'{model}: z max {b[0]:.1f} ({b[1][:34]}, o={b[2]})')
        print(f'  {s.name:7s} ' + ' | '.join(line), f'[{time.time() - t0:.0f} s]', flush=True)
    print(f'\nCandidats z > 6 : {len(hits)} sur 18 balayages (bruit attendu ≈ {neg_hits / 4 * 18:.0f})')

    secs = {s.name: s.runes for s in C.unsolved()}
    conf = 0
    print(f'\n== Vérification sur la fenêtre suivante ({len(hits)} candidats)')
    for name, model, book, o, z in sorted(hits, key=lambda h: -h[4]):
        c = np.asarray(secs[name][W:2 * W + 1])
        if c.size < 50:
            print(f'  {name:7s} {model} {book[:44]:44s} o={o:7d} z={z:.1f} : section trop courte pour vérifier')
            continue
        v, valid, m = series(c, model)
        g = grouped_ioc_at(v, valid, m, keys[book], o + W)
        conf += g > 1.4
        print(f'  {name:7s} {model} {book[:44]:44s} o={o:7d} z={z:.1f} → IoC fenêtre suivante = {g:.3f}'
              f' ({"CONFIRMÉ" if g > 1.4 else "non reproduit"})')
    print(f'\nBilan : {conf} confirmé(s) ; z max sur le LP = {max(maxima):.1f} ; temps total {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
