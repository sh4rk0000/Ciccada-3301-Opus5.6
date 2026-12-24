"""E57 — Autres TRADUCTIONS et ÉDITIONS hors Gutenberg, passées au détecteur de clé-livre continu et tolérant (E52).

Limite rappelée au RAPPORT §26 : un négatif « clé-livre » ne vaut que pour l'édition exacte testée ; une autre
traduction est un tout autre texte-clé. Le corpus local (E37, E53) et Gutenberg (E25, E55, E56) ne contiennent en
général qu'UNE traduction de chaque texte. On rassemble ici des traductions et éditions absentes du corpus local,
de textes liés aux thèmes du Liber Primus (koan, divinité, émergence, sagesse, « question all things »…) :
  - Tao Te Ching : une soixantaine de traductions anglaises (pages HTML de terebess.hu ; Legge exclu, déjà local) ;
  - zen : Mumonkan (Yamada, Blyth, Sekida, Aitken, Cleary, Shibayama…, PDF de terebess.hu), Sutra du Diamant,
    Sutra de l'Estrade, Huang Po (Blofeld), Two Zen Classics (Sekida : Mumonkan + Blue Cliff Record) ;
  - gnose et hermétisme : Évangile de Thomas (autres traductions), Nag Hammadi Library (Robinson), Hermetica
    (Scott, Copenhaver, Chambers), Divine Pymander 1650 (OCR), Sepher Yetzirah (Westcott 1893, Kaplan) ;
  - Livre d'Hénoch (Laurence, Charles 1893 et 1912, 2 Hénoch de Morfill) ;
  - Inde et bouddhisme : Bhagavad Gita (Telang, Besant, Judge, Prabhupada, Shankara/Sastri, Radhakrishnan),
    Upanishads (Hume, Müller), Dhammapada (Wagiswara & Saunders, Narada) ;
  - Nietzsche (Zarathoustra, trad. Tille), Marc Aurèle (Jackson, Gataker, Hammond…), Agrippa (Philosophie occulte,
    éd. 1651 et 1898), Mabinogion (Ellis & Lloyd), Blake (Jerusalem), Whitman (Leaves of Grass 1855),
    Tchouang-tseu (Giles, Lin Yutang, Watson), Yi King (Legge), Crowley (Book of Lies, Magick Without Tears,
    Eight Lectures, Confessions — éditions OCR), The Psychedelic Experience (Leary).
Les PDF/OCR contiennent introductions et notes : la clé, si c'était l'un de ces livres, serait le corps du texte,
interrompu par ces ajouts ; E52 tolère les sauts aux frontières de sections, pas les notes intercalées. C'est une
limite (notée dans le résumé), pas une raison de ne pas tester.
Seuils d'E52 fixés d'avance (z_AB ≥ 5,5 ; z_S contigu ≥ 6,0 ; z_S saut ≥ 6,5), translittérations LP et LATIN26.

Deux temps :
  python3 -m experiences.e57_editions_hors_gutenberg telecharger        # une requête à la fois, ≥ 1,6 s d'écart
  python3 -m experiences.e57_editions_hors_gutenberg balayer PART NPARTS
Textes nettoyés : sources/textes/e57/ (non suivi par git) ; pages brutes : sources/e57_brut/ ;
manifeste : resultats/e57_manifeste.tsv.
"""
import html
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse

from experiences.e17_cle_livre_regroupee import CACHE, HERE
from experiences.e43_cle_livre_tolerante import translits, Cle
import experiences.e52_cle_continue_sections as E52

DOSSIER = os.path.join(CACHE, 'e57')
BRUT = os.path.join(HERE, 'sources', 'e57_brut')
MANIFESTE = os.path.join(HERE, 'resultats', 'e57_manifeste.tsv')
TRS = ('LP', 'LATIN26')
UA = 'Mozilla/5.0 (compatible; text-research-script/1.0)'
PAUSE = 1.6
MIN_LETTRES = 20000
TB = 'https://terebess.hu/'

# ---------------- liste des candidats : (nom, famille, titre, traduction/édition, type, spécification) ----------------
# types : 'web' (une page HTML/texte), 'pdf' (un PDF, converti par pdftotext), 'ia' (identifiant archive.org :
# tous les fichiers *_djvu.txt de l'item, concaténés dans l'ordre).
TAO = {  # page terebess.hu/english/tao/<slug>.html -> traducteur
    'addiss': 'Addiss & Lombardo', 'anon': 'anonyme', 'bahm': 'Archie Bahm', 'beck': 'Sanderson Beck',
    'blakney': 'R. B. Blakney', 'Wieger-Bryce': 'Wieger / Derek Bryce', 'bullen': 'Bullen', 'bynner': 'Witter Bynner',
    'byrn': 'Tom Byrn', 'chan': 'Wing-tsit Chan', 'c-h-chen': 'C. H. Chen', 'cheng': 'Lin Cheng', 'e-m-chen': 'Ellen M. Chen',
    'Chou-Wing-Chohan': 'Chou Wing Chohan', 'Chang': 'Chang', 'clatfelter': 'Clatfelter', 'Cleary': 'Thomas Cleary',
    'crowley': 'Aleister Crowley', 'duyvendak': 'J. J. L. Duyvendak', 'gia': 'Gia-fu Feng & Jane English',
    'ganson': 'Ganson', 'tamgibbs': 'Tam Gibbs', 'gong': 'Gong', 'hansen': 'Chad Hansen', 'henricks': 'Robert Henricks',
    'henricks2': 'Robert Henricks (Guodian)', 'heysinger': 'I. W. Heysinger', 'ron': 'Ron Hogan', 'mantak': 'Mantak Chia',
    'kunesh': 'Kunesh', 'ramsay': 'Ramsay', 'lafargue': 'Michael LaFargue', 'lau': 'D. C. Lau', 'Lin': 'Paul J. Lin',
    'ChengLin': 'Cheng Lin', 'lindauer': 'David Lindauer', 'DerekLin': 'Derek Lin', 'yutang': 'Lin Yutang',
    'ludd': 'Ludd', 'Lynn': 'Richard John Lynn', 'mabry': 'John Mabry', 'mair': 'Victor Mair', 'Marshall': 'Marshall',
    'mccarrol': 'McCarroll', 'mcdonald': 'J. H. McDonald', 'merel': 'Peter Merel', 'mitchell': 'Stephen Mitchell',
    'moran': 'Moran', 'redpine': 'Red Pine', 'rivenrock': 'Rivenrock', 'rosenthal': 'Stan Rosenthal',
    'sarbatoare': 'Sarbatoare', 'shimomisse': 'Eiichi Shimomissé', 'taiyi': 'Tai Yi', 'trottier': 'Trottier',
    'tuffley': 'David Tuffley', 'waley': 'Arthur Waley', 'worldpeace': 'World Peace', 'wrigley': 'Wrigley',
    'wu': 'John C. H. Wu', 'LiuQixuan': 'Liu Qixuan', 'Wing': 'R. L. Wing', 'YiWu': 'Yi Wu',
}
SOURCES = [(f'tao_{s}', 'Tao Te Ching', 'Tao Te Ching', t, 'web', TB + f'english/tao/{s}.html') for s, t in TAO.items()]
SOURCES += [
    # --- zen ---
    ('mumonkan_yamada', 'Zen', 'Mumonkan (texte seul)', 'Kōun Yamada', 'pdf', TB + 'zen/Mumon.pdf'),
    ('mumonkan_blyth', 'Zen', 'Mumonkan', 'R. H. Blyth', 'pdf', TB + 'zen/MumonkanBlyth.pdf'),
    ('mumonkan_blyth_morse', 'Zen', 'The Gateless Gate', 'Blyth, ill. Mark Morse', 'pdf', TB + 'zen/GatelessGate-MarkMorse.pdf'),
    ('mumonkan_seungsahn', 'Zen', 'The Barrier That Has No Gate', 'Seung Sahn / Paul Lynch', 'pdf', TB + 'zen/Wumenguan.pdf'),
    ('mumonkan_gat', 'Zen', 'The Gateless Gate (livre complet)', 'Kōun Yamada (Wisdom, 2004)', 'pdf', TB + 'zen/gat.pdf'),
    ('mumonkan_sekida', 'Zen', 'The Gateless Gate', 'Katsuki Sekida', 'pdf', TB + 'zen/SekidaMumonkan.pdf'),
    ('mumonkan_cleary', 'Zen', "Wumen's Gate", 'J. C. Cleary', 'pdf', TB + 'zen/J.C.Cleary-WumenGate.pdf'),
    ('mumonkan_addiss', 'Zen', 'Wumenguan', 'Stephen Addiss', 'pdf', TB + 'zen/wumenkuan-addiss.pdf'),
    ('mumonkan_aitken', 'Zen', 'The Gateless Barrier', 'Robert Aitken', 'pdf', TB + 'zen/gateless-barrier.pdf'),
    ('mumonkan_gatele', 'Zen', 'The Gateless Barrier: Zen Comments on the Mumonkan', 'Zenkei Shibayama (OCR)', 'pdf', TB + 'zen/mesterek/gatele.pdf'),
    ('mumonkan_gateless_gate', 'Zen', 'The Gateless Gate (texte seul)', 'terebess gateless-gate.pdf (anonyme)', 'pdf', TB + 'zen/mesterek/gateless-gate.pdf'),
    ('mumonkan_shimomisse', 'Zen', 'The Gateless Gate (comparatif)', 'Shimomissé, Blyth, Sekida, Addiss (page comparative)', 'web', TB + 'zen/mumonkan-eng.html'),
    ('mumonkan_ishii', 'Zen', 'The Wu-men kuan', 'Ishii Shūdō', 'pdf', TB + 'zen/IshiiShudo-Wumenkuan.pdf'),
    ('zen_two_classics_sekida', 'Zen', 'Two Zen Classics (Mumonkan + Hekiganroku)', 'Sekida & Grimstone', 'ia',
     'two-zen-classics-the-gateless-gate-and-the-blue-cliff-kazuki-sekida-a.-v.-grimstone-2005'),
    ('zen_huangpo_blofeld', 'Zen', 'The Zen Teaching of Huang Po', 'John Blofeld 1958', 'ia', 'in.gov.ignca.27657'),
    ('zen_diamond_sutra', 'Zen', 'The Diamond Sutra', 'terebess (anglais)', 'web', TB + 'english/diamond.html'),
    ('zen_platform_sutra', 'Zen', 'The Platform Sutra of the Sixth Patriarch', 'terebess (anglais)', 'web', TB + 'zen/huineng-eng.html'),
    ('zen_three_sutras', 'Zen', 'Three Zen Sutras', 'terebess three.pdf', 'pdf', TB + 'english/three.pdf'),
    ('leary_psychedelic_experience', 'Zen', 'The Psychedelic Experience (Bardo Thödol)', 'Leary, Metzner, Alpert', 'web',
     TB + 'english/lexikon/leary.html'),
    # --- Tchouang-tseu, Yi King ---
    ('chuangtzu_giles_1889', 'Taoïsme', 'Chuang Tzu, mystic, moralist…', 'H. A. Giles 1889', 'ia', 'chuangtzumysticm00chua'),
    ('chuangtzu_linyutang', 'Taoïsme', 'Chuang Tzu', 'Lin Yutang (OCR)', 'ia', 'chuangtzulinyutangtranslationocr_525_o'),
    ('chuangtzu_watson', 'Taoïsme', 'Chuang Tzu: Basic Writings', 'Burton Watson', 'ia',
     'burton-watson-chuang-tzu-basic-writings-columbia-university-press-1996'),
    ('iching_legge', 'Taoïsme', 'I Ching (SBE 16)', 'James Legge 1899', 'ia', 'iching00jame'),
    # --- gnose, hermétisme, kabbale ---
    ('thomas_scholars_version', 'Gnose', 'Gospel of Thomas, Scholars Version', 'Patterson & Meyer', 'ia', 'GospelOfThomasScholarsVersion'),
    ('thomas_spiritquest', 'Gnose', 'The Gospel of Thomas', 'SpiritQuest 2014', 'ia', 'TheGospelOfThomas'),
    ('thomas_hamer', 'Gnose', 'The Gospel of Thomas (commentaire, 2015)', 'G. Hamer', 'ia', 'the-gospel-of-thomas'),
    ('nag_hammadi_robinson', 'Gnose', 'The Nag Hammadi Library in English', 'J. M. Robinson (éd.) 1988', 'ia',
     'naghammadilibrarythe3rded.jmrobinson1988'),
    ('hermetica_copenhaver', 'Hermétisme', 'Hermetica', 'Brian Copenhaver', 'ia',
     'hermetica-_-the-greek-corpus-hermeticum-and-the-latin-asclepius-in-a-new-english'),
    ('hermetica_scott_vol3', 'Hermétisme', 'Hermetica (vol. 3)', 'Walter Scott 1926', 'ia', 'hermetica0003walt'),
    ('hermes_chambers', 'Hermétisme', 'Theological and Philosophical Works of Hermes', 'J. D. Chambers 1882', 'ia', 'theologicalphilo00hermrich'),
    ('pymander_1650', 'Hermétisme', 'The Divine Pymander in XVII books', 'Everard 1650 (OCR)', 'ia', 'hermetica'),
    ('yetzirah_westcott_1893', 'Kabbale', 'Sepher Yetzirah', 'W. W. Westcott 1893', 'ia', 'sepheryetzirahb00rittgoog'),
    ('yetzirah_kaplan', 'Kabbale', 'Sefer Yetzirah', 'Aryeh Kaplan 1997', 'ia', 'sefer-yetzirah-the-book-of-creation-1997-aryeh-kaplan'),
    ('yetzirah_mordell', 'Kabbale', 'The origin of letters and numerals (Sefer Yetzirah)', 'P. Mordell 1914', 'ia', 'originoflettersn00mord'),
    # --- Hénoch ---
    ('enoch_laurence_1883', 'Hénoch', 'The Book of Enoch the Prophet', 'Richard Laurence 1883', 'ia', 'bookofenochproph00laur'),
    ('enoch_charles_1893', 'Hénoch', 'The Book of Enoch', 'R. H. Charles 1893', 'ia', 'thebookofenoch00unknuoft'),
    ('enoch_charles_1912', 'Hénoch', 'The Book of Enoch, or 1 Enoch', 'R. H. Charles 1912', 'ia', 'cu31924067146773'),
    ('enoch2_morfill_1896', 'Hénoch', 'The Book of the Secrets of Enoch', 'Morfill & Charles 1896', 'ia', 'bookofsecretsofe00morf'),
    # --- Inde, bouddhisme ---
    ('gita_telang_sbe8', 'Inde', 'Bhagavadgita (SBE 8)', 'K. T. Telang 1882', 'ia', 'india.history.resource.89585'),
    ('gita_besant_1896', 'Inde', 'The Bhagavad Gita', 'Annie Besant 1896', 'ia', 'bhagavadgt00besagoog'),
    ('gita_besant_das_1905', 'Inde', 'The Bhagavad Gita', 'Besant & Bhagavan Das 1905', 'ia', 'wg1100'),
    ('gita_judge_1920', 'Inde', 'Bhagavad-gita, the book of devotion', 'W. Q. Judge', 'ia', 'bhagavadgitabook00judg'),
    ('gita_prabhupada_1972', 'Inde', 'Bhagavad-Gita As It Is (1972)', 'Prabhupada', 'ia', 'bhagavadgitaasitisoriginal1972edition'),
    ('gita_shankara_sastri', 'Inde', 'Bhagavad-Gita with the commentary of Shankara', 'A. M. Sastri', 'ia',
     'Bhagavad-Gita.with.the.Commentary.of.Sri.Shankaracharya'),
    ('gita_radhakrishnan', 'Inde', 'The Bhagavad Gita', 'S. Radhakrishnan', 'ia', 'BhagavadGitaBySRadhakrishnan'),
    ('upanishads_hume', 'Inde', 'The Thirteen Principal Upanishads', 'R. E. Hume 1921', 'ia', 'thirteenprincipa00hume'),
    ('upanishads_muller_1', 'Inde', 'The Upanishads, part 1 (SBE 1)', 'Max Müller 1879', 'ia', 'upanishads01ml'),
    ('upanishads_muller_2', 'Inde', 'The Upanishads, part 2 (SBE 15)', 'Max Müller 1884', 'ia', 'upanishads02ml'),
    ('dhammapada_wagiswara', 'Inde', "The Buddha's Way of Virtue", 'Wagiswara & Saunders 1912', 'ia', 'buddhaswayvirtu00saungoog'),
    ('dhammapada_narada', 'Inde', 'Dhammapada', 'Narada Thera 1993', 'ia', 'DhammapadaWithNotes'),
    # --- philosophie, littérature ---
    ('zarathustra_tille_1896', 'Philosophie', 'Thus Spake Zarathustra', 'Alexander Tille 1896', 'ia', 'thusspakezarathu00nietiala'),
    ('zarathustra_tille_1908', 'Philosophie', 'Thus Spake Zarathustra', 'Alexander Tille 1908', 'ia', 'thusspakezaralt00nietuoft'),
    ('marc_aurele_jackson', 'Philosophie', 'Meditations', 'John Jackson 1906', 'ia', 'meditationstrans00marcuoft'),
    ('marc_aurele_gataker', 'Philosophie', 'Meditations', 'Thomas Gataker 1749', 'ia', 'meditationsempe00gatagoog'),
    ('marc_aurele_1900', 'Philosophie', 'The Meditations of Marcus Aurelius', 'éd. 1900 (toronto)', 'ia', 'themeditationsof00marcuoft'),
    ('marc_aurele_1906', 'Philosophie', 'Meditations', 'éd. 1906 (toronto)', 'ia', 'meditations00marcuoft'),
    ('marc_aurele_hammond', 'Philosophie', 'Meditations', 'Martin Hammond', 'ia',
     'marcus-aurelius-emperor-of-rome-martin-hammond-diskin-clay-meditations'),
    ('agrippa_1898_whitehead', 'Occultisme', 'Three Books of Occult Philosophy', 'Freake, éd. Whitehead 1898', 'ia', 'cu31924028928236'),
    ('agrippa_1651', 'Occultisme', 'Three Books of Occult Philosophy', 'J. F. (Freake) 1651', 'ia', 'threebooksoccult'),
    ('agrippa_fourth_book_1655', 'Occultisme', 'Fourth Book of Occult Philosophy', 'Robert Turner 1655', 'ia',
     'henry-cornelius-agrippas-fourth-book-of-occult-philosophy_202102'),
    ('barrett_magus_1801', 'Occultisme', 'The Magus', 'Francis Barrett 1801', 'ia', 'b22006795'),
    ('mabinogion_ellis_lloyd_1', 'Celtique', 'The Mabinogion, vol. 1', 'Ellis & Lloyd 1929', 'ia', 'mabinogionnewtra0000elli'),
    ('mabinogion_ellis_lloyd_2', 'Celtique', 'The Mabinogion, vol. 2', 'Ellis & Lloyd 1929', 'ia', 'mabinogionnewtra0000unse'),
    ('blake_jerusalem_1877', 'Poésie', 'Jerusalem', 'Blake, éd. 1877', 'ia', 'jerusalememanati00blak'),
    ('blake_jerusalem_1904', 'Poésie', 'Jerusalem', 'Maclagan & Russell 1904', 'ia', 'jerusalemeditedb00blakuoft'),
    ('blake_poetical_sampson_1913', 'Poésie', 'Poetical Works', 'éd. John Sampson 1913', 'ia', 'poeticalworksinc00blakuoft'),
    ('whitman_leaves_1855', 'Poésie', 'Leaves of Grass (1re éd., 1855)', 'Whitman 1855', 'ia', 'whitmanleavesofgrass'),
    # --- Crowley (éditions OCR) ---
    ('crowley_book_of_lies_1913', 'Crowley', 'The Book of Lies', 'éd. 1913 (OCR)', 'ia', 'CrowleyBookOfLies'),
    ('crowley_book_of_law_ia', 'Crowley', 'The Book of the Law', 'éd. OCR archive.org', 'ia', 'CrowleyTheBookOfTheLaw'),
    ('crowley_magick_without_tears', 'Crowley', 'Magick Without Tears', 'OCR archive.org', 'ia', 'magick-without-tears.-aleister-crowley'),
    ('crowley_eight_lectures', 'Crowley', 'Eight Lectures on Yoga', 'OCR archive.org', 'ia', 'aleister-crowley-eight-lectures-on-yoga'),
    ('crowley_confessions_1', 'Crowley', 'The Confessions, vol. 1', 'éd. 1929', 'ia', 'in.ernet.dli.2015.172571'),
]


def curl(url, path):
    r = subprocess.run(['curl', '-sS', '-L', '-f', '-A', UA, '--max-time', '180', '-o', path, url], capture_output=True)
    time.sleep(PAUSE)
    if r.returncode != 0:
        if os.path.exists(path):
            os.remove(path)
        return False
    return True


def fetch(url):
    """Téléchargement avec cache brut ; '' en cas d'échec."""
    os.makedirs(BRUT, exist_ok=True)
    path = os.path.join(BRUT, re.sub(r'[^A-Za-z0-9._-]', '_', url.split('//', 1)[1])[-180:])
    if not os.path.exists(path) and not curl(url, path):
        return '', path
    return open(path, encoding='utf-8', errors='ignore').read(), path


def html_to_text(t):
    if '<' not in t[:5000] and '<' not in t[-5000:]:
        return t
    t = re.sub(r'(?is)<(script|style|head)\b.*?</\1>', ' ', t)
    t = re.sub(r'(?is)<(br|p|div|tr|h\d|li|hr)\b[^>]*>', '\n', t)
    t = html.unescape(re.sub(r'<[^>]+>', ' ', t))
    lines = [re.sub(r'[ \t\xa0]+', ' ', ln).strip() for ln in t.split('\n')]
    nav = re.compile(r'^(terebess|index|home|more english versions|« |back|contents|http)', re.I)
    return '\n'.join(ln for ln in lines if ln and not nav.match(ln) and not re.fullmatch(r'[\d\s.]+', ln))


def pdf_text(url):
    _, path = fetch(url)
    if not os.path.exists(path):
        return ''
    r = subprocess.run(['pdftotext', '-q', '-enc', 'UTF-8', path, '-'], capture_output=True)
    return r.stdout.decode('utf-8', 'ignore')


def ia_text(ident):
    meta, _ = fetch(f'https://archive.org/metadata/{ident}')
    try:
        files = json.loads(meta).get('files', [])
    except ValueError:
        return '', ''
    djvu = sorted(f['name'] for f in files if f['name'].endswith('_djvu.txt'))
    out = []
    for name in djvu:
        url = f'https://archive.org/download/{ident}/' + urllib.parse.quote(name)
        txt, _ = fetch(url)
        out.append(txt)
    return '\n'.join(out), f'https://archive.org/details/{ident}'


def lettres(t):
    return len(re.findall(r'[A-Za-z]', t))


def telecharger():
    os.makedirs(DOSSIER, exist_ok=True)
    rows = []
    for name, fam, title, trad, kind, spec in SOURCES:
        dest = os.path.join(DOSSIER, name + '.txt')
        url = spec if kind != 'ia' else f'https://archive.org/details/{spec}'
        if os.path.exists(dest):
            txt = open(dest, encoding='utf-8').read()
        else:
            try:
                if kind == 'web':
                    txt = html_to_text(fetch(spec)[0])
                elif kind == 'pdf':
                    txt = pdf_text(spec)
                else:
                    txt = ia_text(spec)[0]
            except Exception as e:  # une source qui échoue est simplement notée
                print('échec', name, e)
                txt = ''
            if lettres(txt) > 0:
                open(dest, 'w', encoding='utf-8').write(txt)
        n = lettres(txt)
        etat = 'échec' if n == 0 else ('trop court' if n < MIN_LETTRES else 'ok')
        rows.append((name, fam, title, trad, url, n, etat))
        print(f'{name:40s} {n:9d} {etat}', flush=True)
    with open(MANIFESTE, 'w', encoding='utf-8') as fh:
        fh.write('nom\tfamille\ttitre\ttraduction_ou_edition\tsource\tlettres\tetat\n')
        for r in rows:
            fh.write('\t'.join(map(str, r)) + '\n')


def fichiers():
    ok = set()
    for ln in open(MANIFESTE, encoding='utf-8').read().splitlines()[1:]:
        c = ln.split('\t')
        if c[6] != 'échec':
            ok.add(c[0] + '.txt')
    return [os.path.join(DOSSIER, f) for f in sorted(os.listdir(DOSSIER)) if f in ok]


def balayer(part, nparts):
    files = fichiers()[part::nparts]
    LP = dict(E52.SECS)
    out = os.path.join(HERE, 'resultats', f'e57_editions_hors_gutenberg_part{part}.txt')
    t0 = time.time()
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write(f'E57 partie {part}/{nparts} : {len(files)} textes ; seuils z_AB ≥ {E52.T_AB}, z_S ≥ {E52.T_S}, '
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
        telecharger()
    else:
        balayer(int(sys.argv[2]), int(sys.argv[3]))
