"""Chargement des pages du Liber Primus depuis les transcriptions de relikd (./sources).

Une section est représentée par :
  runes      : liste des indices 0..28 (seules les runes, dans l'ordre)
  word_id    : pour chaque rune, le numéro du mot qui la contient
  pos        : position de la rune dans son mot (0 = première lettre)
  wlen       : longueur du mot qui la contient
  line_break : True si la rune commence une nouvelle ligne de la page (et n'est pas la toute première)
Les retours à la ligne ne séparent PAS les mots (un mot peut être coupé en fin de ligne).
"""
import os
from dataclasses import dataclass, field

from .gematria import INDEX, SEPARATORS

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sources', 'LiberPrayground')
PAGES = os.path.join(ROOT, 'pages')

SOLVED = ['0_warning', '0_welcome', '0_wisdom', '0_koan_1', '0_loss_of_divinity',
          'jpg107-167', 'jpg229', 'p56_an_end', 'p57_parable']
UNSOLVED = ['p0-2', 'p3-7', 'p8-14', 'p15-22', 'p23-26', 'p27-32', 'p33-39', 'p40-53', 'p54-55']


@dataclass
class Section:
    name: str
    runes: list = field(default_factory=list)
    word_id: list = field(default_factory=list)
    pos: list = field(default_factory=list)
    wlen: list = field(default_factory=list)
    line_break: list = field(default_factory=list)
    words: list = field(default_factory=list)  # liste de listes d'indices

    def __len__(self):
        return len(self.runes)


def parse(text, name=''):
    s = Section(name)
    cur, new_line, seen_any = [], False, False

    def close_word():
        nonlocal cur
        if cur:
            s.words.append(cur)
            cur = []

    for ch in text:
        if ch in INDEX:
            if not cur:
                s.word_id.append(len(s.words))
            else:
                s.word_id.append(len(s.words))
            s.pos.append(len(cur))
            cur.append(INDEX[ch])
            s.runes.append(INDEX[ch])
            s.line_break.append(new_line and seen_any)
            new_line, seen_any = False, True
        elif ch in SEPARATORS:
            close_word()
        elif ch == '\n':
            new_line = True
        else:
            # chiffres hexadécimaux (page 56), guillemets, apostrophes : ni rune ni séparateur de mot,
            # sauf s'ils sont entourés d'espaces ; on les traite comme séparateurs pour ne pas souder deux mots.
            if not ch.isspace() and ch not in '"\'':
                close_word()
    close_word()
    s.wlen = [len(s.words[w]) for w in s.word_id]
    return s


def load(name):
    with open(os.path.join(PAGES, name + '.txt'), encoding='utf-8') as fh:
        return parse(fh.read(), name)


def load_plain(name):
    """Texte clair (en runes) d'une section résolue, tel que publié par relikd."""
    with open(os.path.join(PAGES, 'solved_' + name + '.txt'), encoding='utf-8') as fh:
        return parse(fh.read(), name + ' (clair)')


def unsolved():
    return [load(n) for n in UNSOLVED]


def reference_english_words():
    """Corpus de référence : Guerre et Paix translittéré en runes par relikd, un mot par ligne ou séparé par des espaces."""
    path = os.path.join(ROOT, 'data', 'baseline-rune-words.txt')
    with open(path, encoding='utf-8') as fh:
        txt = fh.read()
    words = []
    for tok in txt.split():
        w = [INDEX[c] for c in tok if c in INDEX]
        if w:
            words.append(w)
    return words
