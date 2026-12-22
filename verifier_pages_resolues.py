"""PORTE DE CONTRÔLE : les 9 sections résolues doivent être reproduites rune pour rune.

Si ce script échoue, aucun résultat sur les pages non résolues ne vaut quelque chose
(transcription, alphabet ou convention faux).
"""
import sys

from lp import corpus as C
from lp.ciphers import vigenere, totient_primes, atbash_all, shift, find_interrupts
from lp.gematria import INDEX, nth_primes, to_latin


def key(word_runes):
    return [INDEX[r] for r in word_runes]


DIVINITY = key('ᛞᛁᚢᛁᚾᛁᛏᚣ')            # D I U I N I T Y
FIRFUMFERENFE = key('ᚠᛁᚱᚠᚢᛗᚠᛖᚱᛖᚾᚠᛖ')   # F I R F U M F E R E N F E
PRIMES = nth_primes(2000)

METHODS = {
    '0_warning':          ('atbash', lambda c, I: atbash_all(c), None),
    '0_welcome':          ('Vigenère DIVINITY + interruptions', lambda c, I: vigenere(c, DIVINITY, I),
                           lambda j: DIVINITY[j % 8]),
    '0_wisdom':           ('texte clair', lambda c, I: c, None),
    '0_koan_1':           ('atbash puis décalage +3', lambda c, I: shift(atbash_all(c), 3), None),
    '0_loss_of_divinity': ('texte clair', lambda c, I: c, None),
    'jpg107-167':         ('Vigenère FIRFUMFERENFE + interruptions', lambda c, I: vigenere(c, FIRFUMFERENFE, I),
                           lambda j: FIRFUMFERENFE[j % 13]),
    'jpg229':             ('texte clair', lambda c, I: c, None),
    'p56_an_end':         ('p = c - φ(premier_i) + interruptions', lambda c, I: totient_primes(c, I),
                           lambda j: PRIMES[j] - 1),
    'p57_parable':        ('texte clair', lambda c, I: c, None),
}


def main():
    ok_all = True
    for name in C.SOLVED:
        label, dec, key_at = METHODS[name]
        c, p = C.load(name).runes, C.load_plain(name).runes
        inter = find_interrupts(c, p, key_at) if key_at else []
        out = dec(c, inter)
        bad = sum(a != b for a, b in zip(out, p))
        ok = bad == 0 and len(out) == len(p)
        ok_all &= ok
        print(f"{'OK ' if ok else 'ÉCHEC'} {name:20s} {len(c):4d} runes  {label:42s} interruptions={inter}")
        print(f"      « {to_latin(out[:60])}… »")
    print('\nPORTE :', 'RÉUSSIE — les 9 sections résolues sont reproduites.' if ok_all else 'ÉCHOUÉE')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
