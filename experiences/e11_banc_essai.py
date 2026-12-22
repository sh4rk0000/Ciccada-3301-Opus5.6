"""E11 — Banc d'essai : étalonnage sur les pages résolues, puis batterie des chiffres « historiques » de Cicada
appliqués aux pages non résolues.

Étalonnage : le banc doit dire « CANDIDAT SÉRIEUX » pour le vrai clair des pages résolues chiffrées et
« rejeté » pour leur chiffré brut ou pour du bruit.
Batterie (pages non résolues, section par section puis ensemble) : texte brut, atbash, 29 décalages,
atbash + décalages, Vigenère DIVINITY / FIRFUMFERENFE et autres mots-clés du livre (les deux sens, avec et
sans atbash), flux totient de la page 56 (p = c ∓ (q_i − 1)), avec et sans interruption sur chaque ᚠ.
"""
import numpy as np

from lp import corpus as C
from lp import banc
from lp.gematria import N, F, INDEX, nth_primes, atbash

rng = np.random.default_rng(3301)
PR = nth_primes(4000)

KEYWORDS = ['ᛞᛁᚢᛁᚾᛁᛏᚣ', 'ᚠᛁᚱᚠᚢᛗᚠᛖᚱᛖᚾᚠᛖ', 'ᚳᛁᚱᚳᚢᛗᚠᛖᚱᛖᚾᚳᛖ', 'ᛁᚾᛋᛏᚪᚱ', 'ᛈᚱᛁᛗᚪᛚᛁᛏᚣ', 'ᛞᛁᚢᛁᚾᛁᛏᚣᚹᛁᚦᛁᚾ',
            'ᛈᛁᛚᚷᚱᛁᛗ', 'ᚳᛁᚳᚪᛞᚪ', 'ᛈᚪᚱᚪᛒᛚᛖ', 'ᛖᛗᛖᚱᚷᛖ', 'ᛋᚻᚪᛞᚩᚹᛋ', 'ᚩᛒᛋᚳᚢᚱᚪ', 'ᛗᚩᛒᛁᚢᛋ', 'ᚳᚪᛒᚪᛚ',
            'ᛏᚩᛏᛁᛖᚾᛏ', 'ᛚᛁᛒᛖᚱᛈᚱᛁᛗᚢᛋ', 'ᛁᚾᛏᚢᛋ']


def stream(cipher, key_at, sign, skipF):
    out, j = [], 0
    for c in cipher:
        if skipF and c == F:
            out.append(F)
            continue
        out.append((c - sign * key_at(j)) % N)
        j += 1
    return out


def hypotheses():
    yield 'brut', lambda c: c
    for at in (False, True):
        for s in range(1, N):
            yield f'{"atbash+" if at else ""}décalage {s}', (lambda c, s=s, at=at: [((atbash(x) if at else x) + s) % N for x in c])
    yield 'atbash', lambda c: [atbash(x) for x in c]
    for kw in KEYWORDS:
        key = [INDEX[r] for r in kw]
        for sign in (1, -1):
            for at in (False, True):
                for skip in (False, True):
                    name = f'Vigenère {kw} {"−" if sign > 0 else "+"}{" atbash" if at else ""}{" interr." if skip else ""}'
                    yield name, (lambda c, key=key, sign=sign, at=at, skip=skip:
                                 stream([atbash(x) for x in c] if at else c, lambda j: key[j % len(key)], sign, skip))
    for sign in (1, -1):
        for skip in (False, True):
            for off in (0, 1, 2):
                yield (f'totient page 56 {"−" if sign > 0 else "+"} décal. {off}{" interr." if skip else ""}',
                       lambda c, sign=sign, skip=skip, off=off: stream(c, lambda j: PR[j + off] - 1, sign, skip))


def calibrate():
    print('== Étalonnage sur les pages résolues')
    enc = ['0_welcome', '0_koan_1', 'jpg107-167', '0_warning', 'p56_an_end']
    plain = {n: C.load_plain(n).runes for n in enc}
    ciph = {n: C.load(n).runes for n in enc}
    noise = {n: list(rng.integers(0, N, len(r))) for n, r in ciph.items()}
    for label, cand in (('vrai clair', plain), ('chiffré brut', ciph), ('bruit uniforme', noise)):
        sc = banc.evaluate(cand, rng)
        print(f"  {label:15s} LM = {sc['lm']:.3f}  phrases premières {sc['phrases_premieres'][0]}/{sc['phrases_premieres'][1]}"
              f" (z = {sc['z_premieres']:+.1f})  → {banc.verdict(sc)}")


def battery():
    print('\n== Batterie sur les 9 sections non résolues (ensemble)')
    secs = {s.name: s.runes for s in C.unsolved()}
    rows = []
    for name, f in hypotheses():
        cand = {n: f(r) for n, r in secs.items()}
        sc = banc.evaluate(cand, rng, T=60)
        rows.append((sc['lm'], name, sc))
    rows.sort(key=lambda t: -t[0])
    print(f'  {len(rows)} hypothèses testées ; les 8 meilleures au modèle de langue :')
    for lmv, name, sc in rows[:8]:
        print(f"  {name:45s} LM = {lmv:.3f}  z premières = {sc['z_premieres']:+.1f}  ᛞᛄᚢ•ᛒᛖᛁ = {sc['djubei']}/6  → {banc.verdict(sc)}")
    best_z = max(rows, key=lambda t: t[2]['z_premieres'])
    print(f"  meilleur z de phrases premières : {best_z[1]} (z = {best_z[2]['z_premieres']:+.1f})")
    print(f"  verdicts : {sum(banc.verdict(r[2]) != 'rejeté' for r in rows)} non rejetés sur {len(rows)}")


def recheck(name='totient page 56 − décal. 2 interr.'):
    """Le meilleur z de phrases premières de la batterie, recalculé avec 2 000 permutations et comparé au
    maximum attendu sur 206 candidats aléatoires (effet des tests multiples)."""
    secs = {s.name: s.runes for s in C.unsolved()}
    f = dict(hypotheses())[name]
    cand = {n: f(r) for n, r in secs.items()}
    k, n, z = banc.prime_sentence_z(cand, rng, T=2000)
    zs = [banc.prime_sentence_z({m: list(rng.integers(0, N, len(r))) for m, r in secs.items()}, rng, T=60)[2]
          for _ in range(206)]
    print(f'\n== Contre-vérification de « {name} » : {k}/{n} phrases premières, z = {z:+.2f} (2 000 permutations) ;'
          f' maximum sur 206 candidats aléatoires : {max(zs):+.2f} ; LM = {banc.evaluate(cand, rng, T=10)["lm"]:.3f}'
          ' (niveau du bruit) → faux positif dû aux tests multiples')


if __name__ == '__main__':
    calibrate()
    battery()
    recheck()
