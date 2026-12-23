"""Vérification sceptique d'E52 (clé-livre continue d'une section à l'autre).

Ce script n'écrit rien d'autre que sa sortie standard et ne modifie pas E52 : il IMPORTE le pipeline
d'experiences/e52_cle_continue_sections.py (analyse, faux_lp, bruit_lp…) et le relance avec d'autres graines.

Parties :
 A. Relance complète de la partie « Liber Primus » (5 livres × 4 translittérations). Le pipeline est déterministe
    pour une clé donnée (nuls par permutations à graines fixes), donc les maxima doivent être IDENTIQUES à ceux
    de resultats/e52_cle_continue_sections.txt ; comparaison automatique ligne par ligne.
 B. Témoins positifs avec une graine NOUVELLE (5299), dont des conditions non testées par E52 :
    0,2 % (reproduction), 0,5 % et 1 % d'insertions/suppressions, clé tirée d'un PETIT livre (Blake 1934, Liber AL
    en LATIN26), pour vérifier que la puissance annoncée ne dépend pas d'Emerson.
 C. Nul de bruit contre les PETITS livres (Liber AL, Blake 45315), qu'E52 n'a pas mesuré (nul contre Emerson seul).
 D. Contrôles de cohérence : ordre et tailles des sections, position invalide en tête de section.
Seuils : ceux d'E52, inchangés (z_AB ≥ 5,5 ; z_S ≥ 6,0 contigu ; z_S ≥ 6,5 saut).
Usage : python3 -m experiences.e52_cle_continue_sections_verif > resultats/e52_cle_continue_sections_verif.txt
"""
import re
import time

import numpy as np

import experiences.e43_cle_livre_tolerante as E
import experiences.e52_cle_continue_sections as X
from lp import corpus as C

T0 = time.time()


def log(*a):
    print(*a, flush=True)


def reseed(s):
    """Les générateurs de témoins d'E43 et d'E52 utilisent des RNG globaux de module : on les remplace tous les deux."""
    r = np.random.default_rng(s)
    E.RNG = r
    X.RNG = r


def temoin(label, stream, cle, rate, gen=False):
    secs, etat = X.faux_lp(stream, rate, (0, 0), gen)
    res = X.analyse(secs, cle)
    r, d = X.bilan_temoin(res, etat)
    if d is None:
        log(f'  [{label}] bon chemin ABSENT ; z_AB max {res[0]["zab"]:.1f}  [{time.time() - T0:.0f} s]')
        return 0, {n: 0 for n in X.COURTES}
    parts, ok_s = [], {}
    for n in X.COURTES:
        z, dl, op = d['zs'][n]
        vf = X.etat_vrai(etat, n, 'last')
        ok = z >= X.T_S and abs(op + dl - vf) <= 6
        ok_s[n] = int(ok)
        t = f'{n} {z:.1f}{"+" if ok else "-"}'
        if n in d['zsaut']:
            t += f'/saut {d["zsaut"][n][0]:.1f}'
        parts.append(t)
    fmax = max((max(z for z, _, _ in x['zs'].values()) for x in res if x is not d), default=float('nan'))
    log(f'  [{label}] rang {r}, z_AB {d["zab"]:.1f} ; ' + ' ; '.join(parts) + f' ; faux max z_S {fmax:.1f}'
        f'  [{time.time() - T0:.0f} s]')
    return int(d['zab'] >= X.T_AB), ok_s


def main():
    log('Vérification sceptique d\'E52 — clé-livre continue d\'une section à l\'autre\n')
    # ---------- D. cohérence ----------
    noms = [s.name for s in C.unsolved()]
    log(f'D. Sections de C.unsolved() : {noms}')
    log(f'   ORDRE E52 = {X.ORDRE} ; même ensemble : {sorted(noms) == sorted(X.ORDRE)} ; ordre naturel identique : '
        f'{noms == X.ORDRE} ; total {X.NTOT} runes')
    u, v, wins, front, wsec = X.prepare(X.SECS)
    log(f'   positions invalides en tête de section : {all(not v[X.STARTS[n]] for n in X.ORDRE)} ; '
        f'fenêtres longues {len(wins)}, frontières marquées {int(front.sum())} (attendu 4)')
    log(f'   taux de doublets du LP : {np.mean(~v[1:]):.5f} (≈ 1/151 = {1/151:.5f}, frontières comprises)\n')

    from experiences.e17_cle_livre_regroupee import fetch
    from experiences.e18_regroupement_etendu import liber_al
    textes = {'Emerson 2944': fetch(2944), 'Liber AL': liber_al(), 'Blake 45315': fetch(45315),
              'Blake 1934': fetch(1934), 'Mabinogion 5160': fetch(5160)}
    TR = {n: E.translits(t) for n, t in textes.items()}
    CLES = {n: {k: E.Cle(a) for k, a in d.items()} for n, d in TR.items()}

    # ---------- A. relance LP ----------
    log('A. Relance de la partie Liber Primus et comparaison avec resultats/e52_cle_continue_sections.txt')
    ref = {}
    pat = re.compile(r'^\s+(\S.*?)\s*/(\S+)\s+z_AB max ([\d.\-]+) \(départ (\d+)\) ; z_S max contigu : (.*?) ; saut : (.*?)\s+\[')
    for line in open('resultats/e52_cle_continue_sections.txt', encoding='utf-8'):
        m = pat.match(line)
        if m:
            ref[(m.group(1).strip(), m.group(2))] = (m.group(3), m.group(4), m.group(5), m.group(6))
    ndiff, all_ab, all_s, all_saut = 0, [], [], []
    for book in CLES:
        for tr in X.TRS:
            res = X.analyse(X.SECS, CLES[book][tr])
            best = res[0]
            per = ', '.join(f'{n} {max(d["zs"][n][0] for d in res):.1f}' for n in X.COURTES)
            pers = ', '.join(f'{n} {max(d["zsaut"][n][0] for d in res if d["zsaut"]):.1f}' for n in X.COURTES)
            mine = (f'{best["zab"]:.2f}', str(best['start']), per, pers)
            same = ref.get((book, tr)) == mine
            ndiff += not same
            all_ab += [d['zab'] for d in res]
            all_s += [z for d in res for z, _, _ in d['zs'].values()]
            all_saut += [z for d in res for z, _, _ in d['zsaut'].values()]
            log(f'  {book:16s}/{tr:9s} z_AB {mine[0]} (départ {mine[1]}) ; contigu {per} ; saut {pers} ; '
                f'{"IDENTIQUE" if same else "DIFFÉRENT de " + str(ref.get((book, tr)))}  [{time.time() - T0:.0f} s]')
    log(f'  couples comparés : {len(ref)}, différences : {ndiff}')
    for nom, a, t in (('z_AB', all_ab, X.T_AB), ('z_S contigu', all_s, X.T_S), ('z_S saut', all_saut, X.T_SAUT)):
        a = np.array(a)
        log(f'  LP {nom:12s}: n={a.size}, moyenne {a.mean():.2f}, é.-t. {a.std():.2f}, max {a.max():.2f}, '
            f'≥ seuil {t} : {int((a >= t).sum())}')
    # z_AB de chaque couple pris seul (le max par couple ne doit pas révéler un livre/translittération isolé)
    log('')

    # ---------- B. témoins positifs, graine nouvelle ----------
    reseed(5299)
    log('B. Témoins positifs, graine 5299 (« + » = z_S ≥ 6,0 ET état final à ±6 du vrai ; saut affiché pour info)')
    em = TR['Emerson 2944']
    conds = [('Emerson LP 0,2 %', em['LP'], CLES['Emerson 2944']['LP'], 0.002, False, 2),
             ('Emerson LP 0,5 %', em['LP'], CLES['Emerson 2944']['LP'], 0.005, False, 1),
             ('Emerson LP 1 %', em['LP'], CLES['Emerson 2944']['LP'], 0.01, False, 2),
             ('Emerson LP 1 % + table F[k](p)', em['LP'], CLES['Emerson 2944']['LP'], 0.01, True, 1),
             ('Blake 1934 LP 0,2 %', TR['Blake 1934']['LP'], CLES['Blake 1934']['LP'], 0.002, False, 1),
             ('Liber AL LATIN26 0,2 %', TR['Liber AL']['LATIN26'], CLES['Liber AL']['LATIN26'], 0.002, False, 1)]
    for label, stream, cle, rate, gen, nrep in conds:
        L, S = 0, {n: 0 for n in X.COURTES}
        for _ in range(nrep):
            l1, s1 = temoin(label, stream, cle, rate, gen)
            L += l1
            for n in X.COURTES:
                S[n] += s1[n]
        log(f'    -> {label}: long {L}/{nrep} ; ' + ', '.join(f'{n} {S[n]}/{nrep}' for n in X.COURTES))
    log('')

    # ---------- C. nul de bruit contre les petits livres ----------
    log('C. Nul de bruit (chaînes uniformes, doublets 1/151) contre les petits livres, translittération LP')
    zab, zs = [], []
    for b in range(2):
        secs = X.bruit_lp()
        for book in ('Liber AL', 'Blake 45315'):
            res = X.analyse(secs, CLES[book]['LP'], saut=False)
            zab += [d['zab'] for d in res]
            zs += [z for d in res for z, _, _ in d['zs'].values()]
        log(f'  bruit {b} fait  [{time.time() - T0:.0f} s]')
    for nom, a, t in (('z_AB', zab, X.T_AB), ('z_S contigu', zs, X.T_S)):
        a = np.array(a)
        log(f'  {nom:12s}: n={a.size}, moyenne {a.mean():.2f}, é.-t. {a.std():.2f}, max {a.max():.2f}, '
            f'≥ seuil {t} : {int((a >= t).sum())}')
    log(f'\nDurée totale : {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
