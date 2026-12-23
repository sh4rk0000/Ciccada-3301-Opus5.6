"""E43 — vérification sceptique du « détecteur de clé-livre tolérant aux décalages ».

On réutilise les fonctions d'E43 par import (le fichier d'E43 n'est pas modifié) et l'on ajoute des contrôles que
l'agent n'a pas faits. Le seuil reste celui d'E43 (z_AB ≥ 5,5), fixé avant le Liber Primus ; les nouveaux tests sur
le LP (V5) sont comptés dans la correction pour tests multiples.

  V1  Reproduction EXACTE de la phase Liber Primus d'E43 (detect est déterministe : permutations à graines fixes) :
      5 sections × 5 livres × 4 translittérations ; on compare le max de z_AB par couple à la sortie d'E43.
  V2  Témoins positifs plus exigeants (graine indépendante, RNG d'E43 remplacé) :
      a) chiffre en chaîne GÉNÉRAL s = 1 + F[p, k] (table arbitraire, une permutation par lettre de clé),
         pas la forme σ(p) + τ(k) ;
      b) 0,2 % d'indels, 8 répétitions (E43 n'en avait que 4 : 4/4 donne un IC95 % de puissance ≥ 40 % seulement) ;
      c) clé NON consommée aux doublets (règle plausible non couverte : dérive de −1 à chaque doublet) ;
      d) clé = Liber AL (petit livre de 22 000 runes, autre style) avec 0,2 % d'indels ;
      e) 1 % d'indels à 1 800 runes (la taille réelle des sections du LP, pour la puissance annoncée « ≈ 2/4 »).
      Réussite = un candidat à ±25 du vrai départ avec z_AB ≥ 5,5 ET aucun candidat faux au-dessus de 5,5.
  V3  Témoins négatifs à 1 800 runes (E43 étalonnait le bruit à 1 400) : chiffré en chaîne à clé Mabinogion
      contre Emerson et Blake 45315 (4 translittérations), et chaîne de bruit uniforme avec doublets.
  V4  Le nul par permutation est-il calibré pour les PETITES sections ? bruit à 1 000 runes, et témoin positif
      exact à 1 000 runes (pour savoir si E43 pouvait couvrir p3-7 et p23-26).
  V5  Portions du LP non couvertes par E43 : fin de p40-53 (runes 1 800 à 3 008, ignorées par NMAX), p3-7 et
      p23-26, avec les 5 livres et 4 translittérations. Seuil inchangé 5,5 (≈ 18 000 chemins supplémentaires,
      Bonferroni gaussien total ≈ 8e-4 fausse alarme attendue).

Usage : python3 -m experiences.e43_cle_livre_tolerante_verif > resultats/e43_cle_livre_tolerante_verif_run.txt
"""
import re
import time

import numpy as np

import experiences.e43_cle_livre_tolerante as E
from lp import corpus as C
from lp.gematria import N
from experiences.e17_cle_livre_regroupee import fetch
from experiences.e18_regroupement_etendu import liber_al

T0 = time.time()
E.RNG = np.random.default_rng(20261223)      # graine indépendante de celle d'E43 (43)
RNG = E.RNG
TRS = ('LP', 'TH_NG', 'SANS_DIGR', 'LATIN26')


def log(*a):
    print(*a, flush=True)


def chaine_generale(p, kseg, doublets=1 / 151):
    """s = 1 + F[p, k] : pour chaque lettre de clé k, une permutation indépendante des 29 lettres claires, réduite mod 28."""
    F = np.stack([RNG.permutation(N) % 28 for _ in range(N)], axis=1)     # F[p, k]
    s = 1 + F[p, kseg[:p.size].astype(np.int64)]
    s[RNG.random(p.size) < doublets] = 0
    s[0] = RNG.integers(0, N)
    return np.cumsum(s) % N


def chaine_saut(p, kstream, doublets=1 / 151):
    """σ(p) + τ(k), mais la clé n'avance PAS aux doublets (le doublet ne consomme pas de lettre de clé)."""
    sigma, tau = RNG.permutation(N), RNG.permutation(N)
    s = np.empty(p.size, dtype=np.int64)
    j = 0
    for i in range(p.size):
        if i > 0 and RNG.random() < doublets:
            s[i] = 0
            continue
        s[i] = 1 + (sigma[p[i]] % 28 + tau[int(kstream[j])] % 28) % 28
        j += 1
    s[0] = RNG.integers(0, N)
    return np.cumsum(s) % N


def juge(cands, o0, tol=E.TOL_OFF):
    """(réussite stricte, z du bon chemin, z max des faux candidats)."""
    zt, zf = None, -9.0
    for z, _, o, _ in cands:
        if abs(o - o0) <= tol:
            zt = z if zt is None else max(zt, z)
        else:
            zf = max(zf, z)
    ok = zt is not None and zt >= E.T_AB and zf < E.T_AB
    return ok, zt, zf


def main():
    log('E43 — vérification sceptique (seuil z_AB ≥ 5.5 repris d\'E43, fixé avant le LP)\n')
    textes = {
        'Emerson 2944': fetch(2944), 'Liber AL': liber_al(), 'Blake 45315': fetch(45315),
        'Blake 1934': fetch(1934), 'Mabinogion 5160': fetch(5160),
    }
    TR = {name: E.translits(t) for name, t in textes.items()}
    CLES = {name: {k: E.Cle(v) for k, v in d.items()} for name, d in TR.items()}
    same = np.mean(TR['Emerson 2944']['SANS_DIGR'] == TR['Emerson 2944']['LATIN26'])
    log(f'  Remarque : SANS_DIGR et LATIN26 ont la même longueur (même découpage) ; le partage en groupes de LATIN26 '
        f'raffine celui de SANS_DIGR (étiquettes égales à {same:.0%}), donc 4 translittérations ≈ 3 tests indépendants.')
    log(f'[{time.time() - T0:.0f} s]\n')

    # ================= V1 : reproduction exacte de la phase LP =================
    log('== V1 — reproduction de la phase Liber Primus d\'E43')
    ref = {}
    with open('resultats/e43_cle_livre_tolerante.txt', encoding='utf-8') as fh:
        for line in fh:
            m = re.match(r'\s+(p[\d-]+)\s+z_AB max : (.*?)\s+\[', line)
            if m:
                for item in m.group(2).split(' | '):
                    key, z = item.rsplit(' ', 1)
                    ref[(m.group(1), key)] = float(z)
    names = ('p8-14', 'p15-22', 'p27-32', 'p33-39', 'p40-53')
    secs = {s.name: np.asarray(s.runes) for s in C.unsolved()}
    allz, ecarts, nhit = [], [], 0
    for sn in names:
        best = (-9, '')
        for book in CLES:
            for tr in TRS:
                cands = E.detect(secs[sn], CLES[book][tr])
                zz = [x[0] for x in cands]
                allz.extend(zz)
                nhit += sum(z >= E.T_AB for z in zz)
                r = ref.get((sn, f'{book}/{tr}'))
                if r is not None:
                    ecarts.append(abs(round(max(zz), 1) - r))
                if max(zz) > best[0]:
                    best = (max(zz), f'{book}/{tr}')
        log(f'  {sn:7s} meilleur couple : {best[1]} z_AB = {best[0]:.2f}  [{time.time() - T0:.0f} s]')
    allz = np.array(allz)
    log(f'  {allz.size} chemins (E43 : 22252) ; moyenne {allz.mean():.2f}, écart-type {allz.std():.2f}, max {allz.max():.2f} '
        f'(E43 : 4,46) ; au-dessus de 5,5 : {nhit}')
    log(f'  Couples comparés à la sortie d\'E43 : {len(ecarts)} ; écart max sur le z_AB max arrondi : {max(ecarts):.1f}\n')

    # ================= V2 : témoins positifs exigeants =================
    log('== V2 — témoins positifs plus exigeants (réussite stricte : bon chemin ≥ 5,5 et aucun faux ≥ 5,5)')
    em = TR['Emerson 2944']['LP']
    al = TR['Liber AL']['LP']
    conds = [
        ('a) chaîne générale F[p,k], exacte, 1400', 'gen', em, 'Emerson 2944', 0.0, 1400, 4),
        ('b) σ+τ, 0,2 % indels, 1400', 'st', em, 'Emerson 2944', 0.002, 1400, 8),
        ('c) clé non consommée aux doublets, 1400', 'saut', em, 'Emerson 2944', 0.0, 1400, 4),
        ('d) clé Liber AL, 0,2 % indels, 1400', 'st', al, 'Liber AL', 0.002, 1400, 4),
        ('e) σ+τ, 1 % indels, 1800', 'st', em, 'Emerson 2944', 0.01, 1800, 4),
    ]
    for label, mode, stream, book, rate, n, nrep in conds:
        res = []
        for rep in range(nrep):
            o0 = int(RNG.integers(1000, stream.size - 3 * n))
            seg = E.indels(stream[o0:o0 + 2 * n], rate) if rate > 0 else stream[o0:o0 + 2 * n]
            p = E.plaintext(n)
            if mode == 'gen':
                c = chaine_generale(p, seg)
            elif mode == 'saut':
                c = chaine_saut(p, seg)
            else:
                c = E.chaine(p, seg)
            ok, zt, zf = juge(E.detect(c, CLES[book]['LP']), o0)
            res.append(ok)
            log(f'  {label} rép {rep}: bon chemin z_AB = {"absent" if zt is None else f"{zt:.1f}"}, '
                f'faux max = {zf:.1f} → {"OK" if ok else "raté"}  [{time.time() - T0:.0f} s]')
        log(f'  ⇒ {label} : {sum(res)}/{nrep}')
    log('')

    # ================= V3 : témoins négatifs à 1800 =================
    log('== V3 — témoins négatifs à 1 800 runes')
    mab = TR['Mabinogion 5160']['LP']
    zneg = []
    for rep in range(3):
        o0 = int(RNG.integers(1000, mab.size - 6000))
        c = E.chaine(E.plaintext(1800), mab[o0:o0 + 1805])
        for book in ('Emerson 2944', 'Blake 45315'):
            zz = [E.detect(c, CLES[book][tr])[0][0] for tr in TRS]
            zneg.extend(zz)
            log(f'  clé Mabinogion, rép {rep}, contre {book} : ' + ', '.join(f'{z:.1f}' for z in zz)
                + f'  [{time.time() - T0:.0f} s]')
    zb = []
    for rep in range(4):
        c = E.bruit(1800)
        zb.extend(x[0] for x in E.detect(c, CLES['Emerson 2944']['LP']))
    zb = np.array(zb)
    log(f'  Mabinogion contre mauvais livres : max {max(zneg):.2f} sur {len(zneg)} couples')
    log(f'  bruit 1800 × 4 contre Emerson/LP : {zb.size} chemins, moyenne {zb.mean():.2f}, écart-type {zb.std():.2f}, '
        f'max {zb.max():.2f}  [{time.time() - T0:.0f} s]\n')

    # ================= V4 : sections courtes (1000 runes) =================
    log('== V4 — longueur 1 000 runes (p3-7 : 1145, p23-26 : 1021)')
    zb = []
    for rep in range(4):
        zb.extend(x[0] for x in E.detect(E.bruit(1000), CLES['Emerson 2944']['LP']))
    zb = np.array(zb)
    log(f'  bruit : {zb.size} chemins, moyenne {zb.mean():.2f}, écart-type {zb.std():.2f}, max {zb.max():.2f}')
    for label, rate in (('exacte', 0.0), ('0,2 % indels', 0.002)):
        res = []
        for rep in range(4):
            o0 = int(RNG.integers(1000, em.size - 3000))
            seg = E.indels(em[o0:o0 + 2000], rate) if rate > 0 else em[o0:o0 + 1005]
            ok, zt, zf = juge(E.detect(E.chaine(E.plaintext(1000), seg), CLES['Emerson 2944']['LP']), o0)
            res.append(ok)
            log(f'  1000 runes {label} rép {rep}: bon chemin {"absent" if zt is None else f"{zt:.1f}"}, faux max {zf:.1f}'
                f' → {"OK" if ok else "raté"}')
        log(f'  ⇒ 1000 runes {label} : {sum(res)}/4  [{time.time() - T0:.0f} s]')
    log('')

    # ================= V5 : portions du LP non couvertes =================
    log('== V5 — portions du LP non couvertes par E43 (seuil 5,5 inchangé)')
    parts = [('p40-53[1800:]', secs['p40-53'][1800:]), ('p3-7', secs['p3-7']), ('p23-26', secs['p23-26'])]
    allz, hits = [], []
    for nm, c in parts:
        line = []
        for book in CLES:
            for tr in TRS:
                cands = E.detect(c, CLES[book][tr])
                allz.extend(x[0] for x in cands)
                line.append(f'{book}/{tr} {cands[0][0]:.1f}')
                hits.extend((nm, book, tr, z, o) for z, _, o, _ in cands if z >= E.T_AB)
        log(f'  {nm:14s} ({c.size} runes) : ' + ' | '.join(line) + f'  [{time.time() - T0:.0f} s]')
    allz = np.array(allz)
    log(f'  {allz.size} chemins : moyenne {allz.mean():.2f}, écart-type {allz.std():.2f}, max {allz.max():.2f} ; '
        f'au-dessus de 5,5 : {len(hits)}')
    for h in hits:
        log(f'    {h}')
    log(f'\nDurée totale : {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
