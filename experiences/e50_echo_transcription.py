"""E50 — L'écho intra-mot à distance 5 (E45) résiste-t-il à une autre transcription ?

E45 trouve c_i = c_{i-5} à l'intérieur des mots en excès (104 contre 72,5 attendus, z = +3,76, p_adj = 0,0110 pour un
seuil pré-enregistré de 0,01), mais sur la seule transcription de relikd. Ici :
  1. on lit comme DONNÉES (jamais comme code) cinq transcriptions publiques du Liber Primus ;
  2. on les aligne sur celle de relikd, section par section, et on liste TOUTES les différences (runes et coupures) ;
  3. on recalcule EXACTEMENT la statistique pré-enregistrée d'E45 (22 statistiques, nul de Metropolis à doublets fixés
     par section, B = 10 000, graine 4501, max-T) sur chaque version distincte ;
  4. on cherche si l'excès à d = 5 se concentre sur des runes graphiquement confusables, sur certaines pages ou à
     cheval sur des fins de ligne (signatures attendues d'un artefact de transcription).
Le protocole (seuils, témoins) est dans PROTOCOLE ci-dessous ; il est réimprimé en tête de la sortie.

Données : les transcriptions sont cherchées dans le répertoire DONNEES_E50 (variable d'environnement), par défaut le
bloc-notes de la session ; si un fichier manque, le script tente un « git clone --depth 1 » anonyme du dépôt public.
Seuls des fichiers texte de transcription sont lus ; aucun code de ces dépôts n'est ouvert, importé ni exécuté.

Usage : PYTHONIOENCODING=utf-8 python3 -m experiences.e50_echo_transcription > resultats/e50_echo_transcription.txt
Un seul processus, numpy seul, graines fixes. Durée visée : < 10 minutes.
"""
import difflib
import hashlib
import os
import re
import subprocess
import sys
import time

import numpy as np

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ICI)

from lp import corpus as C  # noqa: E402
from lp.gematria import N, RUNES, LATIN, INDEX  # noqa: E402

T0 = time.time()

# ---------------------------------------------------------------- paramètres repris À L'IDENTIQUE d'E45
DS = list(range(2, 13))          # distances testées
ND = len(DS)
ALPHA = 0.01                     # seuil pré-enregistré d'E45
B_LP = 10000                     # échantillons nuls (comme E45)
CHAUFFE, PAS = 300, 10           # comme E45
GRAINE_LP = 4501                 # graine du nul LP d'E45 (reproduction exacte)
# ---------------------------------------------------------------- paramètres propres à E50
B_TEM = 500                      # nul recalibré pour chaque faux chiffré (comme les témoins d'E45)
N_REP = 10                       # répliques par condition de témoin
Q_CTX = 0.4                      # taux de l'erreur « contextuelle » plantée dans le témoin positif

PROTOCOLE = r"""E50 — L'écho intra-mot à distance 5 résiste-t-il à une transcription indépendante ?
=================================================================================================
PROTOCOLE — écrit le 23/12/2026 AVANT de calculer la moindre statistique d'écho sur une autre transcription.
Honnêteté : avant d'écrire ce protocole, j'avais déjà aligné les transcriptions (étape d'exploration) et vu que les
différences avec relikd sont très peu nombreuses (≤ 1 rune et ≤ 5 coupures de mots par transcription). Aucune
statistique d'écho, aucun z, aucune répartition par page ou par rune n'avait été calculé sur aucune transcription
dans cette session. Les familles de runes confusables ci-dessous sont fixées sur la seule forme des glyphes.

1. Données (lues comme DONNÉES, jamais comme code) :
   R  = transcription de relikd (sources/LiberPrayground/pages), référence d'E45 ;
   M  = « master » de la communauté (rtkd/iddqd, liber-primus__transcription--master.txt) : transcription d'origine
        (2014), qui sert de comparaison principale ;
   T  = Taiiwo/cicada (cicada-library), fichier cicada/liber_primus.txt ;
   V2 = mortlach/RuneDecrypterPrime, liber-primus__transcription--master-v2.txt (version révisée) ;
   PV = pnotisdev/cicada3301, work/ref/lp_verified.txt (« vérifiée ») ;
   S  = scream314/cicada3301, liber_primus.md (mise en page propre : une ligne par phrase).
   Conventions de lecture : runes Unicode ; séparateurs de mots = tout caractère qui n'est ni une rune, ni une
   espace, ni une marque de fin de ligne (« / ») ou de page (« % ») ; les balises [..] de V2 sont retirées (une balise
   [dot_..] compte comme séparateur) ; dans S, un retour à la ligne est une fin de phrase, donc un séparateur.
   Avertissement : ces transcriptions ne sont PAS indépendantes au sens fort ; toutes descendent probablement du
   « master » de 2014. relikd dit avoir revérifié chaque rune sur les images. Une erreur systématique commune à
   toutes ne peut pas être vue ici ; seuls les tests 4 (signatures d'artefact) s'adressent à ce cas.

2. Alignement : pour chaque section non résolue de R, on localise la section dans l'autre flux de runes (ancres de 25
   runes, sinon difflib), puis on l'aligne (difflib, sans « autojunk »). On liste toutes les différences de runes
   (substitution, insertion, suppression) et de coupures de mots, avec la page (d'après les « % » du master).
   Témoin positif de l'alignement : on plante dans R 20 substitutions entre runes confusables, 3 insertions,
   3 suppressions, 10 coupures ajoutées et 10 coupures retirées ; l'alignement doit les retrouver TOUTES (exigence 100 %).

3. Critère principal (repris d'E45 sans changement) : sur chaque version distincte (mêmes runes ET mêmes mots
   comptent pour une), 22 statistiques E_in(2..12), E_out(2..12), nul de Metropolis à doublets fixés par section,
   B = 10 000, graine 4501, max-T unilatéral. L'écho « tient » sur une version ssi p_adj(E_in(5)) < 0,01.
   Contrôle de reproduction : sur R, on doit retrouver E45 à l'identique (104 / 72,5, z = +3,76, p_adj = 0,0110).
   Décision « artefact des différences connues » fixée d'avance : l'écho est imputé aux différences de transcription
   si, sur au moins une autre version, z_in(5) < 2,0 OU |E_in(5)(version) − E_in(5)(R)| ≥ 10.
   Borne déterministe rapportée aussi : nombre de paires intra-mot à d = 5 qui touchent une position différente.

4. Signatures d'un artefact de transcription (sur R ; nul de Metropolis B = 10 000 du point 3, mêmes échantillons) :
   familles confusables (forme des glyphes, fixées avant tout calcul) :
     F1 ᚩ ᚪ ᚫ (O, A, AE : hampe + 1 ou 2 barbes) ; F2 ᚢ ᚣ (U, Y = U barré) ; F3 ᛖ ᛗ ᛞ (E, M, D : deux hampes
     reliées) ; F4 ᛝ ᛟ (NG, OE : losange, avec ou sans jambes) ; F5 ᚻ ᛡ (H, IA) ; F6 ᛁ ᚾ ᛚ (I, N, L : une hampe
     + petit trait) ; F7 ᛉ ᛠ (X, EA) ; F8 ᚦ ᚹ ᛒ (TH, W, B : boucles).
   D1 « quasi-échos » : paires intra-mot à d = 5 avec c_i ≠ c_{i−5} mais dans la même famille. Une erreur qui fabrique
      des échos en lisant une rune comme sa voisine à 5 positions vide cette case : signature = DÉFICIT.
      Seuil : z(D1) ≤ −2,33 (p unilatéral ≤ 0,01, p empirique du nul).
   D2 échos portés par des runes HORS familles confusables : si l'excès y persiste (z(D2) ≥ +2,0), une confusion
      de glyphes ne peut pas l'expliquer (indicateur, pas un test d'artefact).
   D3 concentration par page : X² = Σ_p (O_p − E_p)² / E_p sur les échos intra-mot d = 5 par page (E_p = moyenne
      nulle), p empirique contre le même X² calculé sur le nul. Seuil : p ≤ 0,01.
   D4 échos dont la paire (i−5, i) enjambe une fin de ligne : excès (p empirique ≤ 0,01) = signature d'une erreur de
      recopie aux raccords de lignes.
   Artefact « signé » si au moins un des tests D1, D3, D4 passe après Holm à 0,01 sur ces 3 tests.
   Témoins pour D1 (faux chiffrés en chaîne sur Guerre et Paix, 9 sections de mêmes tailles que le LP, 10 répliques,
   nul recalibré B = 500) :
     TN  (négatif) : chaîne c_i = c_{i−1} + Δ, Δ uniforme 1..28, doublets au taux 86/12 956 ;
     TM  (négatif réaliste) : TN + 2 % de substitutions aléatoires à l'intérieur des familles (erreurs de lecture non
         contextuelles) — sous le nul par permutation, de telles erreurs NE doivent PAS créer d'écho à d = 5 ;
     TC  (positif réaliste) : TN + erreur CONTEXTUELLE : quand c_i et c_{i−5} sont dans le même mot, différents mais de
         la même famille, le « transcripteur » écrit c_i = c_{i−5} avec probabilité 0,4 (≈ 30 échos ajoutés, l'ordre de
         l'excès du LP). Exigences : TC détecté par D1 (z ≤ −2,33) dans ≥ 80 % des répliques ; TN et TM ≤ 10 %.

5. Budget : un seul processus, numpy ; < 20 minutes ; aucune autre ressource.
"""


def titre(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100, flush=True)


def temps():
    return f'[{time.time() - T0:.0f} s]'


# ============================================================================ transcriptions publiques (DONNÉES)
DONNEES = os.environ.get('DONNEES_E50', '/tmp/claude-0/s/118588345460/scratchpad/dl')
SOURCES = {
    # code : (dépôt public, chemin du fichier de données dans le dépôt, répertoire local, retour à la ligne = séparateur)
    'M':  ('rtkd/iddqd', 'liber-primus__transcription--master/liber-primus__transcription--master.txt', 'iddqd', False),
    'T':  ('cicada-solvers/cicada-library', 'cicada/liber_primus.txt', 'cicada-library', False),
    'V2': ('mortlach/RuneDecrypterPrime', 'assets/liber_primus/liber-primus__transcription--master-v2.txt',
           'autres/mortlach_RuneDecrypterPrime', False),
    'PV': ('pnotisdev/cicada3301', 'work/ref/lp_verified.txt', 'autres/pnotisdev_cicada3301', False),
    'S':  ('scream314/cicada3301', 'liber_primus.md', 'autres/scream314_cicada3301', True),
}


def obtenir(code):
    """Chemin du fichier de données ; clone anonyme (données seulement, rien n'est exécuté) s'il manque."""
    depot, chemin, rep, _ = SOURCES[code]
    f = os.path.join(DONNEES, rep, chemin)
    if not os.path.exists(f):
        d = os.path.join(DONNEES, rep)
        try:
            subprocess.run(['git', 'clone', '-q', '--depth', '1', '--filter=blob:none', '--sparse',
                            f'https://github.com/{depot}', d], check=True, timeout=300)
            subprocess.run(['git', '-C', d, 'sparse-checkout', 'set', '--no-cone', '/' + chemin], check=True,
                           timeout=300)
        except Exception as ex:  # noqa: BLE001
            print(f'   {code} : clonage impossible ({type(ex).__name__})')
    return f if os.path.exists(f) else None


def commit_de(code):
    d = os.path.join(DONNEES, SOURCES[code][2])
    try:
        return subprocess.run(['git', '-C', d, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return '?'


def flux(texte, nl_sep):
    """Flux de runes + drapeau « séparateur de mot avant cette rune » + numéro de page (« % ») + fin de ligne avant."""
    texte = re.sub(r'\[[^\]]*\]', lambda m: '-' if 'dot' in m.group(0) else '', texte)
    runes, sep_av, page, ligne_av = [], [], [], []
    sep, pg, nl = False, 0, False
    for ch in texte:
        if ch in INDEX:
            runes.append(ch); sep_av.append(sep); page.append(pg); ligne_av.append(nl)
            sep, nl = False, False
        elif ch == '%':
            pg += 1
        elif ch in '/\n':
            nl = True
            if ch == '\n' and nl_sep:
                sep = True
        elif ch in ' \t\r':
            pass
        else:
            sep = True
    return ''.join(runes), sep_av, page, ligne_av


def localiser(O, R):
    """Début et fin (exclue) de la section R dans le flux O."""
    a, b = O.find(R[:25]), O.find(R[-25:])
    if a >= 0 and b >= a:
        return a, b + 25
    sm = difflib.SequenceMatcher(None, O, R, autojunk=False)
    mb = [m for m in sm.get_matching_blocks() if m.size >= 15]
    a = mb[0].a - mb[0].b
    fin = mb[-1].a + mb[-1].size + (len(R) - mb[-1].b - mb[-1].size)
    return max(a, 0), fin


def aligner(O, sepO, R, sepR):
    """Aligne une section. Renvoie (liste de différences, carte R→O (−1 si absente), sous-flux O, sous-séparateurs).
    sepR[i] / sepO[j] : coupure de mot avant la rune."""
    a, b = localiser(O, R)
    sub, ssep = O[a:b], sepO[a:b]
    sm = difflib.SequenceMatcher(None, sub, R, autojunk=False)
    carte = -np.ones(len(R), dtype=np.int64)
    diffs = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == 'equal':
            carte[j1:j2] = np.arange(i1, i2)
        elif op == 'replace' and i2 - i1 == j2 - j1:
            carte[j1:j2] = np.arange(i1, i2)
            for k in range(j2 - j1):
                diffs.append(('sub', j1 + k, R[j1 + k], sub[i1 + k]))
        else:
            if j2 > j1:
                diffs.append(('del', j1, R[j1:j2], sub[i1:i2]))       # runes de R absentes de O
            if i2 > i1 and j2 == j1:
                diffs.append(('ins', j1, '', sub[i1:i2]))             # runes de O absentes de R
    for j in range(1, len(R)):
        if carte[j] >= 0 and carte[j - 1] >= 0 and carte[j] == carte[j - 1] + 1:
            if sepR[j] != ssep[carte[j]]:
                diffs.append(('coupure+' if ssep[carte[j]] else 'coupure-', j, R[max(0, j - 5):j] + '|' + R[j:j + 5],
                              ''))
    return diffs, carte, a, sub, ssep


def mots_depuis(sub, ssep):
    """Liste de mots (indices 0..28) d'un sous-flux et de ses coupures."""
    mots, cur = [], []
    for ch, s in zip(sub, ssep):
        if s and cur:
            mots.append(cur); cur = []
        cur.append(INDEX[ch])
    if cur:
        mots.append(cur)
    return mots


# ============================================================================ structure et nul (copiés d'E45, même dépôt)
class Jeu:
    """Runes concaténées + identifiants de mot et de section, et paires à comparer (identique à E45)."""

    def __init__(self, sections_mots):
        c, w, s, p = [], [], [], []
        wid = 0
        for k, mots in enumerate(sections_mots):
            for m in mots:
                for j, x in enumerate(m):
                    c.append(x); w.append(wid); s.append(k); p.append(j)
                wid += 1
        self.c = np.array(c, dtype=np.int64)
        self.w = np.array(w, dtype=np.int64)
        self.s = np.array(s, dtype=np.int64)
        self.pos = np.array(p, dtype=np.int64)
        self.n = len(c)
        self.nsec = len(sections_mots)
        A, Bb, seg = [], [], [0]
        self.paires = {}
        for typ in ('in', 'out'):
            for d in DS:
                a = np.arange(self.n - d)
                b = a + d
                if typ == 'in':
                    m = self.w[a] == self.w[b]
                else:
                    m = (self.s[a] == self.s[b]) & (self.w[a] != self.w[b])
                a, b = a[m], b[m]
                self.paires[(typ, d)] = (a, b)
                A.append(a); Bb.append(b); seg.append(seg[-1] + a.size)
        self.A = np.concatenate(A)
        self.B = np.concatenate(Bb)
        self.seg = np.array(seg[:-1])
        self.npaires = np.diff(np.array(seg))
        self.lien = np.zeros(self.n + 1, dtype=bool)
        self.lien[:self.n - 1] = self.s[:-1] == self.s[1:]
        self.classes = [np.arange(r, self.n, 3) for r in range(3)]

    def doublets_par_section(self, c):
        m = self.lien[:self.n - 1] & (c[:-1] == c[1:])
        return np.bincount(self.s[:-1][m], minlength=self.nsec)

    def stats(self, c):
        eq = (c[self.A] == c[self.B]).astype(np.int64)
        return np.add.reduceat(eq, self.seg)


def iteration_metropolis(J, c, rng):
    """Identique à E45 : lot d'échanges à voisinages disjoints, accepté ssi le nombre de doublets ne change pas."""
    P = J.classes[rng.integers(3)]
    cle = J.s[P] * 4.0 + rng.random(P.size)
    P = P[np.argsort(cle)]
    m = P.size // 2 * 2
    a, b = P[0:m:2], P[1:m:2]
    ok = J.s[a] == J.s[b]
    a, b = a[ok], b[ok]
    ca, cb = c[a], c[b]
    cpad = np.concatenate([c, [-1]])

    def loc(x, v):
        g = (x > 0) & J.lien[x - 1] & (cpad[x - 1] == v)
        dr = J.lien[x] & (cpad[x + 1] == v)
        return g.astype(np.int64) + dr

    avant = loc(a, ca) + loc(b, cb)
    apres = loc(a, cb) + loc(b, ca)
    acc = (avant == apres) & (ca != cb)
    c[a[acc]], c[b[acc]] = cb[acc], ca[acc]
    return acc.mean() if acc.size else 0.0


def echantillons_nuls(J, c0, B, rng, extra=None):
    """Identique à E45 (même ordre des tirages aléatoires : les extras ne consomment aucun aléa)."""
    c = c0.copy()
    K0 = J.doublets_par_section(c)
    for _ in range(CHAUFFE):
        iteration_metropolis(J, c, rng)
    S = np.empty((B, 2 * ND), dtype=np.int64)
    X = None
    accs = []
    for t in range(B):
        for _ in range(PAS):
            accs.append(iteration_metropolis(J, c, rng))
        S[t] = J.stats(c)
        if extra is not None:
            e = extra(J, c)
            if X is None:
                X = np.empty((B, e.size))
            X[t] = e
    assert np.array_equal(J.doublets_par_section(c), K0), 'le nombre de doublets a changé !'
    return S, X, float(np.mean(accs))


def max_t(obs, S):
    mu, sd = S.mean(0), S.std(0, ddof=1)
    sd[sd == 0] = 1
    z = (obs - mu) / sd
    Z = (S - mu) / sd
    mx = Z.max(1)
    p1 = np.array([(mx >= zj - 1e-12).mean() for zj in z])
    return z, mu, sd, p1


J5_IN = DS.index(5)
J5_OUT = ND + DS.index(5)

# familles de glyphes confusables (fixées sur la forme seule, cf. protocole)
FAMILLES = ['ᚩᚪᚫ', 'ᚢᚣ', 'ᛖᛗᛞ', 'ᛝᛟ', 'ᚻᛡ', 'ᛁᚾᛚ', 'ᛉᛠ', 'ᚦᚹᛒ']
FAM = -np.ones(N, dtype=np.int64)
for k, f in enumerate(FAMILLES):
    for ch in f:
        FAM[INDEX[ch]] = k
DANS_FAM = FAM >= 0


def extras_signatures(J, a5, b5, page_de, nl_entre, npages):
    """Fabrique la fonction d'extras : D1 quasi-échos, D2 échos hors familles, échos dans familles, D4 fins de ligne,
    D3 échos par page."""
    def f(J_, c):
        ca, cb = c[a5], c[b5]
        e = ca == cb
        quasi = (~e) & (FAM[ca] >= 0) & (FAM[ca] == FAM[cb])
        d2 = e & ~DANS_FAM[ca]
        dfam = e & DANS_FAM[ca]
        d4 = e & nl_entre
        pg = np.bincount(page_de[e], minlength=npages)
        return np.concatenate([[quasi.sum(), d2.sum(), dfam.sum(), d4.sum()], pg]).astype(float)
    return f


def p_haut(x, X):
    return float((X >= x - 1e-12).mean())


def p_bas(x, X):
    return float((X <= x + 1e-12).mean())


def zsc(x, X):
    return float((x - X.mean()) / max(X.std(ddof=1), 1e-9))


# ============================================================================ 0. protocole
print(PROTOCOLE)
print('\n' + '#' * 100 + '\nRÉSULTATS (exécution du script, après le protocole)\n' + '#' * 100)

SECS = C.unsolved()
R_SECS = [''.join(RUNES[x] for x in s.runes) for s in SECS]
R_SEP = []
for s in SECS:
    R_SEP.append([False] + [s.word_id[i] != s.word_id[i - 1] for i in range(1, len(s))])

# ============================================================================ 1. lecture des transcriptions
titre('1. Transcriptions publiques lues comme données')
TX = {}
for code, (depot, chemin, rep, nl) in SOURCES.items():
    f = obtenir(code)
    if f is None:
        print(f'   {code:3s} {depot} : NON DISPONIBLE')
        continue
    brut = open(f, 'rb').read()
    O, sepO, pageO, nlO = flux(brut.decode('utf-8', 'replace'), nl)
    TX[code] = (O, sepO, pageO, nlO)
    print(f'   {code:3s} {depot:32s} commit {commit_de(code):8s} sha256 {hashlib.sha256(brut).hexdigest()[:16]}  '
          f'{len(brut):6d} octets, {len(O):5d} runes')
if 'M' not in TX:
    print('   Le master est indispensable (pages) : arrêt.')
    sys.exit(0)

# pages : d'après les « % » du master (la 1re page non résolue est la page 16 du fichier)
O_M, sepM, pageM, nlM = TX['M']
PAGE = []          # page (numéro LP inféré = page master − 16) de chaque rune de R, par section
for k, R in enumerate(R_SECS):
    a, b = localiser(O_M, R)
    assert O_M[a:b] == R, 'le master doit contenir la section telle quelle pour donner les pages'
    PAGE.append(np.array(pageM[a:b]) - 16)
PAGE_ALL = np.concatenate(PAGE)
print(f'   pages : {PAGE_ALL.min()} à {PAGE_ALL.max()} (master : {len(np.unique(PAGE_ALL))} pages portant des runes ; '
      f'la section p40-53 n\'en a que 13 dans le master, les numéros au-delà de p40 sont donc approximatifs)')

# ============================================================================ 2. témoin de l'alignement + différences
titre('2. Alignement sur relikd : témoin positif, puis liste complète des différences')
rng_a = np.random.default_rng(5001)
k_t = 7                                   # section p40-53 (la plus longue) pour le témoin
R = list(R_SECS[k_t]); sep = list(R_SEP[k_t])
plantes = {'sub': 0, 'ins': 0, 'del': 0, 'coupure+': 0, 'coupure-': 0}
pos_libres = rng_a.permutation(np.arange(50, len(R) - 50))
# 20 substitutions confusables (positions éloignées les unes des autres)
choisies = []
for p in pos_libres:
    if all(abs(p - q) > 8 for q in choisies):
        choisies.append(int(p))
    if len(choisies) == 46:
        break
O_t, sep_t = R[:], sep[:]
attendu = set()
for p in choisies[:20]:
    fam = [f for f in FAMILLES if O_t[p] in f]
    alt = [x for x in (fam[0] if fam else RUNES) if x != O_t[p]]
    O_t[p] = alt[int(rng_a.integers(len(alt)))]
    attendu.add(('sub', p))
for p in choisies[20:30]:
    if not sep_t[p]:
        sep_t[p] = True; attendu.add(('coupure+', p))
for p in choisies[30:40]:
    if sep_t[p]:
        sep_t[p] = False; attendu.add(('coupure-', p))
# insertions / suppressions (en partant de la fin pour garder les indices de R)
for p in sorted(choisies[40:46], reverse=True):
    if len([x for x in attendu if x[0] == 'ins']) < 3 and p % 2 == 0:
        O_t.insert(p, RUNES[int(rng_a.integers(N))]); sep_t.insert(p, False); attendu.add(('ins', p))
    else:
        del O_t[p]; del sep_t[p]; attendu.add(('del', p))
dif_t, _, _, _, _ = aligner(''.join(O_t), sep_t, ''.join(R), sep)
trouve = {(d[0], d[1]) for d in dif_t}
# une coupure plantée à côté d'une insertion/suppression peut être masquée : on ne compte que les sites « propres »
ok = len(attendu & trouve)
faux = len(trouve - attendu)
print(f'témoin : {len(attendu)} différences plantées (subst, coupures +/−, ins, del) ; retrouvées {ok}/{len(attendu)} ; '
      f'fausses alertes {faux}')
TEMOIN_ALIGN = ok == len(attendu) and faux == 0
print(f'exigence 100 % : {"OK" if TEMOIN_ALIGN else "ÉCHEC (voir détail)"}')
if not TEMOIN_ALIGN:
    print('   manquées :', sorted(attendu - trouve)[:20], ' fausses :', sorted(trouve - attendu)[:20])

VERSIONS = {}                     # code -> (sections_mots, positions différentes (indices globaux R))
DIFF_POS = {}
off = np.cumsum([0] + [len(r) for r in R_SECS])
print('\nDifférences avec relikd (sections non résolues ; position = indice de rune dans la section) :')
for code, (O, sepO, pageO, nlO) in TX.items():
    secs_m, touchees, lignes = [], set(), []
    for k, (R, sR) in enumerate(zip(R_SECS, R_SEP)):
        dif, carte, a, sub, ssep = aligner(O, sepO, R, sR)
        ssep = list(ssep)
        ssep[0] = True
        secs_m.append(mots_depuis(sub, ssep))
        for d in dif:
            g = off[k] + d[1]
            touchees.add(int(g))
            if d[0] == 'coupure+' or d[0] == 'coupure-':
                touchees.add(int(g) - 1)
            pg = PAGE[k][min(d[1], len(R) - 1)]
            if d[0] == 'sub':
                lignes.append(f'{SECS[k].name:7s} pos {d[1]:4d} (page {pg}) substitution {d[2]}({LATIN[INDEX[d[2]]]}) '
                              f'→ {d[3]}({LATIN[INDEX[d[3]]]}) ; contexte {R[max(0, d[1] - 5):d[1]]}[{d[2]}]'
                              f'{R[d[1] + 1:d[1] + 6]}')
            elif d[0] in ('ins', 'del'):
                lignes.append(f'{SECS[k].name:7s} pos {d[1]:4d} (page {pg}) {d[0]} R="{d[2]}" autre="{d[3]}"')
            else:
                quoi = 'coupure en plus' if d[0] == 'coupure+' else 'coupure en moins'
                lignes.append(f'{SECS[k].name:7s} pos {d[1]:4d} (page {pg}) {quoi} : {d[2]}')
    VERSIONS[code] = secs_m
    DIFF_POS[code] = touchees
    print(f'  {code} : {len(lignes)} différence(s)')
    for li in lignes:
        print('      ' + li)

# ============================================================================ 3. critère principal sur chaque version
titre('3. Statistique pré-enregistrée d\'E45 recalculée sur chaque version distincte')
LPR = Jeu([s.words for s in SECS])
assert LPR.n == 12956
a5, b5 = LPR.paires[('in', 5)]
# fins de ligne entre i−5 et i (d'après relikd)
lb = np.concatenate([np.array(s.line_break, dtype=bool) for s in SECS])
cum_lb = np.concatenate([[0], np.cumsum(lb)])
nl_entre = (cum_lb[b5 + 1] - cum_lb[a5 + 1]) > 0
NPAGES = int(PAGE_ALL.max()) + 1
page_a5 = PAGE_ALL[a5]
ext = extras_signatures(LPR, a5, b5, page_a5, nl_entre, NPAGES)

signature = {}
groupes = {}
for code, secs_m in VERSIONS.items():
    sig = tuple(tuple(tuple(m) for m in mots) for mots in secs_m)
    groupes.setdefault(sig, []).append(code)
sigR = tuple(tuple(tuple(m) for m in s.words) for s in SECS)
groupes.setdefault(sigR, []).insert(0, 'R')
print('versions distinctes (runes ET mots identiques regroupés) :')
for sig, codes in groupes.items():
    print('   ' + ' = '.join(codes))

RES = {}
S_R = X_R = None
for sig, codes in groupes.items():
    J = Jeu([[list(m) for m in mots] for mots in sig])
    obs = J.stats(J.c)
    t1 = time.time()
    if 'R' in codes:
        S, X, acc = echantillons_nuls(J, J.c, B_LP, np.random.default_rng(GRAINE_LP), ext)
        S_R, X_R = S, X
    else:
        S, _, acc = echantillons_nuls(J, J.c, B_LP, np.random.default_rng(GRAINE_LP))
    z, mu, sd, p1 = max_t(obs, S)
    nom = ' = '.join(codes)
    RES[nom] = (obs[J5_IN], mu[J5_IN], z[J5_IN], p1[J5_IN], J.n, int(J.w.max()) + 1, J.npaires[J5_IN],
                J.doublets_par_section(J.c).sum())
    print(f'\n{nom} : {J.n} runes, {J.w.max() + 1} mots, doublets {J.doublets_par_section(J.c).sum()}, '
          f'paires intra d=5 {J.npaires[J5_IN]} ; nul B = {B_LP}, acceptation {acc:.3f}, {time.time() - t1:.0f} s')
    print('   z intra : ' + ' '.join(f'{d}:{z[i]:+.2f}' for i, d in enumerate(DS)))
    print('   z inter : ' + ' '.join(f'{d}:{z[ND + i]:+.2f}' for i, d in enumerate(DS)))
    print(f'   E_in(5) = {obs[J5_IN]} / {mu[J5_IN]:.1f}, z = {z[J5_IN]:+.2f}, p_adj = {p1[J5_IN]:.4f} → '
          f'{"TIENT" if p1[J5_IN] < ALPHA else "ne tient pas"} (seuil {ALPHA}) ; z_out(5) = {z[J5_OUT]:+.2f}  {temps()}',
          flush=True)

ref = RES[[k for k in RES if k.startswith('R')][0]]
REPRO = ref[0] == 104 and abs(ref[2] - 3.76) < 0.006 and abs(ref[3] - 0.0110) < 1e-9
print(f'\nContrôle de reproduction d\'E45 sur R : E_in(5) = {ref[0]}, z = {ref[2]:+.2f}, p_adj = {ref[3]:.4f} → '
      f'{"IDENTIQUE à E45" if REPRO else "DIFFÉRENT d E45 (à examiner)"}')
ARTEFACT_DIFF = False
for nom, v in RES.items():
    if nom.startswith('R'):
        continue
    dz = v[2] - ref[2]
    de = v[0] - ref[0]
    flag = v[2] < 2.0 or abs(de) >= 10
    ARTEFACT_DIFF |= flag
    print(f'   {nom:10s} : ΔE_in(5) = {de:+d}, Δz = {dz:+.2f} → {"ARTEFACT (critère 3)" if flag else "pas d artefact"}')
print('Borne déterministe : paires intra-mot d = 5 (de R) touchant une position différente :')
for code, pos in DIFF_POS.items():
    if not pos:
        print(f'   {code:3s} : aucune position différente → 0 paire')
        continue
    P = np.array(sorted(pos))
    touche = np.isin(a5, P) | np.isin(b5, P)
    e5 = LPR.c[a5] == LPR.c[b5]
    print(f'   {code:3s} : {len(P)} positions → {touche.sum()} paires intra d=5 touchées, dont {(touche & e5).sum()} '
          f'échos dans R (excès d\'E45 ≈ {104 - 72.5:.0f} paires)')

# ============================================================================ 4. signatures d'artefact (sur R)
titre('4. Signatures d\'un artefact de transcription commun à toutes les versions (sur R, même nul B = 10 000)')
ox = ext(LPR, LPR.c)
nomsD = ['D1 quasi-échos (même famille, ≠)', 'D2 échos hors familles', '   échos dans familles',
         'D4 échos enjambant une fin de ligne']
for j, nm in enumerate(nomsD):
    print(f'   {nm:38s} obs {int(ox[j]):4d}  attendu {X_R[:, j].mean():6.1f}  z = {zsc(ox[j], X_R[:, j]):+.2f}  '
          f'p(≥) = {p_haut(ox[j], X_R[:, j]):.4f}  p(≤) = {p_bas(ox[j], X_R[:, j]):.4f}')
pD1 = p_bas(ox[0], X_R[:, 0])
zD1 = zsc(ox[0], X_R[:, 0])
zD2 = zsc(ox[1], X_R[:, 1])
pD4 = p_haut(ox[3], X_R[:, 3])
# D3 : pages
Op, Xp = ox[4:], X_R[:, 4:]
Ep = Xp.mean(0)
garde = Ep > 0
X2o = (((Op - Ep) ** 2)[garde] / Ep[garde]).sum()
X2n = (((Xp - Ep) ** 2)[:, garde] / Ep[garde]).sum(1)
pD3 = p_haut(X2o, X2n)
print(f'   D3 concentration par page : X² = {X2o:.1f} (nul : moyenne {X2n.mean():.1f}, 99e centile '
      f'{np.quantile(X2n, 0.99):.1f}) ; p = {pD3:.4f}')
zp = (Op - Ep) / np.maximum(Xp.std(0, ddof=1), 1e-9)
ordre = np.argsort(-zp)
print('   pages les plus en excès (page LP inférée : obs / attendu, z) : ' +
      ', '.join(f'p{int(p)} {int(Op[p])}/{Ep[p]:.1f} z={zp[p]:+.1f}' for p in ordre[:6]))
print('   pages en déficit : ' + ', '.join(f'p{int(p)} {int(Op[p])}/{Ep[p]:.1f} z={zp[p]:+.1f}' for p in ordre[::-1][:4]))
# part de l'excès portée par les 5 pages les plus en excès (descriptif)
exc = Op - Ep
print(f'   excès total {exc.sum():+.1f} ; porté par les 5 pages les plus en excès : {np.sort(exc)[::-1][:5].sum():+.1f} '
      f'; nombre de pages en excès / en déficit : {(exc > 0).sum()} / {(exc < 0).sum()}')
# Holm sur D1, D3, D4
ps = np.array([pD1, pD3, pD4])
o = np.argsort(ps)
holm = np.empty(3)
cum = 0
for k, j in enumerate(o):
    cum = max(cum, min(1, (3 - k) * ps[j]))
    holm[j] = cum
SIGNE = bool((holm <= ALPHA).any())
print(f'   Holm (D1, D3, D4) : {holm[0]:.4f}, {holm[1]:.4f}, {holm[2]:.4f} → artefact signé : {"OUI" if SIGNE else "NON"}')
print(f'   D2 (indicateur) : z = {zD2:+.2f} → {"l excès persiste hors runes confusables" if zD2 >= 2 else "pas d excès net hors familles"}')

# description des échos par famille et par rune (descriptif)
e5 = LPR.c[a5] == LPR.c[b5]
cnt = np.bincount(LPR.c[a5][e5], minlength=N)
print('   échos par famille (obs) : ' + ', '.join(f'{f}:{int(sum(cnt[INDEX[ch]] for ch in f))}' for f in FAMILLES) +
      f', hors familles : {int(cnt[~DANS_FAM].sum())}')

# --- AJOUT POST HOC (écrit APRÈS avoir vu D4 ; descriptif, ne change aucun critère ni le verdict) ---
# (a) Les fins de ligne de relikd sont-elles celles du master (« / ») ? (b) D4 dépasse-t-il ce qu'implique l'excès
# global ? À excès uniforme, la part des échos enjambant une ligne serait celle des paires (binomiale conditionnelle).
from scipy import stats as st  # noqa: E402
nl_m = []
for k, R in enumerate(R_SECS):
    a_, b_ = localiser(O_M, R)
    nl_m.append(np.array(nlM[a_:b_], dtype=bool))
nl_m = np.concatenate(nl_m)
nl_m[np.concatenate([[0], np.cumsum([len(r) for r in R_SECS])[:-1]])] = False
print(f'   (post hoc) fins de ligne relikd / master : {lb.sum()} / {nl_m.sum()}, identiques : '
      f'{"oui" if np.array_equal(lb, nl_m) else "non (" + str(int((lb != nl_m).sum())) + " écarts)"}')
part = nl_entre.mean()
n_e, k_e = int(e5.sum()), int((e5 & nl_entre).sum())
print(f'   (post hoc) part des paires intra d=5 enjambant une ligne : {part:.3f} ; échos enjambant : {k_e}/{n_e} '
      f'(attendu à excès uniforme {n_e * part:.1f}) ; binomiale P(X ≥ {k_e}) = {st.binom.sf(k_e - 1, n_e, part):.4f}')
print(f'   (post hoc) taux d\'écho : paires enjambant {k_e}/{nl_entre.sum()} = {k_e / nl_entre.sum():.3f} ; '
      f'autres {n_e - k_e}/{(~nl_entre).sum()} = {(n_e - k_e) / (~nl_entre).sum():.3f} ; uniforme sous le nul ≈ 0,034')
cs_ = np.concatenate([[0], np.cumsum(lb)])
rang = []
for i in np.where(e5 & nl_entre)[0]:
    rang.append(int(np.argmax(lb[a5[i] + 1:b5[i] + 1])) + 1)
rang_tous = [int(np.argmax(lb[a5[i] + 1:b5[i] + 1])) + 1 for i in np.where(nl_entre)[0]]
print('   (post hoc) position de la fin de ligne dans la paire (1 = juste après c_(i−5)) : échos ' +
      str(np.bincount(rang, minlength=6)[1:].tolist()) + ' ; toutes paires ' +
      str(np.bincount(rang_tous, minlength=6)[1:].tolist()))
print(temps(), flush=True)

# ============================================================================ 5. témoins pour D1
titre('5. Témoins pour la signature D1 (faux chiffrés en chaîne sur de l\'anglais, nul recalibré B = 500)')
REF = C.reference_english_words()
TAILLES = [len(s) for s in SECS]
RD = 86 / 12956


def extrait(rng):
    i = int(rng.integers(0, len(REF) - 20000))
    secs = []
    for t in TAILLES:
        mots, tot = [], 0
        while tot < t:
            mots.append(REF[i]); tot += len(REF[i]); i += 1
        secs.append(mots)
    return secs


def chaine(secs, rng):
    out = []
    for mots in secs:
        cprev = int(rng.integers(N))
        cs = []
        for m in mots:
            cm = []
            for _ in m:
                dlt = 0 if rng.random() < RD else int(rng.integers(1, N))
                cprev = (cprev + dlt) % N
                cm.append(cprev)
            cs.append(cm)
        out.append(cs)
    return out


def erreurs_aleatoires(cs, rng, taux=0.02):
    """Erreurs de lecture NON contextuelles : une rune d'une famille est lue comme une autre de sa famille."""
    for sec in cs:
        for m in sec:
            for j, x in enumerate(m):
                if FAM[x] >= 0 and rng.random() < taux:
                    alt = [INDEX[ch] for ch in FAMILLES[FAM[x]] if INDEX[ch] != x]
                    m[j] = alt[int(rng.integers(len(alt)))]
    return cs


def erreurs_contextuelles(cs, rng, q=Q_CTX):
    """Erreur CONTEXTUELLE : c_i lu comme c_{i-5} (même mot) quand les deux sont différents mais confusables."""
    n = 0
    for sec in cs:
        for m in sec:
            for j in range(5, len(m)):
                x, y = m[j], m[j - 5]
                if x != y and FAM[x] >= 0 and FAM[x] == FAM[y] and rng.random() < q:
                    m[j] = y; n += 1
    return cs, n


rng_t = np.random.default_rng(5002)
TEM = {}
for nom in ('TN', 'TM', 'TC'):
    det, zs, zd1, nadd, z_echo = 0, [], [], [], []
    for rep in range(N_REP):
        cs = chaine(extrait(rng_t), rng_t)
        if nom == 'TM':
            cs = erreurs_aleatoires(cs, rng_t)
        if nom == 'TC':
            cs, n = erreurs_contextuelles(cs, rng_t)
            nadd.append(n)
        Jt = Jeu(cs)
        at, bt = Jt.paires[('in', 5)]
        pg = np.zeros(at.size, dtype=np.int64)
        ext_t = extras_signatures(Jt, at, bt, pg, np.zeros(at.size, dtype=bool), 1)
        St, Xt, _ = echantillons_nuls(Jt, Jt.c, B_TEM, rng_t, ext_t)
        ot = Jt.stats(Jt.c)
        oxt = ext_t(Jt, Jt.c)
        zt, mut, _, _ = max_t(ot, St)
        p = p_bas(oxt[0], Xt[:, 0])
        zz = zsc(oxt[0], Xt[:, 0])
        det += zz <= -2.33
        zd1.append(zz); z_echo.append(zt[J5_IN])
    TEM[nom] = det / N_REP
    plus = f' ; échos ajoutés médian {np.median(nadd):.0f}' if nadd else ''
    print(f'   {nom} : D1 détecte (z ≤ −2,33) {det}/{N_REP} ; z(D1) médian {np.median(zd1):+.2f} ; '
          f'z_in(5) médian {np.median(z_echo):+.2f}{plus}   {temps()}', flush=True)
TEMOIN_OK = TEM['TC'] >= 0.8 and TEM['TN'] <= 0.1 and TEM['TM'] <= 0.1
print(f'   exigences (TC ≥ 80 %, TN et TM ≤ 10 %) : {"remplies" if TEMOIN_OK else "NON remplies → D1 non concluant"}')

# ============================================================================ 6. verdict
titre('6. VERDICT')
print(f'Témoin d\'alignement : {"OK" if TEMOIN_ALIGN else "ÉCHEC"} ; reproduction d\'E45 sur R : '
      f'{"identique" if REPRO else "différente"}.')
for nom, v in RES.items():
    print(f'   {nom:22s} E_in(5) = {v[0]} / {v[1]:.1f}  z = {v[2]:+.2f}  p_adj = {v[3]:.4f}  '
          f'→ {"tient" if v[3] < ALPHA else "ne tient pas"}')
print(f'Artefact des différences connues entre transcriptions (critère 3) : {"OUI" if ARTEFACT_DIFF else "NON"}.')
print(f'Signature d\'un artefact commun (D1, D3, D4, Holm 0,01) : {"OUI" if SIGNE else "NON"} '
      f'(témoins D1 {"valides" if TEMOIN_OK else "insuffisants"}).')
print('Limite : aucune transcription publique trouvée n\'est indépendante au sens fort (toutes ont les mêmes runes que '
      'relikd à une rune près) ;\nune erreur commune non contextuelle ne peut de toute façon pas créer d\'écho sous ce '
      'nul par permutation (témoin TM) ;\nune erreur contextuelle commune laisserait la signature D1 (témoin TC).')
print(f'Durée totale : {time.time() - T0:.0f} s')
