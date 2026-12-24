"""E43 — Détecteur de clé-livre TOLÉRANT aux décalages (insertions/suppressions, autre translittération).

Pourquoi. Le test par regroupement (E17-E25, E37) exige un alignement rune pour rune parfait entre le chiffré et le
livre : une seule insertion ou suppression dans la clé (autre édition, OCR, autre translittération) fait perdre
l'alignement pour tout le reste de la fenêtre. Trois sceptiques de la vague E30-E41 ont montré qu'à 0,2-1 %
d'insertions/suppressions le test rigide devient presque aveugle.

Modèle (chaîne, cf. E17) : u_i = Δc_i − 1 (mod 28) = σ(p_i) + τ(k_i) (mod 28) aux positions sans doublet.
À l'intérieur d'un groupe de positions partageant la même lettre de clé, u est une simple substitution de
l'anglais (coïncidences ≈ 1,7 fois le hasard), QUELS QUE SOIENT σ et τ.

Détecteur.
 1. Fenêtres courtes de w = 100 runes. Pour chaque fenêtre j et chaque décalage o du livre, score
       s_j(o) = (A − p·B) / √(p·B)
    où A = nombre de paires (a, b) de la fenêtre avec u_a = u_b ET clé[o+a] = clé[o+b], B = nombre de paires
    à clé égale, p = Σ f_v² (probabilité de coïncidence des u sous le hasard). Calcul par comparaisons de
    tableaux décalés (une par paire à u égal), sans boucle sur o.
 2. Programmation dynamique (Viterbi) sur la DÉRIVE du décalage d'une fenêtre à la suivante :
       V_j(o) = s_j(o) + max( V_{j-1}(o),  max_{|d|≤4} V_{j-1}(o−d) − λ1,  max_{|d|≤64} V_{j-1}(o−d) − λ2 )
    (filtres de maximum glissant, coût linéaire). λ1 = 1,5 ; λ2 = 4.
 3. Les 300 meilleurs chemins (points de départ distincts) sont remontés. Chaque MOITIÉ de la section est
    ensuite affinée séparément (sous-fenêtres de 25 runes, décalage ±4 autour du chemin, montée itérative sur les
    coïncidences avec le reste de la même moitié), pour absorber les insertions/suppressions internes aux fenêtres.
 4. Statistique de décision z_AB : corrélation, groupe par groupe, des profils RÉSIDUELS (n_gv − n_g f_v) de la
    moitié A et de la moitié B, c.-à-d. des coïncidences sur les SEULES paires (A, B), qui n'ont servi à aucune
    sélection ; standardisée par un nul conditionnel (400 renommages aléatoires des valeurs de u de la moitié B,
    qui conservent la structure de chaque moitié). La reproduction d'une moitié sur l'autre est la vérification
    sur données indépendantes. NB : une première version (coïncidences brutes, affinage non corrigé de la loi
    de u) donnait z ≈ 5-5,7 sur un chiffré à clé anglaise testé contre un MAUVAIS livre (la loi de u d'un tel
    chiffré n'est pas tout à fait uniforme) ; corrigé avant tout passage sur le Liber Primus.
    (Le z « croisé brut », standardisé par Poisson, est affiché pour information : il est biaisé par l'affinage.)
 5. Plusieurs translittérations de la clé : LP (orthographe du LP, lp/translit.py), TH_NG (seuls TH et NG/ING
    fusionnés), SANS_DIGR (une rune par lettre latine), LATIN26 (26 groupes, une lettre latine par rune chiffrée).

Seuil FIXÉ AVANT de regarder le Liber Primus (après réglage sur témoins et bruit seulement) : détection si
z_AB ≥ 5,5. Sur le LP : 5 sections × 5 livres × 4 translittérations × 300 chemins = 30 000 tests ; sous N(0,1),
P(z ≥ 5,5) = 1,9e-8, soit ≈ 6e-4 fausse alarme attendue (Bonferroni) ; la loi de z_AB est MESURÉE sur du bruit.

Témoins (positifs réalistes) : faux chiffré en chaîne de 1 400 runes (taille de p27-32), clair = Guerre et Paix,
σ, τ aléatoires, doublets au taux 1/151 (clé consommée), clé = Emerson (Gutenberg 2944) à un décalage aléatoire,
avec 0 %, 0,2 % et 1 % d'insertions/suppressions aléatoires, et avec une autre translittération (TH_NG ; LATIN26 +
0,2 %). Détecteur rigide d'E17 (fenêtre de 400, z > 6, vérification IoC > 1,4 sur la fenêtre suivante) comparé.
Témoins négatifs : chiffrés en chaîne de bruit uniforme (avec doublets) ; chiffré à clé-livre d'un AUTRE livre
(Mabinogion) testé contre Emerson.

Usage : python3 -m experiences.e43_cle_livre_tolerante > resultats/e43_cle_livre_tolerante.txt
"""
import time

import numpy as np
from scipy.ndimage import maximum_filter1d

from lp import corpus as C
from lp.gematria import N, INDEX
from lp.translit import text_to_indices, SINGLE
from experiences.e17_cle_livre_regroupee import fetch, grouped_scan, series, zmax, grouped_ioc_at
from experiences.e18_regroupement_etendu import liber_al

T0 = time.time()
RNG = np.random.default_rng(43)

# ---------------- paramètres fixés d'avance ----------------
WIN = 100          # longueur des fenêtres
D1, LAM1 = 4, 1.5  # petite dérive
D2, LAM2 = 64, 4.0  # grande dérive (bloc inséré/supprimé)
K_CAND = 300       # chemins candidats (points de départ distincts) par livre et par translittération
SUPPR = 30         # séparation minimale entre extrémités
T_AB = 5.5         # seuil de détection sur z_AB (nul exact par permutation), fixé avant le Liber Primus
NMAX = 1800        # runes au plus par section
TOL_OFF = 25       # tolérance sur le décalage de départ pour dire « bon alignement » (témoins)


# ---------------- translittérations de la clé ----------------
def _translit(text, digraphs, single):
    out = []
    for tok in text.split():
        w = ''.join(ch for ch in tok.upper() if 'A' <= ch <= 'Z')
        i = 0
        while i < len(w):
            for dg, lab in digraphs:
                if w.startswith(dg, i):
                    out.append(lab)
                    i += len(dg)
                    break
            else:
                out.append(single[w[i]])
                i += 1
    return np.array(out, dtype=np.int8)


SINGLE_IDX = {ch: INDEX[r] for ch, r in SINGLE.items()}
LATIN_IDX = {chr(65 + i): i for i in range(26)}


def translits(text):
    """Les 4 translittérations d'un texte (flux d'étiquettes de groupe, entiers < 29)."""
    return {
        'LP': np.array(text_to_indices(text), dtype=np.int8),
        'TH_NG': _translit(text, [('ING', INDEX['ᛝ']), ('TH', INDEX['ᚦ']), ('NG', INDEX['ᛝ'])], SINGLE_IDX),
        'SANS_DIGR': _translit(text, [], SINGLE_IDX),
        'LATIN26': _translit(text, [], LATIN_IDX),
    }


# ---------------- série u (modèle en chaîne) ----------------
def useries(c):
    c = np.asarray(c, dtype=np.int64)
    d = np.diff(c, prepend=c[0]) % N
    u = (d - 1) % 28
    valid = d != 0
    valid[0] = False
    return u, valid


def windows_of(n, w=None):
    """Fenêtres [début, fin) sur les indices 1..n-1 ; la dernière, si trop courte, est fusionnée."""
    w = w or WIN
    b = list(range(1, n, w))
    if len(b) > 1 and n - b[-1] < w // 2:
        b.pop()
    return [(b[j], b[j + 1] if j + 1 < len(b) else n) for j in range(len(b))]


class Cle:
    """Flux de clé + sommes cumulées par lettre (pour B)."""

    def __init__(self, k):
        self.k = np.ascontiguousarray(k, dtype=np.int8)
        oh = np.zeros((29, self.k.size + 1), dtype=np.int32)
        np.add.at(oh, (self.k.astype(np.int64), np.arange(1, self.k.size + 1)), 1)
        self.cs = np.cumsum(oh, axis=1, dtype=np.int32)


def window_scores(u, valid, cle, wins, L, p):
    """s_j(o) pour o ∈ [0, L), pour chaque fenêtre j : tableau (J, L) float32."""
    k = cle.k
    S = np.empty((len(wins), L), dtype=np.float32)
    bcache = {}
    for j, (s0, s1) in enumerate(wins):
        idx = np.arange(s0, s1)[valid[s0:s1]]
        uu = u[idx]
        groupes = [idx[uu == v] for v in np.unique(uu)]
        npaires = sum(g.size * (g.size - 1) // 2 for g in groupes)
        # accumulation sur octets (2,5 × plus rapide) quand aucun compteur ne peut dépasser 255 ; résultat identique
        A = np.zeros(L, dtype=np.uint8 if npaires <= 255 else np.int16)
        eq = np.empty(L, dtype=bool)
        eqv = eq.view(np.uint8)
        for pos in groupes:
            for x in range(pos.size):
                a = pos[x]
                ka = k[a:a + L]
                for y in range(x + 1, pos.size):
                    b = pos[y]
                    np.equal(ka, k[b:b + L], out=eq)
                    np.add(A, eqv, out=A, casting='unsafe')
        # B : paires à clé égale dans la fenêtre (positions invalides comprises, effet ≈ 1 %). B ne dépend que de la
        # largeur w = s1 − s0 et de la position s0 + o : calculé une fois par largeur sur toute la clé (identique).
        w = s1 - s0
        if w not in bcache:
            Bw = np.zeros(cle.k.size + 1 - w, dtype=np.int64)
            for g in range(29):
                ng = cle.cs[g, w:] - cle.cs[g, :cle.k.size + 1 - w]
                Bw += ng * (ng - 1) // 2
            bcache[w] = Bw.astype(np.float64)
        B = bcache[w][s0:s0 + L]
        S[j] = (A - p * B) / np.sqrt(p * B + 1.0)
    return S


def viterbi(S):
    """Programmation dynamique sur la dérive ; renvoie les tableaux V_j."""
    J, L = S.shape
    V = np.empty_like(S)
    V[0] = S[0]
    for j in range(1, J):
        prev = V[j - 1]
        m1 = maximum_filter1d(prev, 2 * D1 + 1, mode='constant', cval=-1e9) - LAM1
        m2 = maximum_filter1d(prev, 2 * D2 + 1, mode='constant', cval=-1e9) - LAM2
        V[j] = S[j] + np.maximum(prev, np.maximum(m1, m2))
    return V


def backtrack(V, oJ):
    J, L = V.shape
    path = [oJ]
    o = oJ
    for j in range(J - 1, 0, -1):
        lo, hi = max(0, o - D2), min(L, o + D2 + 1)
        cand = np.arange(lo, hi)
        d = np.abs(o - cand)
        pen = np.where(d == 0, 0.0, np.where(d <= D1, LAM1, LAM2))
        o = int(cand[np.argmax(V[j - 1, lo:hi] - pen)])
        path.append(o)
    return path[::-1]


def top_ends(v, K=None, sep=SUPPR):
    K = K or K_CAND
    order = np.argsort(-v)
    out = []
    taken = np.zeros(v.size, bool)
    for o in order:
        if taken[o]:
            continue
        out.append(int(o))
        taken[max(0, o - sep):o + sep + 1] = True
        if len(out) >= K:
            break
    return out


def coinc(lab_k, lab_u):
    """(A, B) : paires à clé égale et u égal, paires à clé égale."""
    if lab_k.size < 2:
        return 0.0, 0.0
    ck = np.bincount(lab_k, minlength=29).astype(np.float64)
    cku = np.bincount(lab_k * 28 + lab_u, minlength=29 * 28).astype(np.float64)
    return (cku * (cku - 1) / 2).sum(), (ck * (ck - 1) / 2).sum()


def z_croise(u, valid, cle, wins, path, p, part=None):
    """z sur les paires de fenêtres différentes (part=None) ou entre moitiés A/B (part = indice de coupure en fenêtres)."""
    labs_k, labs_u = [], []
    for (s0, s1), o in zip(wins, path):
        idx = np.arange(s0, s1)[valid[s0:s1]]
        labs_k.append(cle.k[o + idx].astype(np.int64))
        labs_u.append(u[idx].astype(np.int64))
    if part is None:
        groups = [[j] for j in range(len(wins))]
    else:
        groups = [list(range(part)), list(range(part, len(wins)))]
    At, Bt = coinc(np.concatenate(labs_k), np.concatenate(labs_u))
    Aw = Bw = 0.0
    for g in groups:
        a, b = coinc(np.concatenate([labs_k[j] for j in g]), np.concatenate([labs_u[j] for j in g]))
        Aw += a
        Bw += b
    A, B = At - Aw, Bt - Bw
    return (A - p * B) / np.sqrt(p * B + 1e-9)


SUB, DREF, NSWEEP, NPERM = 25, 4, 3, 400   # affinage : sous-fenêtres de 25 runes, ±4 autour du chemin, 3 passes


def affine(idx, uu, offs, k, fu):
    """Affinage ICM d'UNE moitié : chaque sous-fenêtre de SUB positions choisit un décalage dans ±DREF autour du
    chemin grossier pour maximiser ses coïncidences (clé égale et u égal, moins l'attendu f_u × clé égale) avec le RESTE de la
    même moitié. Seules des paires internes à la moitié sont utilisées. Renvoie les étiquettes de clé finales."""
    nb = (idx.size + SUB - 1) // SUB
    shifts = np.arange(-DREF, DREF + 1)
    cur = np.zeros(nb, dtype=np.int64)
    pos = idx + offs
    lab = k[pos].astype(np.int64)
    cnt = np.zeros((29, 28))
    np.add.at(cnt, (lab, uu), 1)
    ck = cnt.sum(axis=1)
    for _ in range(NSWEEP):
        changed = 0
        for b in range(nb):
            sl = slice(b * SUB, min((b + 1) * SUB, idx.size))
            ub = uu[sl]
            cnt -= np.bincount(lab[sl] * 28 + ub, minlength=812).reshape(29, 28)   # = np.add.at(…, −1), plus rapide
            ck_rest = cnt.sum(axis=1)
            cand = k[pos[sl][None, :] + shifts[:, None]].astype(np.int64)     # (9, taille)
            # gain corrigé de la loi marginale de u (sinon l'affinage favorise les valeurs fréquentes de u,
            # ce qui crée un faux excès A×B sur un chiffré à clé anglaise testé contre un mauvais livre)
            sc = (cnt[cand, ub[None, :]] - ck_rest[cand] * fu[ub][None, :]).sum(axis=1)
            best = int(np.argmax(sc))
            if best != cur[b] + DREF:
                changed += 1
            cur[b] = best - DREF
            lab[sl] = cand[best]
            cnt += np.bincount(lab[sl] * 28 + ub, minlength=812).reshape(29, 28)
        if not changed:
            break
    return lab


PERMS = np.array([np.random.default_rng(4300 + i).permutation(28) for i in range(NPERM)])


def z_ab_perm(la, lb):
    """Coïncidences entre moitiés A et B (clé égale et u égal, en profils résiduels), standardisées par un nul conditionnel :
    on renomme les valeurs de u de la moitié B par une permutation aléatoire des 28 symboles (ce qui conserve la
    structure de chaque moitié, donc l'effet de l'affinage), NPERM fois."""
    nA = np.zeros((29, 28))
    nB = np.zeros((29, 28))
    np.add.at(nA, la, 1)
    np.add.at(nB, lb, 1)
    # profils RÉSIDUELS des groupes : n_gv − n_g f_v (f = loi de u dans la moitié) ; la statistique mesure la
    # corrélation des profils d'un même groupe entre A et B, insensible à une loi marginale de u non uniforme
    RA = nA - nA.sum(axis=1, keepdims=True) * (nA.sum(axis=0) / nA.sum())[None, :]
    RB = nB - nB.sum(axis=1, keepdims=True) * (nB.sum(axis=0) / nB.sum())[None, :]
    M = RA.T @ RB                                   # M[v, v'] = Σ_g RA[g, v] RB[g, v']
    obs = np.trace(M)
    null = M[np.arange(28)[None, :], PERMS].sum(axis=1)
    return float((obs - null.mean()) / (null.std() + 1e-9))


def detect(c, cle):
    """Détecteur tolérant. Étape 1 : fenêtres + Viterbi sur la dérive ; étape 2 : affinage de chaque moitié
    séparément ; étape 3 : z_AB = excès de coïncidences sur les seules paires (moitié A, moitié B), qui n'ont servi
    à aucune sélection. Renvoie [(z_AB, z_croisé_brut, o_départ, chemin)] triés par z_AB décroissant."""
    c = np.asarray(c)[:NMAX]
    u, valid = useries(c)
    f = np.bincount(u[valid], minlength=28) / valid.sum()
    p = float((f ** 2).sum())
    wins = windows_of(c.size)
    L = cle.k.size - c.size - 1 - DREF
    S = window_scores(u, valid, cle, wins, L, p)
    V = viterbi(S)
    half = len(wins) // 2
    k = cle.k
    out, starts = [], []
    for oJ in top_ends(V[-1], K=4 * K_CAND):
        path = backtrack(V, oJ)
        if any(abs(path[0] - s0) <= SUPPR for s0 in starts):
            continue                       # chemins convergents : un seul par point de départ
        starts.append(path[0])
        path = [max(DREF, o) for o in path]
        zc = z_croise(u, valid, cle, wins, path, p)
        labs = []
        for part in (range(0, half), range(half, len(wins))):
            idx = np.concatenate([np.arange(*wins[j])[valid[wins[j][0]:wins[j][1]]] for j in part])
            offs = np.concatenate([np.full(valid[wins[j][0]:wins[j][1]].sum(), path[j]) for j in part])
            uu = u[idx].astype(np.int64)
            labs.append((affine(idx, uu, offs, k, f), uu))
        zab = z_ab_perm(labs[0], labs[1])
        out.append((float(zab), float(zc), path[0], path))
        if len(out) >= K_CAND:
            break
    out.sort(key=lambda t: -t[0])
    return out


# ---------------- détecteur rigide d'E17 ----------------
def rigide_e17(c, key, o_vrai=None):
    v, valid, m = series(np.asarray(c[:401]), 'M2')
    z, k = zmax(grouped_scan(v, valid, m, np.asarray(key, dtype=np.int64)))
    v2, valid2, _ = series(np.asarray(c[400:801]), 'M2')
    g = grouped_ioc_at(v2, valid2, m, np.asarray(key, dtype=np.int64), k + 400)
    ok_det = z > 6 and g > 1.4
    ok = ok_det and (o_vrai is None or abs(k - o_vrai) <= 2)
    return z, k, g, ok


# ---------------- faux chiffrés (témoins) ----------------
WORDS = None


def plaintext(n):
    global WORDS
    if WORDS is None:
        WORDS = C.reference_english_words()
    s = int(RNG.integers(0, len(WORDS) - 2000))
    p = []
    for w in WORDS[s:]:
        p.extend(w)
        if len(p) >= n:
            break
    return np.array(p[:n])


def indels(seg, rate):
    """Applique des insertions et suppressions aléatoires (taux total `rate` par rune) à un segment de clé."""
    out = []
    for x in seg:
        r = RNG.random()
        if r < rate / 2:
            continue                      # suppression
        if r < rate:
            out.append(seg[RNG.integers(0, len(seg))])   # insertion d'une lettre de même loi
        out.append(x)
    return np.array(out, dtype=np.int8)


def chaine(p, kseg, doublets=1 / 151):
    sigma = RNG.permutation(N)
    tau = RNG.permutation(N)
    s = 1 + ((sigma[p] % 28 + tau[kseg[:p.size].astype(np.int64)] % 28) % 28)
    s[RNG.random(p.size) < doublets] = 0
    s[0] = RNG.integers(0, N)
    return np.cumsum(s) % N


def bruit(n, doublets=1 / 151):
    s = RNG.integers(1, N, n)
    s[RNG.random(n) < doublets] = 0
    return np.cumsum(s) % N


def best_true(cands, o_vrai):
    """(z_croisé max global, rang et z du bon alignement s'il est parmi les candidats)."""
    for r, (z, zab, o0, _) in enumerate(cands):
        if abs(o0 - o_vrai) <= TOL_OFF:
            return r, z, zab
    return None, None, None


def log(*a):
    print(*a, flush=True)


def main():
    log('E43 — détecteur de clé-livre tolérant aux décalages')
    log(f'Paramètres fixés d\'avance : w={WIN}, dérive ±{D1} (λ={LAM1}) et ±{D2} (λ={LAM2}), {K_CAND} chemins candidats, '
        f'affinage ±{DREF} par sous-fenêtres de {SUB}, seuil de détection z_AB ≥ {T_AB}, ≤ {NMAX} runes par section.\n')

    # --- livres
    textes = {
        'Emerson 2944': fetch(2944), 'Liber AL': liber_al(), 'Blake 45315': fetch(45315),
        'Blake 1934': fetch(1934), 'Mabinogion 5160': fetch(5160),
    }
    TR = {name: translits(t) for name, t in textes.items()}
    for name, d in TR.items():
        log(f'  {name:18s} ' + '  '.join(f'{k}={v.size}' for k, v in d.items()))
    CLES = {name: {k: Cle(v) for k, v in d.items()} for name, d in TR.items()}
    TRS = ('LP', 'TH_NG', 'SANS_DIGR', 'LATIN26')
    log(f'[{time.time() - T0:.0f} s]\n')

    # ================= TÉMOINS POSITIFS =================
    n = 1400
    em = TR['Emerson 2944']
    conds = [('0 % (édition exacte)', 'LP', 0.0), ('0,2 % ins./suppr.', 'LP', 0.002),
             ('1 % ins./suppr.', 'LP', 0.01), ('translittération TH_NG', 'TH_NG', 0.0),
             ('translittération LATIN26 + 0,2 %', 'LATIN26', 0.002)]
    NREP = 4
    log(f'== Témoins positifs : faux chiffré en chaîne de {n} runes, clé = Emerson, σ, τ aléatoires, doublets 1/151')
    log('   rigide = E17 tel quel (fenêtre 400, translittération LP, z > 6, IoC fenêtre suivante > 1,4, bon décalage ±2) ;')
    log(f'   tolérant = le bon chemin (départ à ±{TOL_OFF}) a z_AB ≥ {T_AB} dans la translittération de génération (*) ;')
    log('   « zmax » = plus grand z_AB parmi tous les candidats.')
    resume = []
    for label, tr_gen, rate in conds:
        n_rig = n_tol = n_top = 0
        for rep in range(NREP):
            stream = em[tr_gen]
            o0 = int(RNG.integers(1000, stream.size - 3 * n))
            seg = indels(stream[o0:o0 + 2 * n], rate) if rate > 0 else stream[o0:o0 + n + 5]
            c = chaine(plaintext(n), seg)
            zr, kr, gr, okr = rigide_e17(c, em['LP'], o0 if tr_gen == 'LP' else None)
            n_rig += bool(okr)
            parts = []
            found = top = False
            for tr in TRS:
                cands = detect(c, CLES['Emerson 2944'][tr])
                if tr == tr_gen:
                    r, zt, _ = best_true(cands, o0)
                    found = r is not None and zt >= T_AB
                    top = r == 0 and found
                    parts.append(f'{tr}*: bon chemin rang {r} z_AB={"—" if zt is None else f"{zt:.1f}"}')
                else:
                    parts.append(f'{tr}: zmax={cands[0][0]:.1f}')
            n_tol += found
            n_top += top
            where = '' if tr_gen == 'LP' else f' en {tr_gen}'
            log(f'  [{label}] rép {rep}: rigide z={zr:.1f} (o={kr}, vrai {o0}{where}) IoC suiv.={gr:.2f} → '
                f'{"TROUVÉ" if okr else "manqué"} | tolérant → {"TROUVÉ" if found else "manqué"} ; '
                + ' ; '.join(parts) + f'  [{time.time() - T0:.0f} s]')
        resume.append((label, n_rig, n_tol, n_top))
    log(f'\n  Résumé des témoins positifs ({NREP} répétitions par condition) :')
    for label, a, b, t in resume:
        log(f'    {label:34s} rigide E17 : {a}/{NREP}    tolérant E43 : {b}/{NREP} (dont {t} au rang 1)')

    # ================= TÉMOINS NÉGATIFS / FAUX POSITIFS =================
    log('\n== Faux positifs : chiffrés de bruit (chaîne uniforme, doublets 1/151) contre Emerson, 4 translittérations')
    NB = 15
    zs, nfp = [], 0
    for b in range(NB):
        c = bruit(n)
        for tr in TRS:
            cands = detect(c, CLES['Emerson 2944'][tr])
            zs.extend(z for z, _, _, _ in cands)
            nfp += any(z >= T_AB for z, _, _, _ in cands)
    zs = np.array(zs)
    log(f'  {NB} chiffrés × 4 translittérations × {K_CAND} candidats = {zs.size} valeurs de z_AB : '
        f'moyenne {zs.mean():.2f}, écart-type {zs.std():.2f}, max {zs.max():.2f}, P(z ≥ 4) = {np.mean(zs >= 4):.4f} '
        f'(N(0,1) : 0,00003) ; couples (chiffré, translittération) avec un z ≥ {T_AB} : {nfp}/{NB * 4}'
        f'  [{time.time() - T0:.0f} s]')

    log('\n== Témoin négatif réaliste : chiffré en chaîne à clé = Mabinogion (vrai texte anglais), testé contre Emerson')
    mab = TR['Mabinogion 5160']['LP']
    for rep in range(5):
        o0 = int(RNG.integers(1000, mab.size - 3 * n))
        c = chaine(plaintext(n), mab[o0:o0 + n + 5])
        zz = [detect(c, CLES['Emerson 2944'][tr])[0][0] for tr in TRS]
        zm = detect(c, CLES['Mabinogion 5160']['LP'])
        log(f'  rép {rep}: z_AB max contre Emerson (4 translitt.) = ' + ', '.join(f'{z:.1f}' for z in zz)
            + f' ; contre le bon livre (Mabinogion, LP) = {zm[0][0]:.1f}, départ {zm[0][2]} (vrai {o0})')
    log(f'[{time.time() - T0:.0f} s]')

    # ================= LIBER PRIMUS =================
    names = ('p8-14', 'p15-22', 'p27-32', 'p33-39', 'p40-53')
    secs = [s for s in C.unsolved() if s.name in names]
    ntests = len(secs) * len(CLES) * len(TRS) * K_CAND
    log(f'\n== Liber Primus : {len(secs)} sections (≤ {NMAX} premières runes), {len(CLES)} livres, 4 translittérations, '
        f'{K_CAND} chemins : {ntests} tests ; seuil fixé avant : z_AB ≥ {T_AB} '
        f'(Bonferroni gaussien : {ntests * 1.9e-8:.4f} fausse alarme attendue)')
    hits, allz = [], []
    for s in secs:
        c = np.asarray(s.runes)
        line = []
        for book in CLES:
            for tr in TRS:
                cands = detect(c, CLES[book][tr])
                allz.extend(x[0] for x in cands)
                line.append(f'{book}/{tr} {cands[0][0]:.1f}')
                hits.extend((s.name, book, tr, z, zc, o0) for z, zc, o0, _ in cands if z >= T_AB)
        log(f'  {s.name:7s} z_AB max : ' + ' | '.join(line) + f'  [{time.time() - T0:.0f} s]')
    allz = np.array(allz)
    log(f'\n  {allz.size} chemins testés sur le LP : z_AB moyenne {allz.mean():.2f}, écart-type {allz.std():.2f}, '
        f'max {allz.max():.2f}, P(z ≥ 4) = {np.mean(allz >= 4):.4f} (bruit mesuré : max {zs.max():.2f} sur {zs.size})')
    log(f'  Chemins au-dessus du seuil z_AB ≥ {T_AB} : {len(hits)}')
    for h in hits:
        log(f'    {h[0]} {h[1]} {h[2]} z_AB={h[3]:.1f} z_croisé brut={h[4]:.1f} départ {h[5]}')
    log(f'\nDurée totale : {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
