"""E52 — Clé-livre CONTINUE d'une section à l'autre : les sections longues donnent l'alignement, les sections courtes
(p0-2, p3-7, p23-26, p54-55) sont vérifiées à des décalages FIXÉS D'AVANCE.

Pourquoi. Le détecteur tolérant d'E43 travaille section par section et devient presque aveugle sous ≈ 1 000 runes :
p0-2 (729), p3-7 (1 145), p23-26 (1 021) et p54-55 (308) n'y sont pas vraiment couvertes. Si la clé-livre court en
continu sur tout le Liber Primus, dans l'ordre p0-2, p3-7, p8-14, p15-22, p23-26, p27-32, p33-39, p40-53, p54-55,
une section courte hérite de l'alignement trouvé sur les sections longues voisines, et peut être testée sans balayage.

Modèle (chaîne, cf. E17/E43) : u_i = Δc_i − 1 (mod 28) = σ(p_i) + τ(k_i) (ou plus généralement F[k_i](p_i)) aux
positions sans doublet. La première position de chaque section est exclue (pas de Δc à travers une frontière).
Repère : on indexe le LP concaténé par t = 0 … 12 955 ; l'« état » d'un alignement est o = (position dans la clé) − t.
Une clé continue sans erreur a un état constant ; une insertion/suppression le décale de ±1.

Méthode (toutes les fonctions de score d'E43 sont IMPORTÉES, pas recopiées).
 1. Fenêtres de 100 runes dans les 5 sections LONGUES (p8-14, p15-22, p27-32, p33-39, p40-53 : 9 753 runes),
    scores s_j(o) d'E43 (window_scores) calculés dans le repère concaténé, donc la clé avance aussi pendant les
    sections courtes intercalées (p23-26 entre p15-22 et p27-32).
 2. Viterbi sur la dérive (E43 : ±4 à coût 1,5 et ±64 à coût 4 entre fenêtres d'une même section) ; À LA FRONTIÈRE
    entre deux sections longues, dérive tolérée jusqu'à ±128 (saut) à coût 4.
 3. Les K = 50 meilleurs chemins (départs distincts). Pour chacun : affinage d'E43 sur chaque MOITIÉ des sections
    longues (fenêtres 0..J/2−1 et J/2..J−1) et z_AB d'E43 (paires A×B seulement, nul par renommage) — décision
    « clé continue sur les sections longues » si z_AB ≥ 5,5 (seuil d'E43).
 4. Profil de référence : résidus R[g, v] = n_gv − n_g f_v des étiquettes (clé, u) des deux moitiés affinées.
    Pour chaque section courte S, état PRÉDIT d'avance par la règle fixe :
        p0-2 et p3-7 : état de la 1re fenêtre de p8-14 ;  p23-26 : état de la dernière fenêtre de p15-22 ;
        p54-55 : état de la dernière fenêtre de p40-53.
    Score linéaire de S contre R, par tronçons de 50 runes : z_c(δ) = Σ_i R[k(o_pred+δ+t_i), u_i] / √(Σ_i var_g),
    puis petite programmation dynamique sur les tronçons (dérive ±2 à coût 1,5, pour absorber une
    insertion/suppression interne), δ borné : mode CONTIGU |δ| ≤ 32 (dérive de frontière), mode SAUT |δ| ≤ 512
    (texte sauté à une frontière ; appliqué aux 5 meilleurs chemins seulement). Statistique T = max/√(nb tronçons),
    standardisée par un nul de permutation exact (100 renommages des valeurs de u de S, qui refont tout le maximum
    sur δ et la DP) : z_S = (T − moyenne_nul) / écart-type_nul. Le profil R vient des seules sections longues : la
    vérification de S se fait sur des données qui n'ont servi à AUCUNE sélection d'alignement.

Seuils FIXÉS AVANT de regarder le LP (choisis sur le bruit et les témoins seulement, cf. section « bruit ») :
  z_AB ≥ 5,5 (sections longues, comme E43) ; z_S ≥ 6,0 en mode contigu ; z_S ≥ 6,5 en mode saut.
Tests sur le LP : 5 livres × 4 translittérations × 50 chemins = 1 000 z_AB ; × 4 sections courtes = 4 000 z_S contigus ;
5 × 4 × 5 × 4 = 400 z_S en saut. La loi de z_S (statistique de maximum) n'est pas gaussienne : le seuil est vérifié sur
la loi MESURÉE en bruit (chiffrés en chaîne uniformes de même découpage que le LP).

Témoins positifs réalistes : faux LP de 12 956 runes, découpé exactement comme le LP, clair anglais (Guerre et Paix,
corpus de référence), σ, τ aléatoires, doublets au taux 1/151, clé = Emerson (Gutenberg 2944) CONTINUE avec 0,2 %
d'erreurs d'édition (insertions/suppressions) ; variantes : petits sauts de 0 à 30 lettres de clé à chaque frontière ;
grands sauts de 50 à 400 lettres ; translittération TH_NG ; table de chiffrement générale F[k](p).
Témoins négatifs : chaînes uniformes (avec doublets) de même découpage, et faux LP à clé Mabinogion testé contre Emerson.

Usage : python3 -m experiences.e52_cle_continue_sections > resultats/e52_cle_continue_sections.txt
(un seul processus, ≈ 10-15 min sur un cœur).
"""
import time

import numpy as np
from scipy.ndimage import maximum_filter1d

import experiences.e43_cle_livre_tolerante as E
from lp import corpus as C
from lp.gematria import N
from experiences.e17_cle_livre_regroupee import fetch
from experiences.e18_regroupement_etendu import liber_al

T0 = time.time()
E.RNG = np.random.default_rng(52)      # les générateurs de témoins d'E43 (plaintext, chaine) utilisent ce RNG
RNG = E.RNG

# ---------------- paramètres fixés d'avance ----------------
ORDRE = ['p0-2', 'p3-7', 'p8-14', 'p15-22', 'p23-26', 'p27-32', 'p33-39', 'p40-53', 'p54-55']
LONGUES = ['p8-14', 'p15-22', 'p27-32', 'p33-39', 'p40-53']
COURTES = ['p0-2', 'p3-7', 'p23-26', 'p54-55']
PREDIT = {'p0-2': ('p8-14', 'first'), 'p3-7': ('p8-14', 'first'),       # règle de prédiction de l'état
          'p23-26': ('p15-22', 'last'), 'p54-55': ('p40-53', 'last')}
D_FRONT, LAM_FRONT = 128, 4.0     # dérive tolérée entre deux sections longues
K_PATHS = 50                      # chemins candidats par (livre, translittération)
K_SAUT = 5                        # chemins (meilleurs z_AB) testés en mode saut
CH, DCH, LAM_CH = 50, 2, 1.5      # tronçons de la vérification courte, dérive interne, coût
DS_CONTIGU, DS_SAUT = 32, 512     # bornes de δ autour de l'état prédit
NPERM_S = 100
T_AB = E.T_AB                     # 5,5
T_S, T_SAUT = 6.0, 6.5
TOL = 25                          # tolérance sur l'état pour dire « bon chemin » (témoins)
PAD = 2 * DS_SAUT + 64
TRS = ('LP', 'TH_NG', 'SANS_DIGR', 'LATIN26')
PERMS_S = np.array([np.random.default_rng(5200 + i).permutation(28) for i in range(NPERM_S)])


def log(*a):
    print(*a, flush=True)


# ---------------- découpage du LP ----------------
SECS = {s.name: np.asarray(s.runes) for s in C.unsolved()}
LENS = [SECS[n].size for n in ORDRE]
STARTS = dict(zip(ORDRE, np.cumsum([0] + LENS[:-1]).tolist()))
NTOT = int(sum(LENS))


def prepare(sections):
    """u, valid concaténés (1re position de chaque section invalide), fenêtres des sections longues (repère
    concaténé), indicateur « 1re fenêtre d'une nouvelle section longue », et fenêtres de chaque section longue."""
    us, vs = [], []
    for n in ORDRE:
        u, v = E.useries(sections[n])
        us.append(u)
        vs.append(v)
    u = np.concatenate(us)
    v = np.concatenate(vs)
    wins, front, wsec = [], [], {}
    for n in LONGUES:
        w = [(a + STARTS[n], b + STARTS[n]) for a, b in E.windows_of(sections[n].size)]
        wsec[n] = list(range(len(wins), len(wins) + len(w)))
        front += [True] + [False] * (len(w) - 1)
        wins += w
    front[0] = False
    return u, v, wins, np.array(front), wsec


def viterbi_front(S, front):
    """Viterbi d'E43 avec, aux frontières de section, une dérive jusqu'à ±D_FRONT."""
    J, L = S.shape
    V = np.empty_like(S)
    V[0] = S[0]
    for j in range(1, J):
        prev = V[j - 1]
        m1 = maximum_filter1d(prev, 2 * E.D1 + 1, mode='constant', cval=-1e9) - E.LAM1
        d2 = D_FRONT if front[j] else E.D2
        lam2 = LAM_FRONT if front[j] else E.LAM2
        m2 = maximum_filter1d(prev, 2 * d2 + 1, mode='constant', cval=-1e9) - lam2
        V[j] = S[j] + np.maximum(prev, np.maximum(m1, m2))
    return V


def backtrack_front(V, oJ, front):
    J, L = V.shape
    path = [oJ]
    o = oJ
    for j in range(J - 1, 0, -1):
        d2 = D_FRONT if front[j] else E.D2
        lam2 = LAM_FRONT if front[j] else E.LAM2
        lo, hi = max(0, o - d2), min(L, o + d2 + 1)
        cand = np.arange(lo, hi)
        d = np.abs(o - cand)
        pen = np.where(d == 0, 0.0, np.where(d <= E.D1, E.LAM1, lam2))
        o = int(cand[np.argmax(V[j - 1, lo:hi] - pen)])
        path.append(o)
    return path[::-1]


def short_z(us, ts, s0, kpad, o_pred, R30, var30, DS):
    """z_S d'une section courte : score linéaire contre le profil R, tronçons + DP, max sur δ ∈ [−DS, DS],
    standardisé par NPERM_S renommages des valeurs de u. Renvoie (z_S, δ final du chemin identité)."""
    deltas = np.arange(-DS, DS + 1)
    nd = deltas.size
    ch = (ts - s0) // CH
    nc = int(ch.max()) + 1
    RLP = np.empty((30 * 28, NPERM_S + 1), dtype=np.float32)
    RLP[:, 0] = R30.ravel()
    for j in range(NPERM_S):
        RLP[:, j + 1] = R30[:, PERMS_S[j]].ravel()
    Z = np.empty((nd, nc, NPERM_S + 1), dtype=np.float32)
    BLK = 128
    for b0 in range(0, nd, BLK):
        dd = deltas[b0:b0 + BLK]
        G = kpad[PAD + o_pred + dd[:, None] + ts[None, :]].astype(np.int64)          # (B, n)
        row = (np.arange(dd.size)[:, None] * nc + ch[None, :])                       # (B, n)
        flat = (row * 30 + G) * 28 + us[None, :]
        cnt = np.bincount(flat.ravel(), minlength=dd.size * nc * 840).astype(np.float32).reshape(dd.size * nc, 840)
        den = np.sqrt(np.bincount(row.ravel(), weights=var30[G].ravel(), minlength=dd.size * nc) + 1e-9)
        Z[b0:b0 + dd.size] = ((cnt @ RLP) / den[:, None].astype(np.float32)).reshape(dd.size, nc, NPERM_S + 1)
    V = Z[:, 0, :].copy()
    for c in range(1, nc):
        m = maximum_filter1d(V, 2 * DCH + 1, axis=0, mode='constant', cval=-1e9) - LAM_CH
        V = Z[:, c, :] + np.maximum(V, m)
    T = V.max(axis=0) / np.sqrt(nc)
    z = (T[0] - T[1:].mean()) / (T[1:].std() + 1e-9)
    return float(z), int(deltas[np.argmax(V[:, 0])])


def analyse(sections, cle, saut=True, verbose=False):
    """Pipeline complet pour un (pseudo-)LP et une clé. Renvoie la liste des chemins :
    dict(start, path, zab, zs={S: (z, δ)}, zsaut={S: (z, δ)}) triée par z_AB décroissant."""
    u, valid, wins, front, wsec = prepare(sections)
    f = np.bincount(u[valid], minlength=28) / valid.sum()
    p = float((f ** 2).sum())
    k = cle.k
    L = k.size - NTOT - 1 - E.DREF
    if L < 50:
        return []
    S = E.window_scores(u, valid, cle, wins, L, p)
    V = viterbi_front(S, front)
    J = len(wins)
    half = J // 2
    kpad = np.concatenate([np.full(PAD, 29, np.int8), k, np.full(PAD, 29, np.int8)])
    sidx = {}
    for n in COURTES:
        s0 = STARTS[n]
        t = np.arange(s0, s0 + sections[n].size)
        m = valid[s0:s0 + sections[n].size]
        sidx[n] = (u[t[m]].astype(np.int64), t[m], s0)
    out, starts = [], []
    for oJ in E.top_ends(V[-1], K=4 * K_PATHS):
        path = backtrack_front(V, oJ, front)
        if any(abs(path[0] - s) <= E.SUPPR for s in starts):
            continue
        starts.append(path[0])
        path = [max(E.DREF, o) for o in path]
        labs = []
        for part in (range(0, half), range(half, J)):
            idx = np.concatenate([np.arange(*wins[j])[valid[wins[j][0]:wins[j][1]]] for j in part])
            offs = np.concatenate([np.full(valid[wins[j][0]:wins[j][1]].sum(), path[j]) for j in part])
            uu = u[idx].astype(np.int64)
            labs.append((E.affine(idx, uu, offs, k, f), uu))
        zab = E.z_ab_perm(labs[0], labs[1])
        # profil de référence des sections longues (résidus), étendu d'une ligne nulle pour l'étiquette « hors clé »
        nL = np.zeros((29, 28))
        for la, lu in labs:
            np.add.at(nL, (la, lu), 1)
        R = nL - nL.sum(axis=1, keepdims=True) * (nL.sum(axis=0) / nL.sum())[None, :]
        R30 = np.vstack([R, np.zeros((1, 28))])
        var30 = (R30 ** 2).mean(axis=1)
        zs = {}
        for n in COURTES:
            ref, which = PREDIT[n]
            o_pred = path[wsec[ref][0] if which == 'first' else wsec[ref][-1]]
            us, ts, s0 = sidx[n]
            zs[n] = short_z(us, ts, s0, kpad, o_pred, R30, var30, DS_CONTIGU) + (o_pred,)
        out.append(dict(start=path[0], path=path, zab=float(zab), zs=zs, zsaut={}, R30=R30, var30=var30))
        if len(out) >= K_PATHS:
            break
    out.sort(key=lambda d: -d['zab'])
    if saut:
        for d in out[:K_SAUT]:
            for n in COURTES:
                o_pred = d['zs'][n][2]
                us, ts, s0 = sidx[n]
                d['zsaut'][n] = short_z(us, ts, s0, kpad, o_pred, d['R30'], d['var30'], DS_SAUT) + (o_pred,)
    for d in out:
        del d['R30'], d['var30']
    return out


# ---------------- faux LP (témoins) ----------------
def cle_continue(stream, rate, saut=(0, 0)):
    """Clé continue pour le faux LP : lettres de `stream` à partir d'un départ aléatoire, avec insertions et
    suppressions au taux `rate`, et un saut de saut[0]..saut[1] lettres de clé à chaque frontière de section.
    Renvoie (clé de longueur NTOT, état vrai o(t) = source(t) − t)."""
    pos = int(RNG.integers(2000, stream.size - NTOT - 20 * saut[1] - 4000))
    key, src = [], []
    for n in ORDRE:
        if n != ORDRE[0] and saut[1] > 0:
            pos += int(RNG.integers(saut[0], saut[1] + 1))
        need = SECS[n].size
        got = 0
        while got < need:
            r = RNG.random()
            if r < rate / 2:
                pos += 1                                     # suppression
                continue
            if r < rate:
                key.append(stream[int(RNG.integers(0, stream.size))])   # insertion
                src.append(pos)
                got += 1
                if got >= need:
                    break
            key.append(stream[pos])
            src.append(pos)
            pos += 1
            got += 1
    key = np.array(key[:NTOT], dtype=np.int8)
    src = np.array(src[:NTOT])
    return key, src - np.arange(NTOT)


def chiffre(p, key, general=False, doublets=1 / 151):
    """Chaîne c_i = c_{i−1} + s_i : s = 1 + (σ(p) + τ(k)) mod 28, ou s = 1 + F[k](p) (table générale)."""
    if general:
        F = np.array([RNG.permutation(28) for _ in range(29)])
        s = 1 + F[key.astype(np.int64), p % 28]
    else:
        sigma, tau = RNG.permutation(N), RNG.permutation(N)
        s = 1 + ((sigma[p] % 28 + tau[key.astype(np.int64)] % 28) % 28)
    s[RNG.random(p.size) < doublets] = 0
    s[0] = RNG.integers(0, N)
    return np.cumsum(s) % N


def decoupe(c):
    return {n: c[STARTS[n]:STARTS[n] + SECS[n].size] for n in ORDRE}


def faux_lp(stream, rate, saut=(0, 0), general=False):
    key, etat = cle_continue(stream, rate, saut)
    c = chiffre(E.plaintext(NTOT), key, general)
    return decoupe(c), etat


def bruit_lp():
    s = RNG.integers(1, N, NTOT)
    s[RNG.random(NTOT) < 1 / 151] = 0
    return decoupe(np.cumsum(s) % N)


def etat_vrai(etat, n, which):
    """État vrai (moyen) sur la section n, à son début ('first') ou à sa fin ('last') : sur 50 runes."""
    s0, s1 = STARTS[n], STARTS[n] + SECS[n].size
    return int(np.median(etat[s0:s0 + 50] if which == 'first' else etat[s1 - 50:s1]))


def bilan_temoin(res, etat):
    """Bon chemin (départ à ±TOL de l'état vrai sur p8-14) : rang, z_AB, z_S par section courte."""
    o_true = etat_vrai(etat, 'p8-14', 'first')
    for r, d in enumerate(res):
        if abs(d['start'] - o_true) <= TOL:
            return r, d
    return None, None


def main():
    log('E52 — clé-livre continue d\'une section à l\'autre (sections longues → alignement ; sections courtes vérifiées)')
    log(f'Paramètres fixés d\'avance : fenêtres {E.WIN}, dérive interne ±{E.D1}/±{E.D2}, frontière ±{D_FRONT} (λ={LAM_FRONT}), '
        f'{K_PATHS} chemins, tronçons {CH} (dérive ±{DCH}, λ={LAM_CH}), δ contigu ±{DS_CONTIGU}, δ saut ±{DS_SAUT} '
        f'({K_SAUT} meilleurs chemins), {NPERM_S} permutations ; seuils z_AB ≥ {T_AB}, z_S ≥ {T_S} (contigu), '
        f'z_S ≥ {T_SAUT} (saut).')
    log('Découpage : ' + ', '.join(f'{n}={SECS[n].size}' for n in ORDRE) + f' ; total {NTOT} runes ; longues '
        f'{sum(SECS[n].size for n in LONGUES)} runes.\n')

    textes = {'Emerson 2944': fetch(2944), 'Liber AL': liber_al(), 'Blake 45315': fetch(45315),
              'Blake 1934': fetch(1934), 'Mabinogion 5160': fetch(5160)}
    TR = {name: E.translits(t) for name, t in textes.items()}
    CLES = {name: {k: E.Cle(v) for k, v in d.items()} for name, d in TR.items()}
    for name, d in TR.items():
        log(f'  {name:18s} ' + '  '.join(f'{k}={v.size}' for k, v in d.items())
            + ('' if d['LP'].size > NTOT + 100 else '  (trop court pour une clé continue)'))
    log(f'[{time.time() - T0:.0f} s]\n')

    # ================= TÉMOINS POSITIFS =================
    em = TR['Emerson 2944']
    conds = [('0,2 % ins./suppr., clé continue', 'LP', 0.002, (0, 0), False, 3),
             ('0,2 % + petits sauts 0-30 aux frontières', 'LP', 0.002, (0, 30), False, 2),
             ('0,2 % + grands sauts 50-400 aux frontières', 'LP', 0.002, (50, 400), False, 2),
             ('translittération TH_NG + 0,2 %', 'TH_NG', 0.002, (0, 0), False, 2),
             ('table générale F[k](p) + 0,2 %', 'LP', 0.002, (0, 0), True, 2)]
    log('== Témoins positifs : faux LP (même découpage), clair anglais, clé Emerson continue, doublets 1/151')
    log(f'   « long » = bon chemin (±{TOL}) avec z_AB ≥ {T_AB} ; « S » = z_S contigu (puis saut) du bon chemin, '
        f'trouvé si ≥ seuil ET δ final à ±6 de l\'état vrai ; « faux max » = plus grand z_S des autres chemins.')
    resume = []
    for label, trg, rate, saut, gen, nrep in conds:
        cnt = {'long': 0, **{n: 0 for n in COURTES}, **{n + '_saut': 0 for n in COURTES}}
        for rep in range(nrep):
            secs, etat = faux_lp(em[trg], rate, saut, gen)
            res = analyse(secs, CLES['Emerson 2944'][trg])
            r, d = bilan_temoin(res, etat)
            fmax = max((max(z for z, _, _ in x['zs'].values()) for x in res if x is not d), default=float('nan'))
            if d is None:
                log(f'  [{label}] rép {rep}: bon chemin ABSENT ; z_AB max {res[0]["zab"]:.1f} ; faux max z_S {fmax:.1f}'
                    f'  [{time.time() - T0:.0f} s]')
                continue
            cnt['long'] += d['zab'] >= T_AB
            parts = []
            for n in COURTES:
                ref, which = PREDIT[n]
                z, dl, op = d['zs'][n]
                vrai_fin = etat_vrai(etat, n, 'last')
                ok = z >= T_S and abs(op + dl - vrai_fin) <= 6
                cnt[n] += ok
                txt = f'{n} z={z:.1f}{"✓" if ok else "✗"}'
                if n in d['zsaut']:
                    z2, dl2, _ = d['zsaut'][n]
                    ok2 = z2 >= T_SAUT and abs(op + dl2 - vrai_fin) <= 6
                    cnt[n + '_saut'] += ok2
                    txt += f'/saut {z2:.1f}{"✓" if ok2 else "✗"}'
                txt += f' (δ vrai {vrai_fin - op:+d})'
                parts.append(txt)
            log(f'  [{label}] rép {rep}: bon chemin rang {r}, z_AB={d["zab"]:.1f} ; ' + ' ; '.join(parts)
                + f' ; faux max z_S {fmax:.1f}  [{time.time() - T0:.0f} s]')
        resume.append((label, nrep, cnt))
    log('\n  Résumé des témoins positifs (réussites / répétitions) :')
    for label, nrep, cnt in resume:
        log(f'    {label:44s} long {cnt["long"]}/{nrep} ; contigu : '
            + ', '.join(f'{n} {cnt[n]}/{nrep}' for n in COURTES) + ' ; saut : '
            + ', '.join(f'{n} {cnt[n + "_saut"]}/{nrep}' for n in COURTES))

    # ================= TÉMOINS NÉGATIFS =================
    log('\n== Bruit : chaînes uniformes (doublets 1/151) de même découpage, contre Emerson (4 translittérations)')
    zab_n, zs_n, zsaut_n = [], [], []
    for b in range(3):
        secs = bruit_lp()
        for tr in TRS:
            res = analyse(secs, CLES['Emerson 2944'][tr])
            zab_n += [d['zab'] for d in res]
            zs_n += [z for d in res for z, _, _ in d['zs'].values()]
            zsaut_n += [z for d in res for z, _, _ in d['zsaut'].values()]
        log(f'  chiffré de bruit {b} fait  [{time.time() - T0:.0f} s]')
    for nom, arr, t in (('z_AB', zab_n, T_AB), ('z_S contigu', zs_n, T_S), ('z_S saut', zsaut_n, T_SAUT)):
        a = np.array(arr)
        log(f'  {nom:12s} : {a.size} valeurs, moyenne {a.mean():.2f}, écart-type {a.std():.2f}, max {a.max():.2f}, '
            f'P(≥ 4) = {np.mean(a >= 4):.4f}, nombre ≥ seuil {t} : {int(np.sum(a >= t))}')
    log('\n== Témoin négatif réaliste : faux LP à clé Mabinogion continue (0,2 %), testé contre Emerson et contre le bon livre')
    mab = TR['Mabinogion 5160']['LP']
    for rep in range(2):
        secs, etat = faux_lp(mab, 0.002)
        res = analyse(secs, CLES['Emerson 2944']['LP'], saut=False)
        zsm = max(z for d in res for z, _, _ in d['zs'].values())
        res2 = analyse(secs, CLES['Mabinogion 5160']['LP'], saut=False)
        r, d = bilan_temoin(res2, etat)
        bon = ('absent' if d is None else f'rang {r}, z_AB {d["zab"]:.1f}, z_S '
               + ', '.join(f'{n} {d["zs"][n][0]:.1f}' for n in COURTES))
        log(f'  rép {rep}: contre Emerson z_AB max {res[0]["zab"]:.1f}, z_S max {zsm:.1f} ; contre Mabinogion : {bon}'
            f'  [{time.time() - T0:.0f} s]')

    # ================= LIBER PRIMUS =================
    nab = len(CLES) * len(TRS) * K_PATHS
    log(f'\n== Liber Primus (9 sections concaténées dans l\'ordre), {len(CLES)} livres × {len(TRS)} translittérations ; '
        f'≤ {nab} z_AB (seuil {T_AB}), ≤ {nab * 4} z_S contigus (seuil {T_S}), ≤ {len(CLES) * len(TRS) * K_SAUT * 4} '
        f'z_S saut (seuil {T_SAUT})')
    LP = dict(SECS)
    hits, all_ab, all_s, all_saut = [], [], [], []
    for book in CLES:
        for tr in TRS:
            res = analyse(LP, CLES[book][tr])
            if not res:
                log(f'  {book}/{tr} : clé trop courte pour couvrir {NTOT} runes en continu — non testé')
                continue
            all_ab += [d['zab'] for d in res]
            all_s += [z for d in res for z, _, _ in d['zs'].values()]
            all_saut += [z for d in res for z, _, _ in d['zsaut'].values()]
            best = res[0]
            per = {n: max(d['zs'][n][0] for d in res) for n in COURTES}
            pers = {n: max(d['zsaut'][n][0] for d in res if d['zsaut']) for n in COURTES}
            log(f'  {book:16s}/{tr:9s} z_AB max {best["zab"]:.2f} (départ {best["start"]}) ; z_S max contigu : '
                + ', '.join(f'{n} {per[n]:.1f}' for n in COURTES) + ' ; saut : '
                + ', '.join(f'{n} {pers[n]:.1f}' for n in COURTES) + f'  [{time.time() - T0:.0f} s]')
            for d in res:
                if d['zab'] >= T_AB:
                    hits.append((book, tr, 'z_AB longues', d['zab'], d['start']))
                for n in COURTES:
                    if d['zs'][n][0] >= T_S:
                        hits.append((book, tr, f'z_S {n} contigu', d['zs'][n][0], d['start']))
                    if n in d['zsaut'] and d['zsaut'][n][0] >= T_SAUT:
                        hits.append((book, tr, f'z_S {n} saut', d['zsaut'][n][0], d['start']))
    for nom, arr in (('z_AB', all_ab), ('z_S contigu', all_s), ('z_S saut', all_saut)):
        a = np.array(arr)
        log(f'  LP {nom:12s} : {a.size} valeurs, moyenne {a.mean():.2f}, écart-type {a.std():.2f}, max {a.max():.2f}, '
            f'P(≥ 4) = {np.mean(a >= 4):.4f}')
    log(f'  Dépassements de seuil : {len(hits)}')
    for h in hits:
        log(f'    {h[0]} {h[1]} {h[2]} = {h[3]:.2f} (départ {h[4]})')
    log(f'\nDurée totale : {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
