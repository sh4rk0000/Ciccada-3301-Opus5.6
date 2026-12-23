"""E46 — La clé-livre en chaîne est-elle DÉCIDABLE ? (mesure, avant toute nouvelle tentative de cassage)

Modèle (E10c, E35) : u_i = (Δc_i − 1) mod 28 = (σ(p_i) + τ(k_i)) mod 28 ; p = clair anglais (frontières de mots
CONNUES), k = clé courante anglaise (flux continu), σ, τ : {0..28} → Z/28 inconnues. Symétrie exacte :
(σ + c, τ − c) donne le même u ; toute comparaison à la vérité se fait au décalage c près.

Question : sur des chiffrés SYNTHÉTIQUES (clair et clé = deux passages anglais disjoints), le VRAI (σ, τ) est-il le
maximum global d'une vraisemblance complète raisonnable ? Si non, aucune méthode statistique ne peut retrouver
σ, τ (indécidable) ; si oui, l'échec d'E35 est un problème de recherche (décidable mais difficile).

Vraisemblance utilisée (« complète ») : log-probabilité de Viterbi max_{p,k} [log P4(p) + log P4(k)] sous la
contrainte σ(p_i) + τ(k_i) = u_i, avec deux modèles de 4-grammes de runes (clair : 30 symboles, frontière de mot
imposée aux positions connues ; clé : 29 symboles), approchée par un faisceau de largeur 32 (sans recombinaison ; la valeur de référence au vrai (σ, τ) est
max(faisceau, log-prob du vrai couple (p, k)), borne inférieure exacte du maximum de Viterbi), calculée par blocs de
250 runes (contexte remis à zéro à chaque bloc ; identique pour tous les candidats) et vectorisée sur 28 à 56
candidats (σ, τ) à la fois (torch CPU). Vérification indépendante des points finaux : 5-grammes, faisceau 128
avec recombinaison des états, sans blocs (numpy), avec retour arrière (exactitude du clair, extrait lisible).
Modèles appris sur 70 % de Guerre et Paix ; passages tirés des 30 % restants (même livre : favorable à la
décidabilité, donc une conclusion « indécidable » n'en est que plus forte).

Recherche : montée coordonnée (pour chaque coordonnée, les 28 valeurs sont évaluées en un lot, la meilleure est
gardée), sur les 6 lettres les plus fréquentes de p et de k (12 coordonnées, ≈ 48 % de la masse du texte ;
la machine étant partagée, chaque évaluation coûte ≈ 0,3-0,5 s à n = 3 000 : budget de recherche limité),
balayages répétés jusqu'à stagnation ou budget. Départs : (i) vérité (test de maximum local, voisins à une
coordonnée sur les 6 lettres les plus fréquentes de p et de k) ; (ii) vérité avec m = 4 coordonnées fréquentes
faussées (« proche ») ; (iii) points aléatoires (« loin »).

SEUILS FIXÉS AVANT TOUT CALCUL (le Liber Primus n'est PAS utilisé ici : expérience purement synthétique) :
  - exactitude pondérée A = moyenne des exactitudes de σ et de τ sur les 6 lettres explorées (pondérées par leurs
    fréquences), au meilleur décalage c ; point « FAUX » si A < 0,60 ; point « VRAI » si A ≥ 0,90.
  - marge δ = 3 nats.
  - INDÉCIDABLE (pour une condition) si un point FAUX dépasse L(vrai) + δ avec la vraisemblance de recherche ET
    avec la vérification 5-grammes (L5(point) > L5(vrai) + δ).
  - DÉCIDABLE si aucun point trouvé (proche ou loin) ne dépasse L(vrai) + δ, ET si le départ proche revient à un
    point VRAI ; CASSABLE en plus si un départ aléatoire atteint un point VRAI.
  - Sinon : NON TRANCHÉ.
Témoins : (T+i) « indécidabilité détectable » : n = 600 (régime où la vraisemblance ne peut pas identifier σ, τ ;
la recherche doit trouver des points FAUX au-dessus de la vérité) ; (T+d) « décidabilité détectable » : τ connu,
σ inconnu adverse, n = 3 000 : la recherche aléatoire doit retrouver σ ; (T−) négatif : u uniforme (aucun
anglais) : la vraisemblance maximale trouvée doit rester loin sous L(vrai) d'un vrai chiffré de même longueur.
Réplication sur des données indépendantes : la condition principale (adverse, n = 3 000) est refaite avec un
autre couple de passages et d'autres σ, τ.
Un seul processus, torch limité à 1 fil ; budget de temps surveillé (< 18 min).
"""
import sys
import time

import numpy as np
import torch

from lp import corpus as C
from lp.gematria import to_latin

T0 = time.time()
BUDGET = 17.5 * 60
torch.set_num_threads(1)          # 1 fil : avec des cœurs partagés, plusieurs fils OpenMP s’attendent (lenteurs ×10)
M = 28
BND = 29
LBLOC = 250
BEAM = 32
NBC = 6                       # lettres explorées (les 6 plus fréquentes de p et de k : ≈ 48 % de la masse)
rng = np.random.default_rng(4646)


def dt():
    return f'{time.time() - T0:5.0f} s'


def reste():
    return BUDGET - (time.time() - T0)


print('E46 — décidabilité de la clé-livre en chaîne (σ, τ inconnues) : le vrai (σ, τ) est-il le maximum global ?')
print('=' * 110)
print('Restriction ou refus rencontré : aucun. Un seul processus ; numpy + torch CPU (1 fil). Liber Primus non utilisé.')

# ------------------------------------------------------------------ modèles de langue (Guerre et Paix)
W = C.reference_english_words()
cut = int(0.7 * len(W))


def flux_b(words):
    out = []
    for w in words:
        out.extend(w)
        out.append(BND)
    return np.array(out, dtype=np.int64)


SP = flux_b(W[:cut])
SK = SP[SP != BND]
TE = flux_b(W[cut:])


def table_ngram(seq, V, n):
    """Modèle interpolé (type Witten-Bell) ; table dense log P(c | n−1 précédents), aplatie."""
    P = np.bincount(seq, minlength=V).astype(np.float64) + 0.5
    prev = P / P.sum()
    for k in range(2, n + 1):
        idx = np.zeros(len(seq) - k + 1, dtype=np.int64)
        for j in range(k):
            idx = idx * V + seq[j:len(seq) - k + 1 + j]
        cnt = np.bincount(idx, minlength=V ** k).reshape(-1, V).astype(np.float64)
        tot = cnt.sum(1, keepdims=True)
        lam = (cnt > 0).sum(1, keepdims=True) + 0.5
        lower = np.tile(prev.reshape(-1, V), (V, 1)) if k > 2 else np.tile(prev.reshape(1, V), (V, 1))
        prev = ((cnt + lam * lower) / (tot + lam)).reshape(-1)
    return np.log(prev).astype(np.float32)


LP4 = torch.from_numpy(table_ngram(SP, 30, 4))
LK4 = torch.from_numpy(table_ngram(SK, 29, 4))
LP5 = table_ngram(SP, 30, 5)
LK5 = table_ngram(SK, 29, 5)
MP4, MK4 = 30 ** 3, 29 ** 3
MP5, MK5 = 30 ** 4, 29 ** 4
H04 = sum(BND * 30 ** j for j in range(3))
H05 = sum(BND * 30 ** j for j in range(4))
P1 = np.bincount(SK, minlength=29) / len(SK)
ORDRE = np.argsort(-P1)                       # lettres par fréquence décroissante
print(f'Modèles 4-grammes et 5-grammes appris sur {len(SK)} runes en {dt()}.')


# ------------------------------------------------------------------ données synthétiques
def passage(n):
    a = int(rng.integers(0, len(TE) // 2 - 3 * n))
    seg = TE[a:a + int(n * 1.4) + 50]
    p, ws, st = [], [], True
    for x in seg:
        if x == BND:
            st = True
            continue
        p.append(x); ws.append(st); st = False
    b = len(TE) // 2 + int(rng.integers(0, len(TE) // 2 - 3 * n))
    kk = TE[b:]
    return np.array(p[:n]), np.array(ws[:n]), kk[kk != BND][:n].copy()


def adverse():
    """σ, τ qui aplatissent la loi des unigrammes de u (seules compatibles avec le LP, cf. E10, E35)."""
    def ecart(s, t):
        a = np.bincount(s, weights=P1, minlength=M); b = np.bincount(t, weights=P1, minlength=M)
        L = np.real(np.fft.ifft(np.fft.fft(a) * np.fft.fft(b)))
        return float(((L - 1 / M) ** 2).sum())
    s, t = rng.integers(0, M, 29), rng.integers(0, M, 29)
    cur = ecart(s, t)
    for i in range(15000):
        T = 1e-4 * (1e-9 / 1e-4) ** (i / 15000)
        arr = s if rng.random() < .5 else t
        j, v = rng.integers(29), rng.integers(M); old = arr[j]; arr[j] = v
        new = ecart(s, t)
        if new <= cur or rng.random() < np.exp((cur - new) / T):
            cur = new
        else:
            arr[j] = old
    return s, t


def chi2_unigramme(u):
    f = np.bincount(u, minlength=M); e = len(u) / M
    return float(((f - e) ** 2 / e).sum())


def exactitude(s, t, sig, tau, nb=NBC):
    """Exactitude pondérée par les fréquences, sur les nb lettres explorées par la recherche (poids renormalisés),
    au meilleur décalage c (symétrie σ + c, τ − c)."""
    w = np.zeros(29); w[ORDRE[:nb]] = P1[ORDRE[:nb]]; w /= w.sum()
    best = (-1, 0, 0)
    for c in range(M):
        a = float(w[(s - sig) % M == c].sum()); b = float(w[(tau - t) % M == c].sum())
        if a + b > best[0]:
            best = (a + b, a, b)
    return 0.5 * best[0], best[1], best[2]


# ------------------------------------------------------------------ vraisemblance de recherche (torch, lots)
def score_lot(U, WS, SIG, TAU, B=BEAM):
    """U, WS : (G, L) blocs ; SIG, TAU : (C, 29). Renvoie (C,) log-vraisemblance de Viterbi (faisceau B)."""
    Cn = SIG.shape[0]
    G, L = U.shape
    tot = ((SIG[:, :, None] + TAU[:, None, :]) % M).reshape(Cn, 841)
    cnt = np.stack([(tot == v).sum(1) for v in range(M)], 1)
    Mx = int(cnt.max())
    PA = np.full((Cn, M, Mx), -1, dtype=np.int64)
    for c in range(Cn):
        o = np.argsort(tot[c], kind='stable'); st = np.searchsorted(tot[c][o], np.arange(M))
        for v in range(M):
            PA[c, v, :cnt[c, v]] = o[st[v]:st[v] + cnt[c, v]]
    PA = torch.from_numpy(PA)
    pad = PA < 0
    PP = torch.where(pad, 0, PA // 29); KK = torch.where(pad, 0, PA % 29)
    PEN = torch.where(pad, -1e9, 0.).float()
    Ut = torch.from_numpy(U); Wt = torch.from_numpy(WS)
    hp = torch.full((G, Cn, B), H04, dtype=torch.int64)
    hk = torch.zeros((G, Cn, B), dtype=torch.int64)
    sc = torch.full((G, Cn, B), -1e9)
    sc[:, :, 0] = 0
    for t in range(L):
        if t > 0:
            b = Wt[:, t].view(G, 1, 1)
            sc = torch.where(b, sc + LP4[hp * 30 + BND], sc)
            hp = torch.where(b, (hp * 30 + BND) % MP4, hp)
        v = Ut[:, t]
        P = PP[:, v].permute(1, 0, 2); K = KK[:, v].permute(1, 0, 2); pen = PEN[:, v].permute(1, 0, 2)
        cs = (sc.unsqueeze(3) + LP4[hp.unsqueeze(3) * 30 + P.unsqueeze(2)]
              + LK4[hk.unsqueeze(3) * 29 + K.unsqueeze(2)] + pen.unsqueeze(2))
        top, ix = torch.topk(cs.reshape(G, Cn, -1), B, dim=2)
        bi, j = ix // Mx, ix % Mx
        hp = (torch.gather(hp, 2, bi) * 30 + torch.gather(P, 2, j)) % MP4
        hk = (torch.gather(hk, 2, bi) * 29 + torch.gather(K, 2, j)) % MK4
        sc = top
    return sc.max(2).values.sum(0).numpy().astype(np.float64)


def blocs(u, ws):
    G = len(u) // LBLOC
    return u[:G * LBLOC].reshape(G, LBLOC).copy(), ws[:G * LBLOC].reshape(G, LBLOC).copy()


def score_un(U, WS, s, t):
    return float(score_lot(U, WS, s[None], t[None])[0])


# ------------------------------------------------------------------ vérification (5-grammes, faisceau 128, numpy)
def verif(u, ws, sig, tau, Bw=128):
    tot = (sig[:, None] + tau[None, :]) % M
    pairs = [np.nonzero(tot == v) for v in range(M)]
    hp, hk, sc = np.array([H05]), np.array([0]), np.zeros(1)
    bps = []
    for i in range(len(u)):
        if ws[i] and i > 0:
            sc = sc + LP5[hp * 30 + BND]
            hp = (hp * 30 + BND) % MP5
        Pp, Kk = pairs[u[i]]
        if len(Pp) == 0:
            return -1e9, None
        cs = (sc[:, None] + LP5[hp[:, None] * 30 + Pp[None]] + LK5[hk[:, None] * 29 + Kk[None]]).ravel()
        nhp = ((hp[:, None] * 30 + Pp[None]) % MP5).ravel()
        nhk = ((hk[:, None] * 29 + Kk[None]) % MK5).ravel()
        o = np.argsort(-cs, kind='stable')
        _, first = np.unique(nhp[o] * MK5 + nhk[o], return_index=True)
        sel = o[first]
        if len(sel) > Bw:
            sel = sel[np.argpartition(-cs[sel], Bw)[:Bw]]
        bps.append((sel // len(Pp), Pp[sel % len(Pp)]))
        hp, hk, sc = nhp[sel], nhk[sel], cs[sel]
    b = int(np.argmax(sc))
    ps = []
    for par, pp in reversed(bps):
        ps.append(pp[b]); b = par[b]
    return float(sc.max()), np.array(ps[::-1])


def logp_vrai_chemin(p, k, ws):
    """Log-probabilité 4-grammes du VRAI couple (p, k), par blocs comme la recherche (borne inférieure du max)."""
    lp4, lk4 = LP4.numpy(), LK4.numpy()
    tot = 0.0
    for g in range(len(p) // LBLOC):
        hp, hk = H04, 0
        for i in range(g * LBLOC, (g + 1) * LBLOC):
            if ws[i] and i > g * LBLOC:
                tot += lp4[hp * 30 + BND]; hp = (hp * 30 + BND) % MP4
            tot += lp4[hp * 30 + p[i]] + lk4[hk * 29 + k[i]]
            hp = (hp * 30 + p[i]) % MP4; hk = (hk * 29 + k[i]) % MK4
    return tot


def texte(p, ws, n=100):
    out, cur = [], []
    for x, s in zip(p[:n], ws[:n]):
        if s and cur:
            out.append(to_latin(cur)); cur = []
        cur.append(int(x))
    out.append(to_latin(cur))
    return ' '.join(out)


# ------------------------------------------------------------------ recherche : montée coordonnée par lots
def coords(nb, sigma_seul=False):
    """Coordonnées (0 = σ, 1 = τ ; lettre) des nb lettres les plus fréquentes, en alternance p/k."""
    out = []
    for x in ORDRE[:nb]:
        out.append((0, int(x)))
        if not sigma_seul:
            out.append((1, int(x)))
    return out


def montee(U, WS, s, t, crd, max_balayages, limite_s):
    s, t = s.copy(), t.copy()
    cur = score_un(U, WS, s, t)
    t_deb = time.time()
    nb_eval = 1
    for sw in range(max_balayages):
        ameliore = False
        for (w, x) in crd:
            if time.time() - t_deb > limite_s or reste() < 30:
                return s, t, cur, nb_eval, sw, False
            S = np.repeat(s[None], M, 0); T = np.repeat(t[None], M, 0)
            (S if w == 0 else T)[:, x] = np.arange(M)
            sc = score_lot(U, WS, S, T)
            nb_eval += M
            j = int(np.argmax(sc))
            if sc[j] > cur + 1e-3:
                ameliore = True
                cur = float(sc[j])
                (s if w == 0 else t)[x] = j
        if not ameliore:
            return s, t, cur, nb_eval, sw + 1, True
    return s, t, cur, nb_eval, max_balayages, False


def test_local(U, WS, sig, tau, Lv, nb=NBC):
    """Tous les voisins à une coordonnée (nb lettres fréquentes de p et de k) : combien dépassent L(vrai) ?"""
    crd = coords(nb)
    S, T = [], []
    for (w, x) in crd:
        for v in range(M):
            if v == (sig[x] if w == 0 else tau[x]):
                continue
            s2, t2 = sig.copy(), tau.copy()
            (s2 if w == 0 else t2)[x] = v
            S.append(s2); T.append(t2)
    S, T = np.array(S), np.array(T)
    sc = np.concatenate([score_lot(U, WS, S[i:i + 54], T[i:i + 54]) for i in range(0, len(S), 54)])
    return len(sc), int((sc > Lv).sum()), int((sc > Lv + 3).sum()), float(sc.max() - Lv)


def perturbe(sig, tau, m):
    s2, t2 = sig.copy(), tau.copy()
    crd = coords(NBC)
    for i in rng.choice(len(crd), m, replace=False):
        w, x = crd[i]
        arr = s2 if w == 0 else t2
        arr[x] = (arr[x] + rng.integers(1, M)) % M
    return s2, t2


VERDICTS = {}


def condition(nom, n, mode, aleatoires=2, bal_loin=3, bal_proche=3, lim_loin=120, lim_proche=120, nb_local=NBC):
    """Une condition complète : vérité, test local, départ proche, départs aléatoires, vérification 5-grammes."""
    print(f'\n--- {nom} : n = {n}, σ, τ {mode} ---')
    p, ws, k = passage(n)
    if mode == 'adverses':
        sig, tau = adverse()
    else:
        sig, tau = rng.integers(0, M, 29), rng.integers(0, M, 29)
    u = (sig[p] + tau[k]) % M
    U, WS = blocs(u, ws)
    Lfa = score_un(U, WS, sig, tau)
    Lch = logp_vrai_chemin(p, k, ws)
    Lv = max(Lfa, Lch)
    L5v, pd = verif(u, ws, sig, tau)
    print(f'  χ² unigrammes de u = {chi2_unigramme(u):.0f} (27 ddl) ; L(vrai) = {Lv:.1f} nats '
          f'(faisceau {Lfa:.1f}, log-prob du vrai couple (p, k) {Lch:.1f}) ; L5(vrai) = {L5v:.1f} ; '
          f'décodage au vrai σ, τ : p correct {np.mean(pd == p):.2f}   [{dt()}]')
    res = {'Lv': Lv, 'L5v': L5v, 'points': []}
    if nb_local:
        nv, nsup, nsup3, dmax = test_local(U, WS, sig, tau, Lv, nb_local)
        res['local'] = (nv, nsup, nsup3, dmax)
        print(f'  (i) maximum local ? {nv} voisins à une coordonnée : {nsup} > L(vrai), {nsup3} > L(vrai) + 3 ; '
              f'meilleur voisin − vrai = {dmax:+.1f} nats   [{dt()}]')
    departs = [('proche (m = 4)', *perturbe(sig, tau, 4), bal_proche, lim_proche)]
    for r in range(aleatoires):
        departs.append((f'aléatoire {r + 1}', rng.integers(0, M, 29), rng.integers(0, M, 29), bal_loin, lim_loin))
    for (lab, s0, t0, bal, lim) in departs:
        A0 = exactitude(s0, t0, sig, tau)[0]
        L0 = score_un(U, WS, s0, t0)
        s, t, L, ne, nsw, conv = montee(U, WS, s0, t0, coords(NBC), bal, lim)
        A, As, At = exactitude(s, t, sig, tau)
        L5, pdx = verif(u, ws, s, t)
        pc = float(np.mean(pdx == p)) if pdx is not None else 0.0
        res['points'].append((lab, A, L, L5))
        print(f'  ({"ii" if lab.startswith("proche") else "iii"}) départ {lab:15s}: A {A0:.2f} → {A:.2f} (σ {As:.2f}, τ {At:.2f}) ; '
              f'L {L0:.1f} → {L:.1f} (vrai {Lv:.1f}, écart {L - Lv:+.1f}) ; L5 − L5(vrai) = {L5 - L5v:+.1f} ; '
              f'p correct {pc:.2f} ; {ne} évaluations, {nsw} balayage(s){" (stagnation)" if conv else " (arrêt : budget ou nombre de balayages)"}   [{dt()}]')
    # verdict selon les seuils fixés d'avance
    faux_sup = [x for x in res['points'] if x[1] < 0.60 and x[2] > Lv + 3 and x[3] > L5v + 3]
    sup = [x for x in res['points'] if x[2] > Lv + 3]
    proche_ok = any(x[0].startswith('proche') and x[1] >= 0.90 for x in res['points'])
    loin_ok = any(x[0].startswith('aléa') and x[1] >= 0.90 for x in res['points'])
    if faux_sup:
        v = 'INDÉCIDABLE'
    elif not sup and proche_ok:
        v = 'DÉCIDABLE' + (' ET CASSABLE' if loin_ok else ' (mais non cassé depuis un départ aléatoire)')
    else:
        v = 'NON TRANCHÉ'
    VERDICTS[nom] = v
    print(f'  → verdict (seuils fixés d\'avance) : {v}')
    return res


# ------------------------------------------------------------------ témoins
print('\nTÉMOINS')
print('(T+i) indécidabilité détectable : n = 600 (trop court), σ, τ adverses')
condition('T+i n=600', 600, 'adverses', aleatoires=1, bal_loin=1, bal_proche=1, lim_loin=60, lim_proche=60)

print('\n(T+d) décidabilité détectable : τ CONNU, σ inconnu (adverse), n = 3 000, départ aléatoire sur σ')
p, ws, k = passage(3000)
sig, tau = adverse()
u = (sig[p] + tau[k]) % M
U, WS = blocs(u, ws)
Lv = max(score_un(U, WS, sig, tau), logp_vrai_chemin(p, k, ws))
s0 = rng.integers(0, M, 29)
s, _, L, ne, nsw, conv = montee(U, WS, s0, tau, coords(NBC, sigma_seul=True), 2, 150)
A = exactitude(s, tau, sig, tau)[1]
print(f'  départ aléatoire : A(σ) {exactitude(s0, tau, sig, tau)[1]:.2f} → {A:.2f} ; L − L(vrai) = {L - Lv:+.1f} ; '
      f'{ne} évaluations, {nsw} balayage(s)   [{dt()}]')
VERDICTS['T+d (τ connu)'] = 'σ RETROUVÉ' if A >= 0.9 else 'σ NON retrouvé'

print('\n(T−) négatif : même σ, τ, 28 points (σ, τ) aléatoires évalués sur le vrai chiffré et sur u uniforme')
un = rng.integers(0, M, 3000)
Un, WSn = blocs(un, ws)
S, T = rng.integers(0, M, (28, 29)), rng.integers(0, M, (28, 29))
sv, sn = score_lot(U, WS, S, T), score_lot(Un, WSn, S, T)
print(f'  vrai chiffré : L(vrai) = {Lv:.1f} ; points aléatoires : médiane {np.median(sv):.1f}, max {sv.max():.1f}')
print(f'  u uniforme   : points aléatoires : médiane {np.median(sn):.1f}, max {sn.max():.1f}   [{dt()}]')
VERDICTS['T− écart L(vrai) − max(bruit)'] = float(Lv - sn.max())

# ------------------------------------------------------------------ conditions principales
print('\nCONDITIONS PRINCIPALES')
condition('A : adverses n=3000', 3000, 'adverses', aleatoires=1, bal_loin=1, bal_proche=1,
          lim_loin=170, lim_proche=170)
condition('C : adverses n=12000', 12000, 'adverses', aleatoires=0, bal_proche=1,
          lim_proche=max(30, min(250, reste() - 200)), nb_local=2)
print('\nRÉPLICATION (données indépendantes : autres passages, autres σ, τ)')
if reste() > 150:
    condition("A' : adverses n=3000 (réplique)", 3000, 'adverses', aleatoires=0, bal_proche=1,
              lim_proche=max(30, reste() - 100), nb_local=3)
else:
    print('  budget épuisé : réplique non faite')

print('\nRÉCAPITULATIF DES VERDICTS')
for k_, v in VERDICTS.items():
    print(f'  {k_:34s}: {v if isinstance(v, str) else f"{v:.1f}"}')
print(f'Temps total : {dt()}')
