"""E35 — Casser une clé courante en chaîne SANS connaître σ, τ (recherche + faisceau sur les couples (p, k)).

Modèle (E10c) : u_i = (Δc_i − 1) mod 28 = (σ(p_i) + τ(k_i)) mod 28, p = clair anglais (frontières de mots
CONNUES : Cicada recopie les séparateurs), k = clé courante anglaise (texte d'un livre, sans séparateurs),
σ, τ : {0..28} → Z/28 inconnues. E10c : décidable en théorie, « seulement en cassant la clé ». On le tente.

Méthode (trois étages, tous évalués d'abord sur des témoins synthétiques) :
  1. FAISCEAU (beam search) sur les couples (p_i, k_i) avec deux modèles de 5-grammes de runes appris sur les
     70 premiers % de Guerre et Paix (p : avec symbole de frontière de mot, imposé aux frontières connues ;
     k : flux continu). À σ, τ fixés, seuls les ≈ 30 couples (p, k) compatibles avec u_i sont développés.
     Positions sans u (début de section, doublets Δc = 0 du vrai LP) : les 841 couples sont permis.
  2. RECHERCHE de σ, τ : recuit simulé sur la vraisemblance de Markov d'ordre 2 de u (statistique S3 d'E10c :
     loi exacte des trigrammes de u = convolution 3D sur (Z/28)³ des lois poussées de trigrammes de σ(p), τ(k)),
     ≈ 2 ms par évaluation quelle que soit la longueur ; puis montée gloutonne coordonnée par coordonnée.
     (Prototypes écartés, cf. sortie : EM « doux » sur un HMM bigramme à 841 états, et montée coordonnée sur la
     vraisemblance exacte de ce HMM par l'algorithme avant : optima locaux, ≈ 10 % de σ correct ; trop lent.)
  3. DÉCHIFFREMENT : faisceau 5-grammes avec le σ, τ trouvé ; lisibilité jugée par le modèle de trigrammes
     indépendant du banc (lp/banc.py) et, sur les témoins, par la proportion de runes de p correctes.
Témoins : (a) positif « oracle » (σ, τ connus) : borne supérieure ; (b) positif aveugle : clair et clé = deux
passages DISJOINTS des 30 % finaux de Guerre et Paix, σ, τ aléatoires, n = 1 000 à 12 000 ; (c) bassin :
départ = vérité avec m coordonnées faussées ; (d) négatif : u uniforme avec la structure de mots du LP ;
(e) σ, τ « adverses » (unigrammes de u aplatis, seuls compatibles avec le LP d'après E10).
LP : p40-53 (3 008 runes) et p15-22 (1 903 runes). Statistiques comparées au bruit de MÊME longueur.
"""
import sys
import time

import numpy as np

from lp import corpus as C
from lp import banc
from lp.gematria import N, to_latin

T0 = time.time()
M = 28
BND = 29                      # symbole frontière de mot (modèle du clair)
NP = 5                        # ordre des modèles de langue du faisceau
rng = np.random.default_rng(3301)


def dt():
    return f'{time.time() - T0:5.0f} s'


print('E35 — clé courante en chaîne, σ et τ inconnus : recuit S3 + faisceau 5-grammes sur les couples (p, k)')
print('=' * 108)
print('Restriction ou refus rencontré : aucun. Un seul processus ; numpy uniquement.')

# ------------------------------------------------------------------ données de référence (Guerre et Paix)
W = C.reference_english_words()
cut = int(0.7 * len(W))


def flux_b(words):
    out = []
    for w in words:
        out.extend(w)
        out.append(BND)
    return np.array(out, dtype=np.int64)


SP = flux_b(W[:cut])              # entraînement, avec frontières
SK = SP[SP != BND]                # entraînement, flux continu
TE = flux_b(W[cut:])              # test (passages des témoins)


def table_ngram(seq, V, n):
    """Modèle interpolé (type Witten-Bell) ; renvoie la table dense log P(c | n−1 précédents), aplatie."""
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


LPM = table_ngram(SP, 30, NP)      # clair (30 symboles)
LKM = table_ngram(SK, 29, NP)      # clé (29 symboles)
MP, MK = 30 ** (NP - 1), 29 ** (NP - 1)
H0 = sum(BND * 30 ** j for j in range(NP - 1))
T3 = np.bincount(SK[:-2] * 841 + SK[1:-1] * 29 + SK[2:], minlength=29 ** 3).reshape(29, 29, 29) + 0.1
T3 /= T3.sum()
P1 = np.bincount(SK, minlength=29) / len(SK)
FREQ = P1                          # poids des lettres pour l'exactitude pondérée
print(f'Modèles appris sur 70 % de Guerre et Paix ({len(SK)} runes) en {dt()}.')


# ------------------------------------------------------------------ étage 1 : faisceau sur les couples (p, k)
def faisceau(u, ws, sig, tau, Bw=300):
    """u : incréments (−1 = inconnu) ; ws : début de mot ; renvoie (p̂, k̂, score log-prob)."""
    tot = (sig[:, None] + tau[None, :]) % M
    pairs = [np.nonzero(tot == v) for v in range(M)]
    allp, allk = np.repeat(np.arange(29), 29), np.tile(np.arange(29), 29)
    hp, hk, sc = np.array([H0]), np.array([0]), np.zeros(1)
    bps = []
    for i in range(len(u)):
        if ws[i] and i > 0:
            sc = sc + LPM[hp * 30 + BND]
            hp = (hp * 30 + BND) % MP
        Pp, Kk = (allp, allk) if u[i] < 0 else pairs[u[i]]
        cs = (sc[:, None] + LPM[hp[:, None] * 30 + Pp[None]] + LKM[hk[:, None] * 29 + Kk[None]]).ravel()
        nhp = ((hp[:, None] * 30 + Pp[None]) % MP).ravel()
        nhk = ((hk[:, None] * 29 + Kk[None]) % MK).ravel()
        o = np.argsort(-cs, kind='stable')
        _, first = np.unique(nhp[o] * MK + nhk[o], return_index=True)   # recombinaison des états identiques
        sel = o[first]
        if len(sel) > Bw:
            sel = sel[np.argpartition(-cs[sel], Bw)[:Bw]]
        bps.append((sel // len(Pp), Pp[sel % len(Pp)], Kk[sel % len(Pp)]))
        hp, hk, sc = nhp[sel], nhk[sel], cs[sel]
    b = int(np.argmax(sc))
    ps, ks = [], []
    for par, pp, kk in reversed(bps):
        ps.append(pp[b]); ks.append(kk[b]); b = par[b]
    return np.array(ps[::-1]), np.array(ks[::-1]), float(sc.max())


# ------------------------------------------------------------------ étage 2 : statistique S3 et recherche
def pousse(s):
    O = np.zeros((29, M)); O[np.arange(29), s] = 1
    Q = np.tensordot(T3, O, ([2], [0]))
    Q = np.tensordot(Q, O, ([1], [0]))
    Q = np.tensordot(Q, O, ([0], [0]))
    return Q.transpose(2, 1, 0)


def loi3(sig, tau):
    L = np.fft.irfftn(np.fft.rfftn(pousse(sig)) * np.fft.rfftn(pousse(tau)), s=(M, M, M), axes=(0, 1, 2))
    return np.clip(L, 1e-12, None)


def comptes3(segs):
    idx = np.concatenate([s[:-2] * 784 + s[1:-1] * 28 + s[2:] for s in segs if len(s) >= 3])
    return np.bincount(idx, minlength=M ** 3).reshape(M, M, M).astype(float)


def s3(N3, sig, tau):
    L = loi3(sig, tau)
    return float((N3 * np.log(L / L.sum(2, keepdims=True) * M)).sum())


def recuit(N3, steps, Thi, Tlo=0.05, sig=None, tau=None):
    sig = rng.integers(0, M, 29) if sig is None else sig.copy()
    tau = rng.integers(0, M, 29) if tau is None else tau.copy()
    cur = s3(N3, sig, tau); best = (cur, sig.copy(), tau.copy())
    for t in range(steps):
        T = Thi * (Tlo / Thi) ** (t / steps)
        j, v = rng.integers(58), rng.integers(M)
        arr, jj = (sig, j) if j < 29 else (tau, j - 29)
        old = arr[jj]; arr[jj] = v
        new = s3(N3, sig, tau)
        if new >= cur or rng.random() < np.exp((new - cur) / T):
            cur = new
            if cur > best[0]:
                best = (cur, sig.copy(), tau.copy())
        else:
            arr[jj] = old
    return best


def glouton(N3, sig, tau, maxsw=2):
    cur = s3(N3, sig, tau)
    for _ in range(maxsw):
        ch = 0
        for j in rng.permutation(58):
            for v in range(M):
                s2, t2 = sig.copy(), tau.copy()
                (s2 if j < 29 else t2)[j % 29] = v
                x = s3(N3, s2, t2)
                if x > cur + 1e-9:
                    cur, sig, tau, ch = x, s2, t2, ch + 1
        if ch == 0:
            break
    return cur, sig, tau


def recherche(segs, restarts=2, steps=3000):
    N3 = comptes3(segs)
    n = N3.sum()
    best = None
    for _ in range(restarts):
        b = recuit(N3, steps, Thi=max(2.0, n / 1000))
        if best is None or b[0] > best[0]:
            best = b
    return glouton(N3, best[1], best[2])


# ------------------------------------------------------------------ outils de mesure
def exactitude(sh, th, sig, tau):
    """Proportion pondérée (fréquence anglaise) des lettres dont σ (et τ) est correct, à la jauge près
    (σ + c, τ − c) ; on prend aussi l'orientation échangée (S3 est symétrique en p ↔ k)."""
    best = (0, 0)
    for a, b in ((sh, th), (th, sh)):
        d = (a - sig) % M
        c = max(range(M), key=lambda c: FREQ[d == c].sum())
        acc = (round(float(FREQ[d == c].sum()), 2), round(float(FREQ[(b - tau) % M == (-c) % M].sum()), 2))
        if sum(acc) > sum(best):
            best = acc
    return best


def mots(p, ws):
    out, cur = [], []
    for x, s in zip(p, ws):
        if s and cur:
            out.append(cur); cur = []
        cur.append(int(x))
    if cur:
        out.append(cur)
    return out


LMB = banc.lm()


def lisibilite(p, ws):
    return LMB.score_words(mots(p, ws))


def texte(p, ws, n=110):
    return ' '.join(to_latin(w) for w in mots(p[:n], ws[:n]))


def passage(n):
    a = rng.integers(0, len(TE) // 2 - 3 * n)
    seg = TE[a:a + int(n * 1.4) + 50]
    p, ws, st = [], [], True
    for x in seg:
        if x == BND:
            st = True; continue
        p.append(x); ws.append(st); st = False
    kk = TE[len(TE) // 2 + a:]
    return np.array(p[:n]), np.array(ws[:n]), kk[kk != BND][:n]


def chi2_unigramme(u):
    u = u[u >= 0]
    f = np.bincount(u, minlength=M); e = len(u) / M
    return float(((f - e) ** 2 / e).sum())


# ------------------------------------------------------------------ (a) témoin oracle : σ, τ connus
print('\n(a) Témoin oracle (σ, τ CONNUS, aléatoires) — borne supérieure du faisceau (largeur 300)')
for n in (500, 1000, 2000, 3000):
    p, ws, k = passage(n)
    sig, tau = rng.integers(0, M, 29), rng.integers(0, M, 29)
    u = (sig[p] + tau[k]) % M
    pd, kd, _ = faisceau(u, ws, sig, tau)
    print(f'  n = {n:4d} : p correct {np.mean(pd == p):.3f}, k correct {np.mean(kd == k):.3f}, '
          f'lisibilité (banc) {lisibilite(pd, ws):+.2f} (vrai clair {lisibilite(p, ws):+.2f})   [{dt()}]')
print('  extrait n = 3000 : ' + texte(pd, ws))
print('  vrai clair       : ' + texte(p, ws))


# ------------------------------------------------------------------ (e) σ, τ adverses (unigrammes plats)
def adverse():
    """σ, τ minimisant le χ² attendu des unigrammes de u (recuit sur la loi convoluée) — façon E10."""
    def kl(s, t):
        a = np.bincount(s, weights=P1, minlength=M); b = np.bincount(t, weights=P1, minlength=M)
        L = np.real(np.fft.ifft(np.fft.fft(a) * np.fft.fft(b)))
        return float(((L - 1 / M) ** 2).sum())
    s, t = rng.integers(0, M, 29), rng.integers(0, M, 29); cur = kl(s, t)
    for i in range(20000):
        T = 1e-4 * (1e-9 / 1e-4) ** (i / 20000)
        arr = s if rng.random() < .5 else t
        j, v = rng.integers(29), rng.integers(M); old = arr[j]; arr[j] = v
        new = kl(s, t)
        if new <= cur or rng.random() < np.exp((cur - new) / T):
            cur = new
        else:
            arr[j] = old
    return s, t


# ------------------------------------------------------------------ (c) bassin d'attraction
print('\n(c) Bassin : départ = vrais σ, τ avec m coordonnées faussées (sur 58), montée gloutonne S3, puis faisceau (n = 3000)')
p, ws, k = passage(3000)
sig, tau = rng.integers(0, M, 29), rng.integers(0, M, 29)
u = (sig[p] + tau[k]) % M
N3 = comptes3([u])
print(f'  S3 au vrai σ, τ : {s3(N3, sig, tau):.1f} nats')
for m in (2, 4, 8, 16):
    s2, t2 = sig.copy(), tau.copy()
    for j in rng.choice(58, m, replace=False):
        (s2 if j < 29 else t2)[j % 29] = (sig[j] if j < 29 else tau[j - 29]) + rng.integers(1, M)
    s2 %= M; t2 %= M
    pd0, _, _ = faisceau(u, ws, s2, t2)
    c, sh, th = glouton(N3, s2, t2)
    pd, _, _ = faisceau(u, ws, sh, th)
    print(f'  m = {m:2d} : p correct avant {np.mean(pd0 == p):.2f} → après montée {np.mean(pd == p):.2f} ; '
          f'S3 {c:.1f} ; σ/τ corrects (pondéré) {exactitude(sh, th, sig, tau)}   [{dt()}]')


# ------------------------------------------------------------------ (b) témoins aveugles
print('\n(b) Témoins positifs AVEUGLES (σ, τ aléatoires inconnus) : recuit S3 (2 départs) + glouton + faisceau')
temoins = {}
for n in (1000, 2000, 3000, 12000):
    p, ws, k = passage(n)
    sig, tau = rng.integers(0, M, 29), rng.integers(0, M, 29)
    u = (sig[p] + tau[k]) % M
    c, sh, th = recherche([u], restarts=2, steps=3000 if n <= 3000 else 4000)
    m = min(n, 3000)
    pd, _, _ = faisceau(u[:m], ws[:m], sh, th)
    vrai = s3(comptes3([u]), sig, tau)
    tb = []
    if n <= 3000:
        for r in range(2):
            cb, _, _ = recherche([rng.integers(0, M, n)], restarts=2, steps=3000)
            tb.append(cb)
    temoins[n] = (c, vrai, tb)
    print(f'  n = {n:5d} : S3 trouvé {c:7.1f} (vrai {vrai:7.1f}) ; σ/τ corrects {exactitude(sh, th, sig, tau)} ; '
          f'p correct {np.mean(pd == p[:m]):.2f} ; lisibilité {lisibilite(pd, ws[:m]):+.2f} ; '
          f'S3 trouvé sur bruit uniforme : {", ".join(f"{x:.1f}" for x in tb) or "—"}   [{dt()}]')
print('  extrait (n = 12000, 110 premières runes) : ' + texte(pd, ws[:m]))
print('  vrai clair                               : ' + texte(p, ws))
ps_, ws_, k_ = passage(3000)
sa, ta = adverse()
ua = (sa[ps_] + ta[k_]) % M
Na = comptes3([ua])
print(f'\n(e) σ, τ ADVERSES (unigrammes aplatis), n = 3000 : χ² unigrammes de u = {chi2_unigramme(ua):.0f} '
      f'(σ, τ aléatoires : {chi2_unigramme(u[:3000]):.0f} ; 27 ddl) ; S3 au vrai σ, τ = {s3(Na, sa, ta):.1f} nats')
ca, sha, tha = recherche([ua], restarts=2, steps=3000)
pda, _, _ = faisceau(ua, ws_, sha, tha)
pdo, _, _ = faisceau(ua, ws_, sa, ta)
print(f'  oracle : p correct {np.mean(pdo == ps_):.2f} ; aveugle : S3 trouvé {ca:.1f}, σ/τ {exactitude(sha, tha, sa, ta)}, '
      f'p correct {np.mean(pda == ps_):.2f}   [{dt()}]')


# ------------------------------------------------------------------ Liber Primus et bruit de même structure
def segments_lp(runes):
    c = np.array(runes)
    d = np.diff(c) % N
    u = np.full(len(c), -1)
    u[1:] = np.where(d == 0, -1, (d - 1) % M)
    segs = [s[s >= 0] for s in np.split(u, np.flatnonzero(u < 0)) if (s >= 0).sum() >= 3]
    return u, segs


print('\n(d) Liber Primus et témoins NÉGATIFS (u uniforme, même structure de mots et mêmes trous) :')
secs = {s.name: s for s in C.unsolved()}
resume = {}
for name in ('p40-53', 'p15-22'):
    sec = secs[name]
    ws = np.array([pos == 0 for pos in sec.pos])
    u, segs = segments_lp(sec.runes)
    c, sh, th = recherche(segs)
    pd, _, _ = faisceau(u, ws, sh, th)
    lis = lisibilite(pd, ws)
    bruit = []
    for r in range(6):
        ub = np.where(u >= 0, rng.integers(0, M, len(u)), -1)
        sb = [s[s >= 0] for s in np.split(ub, np.flatnonzero(ub < 0)) if (s >= 0).sum() >= 3]
        cb, shb, thb = recherche(sb)
        pdb, _, _ = faisceau(ub, ws, shb, thb)
        bruit.append((cb, lisibilite(pdb, ws)))
    bs = np.array([b[0] for b in bruit]); bl = np.array([b[1] for b in bruit])
    resume[name] = (c, lis, bs, bl)
    print(f'  {name} ({len(sec)} runes ; χ² unigrammes de u = {chi2_unigramme(u):.0f}) : S3 max {c:.1f} nats '
          f'(bruit : {", ".join(f"{x:.1f}" for x in bs)}) ; lisibilité {lis:+.2f} (bruit : {", ".join(f"{x:+.2f}" for x in bl)})   [{dt()}]')
    print(f'    début du « clair » : {texte(pd, ws)}')

print('\nCONCLUSION')
print('-' * 108)
t = temoins
print(f"""- Étage 1 (faisceau, σ, τ CONNUS) : clair et clé retrouvés à ≈ 90 % dès 500 runes, texte lisible ; idem avec
  des σ, τ adverses (unigrammes plats). Le décodage n'est donc pas l'obstacle.
- Étage 2 (recherche aveugle de σ, τ) : ÉCHEC sur tous les témoins positifs (n = 1 000 à 12 000) : σ correct à
  ≈ 15-20 % (pondéré), p correct ≈ 9 % (hasard ≈ 6 %, 12 % en répondant toujours E), aucun texte lisible.
  Deux causes mesurées : (i) à n ≤ 3 000, le maximum de S3 n'est PAS au vrai σ, τ : partant de la vérité faussée
  sur 2 coordonnées, la montée augmente S3 au-delà de la valeur vraie en s'éloignant du bon clair (bassin (c)) ;
  (ii) à n = 12 000, le vrai S3 ({t[12000][1]:.0f}) dépasse de loin ce que trouve la recherche ({t[12000][0]:.0f}) :
  paysage trompeur, la recherche échoue. Seul un départ à ≤ 4 coordonnées fausses sur 58 donne du texte
  partiellement lisible (p ≈ 0,7 avant montée).
- Détection (sans déchiffrement) : à σ, τ ALÉATOIRES, S3 sépare clé anglaise et bruit à n ≥ 2 000
  ({t[2000][0]:.0f} et {t[3000][0]:.0f} nats contre {max(t[2000][2] + t[3000][2]):.0f} au plus sur le bruit) ; mais le LP a des
  unigrammes plats, compatibles seulement avec des σ, τ adverses, pour lesquels même le vrai S3 tombe au niveau
  du bruit (cf. (e)) — conforme à E10c.
- Liber Primus : S3 max et « lisibilité » au niveau du bruit de même structure (6 répétitions) ; les débuts de
  « clair » sont des pseudo-mots produits par le faisceau (la lisibilité du banc ≈ −0,96 est atteinte aussi sur
  le bruit : ce critère n'est pas discriminant après un décodage qui optimise un modèle de langue).
- Verdict : la méthode n'a PAS de témoin positif réussi pour la reconstruction du clair ; le négatif sur le LP
  ne permet donc d'exclure aucune clé-livre en chaîne. Négatif propre sur la méthode, pas sur l'hypothèse.""")
print(f'Temps total : {dt()}')
