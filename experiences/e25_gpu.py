"""E25 sur carte graphique — même test par regroupement qu'E17/E25, en PyTorch (CUDA si disponible, sinon CPU).

Différences avec la version CPU (e25_balayage_gutenberg.py) :
  - balayage vectorisé sur la carte graphique, par blocs de décalages (mémoire bornée par --bloc) ;
  - fenêtre de détection plus longue par défaut (--fenetre 800 runes) : un vrai alignement donne alors z ≈ 15 au
    lieu de ≈ 11, ce qui sépare encore mieux du bruit ; vérification sur la fenêtre suivante comme avant ;
  - téléchargements en parallèle du calcul (un fil dédié), toujours un à la fois, espacés, depuis le miroir pglaf ;
  - corpus élargi possible : --tout prend TOUS les livres anglais du catalogue (≈ 60 000), après les prioritaires.
Les fichiers d'état (resultats/e25gpu_etat.json) et le journal (resultats/e25gpu_balayage.txt) permettent la reprise.

Usage :
  python3 -m experiences.e25_gpu --test            # vérifie que GPU et CPU donnent les mêmes scores (rapide)
  python3 -m experiences.e25_gpu --lot 20000 --duree 36000 [--tout]
Tri du journal par z (locale française : virgule décimale) : LC_ALL=C sort -t$'\t' -k3,3 -nr resultats/e25gpu_balayage.txt
"""
import argparse
import json
import os
import queue
import threading
import time

import numpy as np
import torch

from lp import corpus as C
from lp.gematria import N
from lp.translit import text_to_indices
from experiences.e17_cle_livre_regroupee import series, HERE, grouped_scan
from experiences.e25_balayage_gutenberg import catalog, download, CATALOG, KW

STATE = os.path.join(HERE, 'resultats', 'e25gpu_etat.json')
LOG = os.path.join(HERE, 'resultats', 'e25gpu_balayage.txt')
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def scan_t(vals, valid, m, key_t, block):
    """IoC regroupé moyen pondéré pour chaque décalage o (tenseur sur DEV)."""
    cols = torch.as_tensor(np.nonzero(valid)[0], device=DEV)
    v = torch.as_tensor(np.asarray(vals)[valid], device=DEV, dtype=torch.long)
    n_cols = valid.size
    L = key_t.numel() - n_cols
    out = torch.empty(max(L, 0), device=DEV)
    G = N * m
    for start in range(0, L, block):
        o = torch.arange(start, min(start + block, L), device=DEV)
        K = key_t[o[:, None] + cols[None, :]]
        g = K * m + v[None, :]
        cnt = torch.zeros(o.numel(), G, device=DEV, dtype=torch.float32)
        cnt.scatter_add_(1, g, torch.ones_like(g, dtype=torch.float32))
        cnt = cnt.view(o.numel(), N, m)
        ng = cnt.sum(2)
        num = (cnt * (cnt - 1)).sum((1, 2))
        den = (ng * (ng - 1)).sum(1).clamp(min=1)
        out[start:start + o.numel()] = m * num / den
    return out


def zmax_t(s):
    mu, sd = s.mean(), s.std()
    k = int(torch.argmax(s))
    return float((s[k] - mu) / sd), k


def ioc_at(vals, valid, m, key, o):
    cols = np.nonzero(valid)[0]
    if o + valid.size > key.size:
        return None
    cnt = np.zeros((N, m))
    np.add.at(cnt, (key[o + cols], np.asarray(vals)[valid]), 1)
    ng = cnt.sum(1)
    return float(m * (cnt * (cnt - 1)).sum() / max((ng * (ng - 1)).sum(), 1))


def self_test(W):
    """Contrôles : (1) mêmes scores GPU/CPU que la version numpy ; (2) témoin positif retrouvé ; (3) vitesse."""
    from experiences.e17_cle_livre_regroupee import synthetic
    rng = np.random.default_rng(3301)
    words = C.reference_english_words()
    key = np.array([x for w in words[100000:160000] for x in w])
    p = np.array([x for w in words[5000:5400] for x in w][:W + 1])
    c = synthetic(p, key, 12345, 'M2')
    v, valid, m = series(c, 'M2')
    t0 = time.time()
    s_gpu = scan_t(v, valid, m, torch.as_tensor(key, device=DEV), 8192)
    if DEV.type == 'cuda':
        torch.cuda.synchronize()
    t_gpu = time.time() - t0
    z, k = zmax_t(s_gpu)
    s_cpu = grouped_scan(v, valid, m, key)[:5000]
    diff = float(np.abs(s_gpu[:5000].cpu().numpy() - s_cpu).max())
    print(f'appareil : {DEV} ; clé de {key.size} runes, fenêtre {W}')
    print(f'  écart max GPU/CPU sur 5 000 décalages : {diff:.2e} (doit être ≈ 0)')
    print(f'  témoin positif : décalage {k} (attendu 12345), z = {z:.1f}')
    print(f'  vitesse : {key.size / t_gpu / 1e6:.2f} M décalages/s (fenêtre {W})')
    return diff < 1e-3 and k == 12345


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--lot', type=int, default=20000)
    ap.add_argument('--duree', type=int, default=36000)
    ap.add_argument('--fenetre', type=int, default=800)
    ap.add_argument('--bloc', type=int, default=2048, help='décalages par bloc (mémoire ≈ bloc × fenêtre × 12 octets)')
    ap.add_argument('--tout', action='store_true', help='après les livres prioritaires, tous les livres anglais')
    ap.add_argument('--reessayer', action='store_true', help='retenter aussi les livres abandonnés après 3 échecs')
    a = ap.parse_args()
    W = a.fenetre
    if a.test:
        ok = self_test(W)
        print('TEST', 'RÉUSSI' if ok else 'ÉCHOUÉ')
        return
    t0 = time.time()
    state = json.load(open(STATE)) if os.path.exists(STATE) else {'faits': [], 'confirmes': []}
    state.setdefault('echecs', {})          # téléchargements ratés : réessayés (3 essais au plus)
    state.setdefault('a_verifier', [])      # z > 6 sans fenêtre suivante disponible
    if a.reessayer:
        state['echecs'] = {g: 0 for g in state['echecs']}
    done = set(state['faits']) | {int(g) for g, n in state['echecs'].items() if n >= 3}
    books = [(g, t) for _, g, t in catalog()]
    if a.tout:
        import csv
        seen = {g for g, _ in books}
        for r in csv.DictReader(open(CATALOG, encoding='utf-8')):
            if r['Type'] == 'Text' and r['Language'] == 'en' and int(r['Text#']) not in seen:
                books.append((int(r['Text#']), r['Title'][:60]))
    todo = [(g, t) for g, t in books if g not in done][:a.lot]
    print(f'{len(done)} livres déjà faits ; lot de {len(todo)} ; appareil {DEV}', flush=True)
    secs = []
    for s in C.unsolved():
        c = np.asarray(s.runes)
        w = min(W, len(c) // 2)  # section courte (p0-2) : moitié pour détecter, moitié pour vérifier
        if w < 300:  # trop court pour détecter (p54-55 : 154 runes ne donnent z > 6 que 2 fois sur 40, mesuré
            w = min(W, len(c) - 1)  # sur la RTX 5080) : toute la section, et les candidats vont dans « a_verifier »
        v, valid, m = series(c[:w + 1], 'M2')
        nxt = c[w:2 * w + 1]
        secs.append((s.name, v, valid, m, nxt, w))

    q = queue.Queue(maxsize=8)

    def producer():
        try:
            for gid, title in todo:
                if time.time() - t0 > a.duree:
                    break
                try:
                    text = download(gid)
                except Exception:  # une erreur réseau ne doit pas tout bloquer
                    text = None
                q.put((gid, title, text))
        finally:
            q.put(None)  # le consommateur s'arrête toujours

    threading.Thread(target=producer, daemon=True).start()
    with open(LOG, 'a', encoding='utf-8') as log:
        while True:
            item = q.get()
            if item is None:
                break
            gid, title, text = item
            title = ' '.join(str(title).split())  # certains titres du catalogue contiennent des retours à la ligne
            if text is None:  # échec : noté à part, réessayé au prochain lancement (3 essais au plus)
                state['echecs'][str(gid)] = state['echecs'].get(str(gid), 0) + 1
                log.write(f'{gid}\t0\t0.00\t{title}\tÉCHEC DE TÉLÉCHARGEMENT (essai {state["echecs"][str(gid)]})\n')
                log.flush()
                json.dump(state, open(STATE, 'w'))
                continue
            state['echecs'].pop(str(gid), None)
            state['faits'].append(gid)
            key = np.array(text_to_indices(text))
            if key.size < 2 * W + 50:
                continue
            key_t = torch.as_tensor(key, device=DEV)
            best, hits = [], []
            for name, v, valid, m, nxt, w in secs:
                z, o = zmax_t(scan_t(v, valid, m, key_t, a.bloc))
                best.append(round(z, 2))
                if z > 6:
                    g = None
                    if nxt.size >= 50:
                        v2, valid2, m2 = series(nxt, 'M2')
                        g = ioc_at(v2, valid2, m2, key, o + w)
                    hits.append((name, o, round(z, 2), None if g is None else round(g, 3)))
                    if g is None:
                        state['a_verifier'].append([gid, title, name, o, round(z, 2)])
            conf = [h for h in hits if h[3] is not None and h[3] > 1.4]
            if conf:
                state['confirmes'].append([gid, title, conf])
            log.write(f'{gid}\t{key.size}\t{max(best):.2f}\t{title}\t{hits}{"  <<< CONFIRMÉ" if conf else ""}\n')
            log.flush()
            json.dump(state, open(STATE, 'w'))  # après chaque livre : pas de doublon à la reprise
    json.dump(state, open(STATE, 'w'))
    print(f'fini : {len(state["faits"])} livres, confirmés : {state["confirmes"]} [{time.time() - t0:.0f} s]')


if __name__ == '__main__':
    main()
