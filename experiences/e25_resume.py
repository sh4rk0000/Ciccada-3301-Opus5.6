"""Résumé daté du balayage E25 (à sauvegarder à chaque réveil ; les fichiers vivants ne sont pas suivis par git)."""
import json
import os
import time

from experiences.e17_cle_livre_regroupee import HERE

st = json.load(open(os.path.join(HERE, 'resultats', 'e25_etat.json')))
rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(HERE, 'resultats', 'e25_balayage_gutenberg.txt'), encoding='utf-8')]
rows = [r for r in rows if len(r) >= 4]
top = sorted(rows, key=lambda r: -float(r[2]))[:10]
with open(os.path.join(HERE, 'resultats', 'e25_resume.txt'), 'w', encoding='utf-8') as f:
    f.write(f'Balayage Gutenberg E25 — état au {time.strftime("%d/%m/%Y %H:%M UTC", time.gmtime())}\n')
    f.write(f'Livres traités : {len(st["faits"])} ; livres balayés avec succès : {len(rows)} ; confirmés : {st["confirmes"]}\n')
    f.write('Plus hauts z (tous vérifiés sur la fenêtre suivante ; ≈ 1,7 attendu pour une vraie clé) :\n')
    for r in top:
        f.write(f'  z={r[2]:>5}  #{r[0]:>6}  {r[3]}  {(r[4] if len(r) > 4 else "")[:120]}\n')
print(open(os.path.join(HERE, 'resultats', 'e25_resume.txt'), encoding='utf-8').read())
