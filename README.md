# Cicada 3301 — Liber Primus

Tentative d'analyse des pages non résolues du *Liber Primus* (Cicada 3301, 2014).

## Mise en route

```
./setup_sources.sh                     # télécharge les transcriptions de relikd/LiberPrayground dans sources/
pip install numpy scipy
python3 verifier_pages_resolues.py     # PORTE : les 9 sections résolues doivent être reproduites
./tout_lancer.sh                       # relance toutes les expériences (≈ 50 min)
```

## Contenu

- `lp/` : Gematria Primus, lecture des pages, chiffres des pages résolues, statistiques.
- `verifier_pages_resolues.py` : reproduit rune pour rune les 9 sections résolues (réussi).
- `experiences/` : vingt et une expériences (E1 à E19, plus E10b et E10c), chacune avec témoin positif ; sorties dans `resultats/`.
- `lp/banc.py` : banc d'essai qui juge un déchiffrement candidat (modèle de langue, phrases à somme première,
  cohérence de la paire répétée ᛞᛄᚢ•ᛒᛖᛁ).
- `tout_lancer.sh` : reproduit tous les résultats.
- **`RAPPORT.md` : la synthèse de tous les résultats (à lire en premier).**

Les transcriptions ne sont pas redistribuées ici : elles viennent de
[relikd/LiberPrayground](https://github.com/relikd/LiberPrayground).
