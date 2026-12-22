# Cicada 3301 — Liber Primus

Tentative d'analyse des pages non résolues du *Liber Primus* (Cicada 3301, 2014).

## Mise en route

```
./setup_sources.sh                     # télécharge les transcriptions de relikd/LiberPrayground dans sources/
pip install numpy scipy
python3 verifier_pages_resolues.py     # PORTE : les 9 sections résolues doivent être reproduites
PYTHONIOENCODING=utf-8 python3 -m experiences.e1_empreinte
```

## Contenu

- `lp/` : Gematria Primus, lecture des pages, chiffres des pages résolues, statistiques.
- `verifier_pages_resolues.py` : reproduit rune pour rune les 9 sections résolues (réussi).
- `experiences/e1_empreinte.py` : empreinte statistique des 12 956 runes non résolues
  (IoC = 1,000 ; 86 doublets contre 447 attendus, z = −17 ; doublets indépendants des retours à la ligne ;
  écarts entre doublets conformes à une loi géométrique). Sortie dans `resultats/`.

Les transcriptions ne sont pas redistribuées ici : elles viennent de
[relikd/LiberPrayground](https://github.com/relikd/LiberPrayground).
