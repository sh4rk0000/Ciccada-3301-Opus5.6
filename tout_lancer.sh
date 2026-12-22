#!/usr/bin/env bash
# Reproduit tous les résultats : porte de contrôle puis chaque expérience (sorties dans resultats/).
# Durée totale : environ 50 minutes (E17 télécharge dix livres du Projet Gutenberg) (E12 et E5 sont les plus longues).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
[ -d sources/LiberPrayground ] || ./setup_sources.sh
python3 verifier_pages_resolues.py
for e in e1_empreinte e2_lettre_fantome e3_saut_sur_collision e4_sources_de_cle e5_dichotomie_bijection \
         e6_longueur_des_mots e7_auto_synchronisant e8_repetition_djubei e9_sommes_premieres \
         e10_cle_texte_naturel e10b_cle_texte_bigrammes e10c_cle_texte_longue_portee e11_banc_essai e12_periodes_longues \
         e13_titres e14_structure_des_mots e15_interruptions_viterbi e16_cles_sans_secret e17_cle_livre_regroupee e18_regroupement_etendu e19_cle_par_unite; do
  echo "== $e"
  python3 -m "experiences.$e" > "resultats/$e.txt"
done
echo "terminé : résultats dans resultats/, synthèse dans RAPPORT.md"
