# Pistes et journal de la semaine autonome (22 → 29 décembre 2026)

À chaque réveil, lire ce fichier, faire la tâche « EN COURS » ou la première « À FAIRE », noter le résultat dans le
journal en bas, mettre à jour `RAPPORT.md`, sauvegarder (commit + push sur `claude/awesome-maxwell-23f2hr`).
Règles : chaque test a un témoin positif ; tout signal est vérifié sur des données indépendantes avant d'être annoncé ;
ne jamais présenter un résultat comme un déchiffrement sans texte anglais lisible et vérifiable.
Si la machine a été recyclée : `./setup_sources.sh`, puis `pip install numpy scipy`.

## Tâches

1. **[EN COURS] E25 — balayage Gutenberg** (≈ 12 600 livres de philosophie, religion, mystique, occultisme, poésie,
   classés par pertinence). Lancer un lot à chaque réveil, en arrière-plan :
   `PYTHONIOENCODING=utf-8 python3 -m experiences.e25_balayage_gutenberg --lot 400 --processus 3 --duree 6600`
   État : `resultats/e25_etat.json` (reprise automatique) ; journal ligne à ligne : `resultats/e25_balayage_gutenberg.txt`.
   Un livre « CONFIRMÉ » (IoC regroupé > 1,4 sur la fenêtre suivante) doit être revérifié sur toutes les sections et
   suivi d'une tentative de déchiffrement (méthode E22) avant toute annonce.
2. **[À FAIRE] Intégrer E21** (clé en lettres latines) et **E24** (variantes d'alignement, agent) dans `RAPPORT.md`,
   puis les ajouter à `tout_lancer.sh` (E21 et E25 sont longues : les signaler comme optionnelles).
3. **[À FAIRE] Clé-livre et paire ᛞᛄᚢ•ᛒᛖᛁ** : si un livre est la clé, les deux occurrences (p27-32 runes 28-33,
   p54-55 runes 302-307) imposent que la clé transformée ait les mêmes 5 incréments aux deux endroits. Écrire un
   filtre rapide pour les livres du balayage (positions où la condition est satisfaite) et le croiser avec E25.
4. **[À FAIRE] Archive Cicada** (`/home/user/archive/cicada3301`, clone partiel) : récupérer d'autres textes signés
   ou cités par Cicada (poèmes, chansons « Instar emergence », « 761 ») et les passer au test par regroupement.
5. **[À FAIRE] Nettoyage final** : relancer `tout_lancer.sh` (sans E25), vérifier la reproductibilité, rédiger
   une synthèse finale lisible dans `RAPPORT.md` (et proposer à l'utilisatrice une page web du rapport).

## Journal

- 22/12, 16 h : mise en place. E20 (22 livres) négatif ; E20b : vérification par moitiés invalide (5/12 sur du bruit) ;
  E22 corrigé : candidats de p54-55 au niveau du bruit ; E23 : aucun générateur naturel pour 1/151 ;
  E25 testé sur 2 livres (occultisme) : rien. E21 et E24 tournent encore.
