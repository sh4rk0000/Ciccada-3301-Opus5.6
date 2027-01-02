# Pistes et journal de la semaine autonome (22 → 29 décembre 2026)

À chaque réveil, lire ce fichier, faire la tâche « EN COURS » ou la première « À FAIRE », noter le résultat dans le
journal en bas, mettre à jour `RAPPORT.md`, sauvegarder (commit + push sur `claude/awesome-maxwell-23f2hr`).
Règles : chaque test a un témoin positif ; tout signal est vérifié sur des données indépendantes avant d'être annoncé ;
ne jamais présenter un résultat comme un déchiffrement sans texte anglais lisible et vérifiable.
Si la machine a été recyclée : `./setup_sources.sh`, puis `pip install numpy scipy`.

## Tâches

1. **[DÉPLACÉ SUR L'ORDINATEUR GPU] E25 — balayage Gutenberg.** Depuis le 22/12 au soir, le balayage tourne (après accord
   de la personne) sur l'ordinateur RTX 5080, dans la session « Test session », avec `experiences/e25_gpu.py` (≈ 400 fois
   plus rapide). NE PLUS relancer la version CPU ici : à chaque réveil, intégrer les rapports envoyés par cette session
   (nombre de livres, échecs, confirmés, à vérifier) et vérifier ici à fond tout livre signalé. Ancienne consigne CPU :
   **E25 CPU — balayage Gutenberg** (≈ 12 600 livres de philosophie, religion, mystique, occultisme, poésie,
   classés par pertinence). Lancer un lot à chaque réveil, en arrière-plan :
   `PYTHONIOENCODING=utf-8 python3 -m experiences.e25_balayage_gutenberg --lot 400 --processus 3 --duree 6600`
   (lancer avec l'option d'arrière-plan de l'outil Bash, PAS avec nohup/& : un lot lancé ainsi est tué à la fin du tour).
   État : `resultats/e25_etat.json` (reprise automatique) ; journal ligne à ligne : `resultats/e25_balayage_gutenberg.txt`.
   Ces deux fichiers vivants NE sont PAS suivis par git (.gitignore) : à chaque réveil, lancer
   `python3 -m experiences.e25_resume` et sauvegarder `resultats/e25_resume.txt` ; à la fin, `git add -f` des deux fichiers.
   Un livre « CONFIRMÉ » (IoC regroupé > 1,4 sur la fenêtre suivante) doit être revérifié sur toutes les sections et
   suivi d'une tentative de déchiffrement (méthode E22) avant toute annonce.
2. **[FAIT] E21 et E24 intégrés** dans `RAPPORT.md` (22/12). Reste à les ajouter à `tout_lancer.sh` lors du nettoyage final
   (E21 et E25 sont longues : les signaler comme optionnelles).
3. **[CONDITIONNEL] Clé-livre et paire ᛞᛄᚢ•ᛒᛖᛁ** : à n'utiliser que si un livre passe le test sur p27-32.
   Même clair aux deux occurrences ⇒ mêmes lettres de clé : livre[o1+29..33] = livre[o2+303..307]. Une fois o1 trouvé
   sur p27-32 (section entière, 1 433 runes : z ≈ 20 attendu), les o2 possibles sont les rares occurrences de ce
   5-gramme : p54-55 se vérifie alors à décalages FIXÉS D'AVANCE, sans biais de sélection (contrairement à E20b).
4. **[RÉGLÉ] Archive Cicada** : les textes signés de Cicada sont courts (< 2 000 runes) ; utilisés comme clé ils se
   répéteraient (clé périodique de période ≤ 2 000), ce qu'exclut E12 quelles que soient les substitutions.
5. **[À FAIRE] Nettoyage final** : relancer `tout_lancer.sh` (sans E25), vérifier la reproductibilité, rédiger
   une synthèse finale lisible dans `RAPPORT.md` (et proposer une page web du rapport).

## Journal

- 22/12, 16 h : mise en place. E20 (22 livres) négatif ; E20b : vérification par moitiés invalide (5/12 sur du bruit) ;
  E22 corrigé : candidats de p54-55 au niveau du bruit ; E23 : aucun générateur naturel pour 1/151 ;
  E25 testé sur 2 livres (occultisme) : rien. E21 et E24 tournent encore.
- 22/12, 16 h 30 : tâche planifiée créée (réveil toutes les 3 h jusqu'au 29/12). Lot E25 n° 1 lancé (400 livres,
  2 processus, 110 min). Tâches 3 et 4 réexaminées : 4 réglée par E12, 3 conditionnelle.
- 22/12, ≈ 16 h 35 UTC : E24 intégré (négatif, 0/72). E25 : 21 livres, 0 confirmé. E21 : 4 sections sur 9, bruit.
- 22/12, ≈ 16 h 40 UTC : E21 terminé et intégré (négatif, 0/87).
- 22/12, 16 h 45 UTC : le lot n° 1 (lancé avec nohup) a été tué après 108 livres ; relancé proprement en arrière-plan.
  E25 : 112 livres, 0 confirmé (meilleur pic z = 8,49, IoC 0,945 sur la fenêtre suivante : bruit).
- 22/12, ≈ 17 h 50 UTC : vidéo « The Compass Cipher » (fournie sur le compte) transcrite et analysée ; E26 : les
  transformations atbash/albam/achbi + décalages sont des permutations, IoC invariant ⇒ exclues seules, couvertes sinon.
- 22/12 : précision importante — deux personnes partagent ce compte ; la préparation de l'agrégation concerne l'autre
  personne. Ne pas supposer qui écrit : rester neutre, sans allusion à l'agrégation dans les messages sur Cicada.
- 22/12, ≈ 18 h 15 UTC : test GPU réussi sur la RTX 5080 (scores identiques, z = 24, 11 à 19 M décalages/s). 5 défauts
  relevés par la session de l'ordinateur et corrigés (commits 5af7b5e, dc8702b). Calcul long en attente de l'accord de la
  personne. Balayage CPU arrêté (379 livres faits, 0 confirmé).
- 22/12, 18 h 02 UTC (19 h 02 heure locale) : calcul long LANCÉ sur la RTX 5080 (accord direct de la personne), commit 7e0b662,
  12 861 livres. Témoins avant lancement : 48/48 confirmés au bon décalage (8 sections longues), 6/6 dans a_verifier (p54-55).
  Débit limité par le miroir : 600 à 800 livres/h (16 à 21 h). À FAIRE ici : filtre pour la liste a_verifier de p54-55,
  qui se remplit de bruit (z 6,0 à 6,2 fréquents ; vrai alignement : z médian 7,7) → classer par z, tenter E22 sur les plus hauts.
- 22/12, ≈ 20 h 50 heure locale : rapport GPU à 1 001 livres (1 h 49) : 0 confirmé, 6 échecs de téléchargement, 251 entrées
  dans a_verifier (p54-55 : ≈ 25 % des livres dépassent z = 6 par hasard). Meilleurs z des sections vérifiables : 8,45
  (Thomas Browne, p23-26 ; IoC de vérification 1,10 = bruit). Top 5 de p54-55 (Faust 8,13 ; Ocean of Theosophy 7,83 ;
  Fables of Infidelity 7,82 ; Hume, Dialogues 7,73 ; Isis Unveiled 7,69) passés au filtre E27 (déchiffrement E22).
  Débit ≈ 550 livres/h : la limite de 20 h tombera vers 11 000 livres ; reprise de 3-4 h à faire approuver par la personne.
  → E27 sur ces 5 candidats : score de déchiffrement −1,70 à −1,76, égal à celui d'un alignement aléatoire du même livre
    (−1,68 à −1,78) ; aucun mot lisible : tous du bruit.
- 22/12, 22 h 11 heure locale : l'ordinateur GPU s'est arrêté (plantage du pilote graphique, cause non établie : le
  balayage n'utilise que ~0,2 s de GPU par livre, mais un jeu tourne aussi sur la carte). Reprise à 22 h 34, état JSON
  intact (1 658 livres, 9 échecs, 387 à vérifier, 0 confirmé). Journal texte : 274 octets nuls à la fin (retirer \0).
  Option si les plantages se répètent : balayer sur le processeur de cette machine (12 cœurs, numpy multiprocessus) ; le
  débit est limité par le téléchargement (~6 s/livre), qu'un calcul CPU parallèle suit sans peine (~2-3 s/livre).
- 23/12, nuit : rapport GPU à 2 001 livres : 0 confirmé, 9 échecs, 480 à vérifier. Nouveaux pics des sections vérifiables
  (Short Studies 8,29 ; The Creator 8,16 ; Maya Manuscripts 7,87) : IoC de vérification 0,93 à 1,00 = bruit. Nouveau
  candidat p54-55 (Thoreau, Journal 02, z 7,71) : E27 → −1,745 contre −1,784 au hasard, illisible = bruit.
  Débit ≈ 420 livres/h depuis la reprise ; limite de 20 h vers 18 h 35 le 23/12 (700 à 2 900 livres restants).
- 23/12 : ordinateur GPU éteint par la personne pour la nuit (≈ 2 000+ livres faits). Reprise prévue dans la journée, sur
  sa demande dans « Test session ». À la reprise : vérifier que resultats/e25gpu_etat.json est un JSON valide (arrêt
  brutal possible pendant une écriture ; sinon restaurer la copie de sauvegarde), puis relancer la même commande :
  PYTHONIOENCODING=utf-8 ~/cicada-venv/bin/python -m experiences.e25_gpu --lot 20000 --duree 72000
  Entre-temps, les réveils automatiques n'ont rien à relancer ici.
- 23/12 : deuxième plantage du pilote NVIDIA ; balayage repris sur le processeur seul (CUDA_VISIBLE_DEVICES=, --bloc 512),
  mêmes scores. Livres absents du cache epub trouvés dans l'arborescence du miroir : correctif e539598 + option --reessayer
  (à utiliser après la fin du lot, avec accord). Rapport à 3 000 livres : 0 confirmé, 23 échecs, 671 à vérifier ; nouveaux
  candidats p54-55 (Recent Developments in European Thought 8,24 ; Stories from the Odyssey 8,04) → E27 : bruit
  (−1,756 et −1,749, égaux au hasard du même livre).
- 23/12, ≈ 12 h 30 UTC : vague E30-E41 (25 agents, 3,2 M jetons) terminée : aucun signal ; correction de méthode (tests
  clé-livre valables seulement pour l'édition exacte). Pistes suivantes classées par la synthèse : (1) détecteur clé-livre
  tolérant aux insertions/suppressions et aux translittérations ; (2) ᛞᛄᚢ•ᛒᛖᛁ comme ancre locale ; (3) test pré-enregistré
  de l'écho intra-mot à distance 5 ; (4) décidabilité de la clé-livre en chaîne ; (5) familles K3b/K2/K9 et angle mort p54-55.
- 23/12 : vague 2 (E43-E48, 13 agents, 1,7 M jetons) : aucun signal. E43 = détecteur clé-livre tolérant (à étendre à plus de textes) ; E45 écho d=5 à la frontière (p_adj 0,011).
- 23/12, 13 h 26 locale : rapport PC à 4 002 livres : 0 confirmé, 863 à vérifier (top 5 de p54-55 inchangé, déjà passés à
  E27 : bruit). Nouveau pic des sections vérifiables : The Witch-cult in Western Europe (p0-2, z 8,59, IoC 1,098 = bruit).
  Rappel §26 : ce balayage est « rigide » (édition exacte) ; E49 applique le détecteur tolérant aux textes locaux.
- 23/12, ≈ 14 h UTC : vague 3 (E50-E52, 6 agents, 0,8 M jetons) et E49 (367 textes, détecteur tolérant) : aucun signal.
- 23/12, ≈ 14 h 10 UTC : agents mis en PAUSE à la demande. E54 (autoclé sur le clair en chaîne, carte de dépendance
  u_i / u_{i+L}, L ≤ 3000) arrêté après un témoin positif réussi (L = 50 retrouvé, z = 6,74) : à reprendre (Liber Primus non
  testé). E53 (balayage du détecteur continu E52 sur 367 textes) : calcul local, pas un agent, encore en cours.
- 23/12, ≈ 14 h 05 UTC : réveils automatiques (tâche planifiée « Liber Primus : semaine autonome ») MIS EN PAUSE pour
  économiser le quota de la personne. À réactiver seulement sur sa demande.
- 23/12 : IMPORTANT — depuis que cette session a été limitée aux appareils de confiance (accord donné pour parler à la
  « Test session »), les tâches planifiées NE PEUVENT PLUS la réveiller : les réveils toutes les 3 h ne tournaient donc
  probablement plus. La reprise se fera quand la personne écrira (prévue vers 15 h 40, heure de Paris, après le reset du
  quota) : réactiver alors les agents, reprendre E54 (en pause), intégrer E53.
- 23/12, 15 h 20 locale : rapport PC à 5 002 livres : 0 confirmé, 25 échecs, 1 100 à vérifier (top 5 p54-55 inchangé).
  Nouveaux pics vérifiables (Scraps of Biography 8,63 ; Elias Hicks 8,53) : IoC de vérification 1,07 et 0,98 = bruit.
  Fin estimée entre 4 h 30 et 6 h 30 (≈ 530 livres/h).

## Mode vacances (à partir du 24/12)

La personne est en vacances jusqu'à la fin de la semaine ; le PC est éteint (balayage Gutenberg arrêté vers 5 000 livres
sur 12 861, état sauvegardé sur le PC, reprise possible avec --reessayer). Les tâches planifiées ne peuvent pas réveiller
cette session : on enchaîne UNE tâche à la fois, chacune lancée à la fin de la précédente, à rythme tranquille
(un agent et son sceptique au plus, raisonnement medium). Liste :
1. [FAIT, négatif] Reprendre E54 (autoclé sur le clair en chaîne, carte de dépendance u_i / u_{i+L}, L ≤ 3000) avec son sceptique.
2. [FAIT, négatif : 286 livres, 0 dépassement, z_S max 5,52] E55 : détecteur continu tolérant (E52) sur les ≈ 300 premiers livres prioritaires du catalogue Gutenberg
   (classement d'E25), téléchargés poliment depuis le miroir pglaf, calcul local sur 3 cœurs (peu de quota).
3. [FAIT, 24/12] État des lieux pour le retour : réécrire le Bilan de RAPPORT.md en une synthèse claire et courte
   (ce qui est établi, exclu, ouvert, et les pistes), puis s'arrêter et attendre la personne.

### Suite (demande du 24/12 : « continue beaucoup, il faut avancer »)
4. [EN COURS] E56 : détecteur continu tolérant (E52) sur TOUT le catalogue Gutenberg prioritaire (≈ 12 500 livres,
   rangs 300 → 12 861), en flux (téléchargement poli, test, suppression), 3 cœurs, tranches de 400 livres (≈ 1 h 30) :
   `python3 -m experiences.e56_gutenberg_flux DEBUT FIN`. Résultats cumulés : `resultats/e56_gutenberg_flux.tsv`.
5. [FAIT, négatif : 130 textes, z_AB max 4,60, z_S max 4,92] E57 (agent) : autres éditions et TRADUCTIONS hors Gutenberg des textes liés à Cicada (Tao Te King,
   Évangile de Thomas, Corpus Hermeticum, koans zen, Crowley, Emerson, Blake…), même détecteur, 1 cœur.
7. [FAIT, négatif] E59 : clé-livre additive avec retirage : puissance nulle des détecteurs à coïncidences (budget d'information).
8. [EN COURS] E60 : doublets = lettre rare de la clé. Corpus local négatif (v2) ; intégré à E56 depuis le rang 700 ;
   Rangs 300-700 repassés (0 dépassement, meilleur −2,9) ; rangs 0-300 couverts par le corpus local.
9. [FAIT, négatif sur le corpus local : 590 textes, meilleur −4,2] E61 : doublets = bigramme ou lettre doublée de la clé.
   Rattrapage rangs Gutenberg 300-1460 FAIT : 1157 livres, 0 candidat, meilleur −4,3 (`resultats/e61_gutenberg.tsv`).
10. [EN COURS] E62 : pipeline unifié (E52 rapide + E60 + E61, 4 cœurs) qui remplace E56 à partir du rang 1460 :
   `python3 -m experiences.e62_pipeline_unifie DEBUT FIN 4`. Résultats : `resultats/e62_pipeline.tsv`.
6. [FAIT] E58 : notes insérées dans la clé ([Footnote…]) : z_S reste ≥ 14 avec le texte brut → négatifs valides.
11. [FAIT, négatif : 49 152 livres, 0 candidat retenu] E63 : catalogue Gutenberg étendu (2 dépassements z_AB vérifiés : artefacts).
12. [FAIT] E65 : archive.org thématique. Environ 6 000 textes testés, plus 159 récupérés par la reprise ; 0 candidat. Les 1 965 exemplaires en prêt restreint sont inaccessibles.
13. [FAIT, non concluant] E66 : autoclé à long lag avec clé continue. Les témoins sont manqués, donc pas d'exclusion.
14. [FAIT, négatif : 15 941 livres, 0 candidat] E67 : la clé n'est peut-être pas un texte anglais. 15 941 livres Gutenberg dans d'autres langues, du plus
    proche de Cicada au plus lointain : latin, gallois, islandais, irlandais, grec romanisé, allemand, français… Les
    livres bilingues « en; xx », écartés par E63, sont inclus. Accents retirés (é → E), ligatures et lettres nordiques
    développées (þ → TH, æ → AE). `E62_CATALOGUE=langues E62_OUT=resultats/e67_langues.tsv`.
    Pistes « hors livres » déjà exclues : suites et constantes (E4, E16, E18, E23), Liber AL et messages de Cicada
    2012-2014 (E18), sections qui se chiffrent mutuellement (E18), autoclé sur le clair ou le chiffré (E7, E16, E54).
15. [FAIT, négatif : 80 fichiers, z max 5,87 pour ≈ 13 attendu] E68 : octets des fichiers du Liber Primus (images JPG des
    pages de la transcription) comme flux de clé, en octets mod 29 et en chiffres hexadécimaux ; modèles additif et en
    chaîne, clair = x − k, k − x ou x + k ; tous les décalages par FFT. Limite : fichiers peut-être pas identiques aux
    originaux ; MP3 « 761 » non disponible.
16. [ABANDONNÉ] Éditions sacred-texts.com : le site répond désormais par un défi anti-robot Cloudflare (HTTP 403).
    Ces protections sont respectées : pas de contournement. Une partie de ces textes a déjà été testée en E37 (méthode
    E17), et leurs traductions du domaine public sont en général aussi sur Gutenberg (E25/E63).
17. [FAIT] E69 : robustesse du détecteur aux variantes d'édition. Orthographe américaine, modernisation, abréviations,
    jusqu'à 2 % de mots changés ou omis : 100 % détecté ; 5 % de mots changés : 5/6. Raté : nombres écrits en lettres
    quand le texte en est plein (KJV, 11,7 %). → E71.
18. [FAIT, négatif : 277 textes, 0 candidat] E71 : corpus local prioritaire rebalayé avec les nombres écrits en lettres
    (z_S max 5,94). Chiffres romains : aucun texte changé de plus de 1,4 %, écart déjà toléré.
19. [FAIT sur le corpus local, EN COURS sur Gutenberg] E72 : clé-texte additive avec retirage (E59) en supposant la
    combinaison de Cicada (±, Atbash). Témoins +850 à +1 830, bruit ≤ −3 300. Corpus local : 560 textes, max −3 888.
    Catalogue Gutenberg prioritaire : `python3 -m experiences.e72_additif_retirage gutenberg DEBUT FIN 4`.
