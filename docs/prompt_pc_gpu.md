# Prompt pour une deuxième session Claude Code sur le PC (RTX 5080)

À coller tel quel dans une nouvelle session Claude Code ouverte sur le PC.

---

Tu travailles sur le Liber Primus de Cicada 3301 (énigme publique de 2014), en complément d'une session cloud
(« Résolution des énigmes Cicada 3301 restantes ») et d'une autre session sur ce même PC (« Test session ») qui fait
déjà tourner un balayage de livres Gutenberg sur la carte graphique. **Ne touche pas à ce balayage** ni au dossier
`~/cicada` qu'il utilise.

**Mise en place**
1. Clone le dépôt public dans un dossier séparé :
   `git clone -b claude/awesome-maxwell-23f2hr https://github.com/sh4rk0000/Ciccada-3301-Opus5.6 ~/cicada2 && cd ~/cicada2 && ./setup_sources.sh`
2. Réutilise l'environnement Python existant `~/cicada-venv` (PyTorch CUDA déjà installé). N'installe rien d'autre
   sans me demander.
3. Lis `RAPPORT.md` (ce qui est établi et exclu), `PISTES.md`, `lp/` et `experiences/e25_gpu.py` (test « par
   regroupement » sur GPU, validé).

**Ta mission : chercher une clé pseudo-aléatoire à très grande échelle (E42), un travail que seule la carte graphique permet.**
Une session cloud teste quelques dizaines de graines « évidentes ». Toi, teste-en des millions :
- générateurs : Mersenne Twister (`random.Random(graine)` de Python et `numpy.random.RandomState`), avec
  `randint(0, 28)`, `randrange(29)`, `random()*29` ; SHA-256, SHA-512 et MD5 en mode compteur `H(graine ‖ i)` et en
  mode chaîne `h = H(h)` ; réductions octet mod 29, mod 28, rejet au-delà de 232, octets hauts ;
- graines : entiers de 0 à 10 millions ; mots et expressions anglaises (dictionnaire, vocabulaire du Liber Primus
  résolu : DIVINITY, FIRFUMFERENFE, CIRCUMFERENCE, INSTAR, PRIMUS, CICADA, 3301, 1033…) en majuscules et minuscules ;
  le hachage SHA-512 de la page 56.
- test : pour chaque graine, génère ~3 000 valeurs de clé et applique le test par regroupement avec la clé CONNUE
  (positions regroupées par valeur de clé ; IoC ≈ 1,7 si c'est la bonne clé, ≈ 1,0 sinon, quelles que soient les
  substitutions inconnues) aux décalages 0 à 15, sur les 400 premières runes de chaque section, en modèle « chaîne »
  (u = Δc − 1 mod 28) et en modèle additif. Vectorise sur un lot de graines à la fois.
- témoin positif OBLIGATOIRE avant tout : chiffre de l'anglais avec une graine choisie, vérifie que la recherche la
  retrouve. Mesure le seuil du bruit et corrige pour le nombre énorme de tests (Bonferroni). Tout candidat doit être
  revérifié sur la fenêtre suivante de la même section, puis sur une autre section.

**Contraintes**
- Mémoire graphique ≤ 2 Go (la carte est partagée avec le balayage et un jeu) ; un seul processus ; arrêtable et
  reprenable à tout moment (sauvegarde régulière de l'état).
- Écris le script dans `experiences/e42_graines_gpu.py` et les résultats dans `resultats/e42_graines_gpu.txt`. Ne
  pousse rien sur GitHub sans me demander.
- Demande-moi mon accord avant d'installer quoi que ce soit, et avant tout calcul de plus de 30 minutes.

**Retour** : toutes les heures environ, ou tout de suite si un candidat survit aux deux vérifications, envoie un résumé
à la session cloud « Résolution des énigmes Cicada 3301 restantes » (nombre de graines testées par famille, meilleurs
scores, candidats et leur vérification). N'annonce jamais un déchiffrement sans texte anglais lisible et reproductible.
