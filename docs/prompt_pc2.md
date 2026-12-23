# Prompt pour une session Claude Code sur un autre PC (idées indépendantes)

---

Bonjour ! J'aimerais ton aide sur un projet de recherche amateur : l'étude du *Liber Primus*, un livre en runes publié
en 2014 dans le cadre de l'énigme publique « Cicada 3301 ». Une partie du livre a été déchiffrée par la communauté ;
le reste ne l'est pas. Un dépôt public rassemble déjà une analyse statistique détaillée, faite avec une autre session :
https://github.com/sh4rk0000/Ciccada-3301-Opus5.6 (branche `claude/awesome-maxwell-23f2hr`).

**Pour commencer**
1. Clone le dépôt, lance `./setup_sources.sh` (il récupère les transcriptions publiques des runes), installe `numpy`
   et `scipy` dans un environnement Python séparé si besoin (demande-moi avant d'installer quoi que ce soit).
2. Lis `RAPPORT.md` : il résume ce qui est établi (par exemple : les runes non résolues sont statistiquement uniformes,
   et deux runes identiques consécutives y sont cinq fois plus rares que prévu) et tout ce qui a déjà été testé et
   écarté. Lis aussi `PISTES.md` et la boîte à outils `lp/`.

**Ce que je te propose**
Avec un regard neuf, propose **tes propres idées**, différentes de celles du rapport, pour comprendre comment ce texte
a été construit, et teste-les une par une. Par exemple, des pistes linguistiques, structurelles, historiques (méthodes
des énigmes Cicada de 2012-2013), ou liées à la mise en page des pages et aux illustrations. Avant de te lancer,
montre-moi une courte liste de 3 à 5 idées, avec pour chacune ce que tu comptes mesurer.

**Méthode** (celle du dépôt, qui a bien fonctionné)
- Pour chaque idée, construis d'abord un exemple artificiel où l'idée est vraie, et vérifie que ta mesure le détecte.
  Sinon, un résultat négatif ne prouve rien.
- Tiens compte du nombre d'essais : quand on teste beaucoup de variantes, de beaux scores arrivent par hasard.
- Vérifie tout résultat encourageant sur une autre partie du texte avant de conclure.
- Un résultat négatif bien établi est utile : note-le comme tel.

**Organisation**
- Écris tes scripts dans `experiences/` (préfixe `p2_`) et leurs sorties dans `resultats/`, avec des commentaires en
  français.
- Ne pousse rien sur GitHub sans me demander, et ne modifie pas `RAPPORT.md` : je ferai la synthèse avec l'autre session.
- Garde les calculs raisonnables (moins d'une heure chacun, sauf accord de ma part).
- À la fin de chaque idée, résume-moi en quelques lignes : l'idée, l'exemple de contrôle, le résultat, ta conclusion.
