# Liber Primus — rapport d'analyse (décembre 2026)

**Le Liber Primus n'est pas déchiffré.** Ce rapport décrit ce qui a été établi, avec une méthode
reproductible : chaque test négatif est accompagné d'un **témoin positif**, c'est-à-dire d'un faux chiffré
construit exprès, que le test doit détecter pour que son verdict sur le vrai livre compte.

Données : transcriptions de [relikd/LiberPrayground](https://github.com/relikd/LiberPrayground)
(téléchargées par `setup_sources.sh`). Code : `lp/` (écrit pour ce dépôt). Sorties : `resultats/`.

## 0. Porte de contrôle — `verifier_pages_resolues.py`

Les 9 sections résolues sont reproduites **rune pour rune** (atbash ; Vigenère DIVINITY et FIRFUMFERENFE
avec « interruptions » ᚠ ; page 56 : p = c − φ(q_i) ; textes clairs). Les positions d'interruption retrouvées
coïncident avec celles de la communauté. L'alphabet, la transcription et la lecture des pages sont donc fiables.

## 1. Empreinte des 12 956 runes non résolues — E1

| mesure | valeur | attendu au hasard |
|---|---|---|
| indice de coïncidence | 1,000 | 1,000 (anglais : 1,7–1,8) |
| doublets c_i = c_{i−1} | **86** (0,66 %) | 447 (3,45 %), **z = −17,4** |
| Δc = c_i − c_{i−1} hors 0 | uniforme sur 1..28 (χ² p = 0,04) | uniforme |
| doublets à cheval sur un retour à la ligne | 4 | 3,9 (p = 0,80) |
| écarts entre doublets | géométriques (KS p = 0,67) | géométriques |
| taux de doublets entre les 9 sections | homogène (χ² p = 0,62) | — |

**Proposition 1.** Si c_i = p_i + k_i (mod 29) avec k_i uniforme et indépendant de (p, k_{<i}), alors
P(c_i = c_{i−1}) = 1/29 exactement.
*Preuve.* À (p_{≤i}, k_{<i}) fixés, c_i est uniforme sur Z/29 ; il égale la valeur fixée c_{i−1} avec probabilité 1/29. ∎

La rareté des doublets prouve donc que **la clé dépend du chiffré**. Ce n'est pas une erreur de copie
de fin de ligne, et les doublets se comportent comme des événements indépendants à taux constant.

## 2. Les doublets ne trahissent aucune lettre du clair — E2

Hypothèse testée : un doublet apparaît exactement quand le clair vaut une certaine lettre L. On compare
la position des doublets dans les mots (les séparateurs de mots sont conservés par Cicada) avec le profil
positionnel de chaque lettre en anglais (Guerre et Paix en runes, 572 000 mots).
- Témoin positif (faux chiffré avec L = ᛠ) : retrouvé, LLR = +52.
- Liber Primus : les **29 lettres** ont un LLR négatif (−17 à −60) ; « lettre doublée du clair » : −57.
  **Le modèle nul (doublets placés n'importe où) l'emporte.**

## 3. Quels mécanismes de clé sont compatibles ? — E3

Simulations sur de l'anglais réel, critères (a)–(e) de l'empreinte :
- **Exclus :** saut de clé sur collision avec clé uniforme (0,13 % de doublets) ou jusqu'à disparition (0 %) ;
  clés totient, premiers mod 29, anglais courant, périodiques 8/13/29 ; clé à répétitions réglables
  (ρ ≈ 0,20 donne bien 0,66 %, mais le clair fuit alors dans Δc : χ² = 78 au lieu de 41).
- **Compatibles :** les seuls modèles où le doublet est autorisé par un **événement de clé indépendant
  du clair, de probabilité ≈ 1/151** (chaîne c_i = c_{i−1} + s_i avec s_i ≠ 0 sauf sur cet événement, ou
  équivalent). Point à noter : la chaîne naïve s = 1 + ((p + k) mod 28) n'est pas inversible.

## 4. Vingt-sept familles de clés — E4 (négatif)

Décimales de π, e, φ, √2, √3, ln 2 (bases 10, 28, 29) ; premiers et sommes gématriques du clair résolu ;
suites de premiers liées à 3301 ; π(n), écarts entre premiers… Deux modèles (additif mod 29, chaîne mod 28),
décalages 0..2000, 9 sections.
- Détecteur : **324 témoins positifs sur 324** retrouvés (IoC ≥ 1,67 même sur 300 runes).
- Liber Primus : meilleur rapport au bruit 1,04 ; 134 dépassements pour ≈ 129 attendus par hasard ;
  aucun ne se reproduit sur les deux moitiés d'une section. **Toutes exclues** dans ce cadre.

## 5. Le chiffre est-il une bijection rune par rune ? — E5

**Proposition 2.** Si à chaque position p ↦ c est une bijection de Z/29 fixée par un état indépendant
du clair, alors exactement une lettre L(état) produit un doublet, et
P(doublet en i) = Σ_L π_L q_L(i), avec Σ π_L = 1.
Pour atteindre 0,66 %, π doit se concentrer sur des lettres rares.
- Meilleur mélange bijectif : **π(ᚫ AE) = 0,74**, une construction étrange.
- Le Δ de vraisemblance observé (+6,1) est typique du modèle **non bijectif** (P = 0,64) et dans la queue
  basse du modèle bijectif (P(Δ ≤ obs) ≈ 0,08). Facteur de Bayes approché ≈ 3 en faveur du non bijectif.
- Pouvoir de séparation du test : AUC = 0,81. **Tendance, pas preuve.**

## 6. La longueur des mots — E6

Les mots chiffrés sont plus longs que ceux du clair résolu du même auteur (4,47 contre 4,09 runes ;
mots de 2 runes 15,5 % contre 24 %, sous le minimum de 190 tranches de Guerre et Paix).
- Seul modèle non rejeté : **insertion de ≈ 0,42 rune nulle par mot** (Poisson, p = 0,12).
- Mais le registre seul simule une insertion apparente de 3 à 8 % : **indécidable** face à un texte plus soutenu.
- « Insérer une rune pour casser un doublet » n'explique qu'un tiers de l'allongement : rejeté comme cause principale.
- La paire de mots `ᛞᛄᚢ•ᛒᛖᛁ` apparaît deux fois (début de p27-32 ; 6 dernières runes du livre),
  p ≈ 1 % a posteriori. Déjà notée par la communauté.

## 7. Chiffres auto-synchronisants — E7 (négatif)

c_i = σ_ctx(p_i), où ctx désigne les m runes chiffrées précédentes et σ une table secrète **quelconque**.
À contexte fixé, c_i est une substitution de l'anglais : les coïncidences montent (≈ 0,06 au lieu de 0,035).
- Témoins positifs m = 1, 2, 3 : z = 239, 51, 7.
- Piège évité : sans correction, la rareté des doublets donne un faux z = 7,6 à m = 1 ; l'attendu corrigé l'annule.
- Liber Primus : z = 0,1 ; −0,7 ; 0,1 ; 0,8. **Exclu pour m ≤ 3, quelle que soit la table.**

## 8. La répétition ᛞᛄᚢ•ᛒᛖᛁ — E8 (anomalie réelle, inexpliquée)

La paire de mots apparaît deux fois : mots 3-4 du corps de p27-32 (juste après le titre) et **les deux
derniers mots du livre** (avant le ⁜ final).
- Une 6-gramme répétée seule n'a rien d'exceptionnel (p = 0,14, Monte-Carlo de 2 000 corpus à la même
  structure en mots et aux mêmes doublets rares).
- Mais une paire de **mots entiers** répétée avec le même découpage : **0 sur 2 000 corpus simulés
  (p < 0,0005)**, environ 0,005 après une correction généreuse pour la sélection a posteriori.
- Pas de réutilisation de la clé dans le flux du livre au décalage qui aligne les deux occurrences
  (z = −2,2 sur c, +1,3 sur Δc ; une clé réutilisée sur de l'anglais donnerait un taux deux fois plus haut).
- Aucune des 58 transformations simples (atbash, décalages) ne donne deux mots anglais.
- Pas de clé qui redémarrerait à chaque unité : les deux occurrences sont à des rangs différents dans
  leur phrase (9 contre 293), leur ligne (8 contre 2), leur page (28 contre 70) et leur chapitre (9 contre 293).
- Sous le modèle en chaîne, la rune précédente diffère (ᚠ contre ᛉ) : le premier incrément diffère (23 contre 9)
  et les 5 suivants coïncident (17, 19, 16, 1, 21).
Hypothèses ouvertes : signature volontaire (la fin du livre répète un début de chapitre), ou même clair
chiffré avec un état de clé localement identique. **C'est la meilleure piste de crib connue.**

## 9. « Leurs nombres sont la direction » — E9

Somme des nombres premiers des runes, par mot, ligne, phrase et page, comparée à un modèle nul qui
permute les runes en gardant toute la structure.
- **Clair des pages résolues : 45 phrases sur 102 ont une somme première, contre 15 attendues (z = 8,7).**
  Cicada a construit ses phrases pour cela, surtout dans les passages courts et sentencieux :
  avertissement 9/10, instruction 5/6, parabole 4/4 ; les koans narratifs, non.
  **Conséquence pratique : c'est un critère de validation indépendant pour tout déchiffrement futur.**
- Chiffré non résolu : rien aux échelles mot, ligne et page ; phrases 30 contre 21,8 (p = 0,05).
  Une grappe en p8-14 (pages 12-14 : 6 phrases premières sur 8) donne p = 0,01 avec la fenêtre 8,
  mais 0,02 à 0,55 selon la fenêtre : **non significatif** une fois les choix comptés.

## 10. Banc d'essai — E11 (`lp/banc.py`)

Un juge automatique pour tout déchiffrement candidat, avec trois critères indépendants : modèle de langue
en trigrammes de runes (Guerre et Paix), excès de phrases à somme première (E9), cohérence de la paire
ᛞᛄᚢ•ᛒᛖᛁ (E8).
- Étalonnage sur les pages résolues : vrai clair LM = −0,83 et z(phrases premières) = +5,8, donc « candidat sérieux » ;
  chiffré brut et bruit : LM ≈ −2,3, donc rejetés.
- 206 chiffres « historiques » de Cicada appliqués aux pages non résolues (atbash, décalages, Vigenère avec
  17 mots-clés du livre, flux totient de la page 56, avec et sans interruptions) : **tous rejetés**.
- Faux positif instructif : le flux totient décalé de 2 donne z = +3,2 sur les phrases premières, ce qui
  correspond au maximum attendu sur 206 essais (+3,1), avec un LM au niveau du bruit (−2,31). Croiser les critères évite le piège.

## 11. Une clé tirée d'un livre ? — E10 (agent Opus ; négatif honnête)

Hypothèse : une clé en langue naturelle n'est pas uniforme, et cela doit se voir dans le chiffré.
- Avec une combinaison naïve (identité) : χ² = 672, exclue ; avec des substitutions aléatoires : χ² de 137 à 700, exclue.
- **Mais si le chiffreur choisit ses substitutions σ et τ de façon adverse**, la loi des runes isolées
  devient indiscernable de l'uniforme (χ² simulé ≈ 31 à 34 contre 26,4 et 41,2 observés). Une clé faite de
  10 chiffres uniformes passe même en modèle chaîne. **Les unigrammes n'excluent donc pas « clé = livre ».**
- **E10b (paires de runes consécutives, transformée de Fourier 2D sur 784 fréquences mixtes)** : en modèle
  additif, la clé-livre est exclue (≥ 10,8 σ), mais par le déficit de doublets, que l'adversaire ne sait pas
  reproduire, et non par les bigrammes. **En modèle chaîne, l'adversaire aplatit aussi les paires** : son
  meilleur point est à +1,9 à +2,6 σ de l'observé (seuil 4 σ), et la simulation le confirme. Une clé anglaise ou
  en chiffres décimaux n'est donc pas exclue ; il faudrait une statistique à plus longue portée (trigrammes).
- **E10c (vraisemblance de Markov d'ordre 2 exacte, algorithme avant, test du rapport de vraisemblance généralisé)** :
  avec σ, τ **connus**, la clé-livre est détectée à 100 % (signal ≈ 60 nats, 6 à 9 σ) ; chaque couple adverse
  trouvé jusqu'ici, et son voisinage, est exclu à plus de 6 σ. Mais avec σ, τ **inconnus**, la recherche ne
  retrouve qu'environ 25 nats sur les simulations, autant que sur le bruit (18 ± 7) : **puissance 0 %**.
  Le signal de l'adversaire (≈ 60 nats) est plus petit que la taille de l'espace des hypothèses (≈ 190 nats).
  **Conclusion : la clé-livre en chaîne n'est pas exclue par les statistiques d'ordre ≤ 3.** En théorie la
  question est décidable (l'entropie de l'anglais laisse un déficit de l'ordre de 0,8 bit par rune), mais
  l'exploiter revient à casser une clé courante avec σ, τ inconnus, ce qui n'a pas été tenté.

## 12. Clés périodiques de longue période — E12 (négatif)

Les écarts de la répétition E8 (274 dans la section, 6 395 dans le livre) suggèrent des périodes 137, 274,
1 279… On cherche toutes les périodes P = 2..2000, dans le modèle additif (colonnes de c) **et dans le modèle
en chaîne** (colonnes de u = Δc − 1).
- Témoins positifs (période 1 279) : z = +34,5 (additif) et +44,9 (chaîne).
- Livre entier : meilleur z = +4,4, comme le témoin négatif (+4,2) ; périodes motivées par E8 toutes |z| < 3.
- Section par section : les meilleurs candidats (z jusqu'à 6,7 avec 10 permutations) retombent à z = 1,2 à 4,0
  avec 400 permutations, ce qui est compatible avec ≈ 7 000 périodes testées. **Aucune clé périodique jusqu'à 2 000.**

## 13. Les titres — E13 (négatif)

Les six sections non résolues qui ont un titre (8+5, 2+11+3, 2+6+3+5, 3+12+4, 2+8, 1+8 runes) déchiffrées avec
les 206 chiffres historiques du banc (clé démarrant au début de la section) : **aucun titre ne donne des mots
du vocabulaire** (Guerre et Paix + clair LP résolu, 6 609 mots), alors qu'aucun succès n'est attendu par hasard,
de sorte qu'un seul aurait été remarquable. (Le témoin positif sur les titres résolus valide la chaîne de traitement ;
il n'est pas indépendant, car ces mots sont dans le vocabulaire.)

## 14. Le chiffre ignore les mots — E14 (négatif)

Lois de c et de Δc selon la position dans le mot, la longueur du mot et la frontière de mot (χ² de contingence).
- Témoin positif (chaîne dont la clé est remise à une valeur fixe en début de mot) : p ≈ 10⁻³⁰⁵.
- Liber Primus : p = 0,94 ; 0,58 ; 0,09 ; 0,55. **La clé ne redémarre pas et ne change pas de règle aux mots** ;
  les séparateurs sont simplement recopiés. Les 29 runes sont uniformes (χ² p = 0,55) et ᚠ n'est pas en excès
  (458 pour 447 attendues) : la convention des « interruptions » des pages résolues ne se voit pas ici.

## 15. Flux « page 56 » avec interruptions inconnues — E15 (négatif)

Sur les pages résolues, Cicada laisse passer un sous-ensemble de ᚠ sans consommer de clé ; le banc E11 ne
testait que « aucune » ou « toutes ». Recherche exacte du meilleur sous-ensemble par programmation dynamique
(Viterbi sur l'état « nombre d'interruptions prises », score bigrammes), pour 7 flux (q − 1 comme la page 56,
q, q + 1, φ(n), n, n², Fibonacci), les deux sens, avec et sans atbash, décalages 0..199.
- Témoin positif (clair LP chiffré façon page 56, 40 % des ᚠ en interruptions, décalage 37) : retrouvé au bon
  décalage, score −1,29 (anglais) contre −2,78 pour le bruit.
- Liber Primus : meilleur score par section entre −2,64 et −2,76, **niveau du bruit partout**.

## 16. Clés calculables sans secret — E16 (négatif)

Lecture possible de « leurs nombres sont la direction » : la clé serait une fonction déterministe du texte
déjà écrit, à mémoire illimitée (E7 couvrait m ≤ 3). Testé : sommes cumulées des indices ou des premiers,
produit cumulé, somme gématrique du mot précédent ou en cours, rang ; source = chiffré ou clair (autoclé) ;
remise à zéro par section, phrase ou mot ; c ∓ k, avec et sans atbash (168 règles) ; et 42 règles en chaîne.
- Témoin positif (autoclé « Σ premiers du clair », remise par phrase) : retrouvé, −1,29 contre −2,99 pour le bruit.
- Liber Primus : −2,86 à −2,99 en additif, IoC ≤ 1,06 en chaîne, **niveau du bruit dans les 9 sections**.

## 17. Clé = livre lié à Cicada, test par regroupement — E17 (négatif)

L'obstacle d'E10c (substitutions σ, τ inconnues) se contourne si l'on dispose du livre : en regroupant les
positions du chiffré par lettre de clé alignée, chaque groupe devient une substitution de l'anglais
(IoC ≈ 1,7) **quels que soient σ et τ**. Balayage de toutes les positions de départ (≈ 5,8 millions) dans
Emerson (Self-Reliance, deux recueils), Blake (Marriage of Heaven and Hell ; Songs of Innocence and Experience),
The Mabinogion, Marc Aurèle, Tao Te King, Zarathoustra, La République, la Bible King James et le clair résolu du LP,
translittérés avec l'orthographe du LP (`lp/translit.py`), en modèle additif et en chaîne, fenêtre de 400 runes par section.
- Témoins positifs (clé = Emerson au décalage 12 345, σ et τ aléatoires) : retrouvés au décalage exact, z = 12,5 et 11,3.
- Liber Primus : 45 alignements à z > 6, ce qui est le niveau du bruit pour ce nombre de décalages ; **aucun des 39
  vérifiables ne se reproduit** sur la fenêtre suivante (IoC regroupé 0,85 à 1,18, contre ≈ 1,7 attendu).
  Les 6 candidats de p54-55 (section trop courte pour cette vérification) sont au niveau du bruit (z ≤ 7,1).
- **Ces textes ne sont pas la clé**, sous l'hypothèse « une rune de clé par rune, depuis un point quelconque du livre ».

## 18. Regroupement étendu — E18 (négatif)

Même test qu'E17 (indépendant de toute substitution τ sur la clé, donc il généralise E4) :
- **Liber AL vel Legis** (Crowley), le livre du code de l'énigme 2013, et les messages signés de Cicada 2012-2014 ;
- décimales de π, e, φ, √2, √3, ln 2 (base 10, 12 000 chiffres) ; premiers, q − 1, Fibonacci, φ(n) mod 29 ;
- le chiffré et les incréments des **autres sections** (des sections qui se chiffreraient mutuellement).
Témoins positifs : Liber AL au décalage 4 321 retrouvé (z = 11,0 et 9,3) ; décimales de π au décalage 777 (z = 15,9).
Liber Primus : z max ≤ 6,2 partout ; le seul candidat (√2, p23-26) ne se reproduit pas (IoC 0,98). **Exclu.**

## 19. Une clé par mot, par phrase ou par ligne ? — E19 (négatif)

Si la lettre de clé restait constante sur une unité, deux runes d'une même unité coïncideraient avec la
probabilité de l'anglais, quels que soient σ, τ et la clé (aucune hypothèse sur la suite des clés).
- Témoins positifs (chaîne) : clé par mot z = +4,1 sur 2 979 runes (≈ +8,5 attendu à la taille du LP) ;
  clé par phrase z = +37,2. Témoin négatif (clé par rune) : z = +0,4 et −1,3.
- Liber Primus, modèle en chaîne : z = +0,2 (mot), +1,3 (phrase), −0,1 (ligne). **Exclu.** (En additif, les z
  négatifs viennent de la rareté des doublets, comme dans le témoin négatif.)

## 20. Bibliothèque élargie — E20, E20b (négatif ; limite pour p54-55)

Test par regroupement sur 22 autres textes spirituels et philosophiques (Kybalion, Bhagavad-Gita, Dhammapada,
Upanishads, Épictète, Gibran, Thoreau, Whitman, Milton, Dante, Hesse, Spinoza, Kant…), 5,1 millions de décalages.
- **0 confirmé sur 49 candidats vérifiables** (fenêtre suivante).
- p54-55 (308 runes) ne se vérifie pas par la fenêtre suivante ; un test par moitiés « confirme » 9 candidats
  sur 13… mais aussi **5 sur 12 sur du bruit pur** (E20b) : il est biaisé par la sélection et ne vérifie rien.
  Sur une section aussi courte, un z de 6 à 7,4 est atteint par le bruit.

## 21. Déchiffrement réel de p54-55 aux alignements candidats — E22 (négatif, puissance modeste)

Au bon alignement, on estime les 29 décalages de groupe (montée sur l'IoC fusionné) puis la substitution
(injective, recuit simulé, modèle de trigrammes, frontières de mots connues).
- Témoins (clé connue, σ, τ aléatoires, 308 runes) : score −1,58 (fragments lisibles, pas un texte) ;
  surajustement sur un alignement aléatoire : −1,75 à −1,78.
- 13 candidats de p54-55 : −1,70 à −1,79, **tous dans la zone du bruit**. (Une première version du solveur, non
  injective, s'effondrait sur E, S, U : corrigée.)

## 22. Quel générateur de clé donne un doublet sur 151 ? — E23 (agent Opus)

58 générateurs « à la Cicada » : nombres premiers, φ(n), π(n), sommes de premiers, produits de valeurs
gématriques, Fibonacci, chiffres, octets réduits mod 29…
- Ils donnent tous un 0 avec probabilité ≈ 1/29 ou plus (φ(n) mod 29 ≈ 0,038 ; flux de la page 56 : 1/28),
  ou presque jamais. Réduire mod 29 ne descend pas sous 1/57.
- Seules des constructions **ad hoc** passent (événement de probabilité 1/151, ensemble de cardinal 1 + 28m,
  produits de j premiers parmi m choisis après coup). **Aucun générateur simple et naturel n'explique les doublets.**

## 23. Variantes d'alignement de la clé-livre — E24 (agent Opus ; négatif)

Sept livres prioritaires (Liber AL, Emerson, deux Blake, Mabinogion, Marc Aurèle, Tao Te King), sept façons de lire
la clé : espace compté comme symbole, livre à l'envers, une lettre sur 2 ou sur 3, clé bloquée sur les doublets,
acrostiche (première lettre de chaque mot), somme gématrique par mot ; redémarrage au décalage 0.
- 14 témoins positifs retrouvés au décalage exact (z = 8,6 à 15,6).
- Liber Primus : z max ≤ 7,3 (niveau du bruit) ; **0 sur 72 candidats vérifiables reproduit** (IoC 0,86 à 1,30 sur la
  fenêtre suivante, contre ≈ 1,7) ; le décalage 0 ne ressort jamais (z ≤ 3,2).

## 24. Clé-livre lue en lettres latines — E21 (négatif)

Les tests E17, E18 et E20 translittéraient la clé en runes. Ici, la clé est la suite des lettres latines A..Z du livre
(26 groupes, une lettre par rune chiffrée, sans fusion des digrammes), pour les 34 textes déjà réunis
(11,7 millions de lettres), modèles additif et chaîne.
- Témoins positifs (Liber AL au décalage 2 222, σ, τ aléatoires) : retrouvés au décalage exact, z = 11,3 et 13,0.
- Liber Primus : z max ≤ 7,4 ; **0 sur 87 candidats vérifiables reproduit** (IoC 0,81 à 1,21 sur la fenêtre suivante).

## 25. Le « Compass Cipher » (vidéo YouTube, 11/10/2025) — E26 (exclu en tant que tel)

Thèse : les symboles des illustrations du LP désignent des transformations fixes de la Gematria Primus
(atbash = rotation de 180° de la table ; albam = pliage, échange des deux moitiés ; achbi = pliage puis rotation)
suivies de décalages. Elle retrouve « atbash puis +3 » sur la page du koan, solution déjà connue ; l'auteur indique
lui-même que l'application directe aux sections non résolues « did not translate ».
**Proposition 3.** Toute composition de transformations fixes est une permutation de Z/29 appliquée à chaque rune ;
l'IoC est invariant par permutation. Les sections non résolues ont un IoC ≈ 1,00 (anglais ≈ 1,7) : aucune composition
ne peut produire de l'anglais. *Preuve.* Une permutation ne fait que renommer les classes : les effectifs, donc
Σ n_k(n_k − 1), sont inchangés. ∎
- Vérification : 232 compositions, IoC inchangé à 10⁻⁴ près dans les 9 sections, score de langue ≈ −2,2 (bruit) ;
  contrôle : le koan est reproduit exactement.
- Ces transformations ne peuvent donc intervenir qu'avec une clé variable ; elles sont alors absorbées par les
  substitutions inconnues σ, τ, auxquelles les tests E10 à E25 sont indifférents : **elles sont déjà couvertes**.

## 26. Vague d'attaques parallèles E30-E41 (12 agents + 12 sceptiques)

Douze pistes nouvelles, chacune avec témoin positif, puis relancée par un agent sceptique chargé de la réfuter
(synthèse complète : `resultats/e30_e41_synthese.txt`, vérifications : `resultats/*_verif.txt`). **Aucun signal validé.**
- **E30 ordre de lecture** (256 ordres) : seuls l'ordre naturel et son inverse portent le déficit de doublets, qui traverse
  les fins de ligne (4 doublets pour 18,4 attendus). Une transposition APRÈS la substitution est exclue (≥ 76 % des paires
  naturelles sont consécutives dans l'ordre de chiffrement) ; une transposition AVANT reste invisible par construction.
- **E31 flux pseudo-aléatoires** (≈ 8 700 flux : Mersenne Twister, PCG, MD5/SHA en chaîne ou compteur, graines Cicada) :
  z max 5,63 (bruit) ; témoins z = 17 à 238. p54-55 n'y est pas couverte.
- **E32 rétroaction à distance L ≤ 3 000** (et couples ≤ 200) : 83 490 tests, z max 4,12 ; témoins z = 40 à 190. Exclu.
- **E33 classifieur** (45 familles) : le LP est classé « chaîne avec doublets rares » ; ne distingue pas une clé-livre adverse.
- **E34 doublets** (157 tests) : 0 rejet (Holm, BH) ; puissance limitée à des effets ×3 ou plus.
- **E35 casser une clé-livre en chaîne sans σ, τ** : la méthode échoue sur son propre témoin aveugle jusqu'à 12 000 runes
  → négatif sur la méthode, pas sur l'hypothèse.
- **E36 crib ᛞᛄᚢ•ᛒᛖᛁ** : 38 textes et 10 clés f(position) incompatibles (édition exacte seulement).
- **E37 clés-livres hors Gutenberg** (89 textes : Crowley, Gibson, Évangile de Thomas, Kalevala…) : 0/60 reproduit.
- **E38 artefacts numériques du LP** (hachage de p56, tableau, mise en page) : z max 4,90, sous le seuil. Exclu.
- **E39 veille** : un écho à distance 5 à l'intérieur des mots (c_i = c_{i−5} : 104 contre 72,6 attendus, z = 3,7) tient
  une correction sur 11 distances (p = 0,006), mais il a été repéré a posteriori par la communauté : **à tester avec un
  protocole fixé d'avance**, pas à annoncer.
- **E40 chiffres en chaîne inversibles** : restent possibles des constructions ad hoc (K2/K9, K3b) ; τ identité ou aléatoire exclus.
- **E41 autres langues** : allemand, vieil anglais et gallois incompatibles (mots d'une rune) ; latin, français et anglais
  non départagés.

**Correction de méthode importante** (relevée indépendamment par trois sceptiques) : le test de clé-livre par regroupement
exige un alignement rune pour rune parfait. Avec 0,2 à 1 % d'insertions ou de suppressions, une autre édition du livre ou
une autre translittération, il échoue. **Les négatifs E17-E25, E37 et le balayage Gutenberg (E25) ne valent donc que pour
l'édition et la translittération exactes testées** ; ils sont plus étroits que ce que ce rapport annonçait.

## 27. Deuxième vague E43-E48 (6 agents + 6 sceptiques) — aucun signal

(Synthèse : `resultats/e43_e48_synthese.txt`.)
- **E43 détecteur de clé-livre tolérant** (fenêtres de 100 runes, dérive suivie par Viterbi, décision sur deux moitiés
  indépendantes) : retrouve une clé-livre avec 0,2 % d'insertions/suppressions (≈ 75 %) ou une autre translittération, là où
  le détecteur rigide d'E17 en rate 15 sur 16. Sur 5 livres prioritaires (Liber AL, Emerson, deux Blake, Mabinogion) et
  5 sections : 22 252 chemins, z max 4,46 (seuil 5,5). **Négatif**, à puissance moyenne ; presque aveugle sous 1 000 runes.
- **E44 ancre ᛞᛄᚢ•ᛒᛖᛁ** : 477 textes (25 M runes), clé repartant d'un point libre à chaque section : z max 5,18 contre ≈ 30
  attendu pour une vraie clé (édition exacte ; ≈ 5/8 avec 0,1 % d'erreurs). **Négatif.**
- **E45 écho intra-mot à distance 5**, protocole fixé d'avance : z = +3,76, p_adj = 0,011 pour un seuil de 0,01 (0,0077 avec
  une autre graine). Absent des pages résolues. **À la frontière : curiosité, pas un signal** (pas de données indépendantes).
- **E46 décidabilité de la clé-livre en chaîne** : la vraie solution est un maximum local strict, mais une clé uniforme aussi ;
  témoins en échec → **non tranché**.
- **E47 familles restantes et p54-55** : K3b déjà couverte par les tests (doublets = trous) ; variante « clé non consommée »
  négative sur 4 textes ; p54-55 reste presque aveugle. **Négatif.**
- **E48 latin et français** : chiffres historiques (E11), flux « page 56 » avec interruptions (E15), clés sans secret (E16)
  exclus aussi pour un clair latin ou français (27 témoins sur 27). **Négatif.**

## 28. Troisième vague et balayage tolérant — E49 à E52 (aucun signal)

- **E49 détecteur tolérant (E43) sur tout le corpus local** : 367 textes assez longs (Gutenberg déjà téléchargés,
  89 textes hors Gutenberg d'E37 dont Crowley, Gibson, Évangile de Thomas, Kalevala ; langues d'E41 ; Liber AL), 4 sections
  longues, translittérations LP et LATIN26 : z_AB max 4,88 (seuil 5,5 fixé d'avance par E43). **Aucun au-dessus du seuil.**
- **E50 l'écho à distance 5 et la transcription** : cinq transcriptions publiques (iddqd, Taiiwo, mortlach, pnotisdev,
  scream314) ont les mêmes runes que relikd à une près, et donnent la même statistique (z = +3,76). Elles descendent
  toutes du même original de 2014 : il n'existe pas de donnée vraiment indépendante en ligne. Une confusion de glyphes est
  peu probable (test D1 nul, avec témoin). L'excès semble plus fort aux fins de ligne, mais le sceptique montre que ce
  test est gonflé par l'excès global : **l'écho reste une curiosité à la frontière, sans explication**.
- **E51 clé-livre qui repart à chaque page** (11 livres) : z de −1,75 à +0,97 ; témoins z = 5,7 à 33,6. **Négatif.**
- **E52 clé-livre continue d'une section à l'autre** (5 livres prioritaires, 4 translittérations, 0,2 % d'erreurs,
  sauts aux frontières) : z_AB max 3,80, z_S max 4,19 ; une vraie clé donnerait z_S ≈ 15 à 50, **y compris sur p54-55**
  (≈ 18), enfin couverte. **Négatif.**
- **E53 détecteur continu (E52) sur tout le corpus local** : 188 textes, translittérations LP et LATIN26 ; z_AB max 4.74
  (seuil 5,5), z_S max 7.07 (seuil 6,0), z_S saut max 4.24 (seuil 6,5) ; 1 dépassement, qui est un artefact : z_S = 7,07 sur p0-2 pour un message signé de Cicada composé
  surtout d'hexadécimal (clé dégénérée à faible entropie, déjà écartée comme non textuelle par E44), avec z_AB = 2,47
  seulement sur les sections longues, donc sans alignement réel ; pic isolé parmi ≈ 186 000 valeurs. **Négatif, sections
  courtes comprises.**

## 29. Autoclé sur le clair en chaîne — E54 (négatif)

Hypothèse u_i = σ(p_i) + τ(p_{i−L}) (la clé est la lettre du clair L positions plus tôt) : u_i et u_{i+L} dépendent alors
de la même lettre, quelles que soient σ et τ. Protocole figé avant de voir le LP (χ² 28×28, nul par permutation
intra-section, max-T sur L = 1..3000). Témoins détectés à L = 1, 7, 50, 500 (z de 7 à 10) et 1 000 (de justesse).
Liber Primus : z max 3,90 à L = 60, p_maxT = 0,48, seuil 4,56 ; reproduit par le sceptique (réimplémentation : 3,96,
p = 0,41). **Autoclé pure à un seul lag exclue pour L ≲ 1 000** ; restent ouverts les lags ≳ 1 500, une autoclé diluée
à 50 % ou plus, et les combinaisons de plusieurs lags (invisibles pour un test sur des paires).

## 30. Détecteur continu sur 286 livres Gutenberg prioritaires — E55 (négatif)

Le détecteur continu tolérant d'E52 a été appliqué aux 300 premiers livres du classement d'E25 (286 téléchargés depuis
le miroir pglaf), avec les translittérations LP et LATIN26, soit 572 mesures. Les seuils sont repris d'E52 et E53.
z_S max 5,52 (seuil 6,0), avec z_AB = 3,68 seulement ; z_AB max 4,84 (seuil 5,5). **Aucun dépassement.** Une vraie clé
avec 0,2 % d'erreurs donnerait z_S ≈ 15 à 50. (`resultats/e55_resume.txt`)

## 31. Autres traductions et éditions hors Gutenberg — E57 (agent ; négatif)

Une autre traduction est une clé entièrement différente : les négatifs précédents ne la couvraient pas. 135 candidats
(132 téléchargés depuis terebess.hu et archive.org, poliment ; sacred-texts, hermetic.com et wikisource refusent),
130 analysés par le détecteur continu tolérant d'E52 (LP et LATIN26) : 61 traductions du Tao Te King (dont Crowley,
Waley, Feng & English, Mitchell, Lau, Mair, Bynner, Blakney), 19 textes zen (13 versions du Mumonkan, Blue Cliff Record,
Huang Po, sutras), Gita, Upanishads, Dhammapada, Zarathoustra, Marc Aurèle, éditions OCR de Crowley (Book of Lies 1913,
Book of the Law…), Évangile de Thomas (3 versions) et bibliothèque de Nag Hammadi, Corpus Hermeticum, Hénoch, Agrippa,
Barrett, Blake (Jerusalem), Whitman 1855, Sepher Yetzirah (3), Mabinogion (Ellis & Lloyd). z_AB max 4,60, z_S max 4,92 ;
**aucun dépassement**. Limites : éditions annotées (notes intercalées non tolérées), OCR anciens très bruités, traductions
sous droits absentes (Copenhaver, Easwaran, Mascaro…). (`resultats/e57_resume.txt`, `resultats/e57_manifeste.tsv`)

## 32. Notes insérées dans le texte-clé — E58 (témoin ; les négatifs tiennent)

122 des 286 livres d'E55 contiennent des notes, illustrations ou manchettes insérées en ligne ([Footnote …], jusqu'à 33 %
du texte). Un chiffreur qui tape la clé depuis un livre imprimé les aurait sautées. Témoin : clé du chiffreur = texte
nettoyé (0,2 % d'erreurs), 6 livres très annotés × 3 départs, détecteur E52 sur le texte nettoyé ou BRUT (comme dans
les balayages). Nettoyé : z_AB 10,5 à 13,3, z_S 29 à 50. Brut : z_AB tombe sous 5,5 dans 5 essais sur 18, mais **z_S
reste entre 14 et 49 dans les 18** (seuil 6,0). **Une vraie clé aurait donc été signalée dans tous les cas** : les
négatifs E53, E55, E56, E57 valent aussi pour les livres annotés. Leçon : un dépassement de z_S avec z_AB faible n'est
pas un artefact par principe ; c'est son ampleur qui tranche (E53 : 7,07 sur une clé hexadécimale dégénérée, contre ≥ 14
pour une vraie clé). (`resultats/e58_notes_inserees_temoin.txt`)

## 33. Lecture de deux projets publics de 2026, et une lacune : le modèle additif avec retirage — E59

Deux projets publics, consultés pour la bibliographie seulement (pas de code repris) : RETSAM3301/cicada3301
(registre des attaques exclues : générateurs de bibliothèques sur 2^32 graines, ≈ 200 textes en clé courante,
« pads » publics) et RiskAverseTech/cicada-ioc (licence MIT, pause au 01/11/2026 : 1,24 milliard de tests
pré-enregistrés, tous nuls). **Aucune page résolue en 2026.** Points utiles :
- leurs tests de clé-livre sont EXACTS (une différence d'édition de cinq runes fait passer la vraie clé sous leur
  seuil) : nos détecteurs tolérants (E43, E52, E53-E58) les complètent sans les doubler ;
- ils retrouvent nos curiosités : écho intra-mot à distance 5 (102 contre 71), plus un écho à distance 6 (relation
  affine, 77 contre 44), et une autocorrélation des écarts entre doublets successifs (r = +0,38, p ≈ 0,001) ;
- ils expliquent le déficit de doublets par un **retirage** : clé additive c = p + k, et si c_i = c_{i−1}, la clé est
  retirée environ 81 % du temps. Sur le chiffré, c'est indiscernable de notre modèle en chaîne (E3 : même classe).

**E59.** Avec une clé-livre, ce retirage fait sauter une lettre de clé ≈ 2,8 % du temps (en avant seulement). E10b
n'excluait la clé-livre additive que par le déficit de doublets, que le retirage reproduit. Témoin : notre score
de coïncidences, avec une dérive suivie par programmation dynamique, a une **puissance nulle** (z de −0,7 à +1,4).
Budget d'information : le signal local des coïncidences, sans σ, τ, vaut ≈ 300 nats sur le LP, et l'entropie des
positions de saut ≈ 1 700 nats ; le bruit l'emporte toujours. **Aucun détecteur à coïncidences (ni les nôtres, ni les
tests exacts publics) ne peut voir ce modèle.** L'information existe pourtant (≈ 6 800 nats si le profil lettre de
clé → loi de c était connu), mais il faudrait chercher conjointement le profil et l'alignement, ce sur quoi E35 a
échoué. **Hypothèse ouverte et hors de portée des balayages.** (`resultats/e59_additif_saut.txt`)

## 34. Les doublets marquent-ils une lettre rare de la clé ? — E60 (test nouveau, indépendant de σ, τ ; négatif)

Les écarts entre doublets successifs sont corrélés (r = +0,38, p = 0,0005 par permutation, ce qui reproduit le
résultat d'un projet public) : les longs écarts se suivent, par exemple 1 seul doublet sur les ≈ 1 100 runes des pages
41-45. Idée : si le doublet est l'« événement de clé » d'E3, le plus simple est « la lettre de clé vaut ℓ », pour une
lettre rare (≈ 0,66 %, entre ᛠ et ᛝ en anglais) : rune nulle insérée. Les lettres rares se groupent dans un texte, ce
qui expliquerait la corrélation. **Test direct** : les 86 positions de doublets doivent coïncider avec les occurrences
de ℓ dans le texte-clé (corrélation par FFT, tous décalages, toutes les lettres de fréquence 0,1 à 3 %, LP entier et
sections longues séparément). Témoins : 11/12 détectés (jusqu'à 0,5 % d'erreurs d'édition, p jusqu'à 10⁻²⁰⁰) ; bruit
0/6 ; environ 1 s par livre.
Premier passage sur le corpus local : 3 « dépassements » (Hénoch de Charles, Gita SBE, pg67792), tous sur la lettre X,
dans des zones de **chiffres romains** groupés, alignés sur la grappe de doublets des pages 27-32 : la loi de Poisson
à fréquence globale ne tient pas quand les deux suites sont en grappes. **Version 2** : l'attendu en chaque décalage
utilise la densité locale de ℓ dans la clé (±250 lettres) ; témoins inchangés, les trois artefacts retombent à
log10 p ≈ 0. Corpus local (480 textes, dont les 130 traductions d'E57) : **0 dépassement**, meilleur log10 p = −3,4
sur 2 342 mesures. Intégré au balayage E56 à partir du rang 700. (`resultats/e60_corpus_local.txt`)

## 35. Doublets = événement de la clé (bigramme, lettre doublée) — E61 ; pipeline unifié — E62 (négatif)

**Idée (généralise E60).** Si le chiffreur évite les doublets sauf quand la clé présente un événement particulier
(un bigramme donné, ou une lettre répétée), alors les 86 doublets du LP tombent aux positions de cet événement dans
la clé, à un décalage près, quels que soient σ et τ. E61 teste, pour chaque livre et chaque translittération, tous les
bigrammes de fréquence 0,1-3 % (≈ 230 événements), la lettre doublée (toutes lettres) et chaque lettre doublée
séparément, avec le nul d'E60 v2 (densité locale de l'événement, Poisson, Bonferroni sur les décalages ; seuils
log10 p < −12 en continu, ou deux sections longues < −9 cohérentes). Calcul exact creux (histogramme des différences
de positions) : 4 s par translittération au lieu d'une minute.
**Témoins** (`resultats/e61_temoin.txt`) : 8/8 vrais événements détectés, y compris avec 0,2 % d'erreurs d'édition
(log10 p de −17 à −113) ; bruit 0/4 (meilleur −2,5) ; Emerson contre le vrai LP : −1,5.
**Corpus local** (590 textes, `resultats/e61_corpus_local.txt`) : **0 dépassement**, meilleure valeur −4,2.
**E62.** Pour aller plus vite, chaque livre du catalogue est désormais téléchargé UNE fois et passe E52 (configuration
rapide : 20 chemins, 50 permutations, sans mode saut ; témoins 6/6, z_S 16-38, bruit 0/4, 1,6 × plus rapide), E60 et
E61, sur 4 cœurs (≈ 10 s par livre contre 18 s pour E56). Rangs 1460-3200 : 1740 livres, 0 candidat ; un seul
« à classer » (rang 2928, z_S 6,07 avec z_AB −1,18, profil des artefacts de tests multiples).
**Fin du balayage du catalogue prioritaire (rangs 3200-12861, E62)** : 0 candidat ; ≈ 20 « à classer », tous de profil
z_S 6,0-7,4 avec z_AB ≤ 2,23 (le plus proche, pg46176, retombe à 5,8-6,2 avec 400 permutations neuves). Avec E55
(rangs 0-300) et E56 (300-1460), **tout le catalogue d'E25 (12 861 livres) est passé au détecteur continu tolérant**,
et presque tout aussi à E60/E61 (`resultats/e62_pipeline.tsv`, `resultats/e56_gutenberg_flux.tsv`).
Accélération à résultats identiques (vérifiée sur deux livres × deux translittérations) : dans `window_scores`, le
terme B ne dépend que de la largeur de fenêtre et de la position, il est calculé une fois par largeur (5 × plus
rapide) ; l'affinage utilise `bincount` au lieu de `add.at`. Depuis le rang 3200, E60 passe aussi sur les
translittérations TH_NG et SANS_DIGR.
Les rangs 300-1460, balayés avant E61, ont été rattrapés avec `E62_TESTS=E61` : 1157 livres, 0 candidat, meilleur
log10 p = −4,3 (`resultats/e61_gutenberg.tsv`).
**Vérification E56, rang 1442** (Daniel, Bible King James, LATIN26, z_AB 5,98) : 5,1 avec 2 000 permutations neuves,
z_S ≤ 1,4 sur le même chemin alors que toute vraie clé témoin donne z_S ≥ 16 → artefact
(`resultats/e56_verif_depassements.txt`).

## 36. Catalogue Gutenberg étendu (E63), archive.org thématique (E65), autoclé à long lag (E66)

- **E63** : même pipeline (E52 rapide + E60 + E61) sur les livres anglais de Gutenberg hors catalogue E25 (49 152 livres,
  par numéro croissant). **Terminé : 49 152 livres, 0 candidat retenu.** 146 téléchargements ont échoué (dont l'intégrale
  de Mark Twain, pg3200, 16 Mo, dont les livres sont testés un par un) et 1 453 textes sont trop courts pour servir de clé.
  Deux lignes ont franchi le seuil « CANDIDAT » (z_AB ≥ 5,5) : pg38569 *Fifty-One Years of Victorian Life* (5,51) et
  pg54980 *The Country of Sir Walter Scott* (5,58). Avec 400 nouvelles permutations, elles retombent à 4,7-5,1, et aucune
  section ne répond sur leur chemin (z_S ≤ 1,3). Ce sont des artefacts du mode rapide.
  Une trentaine de cas « à classer » ont un z_S de 6,0 à 8,2. Les plus hauts ont été recalculés : pg10345 (7,70 → 6,05),
  pg41632 (8,17 → 6,1), pg67971 (8,15 → 6,3), pg23916, pg43795, pg53478. Ce sont tous des artefacts : leur z_AB vaut au plus 0,6
  sur leur propre chemin, alors qu'une vraie clé donne z_S ≥ 16. Détails dans e56_verif_depassements.txt.
  Le catalogue E25 est clos : Meredith et Ebers (≈ 14,6 M caractères chacun) ont été testés en morceaux de 1,5 M. 17 livres
  n'ont pas de version texte sur Gutenberg.
- **E64** : réécriture d'E60/E61 pour aller plus vite. Les sorties étaient identiques, mais le calcul était 8 à 15 fois
  plus lent. Abandonnée.
- **E65** : 8 072 documents OCR anglais d'archive.org, sur 43 sujets proches de Cicada (occultisme, gnose, kabbale,
  hermétisme, Thelema, bouddhisme zen, taoïsme, mythologies, runes, chiffres, Blake, Emerson, Nietzsche…). Les plus
  téléchargés passent en premier.
  Le nettoyage OCR retire les numéros de page et les titres courants, et recolle les mots coupés.
  Les sites protégés contre les robots, ou dont le robots.txt l'interdit, sont exclus : Gutenberg Australia, la recherche
  de Faded Page.
  **Terminé : 0 candidat.** Le catalogue a été parcouru en entier (8 068 entrées), mais 2 205 téléchargements avaient
  échoué, dont *The Book of the Sacred Magic of Abra-Melin*. Ils ont été repris un par un (`e65_archive_thematique reprise`).
  Le lien /download/ renvoyait parfois vers un miroir en panne (erreur 500), contourné par les serveurs « workable »
  indiqués dans les métadonnées.
  Classement des 2 205 échecs : 1 965 exemplaires en prêt restreint (non téléchargeables, laissés de côté), 69 sans texte,
  12 trop gros (> 15 Mo), **159 récupérés puis analysés : 0 candidat** (Abra-Melin : z_AB 1,33, z_S 4,13).
  Au total, environ 6 000 textes thématiques ont été réellement testés.
  Les dépassements isolés ont été recalculés avec de nouvelles permutations. Ce sont tous des artefacts, détaillés dans
  e56_verif_depassements.txt : Enochian (z_AB 5,35), Regardie (5,32), Synesius (5,36), z_S de 6,5 à 7,75 (SPR,
  Debatable Land, Ghat Ramayan, History of the Supernatural, poèmes arthuriens…). Aucun ne dépasse 3 sur son propre
  chemin, alors qu'une vraie clé donne z_S ≥ 16.
- **E66** : protocole d'E54, mais avec des paires qui traversent les sections (clé continue) et L = 1..10 000.
  **Résultat non concluant** : les témoins positifs sont manqués (L = 1 500 : p_maxT 0,80 ; 3 000 : 0,066 ; 6 000 et 9 000 :
  manqués), et le Liber Primus ne montre aucun signal (z max 4,35, p_maxT 0,28).
  Le χ² sur 784 cases des paires (u_i, u_{i+L}) n'a pas la puissance voulue. La dépendance par une seule lettre du clair est
  noyée par l'autre lettre qui entre dans chaque incrément, et la correction sur 20 000 tests relève le seuil à ≈ 4,5.
  L'autoclé à long lag **reste donc ouverte** : elle est indétectable par des statistiques de paires.

## 37. Clé-texte dans une autre langue que l'anglais — E67 (négatif)

Le clair est en anglais, mais rien n'oblige la clé à l'être. Cicada aime le latin, et le Mabinogion vient du gallois.
E63 ne retenait que les livres Gutenberg marqués exactement « en ». E67 passe **les 15 941 livres Gutenberg dans
d'autres langues** au même pipeline (E52 rapide + E60 + E61, translittérations LP et LATIN26). L'ordre va du plus proche
de Cicada au plus lointain :
- latin (101), bilingues anglais-latin et français-latin, gallois (12), islandais (7), irlandais (6), grec (216) ;
- puis allemand (2 451), français (4 221), néerlandais, italien, espagnol, portugais, langues scandinaves, espéranto,
  catalan, finnois (3 698), hongrois…
Préparation des textes : les accents sont retirés (é → E) plutôt que les lettres supprimées, car une lettre perdue décale
la clé. Les ligatures et lettres nordiques sont développées (æ → AE, þ → TH, ð → D, ß → SS) et le grec est romanisé lettre
à lettre.
- **0 candidat.** 46 téléchargements ont échoué ; 246 textes sont trop courts pour servir de clé.
- Les dépassements isolés ont été recalculés avec 400 nouvelles permutations. Ce sont tous des artefacts, avec un z_AB
  négatif sur leur propre chemin : grec pg34133 (z_S 7,24, sur p54-55), italiens pg60569 et pg62302 (z_S 7,1 et 7,6),
  espagnol pg47650 (z_S 6,7). Détails dans e56_verif_depassements.txt.
- Comme en E63, la limite reste l'édition : la clé doit être ce texte-là, à moins de ≈ 1 % d'écart.

## 38. Les octets des fichiers du Liber Primus comme clé — E68 (négatif)

Idée : Cicada cache souvent des données dans ses fichiers. La clé pourrait donc être lue dans les octets d'une image du
livre plutôt que dans un texte. E68 prend les 80 images de la transcription de relikd (73 pages JPG et 7 images annexes),
et pour chacune deux flux de clé : les octets réduits mod 29, et les chiffres hexadécimaux (demi-octets).
- Modèles : x = runes de la section, ou différences c_i − c_{i−1} (chaîne) ; clair = x − k, k − x ou x + k (mod 29).
- Statistique : log-vraisemblance unigramme anglaise des 400 premières runes déchiffrées, calculée pour **tous** les
  décalages du fichier à la fois par FFT (une corrélation par valeur de clé).
- Témoins : un clair résolu chiffré avec un flux d'image à un décalage au hasard ressort à **z = 13,1**, au bon décalage,
  en additif comme en chaîne. Des octets mélangés donnent au plus 4,8.
- **Résultat : 8 640 maxima, z max 5,87** (moyenne 4,5) : du bruit. Aucun fichier ne donne la clé de cette façon.
- Limites : les images de la transcription ne sont peut-être pas les fichiers d'origine octet pour octet ; le MP3 « 761 »
  n'est pas disponible ici ; une substitution inconnue entre octet et rune ne serait pas vue par ce test unigramme direct.

## 39. Clé courte répétée en boucle, période 2 000 < P ≤ 12 000 — E70 (négatif)

E12 s'arrêtait à P = 2 000. Un poème ou un texte court lu en boucle (les 1 453 textes « trop courts » d'E63 en sont)
donne une période de quelques milliers de runes. À distance P, la lettre de clé est la même, donc en chaîne
u_i = u_{i+P} exactement quand les deux lettres du clair sont égales, quels que soient σ, τ et le texte.
- Témoins (faux LP en chaîne, clé bouclée) : z = 15,5 (P = 3 000), 9,0 (6 000), 10,4 (9 000), 5,8 (11 000), chaque
  fois au vrai P. Bruit : z max 3,8 à 4,2 en chaîne.
- **Liber Primus : z max 3,82 (P = 7 550)**, comme le bruit. Aucune clé bouclée jusqu'à P ≈ 11 000, clé continue d'une
  section à l'autre.
- En additif, z max 4,18 (P = 6 002), également du niveau du bruit ; ce modèle est de toute façon exclu par les doublets.

## 40. Le détecteur voit-il la clé dans une autre édition du même texte ? — E69 (témoins)

Les exclusions de clés-textes supposent que Cicada a utilisé une édition proche de la nôtre. E69 le mesure : faux LP
en chaîne dont la clé est le texte **transformé** (l'édition supposée de Cicada), détecteur E52 rapide (celui des
balayages E62/E63/E67) appliqué au texte **d'origine**. Trois textes (pg10 Bible KJV, pg131, pg2944), 11
transformations, 2 tirages chacune ; « détecté » = critère candidat d'E56 (un vrai clé donne z_S ≈ 30 à 55).

| Transformation | Écart (lettres) | Détectés | z_S typique |
|---|---|---|---|
| aucune (témoin) | 0 % | 6/6 | 38 – 48 |
| orthographe américaine | 0,1 % | 6/6 | 38 – 51 |
| archaïsmes modernisés (thou → you, -eth → -s…) | 0,3 – 1,7 % | 6/6 | 36 – 51 |
| abréviations développées (Mr. → Mister, & → and…) | 0 – 0,1 % | 6/6 | 36 – 57 |
| 0,5 / 1 / 2 % des mots remplacés | 0,4 – 1,9 % | 18/18 | 28 – 50 |
| 1 / 2 % des mots omis | 1,0 – 2,2 % | 12/12 | 11 – 44 |
| 5 % des mots remplacés | 3,9 – 4,4 % | 5/6 | 5 – 33 |
| nombres écrits en lettres | 0 % (pg2944), 4,6 % (pg131), **11,7 % (KJV)** | 4/6 | **3,4 – 4,0 pour la KJV** |

- Les différences **diffuses** d'édition (orthographe, modernisation, mots changés ou omis jusqu'à ≈ 2 %) ne cachent
  pas la clé : la puissance reste de 100 %. Elle commence à baisser vers 4 – 5 % de mots changés (5/6).
- Ce que le détecteur **rate** : une différence **dense et structurelle**, ici les numéros de versets de la KJV écrits
  en lettres (11,7 % de lettres en plus, réparties partout). Nos balayages retirent les chiffres ; une édition de Cicada
  qui aurait ses nombres en toutes lettres (ou l'inverse : nos chiffres romains, ses chiffres arabes) échapperait.
- Cela nuance la limite du Bilan : la « puissance 50 % à 1 % » concernait des lettres isolées insérées ou supprimées
  au hasard ; des variantes d'édition réalistes, au niveau des mots, sont tolérées bien au-delà.
- Suite directe : E71 rebalaye le corpus prioritaire avec ces deux variantes structurelles.

## 41. Corpus prioritaire rebalayé avec les nombres en lettres — E71 (négatif)

Suite d'E69 : le corpus local prioritaire (1 017 fichiers : textes religieux, ésotériques, liés à Cicada, traductions
hors Gutenberg) est rebalayé avec deux variantes structurelles, pour chaque texte que la variante change de plus de 2 %.
Détecteur et critère identiques à E62/E63, translittérations LP et LATIN26 ; clés énormes découpées comme en E62.
- **Nombres écrits en lettres** : 277 textes concernés (versets numérotés : Évangile de Thomas, Dhammapada, Tao Te
  King, Gita, Enoch, Upanishads, Liber 777, Marc Aurèle…). **0 candidat** ; z_S max 5,94 (pg38590), z_AB max 4,66,
  le niveau du bruit (un vrai clé : z_S ≈ 30 à 55).
- **Chiffres romains retirés** : aucun texte n'est changé de plus de 1,4 % (Liber 777, index OTO). Cet écart est déjà
  toléré (E69) : pas de rebalayage nécessaire.
- Le trou identifié par E69 est donc fermé pour le corpus prioritaire. Il reste ouvert pour les ≈ 83 000 textes des
  balayages de masse, mais il ne concerne que les textes pleins de nombres, surtout des ouvrages religieux à versets,
  déjà presque tous dans le corpus prioritaire.

## 42. Clé-texte additive avec retirage, combinaison de Cicada — E72 (négatif sur le corpus prioritaire)

E59 jugeait ce modèle hors de portée (c = p + k, la clé est retirée quand c_i = c_{i−1}, ce qui reproduit le déficit de
doublets), mais seulement parce que la combinaison (σ, τ) était supposée inconnue. Si Cicada combine comme dans les
pages résolues (Gematria Primus, addition ou soustraction mod 29, avec ou sans Atbash), le clair se calcule directement
pour un alignement donné, et chaque lettre bien alignée rapporte ≈ 0,3 nat de vraisemblance anglaise.
- Détecteur : fenêtres de 48 runes dans l'ordre du livre, score unigramme pour chaque décalage de la clé, programmation
  dynamique sur les fenêtres (avance de 0 à 6 lettres par fenêtre pour les retirages, recul de 1-2 pour les différences
  d'édition, saut libre aux frontières de section). 6 combinaisons : c−k, k−c, c+k et leurs versions Atbash.
- Témoins (faux LP avec retirage à 81 %, 81 à 93 doublets comme le LP) : vraie clé **+1 764** et **+1 832** ; même faux
  avec une mauvaise clé −3 339 à −4 700 ; édition de Cicada différente : 2 % de mots remplacés **+849**, 2 % omis
  **+914**, archaïsmes modernisés **+1 819**. Liber Primus avec pg2944 ou pg10 : −4 170 à −4 270.
- **Corpus local prioritaire : 560 textes × 2 translittérations × 6 combinaisons, meilleur score −3 888**, du niveau du
  bruit, à plus de 4 700 nats de la vraie clé la plus faible. (`resultats/e72_additif_retirage.tsv`)
- La piste 4 du Bilan est donc fermée pour ces textes **avec la combinaison de Cicada** ; avec une combinaison
  arbitraire (σ, τ), elle reste hors de portée (E59). Extension en cours au catalogue Gutenberg prioritaire.

## Bilan (état au 02/01/2027, après 72 expériences)

**En une phrase.** Aucune page n'a été déchiffrée. Le travail a établi, avec des contrôles, comment le chiffre se
comporte, et il a exclu une très grande partie des clés-textes accessibles en ligne.

**Ce qui est établi.**
- Les 12 956 runes non résolues (9 sections) se comportent comme un **masque jetable** : runes uniformes (IoC 1,00),
  aucune période jusqu'à 2 000, aucune dépendance aux mots, aux lignes, ni aux m ≤ 3 runes précédentes.
- Une seule anomalie, forte et homogène : **trop peu de doublets** (86 au lieu de 447, environ 1 sur 151 de ce qu'on
  attend), indépendamment du clair et de la place dans le mot (E1-E3, E34).
- Cela impose une clé qui **dépend du chiffré**. Le modèle « en chaîne » c_i = c_{i−1} + s_i, où un doublet est une
  position interdite, est le seul des modèles testés qui reproduit toute l'empreinte (E33). Le modèle additif simple est
  exclu par les doublets.
- Les pages résolues sont reproduites rune pour rune (`verifier_pages_resolues.py`). Le banc d'essai `lp/banc.py` juge
  toute hypothèse : modèle de trigrammes, test ᛞᛄᚢ•ᛒᛖᛁ, et **sommes de phrases premières** (z = 8,7 dans le clair
  connu, un critère de validation indépendant).

**Ce qui est exclu** (chaque fois avec un témoin positif, puis une vérification des dépassements) :
- les chiffres historiques de Cicada (206 variantes, flux « page 56 » avec interruptions), en anglais, latin et français ;
- 27 familles de clés mathématiques, ≈ 8 700 flux pseudo-aléatoires et hachages (MT, PCG, MD5/SHA, graines Cicada) ;
- les clés périodiques ≤ 2 000 (E12), et les clés courtes bouclées jusqu'à P ≈ 11 000 (E70) ; l'auto-synchronisation m ≤ 3, la rétroaction à distance L ≤ 3 000 ;
- le saut de clé, la « lettre fantôme », une clé qui redémarre (mot, phrase, ligne, page, chapitre) ;
- une transposition **après** chiffrement ; l'autoclé sur le clair à un seul lag L ≲ 1 000 (E54) ;
- les artefacts numériques du livre (hachage de p56, tableau, mise en page : E38) et les **octets des 80 images** de la
  transcription (E68) ;
- les **clés-textes**, avec le détecteur continu tolérant E52 complété par E60/E61, translittérations runique et latine,
  en édition proche de celle testée :

  | Corpus | Textes testés | Candidats après vérification |
  |---|---|---|
  | Gutenberg, catalogue prioritaire (E56/E62) | 12 861 | 0 |
  | Gutenberg, reste du catalogue anglais (E63) | 49 152 | 0 |
  | Gutenberg, autres langues (E67) | 15 941 | 0 |
  | archive.org thématique (E65) | ≈ 6 000 + 159 repris | 0 |
  | Corpus local et traductions hors Gutenberg (E53, E57) | 318 | 0 |

  Au total, **environ 84 000 textes**, dont le Liber AL, Crowley, Blake, Emerson, le Mabinogion, Gibson, l'Évangile de
  Thomas, le Kalevala, le Tao Te King et la plupart des textes religieux et ésotériques du domaine public.

**Limite à garder en tête.** Ces exclusions ne valent que pour une édition proche de celle testée et pour les
translittérations essayées (§26). E69 a mesuré cette proximité : les variantes diffuses réalistes (orthographe,
modernisation, jusqu'à ≈ 2 % de mots changés ou omis) sont toujours détectées ; à 5 % de mots changés, 5 fois sur 6 ;
en revanche, 1 % de lettres isolées changées au hasard fait tomber la puissance à 50 %, et une différence dense et
structurelle (nombres écrits en lettres dans la KJV, 11,7 %) cache la clé (E69). Cette variante a été rebalayée sur
le corpus prioritaire, sans candidat (E71).

**Ce qui reste ouvert.**
1. Une clé-texte **dans une édition différente** (> 1 % d'écart), ou un texte **absent d'Internet** (livre papier, texte
   écrit par Cicada). C'est l'hypothèse naturelle restante ; on ne peut pas casser la clé sans le texte (E35, E46).
2. Une clé pseudo-aléatoire inconnue. Elle est indéchiffrable sans la graine.
3. Les autoclés à lag ≳ 1 500, diluées, ou à plusieurs lags : indétectables par des statistiques de paires (E66).
4. Une clé-texte **additive avec retirage sur collision** (E59) : indétectable avec une combinaison arbitraire. Avec la
   combinaison de Cicada, E72 la détecte très nettement, et l'exclut pour le corpus prioritaire (560 textes).
5. Deux curiosités sans explication :
   - la paire de mots **ᛞᛄᚢ•ᛒᛖᛁ** répétée (p < 0,0005), la meilleure piste de crib ;
   - l'**écho intra-mot à distance 5** (z = 3,76, p_adj = 0,011 pour un seuil de 0,01), identique dans les cinq
     transcriptions publiques, qui descendent toutes du même original.

**Pistes pour la suite.**
- Les fichiers d'origine de Cicada (images d'origine octet pour octet, MP3 « 761 ») si une copie fiable est disponible ;
  E68 se relance tel quel sur n'importe quel fichier.
- Obtenir une **transcription vraiment indépendante** depuis les images d'origine, pour trancher l'écho à distance 5.
- Les éditions papier ou rares des textes de Cicada, si quelqu'un peut les fournir en texte.
- Garder le banc `lp/banc.py` comme juge de toute nouvelle idée. Une vraie solution doit passer les sommes premières.
