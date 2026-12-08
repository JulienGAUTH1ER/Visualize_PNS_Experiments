# Prompt : « Axis scaling » entre sujets, interface plus lisible, suppression de « Axis relations »

**Mode d'emploi.** Copier tout ce qui suit la ligne dans une nouvelle session Claude, et joindre le dernier zip du projet
(`pns_glm_scaling.zip` ou plus récent). Ce prompt **remplace** `PROMPT_scaling.md` et `PROMPT_axis_relations.md`.

---

## 1. Façon de travailler

- **Langue :**
  - parle-moi en **français** ;
  - le code, les commentaires, les libellés de l'interface, le texte des figures et le README restent en **anglais**.
- **Étape par étape (section 9) :** à la fin de chaque étape, montre ce qui a été fait (tableaux, figures, sortie des tests), explique tes choix et leurs limites, puis **arrête-toi et attends mon accord**. Ne jamais enchaîner deux étapes dans le même tour.
- **Choix ouverts :** si un choix n'est pas tranché ici, propose une valeur par défaut en disant pourquoi, mais attends ma réponse avant de la coder.
- **Ne jamais inventer de chiffres.** Quand les données manquent (axe non mesuré, τ absent, session sans stimulation), dis-le et signale-le dans les tableaux.
- **Configuration :** tout réglage va dans `config.yaml`. Le code doit continuer à marcher quand j'ajoute des sujets, des axes ou des temps de montée, sans modification du code.
- **Tests :** lance toute la suite de tests à la fin de chaque étape (`python -m unittest discover -s tests -t . -v`).
- **Environnement :** Windows, Anaconda, environnement `pns_glm`. Si tu ne peux pas lancer Dash/Plotly ou ouvrir l'interface dans un navigateur, dis clairement ce que tu n'as pas pu vérifier.

## 2. Le projet en bref

Le package Python `pns_glm/` traite des mesures de stimulation nerveuse périphérique (PNS), impulsion par impulsion, faites sur un système de gradients d'IRM :
- chaque **session** est un sujet, un axe de gradient et un temps de montée τ ;
- chaque **impulsion** a une amplitude G (en mT/m) et une réponse stimulé oui/non.

Ce qui existe déjà et reste :
- **Seuil individuel :** `subject_curves.py` calcule le seuil individuel **G50** pour chaque sujet × axe × τ (`outputs/subject_tau_curves.csv`), avec un statut :
  - `ok` ;
  - `separated` : le seuil est seulement encadré entre le plus haut « non » et le plus bas « oui » ;
  - `no_stimulation` ;
  - …
- **Droites de seuil :** `models/` et `lines.py` donnent les droites G50(τ) de la population et de chaque sujet.
- **Le reste :** `plots.py`, `hardware.py`, `synthetic.py`, `validation.py`, `cli.py` et l'interface `gui/` (`state.py`, `figures.py`, `app.py`).
- **Noms des axes :** X, Y, Z (axes simples) et X+Y, X+Z, Y+Z, X-Y, X+Y+Z… (axes combinés). G est toujours l'amplitude de la **norme** du vecteur gradient.

Données disponibles aujourd'hui : 2 sujets, 2 à 3 temps de montée par axe, avec des mesures sur X, Y, Z, X+Y, X+Z et Y+Z.

## 3. Ce que je veux changer (résumé)

1. **Nouvelle méthode pour « Axis scaling » : la prédiction entre sujets** (section 4). Elle **remplace** la méthode actuelle, qui comparait un sujet à lui-même.
2. **Lisibilité** : moins de notations, des noms en clair partout (section 5).
3. **Interface : la colonne de gauche change avec l'onglet** (section 6).
4. **Le bootstrap ne sert qu'à estimer l'incertitude** (section 7).
5. **Supprimer complètement la partie « Axis relations »** (section 8).

## 4. Nouvelle méthode : prédire un sujet à partir d'un sujet de référence

**Idée.** On choisit un **sujet de référence**, mesuré sur tous les axes. Pour un autre sujet, appelé **sujet cible**, on regarde de combien ses seuils diffèrent de ceux de la référence sur les axes simples X, Y et Z. On utilise ensuite ces écarts pour prédire ses seuils sur un axe combiné à partir des mesures de la référence sur ce même axe combiné. On compare enfin la prédiction à la mesure réelle de la cible.

C'est la méthode 2 du PowerPoint « Scaling approach to fix MRG inaccuracy » (A. Poure, 2026-04-15) : les deux modèles de corps (H/F) y sont remplacés par deux sujets.

### 4.1 Facteur d'échelle d'un axe simple

Pour un axe simple (X, Y ou Z), le **facteur d'échelle** de la cible par rapport à la référence est le rapport typique de leurs seuils au même τ :

> facteur_X = seuil de la cible sur X ÷ seuil de la référence sur X

- **Plusieurs τ en commun :** on prend la moyenne géométrique des rapports. C'est l'estimation au sens des moindres carrés en log, cohérente avec une erreur en log.
- **Lecture :** un facteur de 1,20 veut dire que la cible a besoin d'un gradient 20 % plus fort que la référence pour être stimulée.
- **Contrôle :** montre aussi le rapport à chaque τ, pour voir s'il est constant. S'il change avec τ, les deux sujets n'ont pas la même chronaxie, et une simple mise à l'échelle n'est qu'une approximation.

### 4.2 Prédiction d'un axe combiné

Pour un axe combiné, par exemple X+Y :

> seuil prédit de la cible sur X+Y (à τ) = facteur combiné × seuil de la référence sur X+Y (au même τ)

Le **facteur combiné** est construit uniquement à partir des facteurs des axes simples qui le composent. **Aucune mesure combinée de la cible n'est utilisée pour la prédiction.** Règles à comparer, avec des noms en clair :

| Règle (nom affiché) | Facteur combiné pour X+Y |
|---|---|
| No scaling | 1 (la cible est supposée identique à la référence) |
| Factor of X | facteur_X |
| Factor of Y | facteur_Y |
| Geometric mean of the factors | √(facteur_X × facteur_Y) |
| Arithmetic mean of the factors | (facteur_X + facteur_Y) / 2 |
| Smallest factor / Largest factor | min / max des deux |
| Best single axis, learned on the other pairs | la composante (X ou Y) qui a le mieux marché sur les **autres** paires référence–cible ; jamais choisie sur la cible elle-même |

- **Trois composantes (X+Y+Z) :** même principe.
- **Repère de comparaison (« Observed combined factor ») :** à titre d'information seulement, calcule aussi le facteur mesuré directement sur l'axe combiné, c'est-à-dire seuil combiné de la cible ÷ seuil combiné de la référence. C'est la meilleure valeur qu'une règle pourrait atteindre. **Ce n'est pas une règle de prédiction.**

### 4.3 Données utilisées

- **Seuils :** les G50 individuels de `subject_tau_curves`, comparés au même τ. Les sessions `separated` sont utilisées par défaut, avec le **milieu de l'encadrement** [plus haut « non », plus bas « oui »] ; c'est une option dans `config.yaml`. Les sessions sans stimulation sont exclues et listées.
- **τ manquant :** si la référence n'est pas mesurée au τ voulu, interpole sur sa propre courbe entre ses τ voisins. Ne jamais extrapoler. Les valeurs interpolées sont signalées.
- **Erreur :** une **erreur en log**, affichée comme une **erreur relative en %**. Explique-la une fois en clair dans l'interface et le README. Exemple : « 10 % » veut dire que la prédiction est en moyenne à 10 % de la mesure.

### 4.4 Choix de la référence et validation

- **Référence :** elle se choisit dans `config.yaml` (`scaling.reference`) et dans l'interface.
- **Mode « chaque sujet comme référence à tour de rôle » :** toutes les paires (référence, cible) sont évaluées. C'est la seule façon d'avoir assez de cas avec peu de sujets.
- **Questions auxquelles les résultats doivent répondre :**
  1. Pour chaque cible, quels sont les facteurs X, Y et Z par rapport à la référence, et sont-ils constants avec τ ?
  2. Pour chaque axe combiné, quelle règle prédit le mieux, et de combien elle bat « No scaling » ?
  3. Est-ce la **même règle** pour tous les axes combinés et toutes les paires de sujets ? Par exemple : « X+Y se prédit toujours avec le facteur de Y ».
  4. Le résultat dépend-il du choix de la référence ?
- **Recommandation :** à la fin, donne une recommandation claire et argumentée, avec ses limites.

## 5. Lisibilité (règle générale)

Retour sur la version précédente : on se perdait dans les notations (`free_*`, `scaled_*`, `factor_root_*`, α, LOO, LOSO…).

- **Noms en clair :** utilise des noms en clair dans l'interface, les tableaux exportés, les figures et le README. Par exemple « Scale factor X (target / reference) », « Rule », « Prediction error (%) ». Les noms courts restent possibles dans le code.
- **Une seule notation pour le facteur :** « facteur d'échelle » en français, « scale factor » en anglais. Pas de α, pas d'indice.
- **Pas de règles équivalentes en double :** pas de candidats qui ne diffèrent que par une constante.
- **Tableaux courts :** peu de colonnes, triées par la règle la plus utile. Les détails vont dans les fichiers CSV, pas à l'écran.
- **Figures avec titre et légende complets :** pas d'abréviation sans explication.
- **Glossaire :** un glossaire de 5 à 6 lignes en haut de l'onglet et de la section README (référence, cible, facteur d'échelle, règle, erreur de prédiction, intervalle bootstrap).

## 6. Interface : colonne de gauche propre à chaque onglet

Aujourd'hui, la colonne de gauche montre tous les réglages de tous les onglets. Je veux que **son contenu change quand on change d'onglet** :

- **Réglages communs**, visibles partout : filtres de sujets, de sexe et d'âge, et le nombre de réplicats bootstrap.
- **Onglets des droites de seuil** (Threshold line, Subjects, Model & data) : seulement leurs réglages, c'est-à-dire axe, covariables, modèle, valeurs des covariables et options d'affichage.
- **Onglet Axis scaling**, seulement :
  - le sujet de référence (ou « each subject in turn ») ;
  - le sujet cible à afficher ;
  - les axes combinés ;
  - la ou les règles à tracer ;
  - les options de données (sessions `separated`, interpolation) ;
  - le bouton « Compute uncertainty (bootstrap) ».
- **Masquage :** les réglages masqués **gardent leur valeur** quand on revient sur l'onglet (les masquer, ne pas les détruire).

## 7. Bootstrap : uniquement pour l'incertitude

- **Il n'ajoute que des intervalles :** le bootstrap ne sert qu'à calculer des **intervalles de confiance** (facteurs d'échelle, prédictions, erreurs, paramètres des droites).
- **Il ne change rien d'autre :** les valeurs principales (facteurs, prédictions, classement des règles, droites) sont **toujours** calculées sans bootstrap et restent **identiques** avant et après. Le bootstrap ne doit jamais remplacer une valeur, changer un classement ou choisir une règle.
- **Vérification sur tout le projet :** applique la même règle partout, y compris au bootstrap des droites de population. Ajoute un test qui vérifie que les valeurs principales sont identiques avant et après le bootstrap.
- **Ce qui est rééchantillonné :** pour Axis scaling, ce sont les **mesures** (incertitude de chaque G50 : intervalle du profil pour `ok`, uniforme dans l'encadrement pour `separated`). Si tu proposes autre chose, demande-moi.

## 8. Supprimer « Axis relations »

Supprimer :
- le module `axis_relations.py` ;
- les commandes `axis-relations` et `validate-relations` ;
- l'onglet « Axis relations » et son bloc dans l'interface ;
- son cache et ses exports dans `gui/state.py` ;
- ses figures dans `gui/figures.py` et `plots.py` ;
- `validate_relations` dans `validation.py` ;
- `tests/test_axis_relations.py` et `TestGuiRelations` ;
- la section 10 du README ;
- `PROMPT_axis_relations.md` ;
- les sorties `axis_relation_*` et `validation_relations_*`.

**Attention aux dépendances.** `scaling.py` utilise aujourd'hui `components`, `axis_vector` et `build_observations` (avec l'interpolation) d'`axis_relations`, et `synthetic.py` (`simulate_geometry`) utilise `axis_vector`, `components` et `predict`. Déplace ce qui est encore utile dans un petit module neutre (par exemple `axes.py` ou `geometry.py`) **avant** de supprimer. Ensuite, aucun import cassé et tous les tests restants passent.

**L'ancienne méthode d'Axis scaling** (sujet comparé à lui-même) est elle aussi retirée : ses fonctions, ses sorties, ses figures et ses tests. Garde seulement ce qui sert à la nouvelle méthode.

## 9. Étapes (une à la fois, dans cet ordre ; s'arrêter après chacune)

**Étape 0 : lecture et plan (pas de code).**
1. Lis README, `config.yaml`, `scaling.py`, `axis_relations.py`, `subject_curves.py`, `gui/` et les tests.
2. Reformule la méthode de la section 4 avec tes mots, sur un exemple chiffré **fictif et annoncé comme tel**.
3. Donne l'inventaire des données réelles : pour chaque sujet, les axes × τ × statut, et pour chaque paire (référence, cible) et chaque axe combiné, les τ utilisables avec et sans interpolation.
4. Liste ce qui sera supprimé, déplacé et créé (noms de fichiers, de fonctions et de colonnes).
5. Pose-moi les questions de la section 10. **Stop.**

**Étape 1 : suppression d'« Axis relations » et de l'ancienne méthode.**
1. Déplace d'abord les fonctions encore utiles, puis supprime.
2. Le projet tourne et tous les tests restants passent.
3. Montre la liste des fichiers et fonctions supprimés ou déplacés. **Stop.**

**Étape 2 : calculs et tests unitaires.**
1. Écris les fonctions pures de la nouvelle méthode : facteurs des axes simples, règles du tableau 4.2, erreur, interpolation de la référence, mode « chaque sujet comme référence ».
2. Tests sur données synthétiques avec des facteurs connus : on retrouve les facteurs, la bonne règle gagne quand elle est vraie, et les cas limites ne plantent pas (axe absent, un seul τ, aucune paire).
3. Montre la sortie des tests. **Stop.**

**Étape 3 : résultats sur données réelles et commande en ligne.**
1. Crée `python -m pns_glm.cli scaling`, avec ses options dans `config.yaml`.
2. Produis des tableaux courts et lisibles : facteurs par paire et par axe, erreur par règle × axe combiné × paire, et la règle gagnante.
3. Réponds aux questions 1 à 4 de la section 4.4 et donne ta recommandation. **Stop et discussion.**

**Étape 4 : incertitude (bootstrap).**
1. Calcule les intervalles des facteurs, des prédictions et des erreurs selon la section 7.
2. Ajoute le test « valeurs principales identiques avant et après ».
3. Vérifie la même règle sur le bootstrap des droites. **Stop.**

**Étape 5 : interface et figures.**
1. Colonne de gauche par onglet (section 6).
2. Nouvel onglet Axis scaling, avec :
   - le glossaire ;
   - une figure par axe combiné : courbe de la référence, mesures de la cible, prédiction de chaque règle choisie, limite matérielle ;
   - un tableau d'erreurs par règle ;
   - les facteurs des axes simples par paire, avec leurs intervalles s'ils sont calculés.
3. Figures statiques équivalentes et exports (PNG/SVG/PDF, HTML, ZIP).
4. Tests du back-end comme dans `tests/test_gui_state.py`. **Stop.**

**Étape 6 : documentation et livraison.**
1. README : remplace la section scaling par une section claire (glossaire, méthode, comment lire un facteur, règle recommandée, limites) et retire toute mention d'Axis relations.
2. Mets ce prompt à jour avec ce qui est FAIT et les résultats.
3. Lance tous les tests.
4. Livre le nouveau zip et les commandes exactes à lancer.

## 10. Questions à me poser à l'étape 0 (avec ta proposition)

1. **Sujet de référence par défaut :** proposition, le mode « chaque sujet à tour de rôle », avec un choix possible d'un sujet fixe.
2. **Combinaison des τ dans le facteur :** une seule valeur par paire (moyenne géométrique des rapports), ou aussi une version « un facteur par τ » ?
3. **Sessions `separated` :** les garder par défaut (milieu de l'encadrement) ?
4. **Langue de l'interface :** les libellés restent-ils en anglais ?
5. **Axes combinés à inclure :** par défaut ceux mesurés chez la référence **et** la cible (aujourd'hui X+Y, X+Z, Y+Z) ?

## 11. Limites à rappeler dans les résultats

- **Peu de cas :** avec 2 sujets il n'y a que 2 paires (référence, cible). On peut seulement **contredire** l'idée d'une règle commune à tous, pas la prouver.
- **Facteur dépendant de τ :** si le rapport entre sujets change avec τ, un facteur unique ne suffit pas ; le dire pour chaque paire.
- **Incertitude supplémentaire :** les valeurs interpolées et les milieux d'encadrement des sessions `separated` ajoutent de l'incertitude. Donne les résultats avec et sans ces valeurs au moins une fois.
- **Référence imparfaite :** la mesure de la référence sur l'axe combiné a sa propre erreur, et elle se retrouve directement dans la prédiction.

## 12. Décisions prises (étape 0)

- **Un seul facteur d'échelle par droite** (par axe et par paire référence → cible), moyenne géométrique des rapports sur les τ communs. Pas de facteur par τ, pas de tableau des rapports par τ.
- Référence par défaut : chaque sujet à tour de rôle (`scaling.reference: each`), ou un sujet fixe.
- Sessions `separated` gardées par défaut (milieu de l'encadrement) ; résultats « ok seulement » montrés une fois en contrôle.
- Interface en anglais, noms en clair. Axes combinés : ceux mesurés chez la référence et la cible.
- Règle « meilleur axe » apprise sur les **autres axes combinés** de la même paire (avec 2 sujets, la paire inversée n'apporte rien de nouveau).
- `PROMPT_scaling.md` supprimé.
- **Droites, pas de points reliés (étape 5) :** la valeur de la référence à un τ est lue sur sa droite des moindres carrés G = a + b·τ (ses propres points sur cet axe, jamais extrapolée). Les figures tracent ces droites ; les points expérimentaux ne sont jamais reliés entre eux. `interpolate: false` = seulement les τ mesurés chez les deux sujets.

- **Droites prolongées :** dans les figures, chaque droite est prolongée de τ = 0 jusqu'au bord ; la partie hors des τ mesurés est pâle. Le calcul ne lit jamais de valeur sur la partie prolongée.

## 13. État : FAIT (étapes 0 à 6)

| Étape | Contenu | État |
|---|---|---|
| 0 | Lecture, plan, décisions (section 12) | FAIT |
| 1 | Suppression d'« Axis relations » et de l'ancien scaling | FAIT |
| 2 | Calculs purs (`scaling.py`) + tests synthétiques | FAIT |
| 3 | Commande `python -m pns_glm.cli scaling`, options dans `config.yaml` | FAIT |
| 4 | Bootstrap de mesure (intervalles seulement ; test « valeurs inchangées ») | FAIT |
| 5 | Colonne de gauche par onglet, onglet Axis scaling, figures statiques, exports, droites au lieu de points reliés | FAIT |
| 6 | README section 10, ce prompt, tests, zip | FAIT |

Tests : 97 OK. Interface vérifiée dans le navigateur (changement de colonne, onglet, bouton bootstrap) ; les téléchargements d'export ne sont vérifiés que par les tests.

### Résultats

Les résultats sur les sujets réels ne sont pas versionnés : voir `RESULTS_local.md` (ignoré par git).
