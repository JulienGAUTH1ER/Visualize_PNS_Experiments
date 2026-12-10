# Prompt : « Line combination » entre sujets, à partir de la rhéobase et de la chronaxie

> Seule méthode entre sujets du projet : l'ancienne méthode « Axis scaling » (facteur α) a été **supprimée** à ma demande
> (code, commande, onglet, tests, documentation et résultats).

## 1. Façon de travailler

- Parle-moi en français. Le code, les commentaires, les libellés du GUI et le README sont en anglais.
- Travaille **étape par étape** (section 8). Arrête-toi après chaque étape, résume ce qui a été fait, et attends mon accord.
- **N'invente aucun chiffre.** Un exemple sans données réelles doit être annoncé comme fictif.
- Toute la configuration est dans `config.yaml` (une nouvelle section `line_combination:`). Les valeurs propres à la machine vont dans `config.local.yaml`, qui n'est pas versionné.
- Lance toute la suite de tests à chaque étape.
- Dis clairement ce qui n'a pas pu être vérifié, par exemple l'affichage dans le navigateur.
- Ne mets aucune donnée de participant dans les fichiers versionnés. Les résultats réels vont dans `RESULTS_local.md`.

## 2. Idée

La méthode garde toute la **droite** de chaque axe, décrite par ses deux paramètres physiologiques : la **rhéobase** et la **chronaxie**.

- La droite G50 = a + b·τ est la droite des moindres carrés de `axes.straight_line`.
- On l'écrit sous la forme de Weiss/Lapicque, comme dans le reste du projet (`hardware.rheobase_chronaxie`, GUI d'expérience) : G50 = R·(1 + τ/c).
  - **R = rhéobase** = ΔGmin = a, l'ordonnée à l'origine, en mT/m.
  - **c = chronaxie** = a/b, en µs (b en mT/m par µs).

Pour un axe combiné, par exemple X+Y, on dispose de **4 valeurs** venant des axes simples : R et c de X, R et c de Y. On les compare entre la référence et la cible, puis on cherche la meilleure façon de les combiner pour prédire la **droite X+Y de la cible** à partir de la droite X+Y de la référence.

**Interprétation :** si la cible est seulement « α fois moins sensible », sa rhéobase est multipliée par α et sa chronaxie ne change pas (r_R = α, r_c = 1). Le rapport des chronaxies montre si la différence entre sujets dépend aussi de la durée du gradient.

C'est la même chose pour X+Z et Y+Z.

## 3. Méthode proposée (à confirmer à l'étape 0)

### 3.1 Droites

- Pour chaque sujet × axe, on ajuste la droite sur les sessions `ok` et `separated` (milieu de l'encadrement).
- Il faut au moins 2 τ distincts ; sinon, la droite est absente et la raison est donnée.
- Les sessions `no_stimulation` **ne sont pas** utilisées dans l'ajustement (voir 5.2).

- On en tire R = a et c = a/b.
- Si R ≤ 0 ou c ≤ 0 (droite non physiologique), la droite est marquée `not_physiological`. Elle est affichée, mais pas utilisée dans les rapports.

### 3.2 Rapports entre sujets, sur chaque axe simple

- r_R(axe) = R_cible / R_référence (rhéobase)
- r_c(axe) = c_cible / c_référence (chronaxie)

Pour X+Y, les 4 valeurs sont donc r_R(X), r_c(X), r_R(Y), r_c(Y).

### 3.3 Règles fixes (aucun paramètre ajusté)

Chaque règle s'applique **séparément** à la rhéobase (avec r_R de chacun des deux axes) et à la chronaxie (avec r_c de chacun des deux axes).

| Règle | Rapport utilisé pour l'axe combiné |
|---|---|
| `no_change` | 1, donc la droite de la référence telle quelle (règle de base à battre) |
| `axis_1`, `axis_2` | le rapport du premier ou du second axe composant (par exemple X ou Y pour X+Y) |
| `geometric_mean` | √(r₁·r₂) |
| `arithmetic_mean` | (r₁ + r₂)/2 |
| `smallest`, `largest` | min(r₁, r₂), max(r₁, r₂) |
| `rheobase_only` | rhéobase mise à l'échelle (moyenne géométrique), chronaxie de la référence gardée (r_c = 1) |
| `chronaxie_only` | chronaxie mise à l'échelle (moyenne géométrique), rhéobase de la référence gardée (r_R = 1) |

### 3.4 Droite prédite et erreur

- **Droite prédite** de la cible sur l'axe combiné :
  - R_pred = r_R·R_réf et c_pred = r_c·c_réf, où R_réf et c_réf viennent de la droite de la référence sur cet axe combiné ;
  - donc G50_pred(τ) = R_pred·(1 + τ/c_pred).
- **Erreur :** l'erreur logarithmique entre la droite prédite et les **seuils mesurés** de la cible sur l'axe combiné, aux τ mesurés (dans la plage de τ de la référence, jamais extrapolée), exprimée en %.
- **En information :** R et c observés de la cible sur l'axe combiné, à côté de R et c prédits.

### 3.5 Référence

- Chaque sujet à tour de rôle (`reference: each`), ou un sujet fixe.

## 4. Risque connu (à traiter à l'étape 0)

- Avec 2 à 4 τ par droite, la rhéobase (ordonnée) et la pente **se compensent** : une petite erreur sur un point fait monter l'une et baisser l'autre.
- La chronaxie c = a/b amplifie cet effet, puisque les deux bougent en sens opposés.
- Une ordonnée proche de 0 ou négative rend aussi c instable ou non physiologique.
- À l'étape 0 :
  - montre R et c réels par sujet × axe, les rapports, et leur intervalle bootstrap si possible ;
  - dis franchement si la chronaxie est trop mal connue sur ces données pour être transférée d'un axe à l'autre.
- Je déciderai ensuite.

## 5. Affichage

### 5.1 Onglet « Line combination » (nouveau)

- La colonne de gauche est propre à l'onglet : référence, paire affichée, axes combinés, règles dessinées, options. Les contrôles des autres onglets sont masqués (pas détruits).
- On y trouve :
  - un glossaire court en mots simples ;
  - un bloc **« Equations used »** qui écrit les équations réellement calculées (droite, rhéobase, chronaxie, rapports, règle, droite prédite, erreur), en notation mathématique lisible (Dash `dcc.Markdown` avec `mathjax=True`) ;
  - une figure par axe combiné : points mesurés de la référence et de la cible, leurs droites prolongées (partie pâle hors des τ mesurés), et la droite prédite par chaque règle choisie ;
  - un tableau de la rhéobase (mT/m) et de la chronaxie (µs) par sujet × axe ;
  - un tableau des erreurs par règle × axe combiné × paire.
- Chaque équation affichée doit correspondre exactement au code. Un test vérifie, sur un exemple, que la valeur calculée avec l'équation écrite égale celle du code.

### 5.2 Toutes les valeurs expérimentales affichées

- `ok` : cercle plein.
- `separated` : cercle vide au milieu de l'encadrement. C'est déjà le cas aujourd'hui.
- **`no_stimulation` (nouveau) :** triangle vers le haut au gradient le plus fort testé, avec la légende « no stimulation: threshold > this value ». Ces sessions ne sont pas utilisées dans les droites ni dans les erreurs.
- Le cas `all_stimulation`, s'il existe, est montré de la même manière : triangle vers le bas, au plus faible gradient testé.

## 6. Bootstrap

- Il sert uniquement à l'incertitude. On redessine chaque seuil dans sa propre incertitude, puis on recalcule les droites, les rapports et les erreurs.
- Le bootstrap ne change jamais les valeurs principales. Un test le vérifie.

## 7. Sorties

- Commande `python -m pns_glm.cli line-combination`, avec les options `--reference`, `--statuses`, `--separated-value`, `--bootstrap`, `--no-figures`.
- CSV :
  - `line_combination_lines.csv` (a, b, rhéobase, chronaxie, τ utilisés, statut) ;
  - `line_combination_ratios.csv` ;
  - `line_combination_errors.csv` ;
  - `line_combination_predictions.csv` ;
  - `line_combination_summary.csv`.
- Figures : `line_combination_<ref>_to_<tgt>.png` et `line_combination_errors.png`.
- Exports du GUI : PNG, SVG, PDF, HTML et ZIP.

## 8. Étapes (une à la fois ; s'arrêter après chacune)

**Étape 0 : lecture et plan (pas de code).**
1. Donne le tableau réel de la rhéobase et de la chronaxie par sujet × axe, et les rapports r_R et r_c par paire.
2. Montre ce que donne la section 4 sur ces données.
3. Reformule la méthode sur un exemple chiffré **fictif et annoncé comme tel**.
4. Pose les questions de la section 9. **Stop.**

**Étape 1 : calculs et tests.**
1. Écris les fonctions pures : droites, rapports, règles et erreurs.
2. Tests synthétiques : avec des rapports connus, on les retrouve, et la bonne règle gagne quand elle est vraie.
3. Les cas limites ne plantent pas : un seul τ, un axe absent, une ordonnée nulle ou négative. **Stop.**

**Étape 2 : commande et résultats réels.**
1. Crée la commande, les CSV et les tableaux lisibles.
2. Donne ta recommandation. **Stop.**

**Étape 3 : affichage de toutes les valeurs expérimentales** (section 5.2 ; dans le nouvel onglet et dans ses figures statiques), avec ses tests. **Stop.**

**Étape 4 : incertitude (bootstrap)**, avec le test « valeurs principales identiques ». **Stop.**

**Étape 5 : onglet GUI, figures statiques et exports**, avec leurs tests. Vérifie dans le navigateur. **Stop.**

**Étape 6 : documentation et livraison.**
1. Ajoute une section dans le README.
2. Mets ce prompt à jour avec ce qui est FAIT.
3. Ajoute les résultats dans `RESULTS_local.md`.
4. Lance les tests, puis fais un commit et un push (code seulement).

## 9. Questions à me poser à l'étape 0 (avec ta proposition)

1. **Règles :** la liste de la section 3.3 te convient-elle, faut-il en retirer ou en ajouter ?
2. **Combinaison :** la même règle pour la rhéobase et la chronaxie (proposition), ou toutes les paires de règles (une pour R, une pour c) ?
3. **Erreur :** mesurée sur les seuils mesurés de la cible (proposition), ou aussi sur l'écart entre R et c prédits et observés ?
4. **Sessions `separated` :** les garder dans les droites (proposition : oui, au milieu de l'encadrement) ?

## 10. Décisions déjà prises

- Méthode **entre sujets** : une référence, une cible.
- Paramètres comparés : **rhéobase** (R = ΔGmin, en mT/m) et **chronaxie** (c = ΔGmin/SR_min, en µs), avec les mêmes définitions que le reste du projet. On utilise des rapports entre sujets.
- **Règles fixes uniquement**, sans aucun poids ajusté sur les données.
- Les sessions `no_stimulation` sont **affichées** comme bornes inférieures, mais **pas utilisées** dans l'ajustement.
- Même règle pour la rhéobase et la chronaxie ; erreur mesurée sur les seuils mesurés de la cible ; sessions `separated` gardées (milieu de l'encadrement) (réponses de l'étape 0).
- **Axis scaling supprimé** : la règle de base s'appelle `no_change` (droite de la référence inchangée).

## 11. État

| Étape | État |
|---|---|
| 0 | FAIT |
| 1 | FAIT (`pns_glm/line_combination.py`, `tests/test_line_combination.py`) |
| 2 | FAIT (commande `line-combination`, 5 CSV) |
| Suppression d'Axis scaling | FAIT (aides communes déplacées dans `pns_glm/thresholds.py`, testées dans `tests/test_thresholds.py`) |
| 3 à 6 | à faire |
