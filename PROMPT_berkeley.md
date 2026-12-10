# Prompt : données de Berkeley dans le projet et le GUI (cohérence avec mes mesures, facteur simulation → mesure)

## 1. Façon de travailler

- Parle-moi en français. Le code, les commentaires, les libellés du GUI et le README sont en anglais.
- Travaille **étape par étape** (section 7). Arrête-toi après chaque étape, résume ce qui a été fait (fichiers, tests, chiffres), et attends mon accord.
- **N'invente aucun chiffre.** Un exemple sans données réelles doit être annoncé comme fictif. Chaque hypothèse (unité, convention) est écrite dans `config.yaml` et dans le README, jamais cachée dans le code.
- Toute la configuration est dans `config.yaml` (nouvelle section `berkeley:`). Les valeurs propres à la machine (chemins) vont dans `config.local.yaml`, qui n'est pas versionné.
- Lance toute la suite de tests à chaque étape (`python -m unittest discover -s tests`, dans l'environnement conda `pns_glm`).
- Dis clairement ce qui n'a pas pu être vérifié, par exemple l'affichage dans le navigateur.
- **Données de participants :** les fichiers de Berkeley ne doivent jamais être commités. Mets-les dans un dossier ignoré par git. Aucun résultat réel, identifiant de sujet ni chemin local dans les fichiers versionnés ; les résultats réels vont dans `RESULTS_local.md`. Ne commite et ne pousse rien sans que je le demande.
- Écris tes scripts de modification avec l'outil Write puis exécute-les ; pas de heredoc bash contenant des chemins Windows.

## 2. Objectif

1. Ajouter les données de Berkeley au dossier du projet et les charger dans le GUI.
2. Pouvoir **afficher** dans le GUI les seuils de Berkeley et leurs droites de seuil, à côté des miennes.
3. **Vérifier si mes mesures sont cohérentes** avec celles de Berkeley.
4. **Affiner le facteur α entre simulations et mesures** (`scale_factor.py`) en utilisant aussi les données de Berkeley.

## 3. Les données

Trois fichiers CSV que je fournis : `Berkeley data X axis.csv`, `Berkeley data Y axis.csv`, `Berkeley data Z axis.csv`. Je te donnerai leur emplacement : copie-les dans le projet, dans un dossier ignoré par git (par exemple `external/berkeley/`, à ajouter au `.gitignore`), et mets ce dossier dans `berkeley.dir` de `config.yaml` (chemin relatif au projet).

Format (une ligne par sujet, un fichier par axe) :

`Subject, Sex, Age (years), Height (cm), Weight (kg), G<a>_Location, G<a>_100, G<a>_220, G<a>_300, G<a>_500`

- `<a>` = `x`, `y` ou `z`. Le nombre après `G<a>_` est le rise time.
- Une valeur numérique est un **seuil** (pas de pulses individuels : un seul nombre par sujet × axe × rise time).
- `No_PNS` (aussi écrit `NoPNS`) : pas de stimulation jusqu'au gradient maximal → **valeur censurée**.
- `G<a>_Location` : lieu de la sensation (texte libre, parfois vide ou `N/A`) ; à garder pour l'info-bulle, pas pour les calculs.
- Les sujets ne sont pas tous présents sur les trois axes. Un même numéro de sujet désigne la même personne d'un fichier à l'autre.

**À me demander avant de coder (étape 1), puis à écrire dans `config.yaml` :**
- unité des rise times (hypothèse : µs) et des seuils (hypothèse : mT/m) ;
- gradient maximal atteignable à Berkeley (pour placer les triangles des valeurs censurées) et éventuelle limite de slew rate ;
- convention d'axes : le X, Y, Z de Berkeley correspond-il à mes X, Y, Z ? (prévois un mapping configurable) ;
- forme d'onde de Berkeley (trapèze, nombre de lobes, plateau) si elle est connue, pour la noter dans le README.

**Contrôles qualité à faire et à me montrer (sans rien supprimer de toi-même) :** valeurs non numériques autres que `No_PNS`, seuils non croissants avec le rise time chez un même sujet, et valeurs très éloignées des autres au même axe × rise time. Il y en a au moins une sur Y au rise time le plus court. Prévois une liste d'exclusion dans `config.yaml` (`berkeley.exclude: [{subject, axis, tau_us}]`), vide par défaut ; c'est moi qui décide.

## 4. Méthode : la même que pour mes droites de seuil

Mes données ont deux méthodes :
- le **GLM logistique** (`glm.py`, onglet Threshold line), qui a besoin de **chaque pulse** (stimulé ou non) ;
- les **droites de seuil** (`thresholds.session_thresholds` → `line_combination.line_parameters` / `subject_lines` → `mean_lines.mean_lines`), qui partent d'**un seuil par session**.

Berkeley ne fournit que des seuils : le GLM ne s'applique pas. Utilise **la méthode des droites de seuil, sans la modifier** :

- Seuil d'une session = la valeur de Berkeley (l'équivalent de mon G50 `ok`). `No_PNS` = censuré, comme mon statut `no_stimulation` : jamais utilisé dans une droite, dessiné en triangle au gradient maximal.
- Droite d'un sujet : moindres carrés G = a + b·τ sur ses seuils (au moins 2 rise times), écrite G = R·(1 + τ/c) avec R = a (rhéobase) et c = a/b (chronaxie), statut comme dans `line_parameters` (droite non physiologique si a ≤ 0 ou b ≤ 0).
- Droite moyenne de Berkeley : `mean_lines` (moyenne des a et des b), trait plein sur le recouvrement des rise times mesurés, pointillé ailleurs.
- **Réutilise ces fonctions** : construis un tableau au même format que les sessions (`subject, axis, tau_us, status, G50, …`) pour que tout le code existant fonctionne tel quel. Si une fonction doit changer, dis-le-moi avant.
- Si tu penses qu'une autre méthode serait meilleure (par exemple une régression tenant compte des valeurs censurées), propose-la à part, sans l'implémenter sans mon accord.

## 5. GUI

Dans l'encadré « Display », une case **« Berkeley data »** (désactivée avec un message s'il n'y a pas de données), avec des sous-options :
- seuils de Berkeley (points semi-transparents, couleur propre, triangles pour `No_PNS`, info-bulle : sujet, sexe, âge, lieu) ;
- droites des sujets de Berkeley (fines, semi-transparentes) ;
- droite moyenne de Berkeley (épaisse) et une bande de dispersion entre sujets (par exemple 25–75 % des droites évaluées à chaque τ, uniquement dans leur plage mesurée) ; écris l'équation de la bande sous la figure.

Règles :
- Seulement pour les axes X, Y, Z ; sur un autre axe, une note dit qu'il n'y a pas de données de Berkeley.
- Les filtres Sexe et Âge du GUI s'appliquent aussi à Berkeley (calcule l'IMC comme pour mes sujets). Le filtre de sujets ne concerne que mes sujets.
- Sous la figure : tableau des droites de Berkeley (moyenne et par sujet : R, c, rise times, statut) et nombre de valeurs censurées par rise time.
- L'export de figure matplotlib inclut les mêmes éléments.
- Mes données et le GLM restent inchangés.

## 6. Analyses

### 6.1 Cohérence de mes mesures avec Berkeley (axes X, Y, Z)

Nouvelle section sous la figure (option « Compare with Berkeley ») et commande CLI (par exemple `compare-berkeley`) qui écrit des CSV dans `outputs/` :
- pour chacun de mes seuils : percentile dans la distribution de Berkeley au même rise time (droites de Berkeley évaluées à mon τ, seulement dans leur plage mesurée) ; nombre de mes seuils hors de l'intervalle 25–75 % et ce qu'on attendrait par hasard ;
- ma droite moyenne contre celle de Berkeley : R et c, avec un intervalle de confiance par **bootstrap sur les sujets** de Berkeley (graine fixe, nombre de réplicats dans `config.yaml`) ;
- dis clairement que les rise times diffèrent (Berkeley 100/220/300/500 µs ; les miens sont ceux de mes données) et qu'aucune extrapolation n'est faite.

### 6.2 Facteur α simulation → mesure

Étends `scale_factor.py` et la section « Scale factor » du GUI :
- nouvelle option **« Measured data »** : mes données / Berkeley / les deux ;
- les mêmes équations qu'aujourd'hui (α = moyenne géométrique de G_mesuré / G_simulé, rise times hors de la plage simulée exclus, pas d'extrapolation) ; les valeurs `No_PNS` sont exclues et leur nombre est affiché (elles biaisent α vers le bas : à écrire dans les notes) ;
- α avec intervalle de confiance par bootstrap sur les sujets, pour chaque source ; test de la différence entre α(mes données) et α(Berkeley), par axe et global ;
- tableau par axe : α de chaque source, erreur avec le α unique, erreur en laissant l'axe de côté (comme aujourd'hui) ;
- option « modèle du même sexe » (hommes → MZygote, femmes → FZygote) si les deux modèles existent ;
- Berkeley n'a que X, Y, Z : les axes combinés restent estimés avec mes seules données ; dis-le dans les notes.

## 7. Étapes (arrête-toi après chacune)

1. **Questions et chargement.** Pose les questions de la section 3. Copie les données dans le dossier ignoré, ajoute la section `berkeley:` à `config.yaml`, écris le lecteur (`pns_glm/berkeley.py`) et ses tests (valeurs fictives dans les tests). Montre-moi le résumé des données et les contrôles qualité.
2. **Droites.** Droites des sujets et droite moyenne de Berkeley avec les fonctions existantes ; tests ; tableau des résultats dans `RESULTS_local.md`.
3. **GUI : affichage.** Option « Berkeley data » (section 5), export matplotlib, tests de `gui/state.py` ; vérification dans le navigateur (GUI lancé sur un port libre, pas 8050).
4. **Cohérence** (section 6.1) : code, commande CLI, section du GUI, tests.
5. **Facteur α** (section 6.2) : code, GUI, tests ; compare avec les valeurs actuelles et explique les différences.
6. **Finitions.** README (nouvelle section, hypothèses, limites), `bundle.py` (copier les données de Berkeley dans le dossier autonome et le signaler dans `README_GUI.txt` : ce sont des données de participants), reconstruction du dossier autonome **sans effacer un dossier en cours d'utilisation** (construire ailleurs puis copier), tests complets.

## 8. Limites à garder en tête et à écrire dans le README

- Matériel, forme d'onde et méthode de détection du seuil de Berkeley peuvent différer des miens : un écart de seuils ou de α peut venir de là, pas seulement des sujets.
- Un seuil de Berkeley est une valeur unique, sans intervalle de confiance ; mes G50 ont un intervalle.
- Les valeurs censurées ne sont pas modélisées ; le dire partout où elles sont exclues.
