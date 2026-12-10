# Méthodologie technique et scientifique

## 1. Contexte et problématique

**Question expérimentale :** un modèle de régression linéaire multiple peut-il estimer une variable continue `price_tnd` à partir des caractéristiques d'un logement ?

**Hypothèses à tester :**
1. Un modèle MCO ajuste mieux les données fictives que la prédiction constante par la moyenne des prix du train.
2. Une implémentation de la descente du gradient peut s'approcher de la solution MCO lorsqu'on diminue la MSE.
3. Une transformation préalablement apprise sur train peut être réutilisée sur test et lors de la simulation d'un nouveau bien.

## 2. Formulation mathématique

Donné $D=\{(\mathbf{x}_i,y_i)\}_{i=1}^{n}$ :

$$\widehat y_i = w_0 + \sum_{j=1}^{k} w_j x_{ij}$$

$$\operatorname{MSE}(\mathbf w) = \frac{1}{n}\sum_{i=1}^{n}(y_i-\widehat y_i)^2$$

Pour le paramètre $w_j$ :

$$\frac{\partial\operatorname{MSE}}{\partial w_j}=\frac{2}{n}\sum_i (\widehat y_i-y_i)x_{ij}$$

Pour le biais $w_0$ :

$$\frac{\partial\operatorname{MSE}}{\partial w_0}=\frac{2}{n}\sum_i (\widehat y_i-y_i)$$

Les paramètres sont mis à jour **simultanément** à chaque itération :

$$w_j^{(t+1)} = w_j^{(t)}-\alpha\frac{\partial\operatorname{MSE}}{\partial w_j}$$

Cette implémentation est en **batch gradient descent** : toutes les observations d'entraînement contribuent au gradient à chaque itération. La perte affichée dans l'application est calculée sur le prix **standardisé** (sans unité) ; les prix prédits sont reconvertis en TND.

Le code principal est `immopredict/model.py`, classe `GradientDescentRegressor`.

## 3. Pipeline d'apprentissage

1. **Validation de schéma** avec `validate_housing_csv` : 11 colonnes attendues, cible numérique strictement positive, minimum de lignes et contraintes de base.
2. **Séparation aléatoire** : 80 % train / 20 % test par défaut, graine 42.
3. **Variables numériques** : imputation de la médiane puis standardisation ($z=(x-\mu)/\sigma$), paramètres ajustés uniquement sur train.
4. **Variables catégorielles** : imputation de la modalité la plus fréquente puis one-hot encoding avec une catégorie de référence omise et `handle_unknown='ignore'`.
5. **Deux estimateurs** : `sklearn.linear_model.LinearRegression` et `GradientDescentRegressor` basé sur NumPy.
6. **Baseline** : moyenne des prix du train comme unique valeur prédite.
7. **Évaluation** : MAE, MSE, RMSE, R² calculés seulement sur la partie test.
8. **Simulation** : transformation des nouveaux attributs par le *même* préprocesseur déjà ajusté, puis prédiction.

**Attention :** un identifiant unique d'annonce, le prix dans les entrées, une caractéristique mesurée après vente ou une statistique calculée à partir du test ne doivent pas être fournis comme prédicteurs (risque de fuite de données).

## 4. Metrics

Pour $m$ observations de test :

$$\operatorname{MAE}=\frac{1}{m}\sum_i |y_i-\widehat y_i|$$

$$\operatorname{MSE}=\frac{1}{m}\sum_i (y_i-\widehat y_i)^2$$

$$\operatorname{RMSE}=\sqrt{\operatorname{MSE}}$$

$$R^2=1-\frac{\sum_i(y_i-\widehat y_i)^2}{\sum_i(y_i-\overline y)^2}$$

La référence $\overline y$ utilisée dans le dénominateur de $R^2$ est la moyenne **du test**, suivant la définition standard. La baseline utilisée pour prédire est la moyenne **du train**, ce qui explique qu'un R² de baseline puisse être négatif.

- MAE et RMSE sont exprimées en TND ; la MSE est exprimée en TND² ; R² est sans unité.
- Un bon R² sur la simulation signifie seulement que la régression capture la loi génératrice de cette simulation.
- Une faible différence de RMSE entre MCO et gradient est un diagnostic utile de convergence, pas une preuve d'équivalence stricte après un nombre fini d'itérations.

## 5. Interprétation des coefficients

Le préprocesseur transforme les attributs en $z_j$. Ainsi, $\widehat y=w_0+\sum w_jz_j$, et **pas directement** une équation avec l'aire en m² et les attributs textes originaux.

- Un coefficient numérique correspond au prix théorique associé à **une augmentation d'un écart-type** de la variable initiale, les autres variables transformées restant constantes.
- Un coefficient catégoriel décrit le contraste par rapport à une **catégorie de référence**, à autres covariables fixées.
- En raison des corrélations entre les variables (ex. surface/chambres), les coefficients peuvent être sensibles à la colinéarité.
- Un coefficient ne démontre **pas** une relation causale.

## 6. Limites de validité et extensions

- **Validité interne** : sur les données générées, comparaison objective à test fixe et baseline.
- **Validité externe** : non établie, car aucune vente réelle n'est utilisée dans la base fournie.
- **Évaluation supplémentaire recommandée** : validation croisée, test temporel, analyse par ville/type, stabilité des paramètres, contrôle des outliers, intervalles d'incertitude calibrés et surveillance de dérive.
- **Données réelles** : documenter les sources légales, le dictionnaire des variables, les unités et dates, le traitement des doublons et le risque de biais.
- **Usage pédagogique uniquement.** Ne pas utiliser les prédictions pour conseiller un achat, une évaluation financière ou une décision contractuelle.

## 7. Traçabilité des sources du cours

- *Chapitre 2, Prétraitement des données* : nettoyage, intégration, corrélation et transformation.
- *Chapitre 3, Modèles de Régression* : prédicteur $w_0+\sum w_jx_j$, MSE, descente de gradient et régression multiple, pages 5–11.

Les choix d'ingénierie logicielle supplémentaires (one-hot encoding, découpage train/test, baseline et interface) sont des ajouts de ce projet et non des affirmations directement tirées du cours.
