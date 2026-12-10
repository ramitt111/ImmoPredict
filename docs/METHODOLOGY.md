# Méthodologie technique

## 1. Problématique

L'objectif est d'estimer une variable continue `price_tnd` à partir des caractéristiques d'un logement.

Les expériences comparent :
1. la régression linéaire multiple par moindres carrés ordinaires ;
2. une implémentation de la descente du gradient par lots avec NumPy ;
3. une référence qui prédit la moyenne des prix de l'ensemble d'entraînement.

## 2. Formulation mathématique

Pour un ensemble de données \(D=\{(\mathbf{x}_i,y_i)\}_{i=1}^{n}\) :

\[
\widehat y_i = w_0 + \sum_{j=1}^{k} w_j x_{ij}
\]

Les paramètres sont estimés en minimisant l'erreur quadratique moyenne :

\[
\operatorname{MSE}(\mathbf w) =
\frac{1}{n}\sum_{i=1}^{n}(y_i-\widehat y_i)^2
\]

Pour le paramètre \(w_j\) :

\[
\frac{\partial\operatorname{MSE}}{\partial w_j}
=\frac{2}{n}\sum_i (\widehat y_i-y_i)x_{ij}
\]

Pour le biais \(w_0\) :

\[
\frac{\partial\operatorname{MSE}}{\partial w_0}
=\frac{2}{n}\sum_i (\widehat y_i-y_i)
\]

Les paramètres sont mis à jour simultanément à chaque itération :

\[
w_j^{(t+1)} =
w_j^{(t)}-\alpha\frac{\partial\operatorname{MSE}}{\partial w_j}
\]

L'algorithme utilisé est une **descente du gradient par lots** : toutes les observations d'entraînement contribuent au gradient à chaque itération. La perte affichée dans l'application est calculée sur la cible standardisée ; les prédictions sont reconverties en TND.

Le code principal se trouve dans `immopredict/model.py`, classe `GradientDescentRegressor`.

## 3. Pipeline d'apprentissage

1. **Validation du schéma** avec `validate_housing_csv` : contrôle des colonnes, de la cible numérique et des contraintes de base.
2. **Séparation des données** : 80 % pour l'entraînement et 20 % pour le test par défaut, avec une graine fixée.
3. **Variables numériques** : imputation par la médiane puis standardisation ; les paramètres sont ajustés uniquement sur l'ensemble d'entraînement.
4. **Variables catégorielles** : imputation par la modalité la plus fréquente puis encodage *one-hot*.
5. **Entraînement** : `sklearn.linear_model.LinearRegression` et `GradientDescentRegressor` basé sur NumPy.
6. **Référence** : prédiction constante égale à la moyenne des prix de l'ensemble d'entraînement.
7. **Évaluation** : calcul de MAE, MSE, RMSE et R² sur l'ensemble de test.
8. **Prédiction** : transformation des nouvelles caractéristiques avec le préprocesseur ajusté, puis calcul de l'estimation.

Le prétraitement est ajusté uniquement sur l'ensemble d'entraînement, puis réutilisé pour le test et les nouvelles observations.

## 4. Métriques d'évaluation

Pour \(m\) observations de test :

\[
\operatorname{MAE}=\frac{1}{m}\sum_i |y_i-\widehat y_i|
\]

\[
\operatorname{MSE}=\frac{1}{m}\sum_i (y_i-\widehat y_i)^2
\]

\[
\operatorname{RMSE}=\sqrt{\operatorname{MSE}}
\]

\[
R^2=1-\frac{\sum_i(y_i-\widehat y_i)^2}
{\sum_i(y_i-\overline y)^2}
\]

La moyenne \(\overline y\) du calcul de R² est celle de l'ensemble de test. La référence utilisée pour les prédictions est calculée à partir de la moyenne de l'ensemble d'entraînement.

- MAE et RMSE sont exprimées en TND.
- MSE est exprimée en TND².
- R² est sans unité.

## 5. Interprétation des coefficients

Le préprocesseur transforme les variables numériques et catégorielles avant l'entraînement. Le modèle s'écrit donc dans l'espace des variables transformées :

\[
\widehat y=w_0+\sum_j w_jz_j
\]

- Un coefficient numérique correspond au prix théorique associé à une augmentation d'un écart-type de la variable initiale, toutes les autres variables transformées étant constantes.
- Un coefficient catégoriel décrit le contraste par rapport à une catégorie de référence.
- Les coefficients peuvent être sensibles aux corrélations entre les variables.
- Un coefficient ne démontre pas une relation causale.

## 6. Paramètres reproductibles

La configuration par défaut utilise :
- une graine aléatoire de `42` pour la séparation entraînement/test ;
- une proportion de test de `0.20` ;
- un taux d'apprentissage de `0.08` ;
- un maximum de `1600` itérations.

Pour régénérer le jeu de données et relancer l'expérience :

```bash
python -m scripts.generate_dataset --rows 1200 --seed 2026
python -m scripts.train
python -m pytest -q
```
