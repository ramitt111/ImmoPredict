# Préparation de la soutenance — ImmoPredict

## Présentation recommandée : 7 à 9 minutes

**Slide 1 — Problématique (45 s)**  
« Peut-on estimer le prix d'un logement à partir de sa surface, de sa ville et de son équipement ? » Présenter le problème de régression supervisée et rappeler que le dataset du mini-projet est synthétique.

**Slide 2 — Dataset (60 s)**  
Expliquer les 1 200 observations fictives, les 10 variables explicatives, la cible `price_tnd`, les contrôles de qualité. Montrer la page **Explorer les données**.

**Slide 3 — Méthode (90 s)**  
Écrire $\widehat y=w_0+\sum_jw_jx_j$ ; expliquer la MSE et la descente du gradient $w\leftarrow w-\alpha\nabla\mathrm{MSE}$. Montrer que la solution MCO et l'implémentation NumPy résolvent le **même objectif**.

**Slide 4 — Pipeline (60 s)**  
Séparation 80/20, médiane/mode, standardisation, encodage catégoriel. Expliquer pourquoi les traitements sont ajustés sur train pour éviter la fuite de données.

**Slide 5 — Résultats (90 s)**  
Montrer sur **Laboratoire ML** : RMSE MCO ≈ 44 647 TND, RMSE gradient ≈ 44 644 TND, baseline ≈ 159 806 TND, R² ≈ 0,9203. Souligner **que ces résultats ne sont valables que sur le jeu fictif**. Montrer prédictions vs réel, résidus et convergence.

**Slide 6 — Démo interactive (90 s)**  
Dans **Estimation interactive** : choisir ville, surface, chambres et autres attributs. Simuler « +20 m² », commenter la variation tout en précisant qu'il s'agit d'une projection du modèle, non d'un effet causal prouvé.

**Slide 7 — Limites et conclusion (45 s)**  
Expliquer que les données ne sont pas des ventes réelles. Proposer comme suite une collecte réelle, une validation externe et une analyse par ville.

## Questions que l'enseignant peut poser

**Pourquoi régression linéaire multiple ?**  
Parce qu'on prédit une variable continue à partir de plusieurs attributs et que cette famille est explicitement étudiée au chapitre 3.

**Pourquoi ne pas appliquer le prétraitement avant la séparation ?**  
La médiane et la moyenne calculées sur tout le dataset exploiteraient des informations du jeu test ; cela biaise l'évaluation.

**Pourquoi comparer au prix moyen ?**  
La baseline permet de prouver que la réduction d'erreur vient de l'utilisation des variables explicatives plutôt que d'un prédicteur trivial.

**Pourquoi la descente du gradient si scikit-learn a déjà LinearRegression ?**  
Pour montrer que l'on a compris la MSE, son gradient, le taux d'apprentissage et la convergence, au lieu d'utiliser une bibliothèque comme une boîte noire.

**Quelle différence entre MSE et RMSE ?**  
La MSE s'exprime en TND², la RMSE en TND : la RMSE se lit plus facilement mais les deux pénalisent les grosses erreurs.

**Un R² ≈ 0,92 prouve-t-il que le projet sait évaluer un vrai appartement ?**  
Non. La simulation a été construite avec une relation essentiellement linéaire ; ce score évalue la reconstruction de cette simulation, pas le marché immobilier.

**Qu'est-ce qu'un coefficient après StandardScaler ?**  
Un effet de variation d'un écart-type de la variable d'origine, à autres variables transformées fixes ; pas un effet par m² directement.

**Que deviennent les catégories inconnues ?**  
Le one-hot encoder les représente par zéro sur les dimensions de la catégorie et peut émettre un avertissement. Pour une étude réelle, il faut gérer la couverture des modalités et leur stabilité.

## Démonstration live : ordre conseillé

Tableau de bord → Explorer (filtre + corrélation) → Laboratoire (baseline, gradient) → Estimation (+20 m²) → Méthodologie (équations).

Astuce : préinstaller toutes les dépendances et ouvrir l'application localement avant la présentation. Se connecter à Internet n'est pas nécessaire une fois les dépendances installées et le projet téléchargé ; les polices externes peuvent simplement ne pas se charger.
