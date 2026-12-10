<p align="center">
  <img src="docs/assets/hero-banner.png" alt="ImmoPredict — Estimation des prix immobiliers" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/NumPy-Descente%20du%20gradient-4DABCF?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Tests-19%20réussis-2EA44F" alt="19 tests réussis">
  <img src="https://img.shields.io/badge/Licence-MIT-blue.svg" alt="Licence MIT">
</p>

<h3 align="center">Une application interactive pour explorer des données immobilières, entraîner des modèles et estimer des prix.</h3>

<p align="center">
  Python · Streamlit · scikit-learn · NumPy · Pandas · Plotly
</p>

---

## Présentation

**ImmoPredict** est une application interactive de machine learning dédiée à l’exploration de données immobilières et à l’estimation des prix des logements à partir de plusieurs caractéristiques : surface, nombre de chambres, ancienneté, ville, type de bien et équipements.

Le projet compare la régression linéaire multiple à une implémentation personnalisée de la descente du gradient par lots, développée avec NumPy. Il propose également un explorateur de données, des outils d’analyse des modèles et une interface de prédiction interactive.

## Aperçu

<p align="center">
  <img src="docs/assets/data-overview.png" alt="Vue d'ensemble des données immobilières" width="100%">
</p>

<p align="center">
  <img src="docs/assets/model_results.png" alt="Performances des modèles et convergence de la descente du gradient" width="100%">
</p>

<p align="center">
  <img src="docs/assets/ml-pipeline.png" alt="Pipeline de machine learning" width="100%">
</p>

## Fonctionnalités

| Module | Description |
|---|---|
| **Tableau de bord** | Indicateurs clés, métriques des modèles, comparaison entre valeurs réelles et prédites, statistiques par ville |
| **Explorateur de données** | Filtres, distributions, corrélations, analyse des valeurs manquantes, aperçu et export CSV |
| **Laboratoire ML** | Comparaison des modèles, MAE, MSE, RMSE, R², analyse des résidus, convergence et coefficients |
| **Estimation interactive** | Saisie des caractéristiques d’un logement et génération d’une estimation |
| **Import CSV** | Chargement d’un jeu de données respectant le schéma documenté |
| **Méthodologie** | Présentation du modèle de régression, du pipeline d’apprentissage et des métriques |

## Technologies utilisées

- **Python 3.10+**
- **Streamlit** — interface web interactive
- **Pandas** — manipulation des données
- **NumPy** — implémentation de la descente du gradient
- **scikit-learn** — prétraitement et régression linéaire
- **Plotly** — visualisations interactives
- **pytest** — tests automatisés

## Installation et lancement

### Prérequis

- Python 3.10 ou supérieur
- `pip`

### 1. Cloner le dépôt

```bash
git clone https://github.com/VOTRE_NOM/ImmoPredict.git
cd ImmoPredict
```

### 2. Créer un environnement virtuel

**Windows — PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Démarrer l’application

```bash
python -m streamlit run app.py
```

Ouvrir ensuite **http://localhost:8501** dans le navigateur.

Aucune clé API ni aucun compte externe n’est nécessaire.

## Utilisation

1. Ouvrir le tableau de bord pour consulter les indicateurs principaux.
2. Explorer les données et examiner les distributions et les corrélations.
3. Accéder au laboratoire ML pour comparer les différentes approches de régression.
4. Utiliser l’estimateur interactif pour saisir les caractéristiques d’un logement et obtenir une prédiction.
5. Importer un fichier CSV conforme au schéma documenté pour effectuer une analyse sur un autre jeu de données.

## Approche de machine learning

### Régression linéaire multiple

Le modèle estime une variable cible continue à partir de plusieurs caractéristiques :

\[
\widehat{y}_i = w_0 + \sum_{j=1}^{k} w_j x_{ij}
\]

Les paramètres sont estimés en minimisant l’erreur quadratique moyenne :

\[
\mathrm{MSE}(\mathbf{w}) =
\frac{1}{n}\sum_{i=1}^{n}(y_i-\widehat{y}_i)^2
\]

### Descente du gradient par lots

L’implémentation NumPy met à jour les paramètres du modèle de manière itérative :

\[
w_j^{(t+1)} =
w_j^{(t)}-\alpha
\frac{\partial \mathrm{MSE}}{\partial w_j}
\]

### Pipeline d’apprentissage

1. Validation du schéma du fichier CSV.
2. Séparation des données en ensembles d’entraînement et de test.
3. Imputation des valeurs manquantes numériques et catégorielles.
4. Standardisation des variables numériques et encodage *one-hot* des variables catégorielles.
5. Entraînement du modèle de régression scikit-learn et du modèle de descente du gradient NumPy.
6. Comparaison avec une référence fondée sur la moyenne des prix de l’ensemble d’entraînement.
7. Évaluation des performances sur l’ensemble de test.

Le prétraitement est ajusté sur les données d’entraînement, puis appliqué aux données de test afin d’éviter les fuites de données.

Pour davantage de détails, consulter [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Résultats de démonstration

Les résultats suivants sont reproductibles avec la configuration de démonstration incluse : graine aléatoire `42`, séparation 80/20, taux d’apprentissage `0.08` et 1 600 itérations.

| Modèle | MAE (TND) | RMSE (TND) | R² |
|---|---:|---:|---:|
| Régression linéaire — scikit-learn | 35 868 | 44 647 | 0,9203 |
| Descente du gradient — NumPy | 35 878 | 44 644 | 0,9203 |
| Référence — moyenne | 128 520 | 159 806 | -0,0212 |

Ces résultats illustrent le fonctionnement et la comparaison des modèles sur le jeu de démonstration fourni.

## Jeu de données

Le dépôt contient un jeu de données de démonstration reproductible : `data/tunisia_housing_SYNTHETIC.csv`. Il comprend 1 200 lignes et les variables suivantes :

| Colonne | Description |
|---|---|
| `area_m2` | Surface du logement en mètres carrés |
| `bedrooms` | Nombre de chambres |
| `bathrooms` | Nombre de salles de bain |
| `age_years` | Âge du logement en années |
| `floor` | Étage |
| `distance_center_km` | Distance au centre-ville en kilomètres |
| `city` | Ville |
| `property_type` | Type de bien |
| `parking` | Disponibilité d’un parking |
| `elevator` | Disponibilité d’un ascenseur |
| `price_tnd` | Prix du logement, en dinars tunisiens — variable cible |

Le dictionnaire des données et les règles d’importation sont détaillés dans [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).

### Générer un nouveau jeu de démonstration

```bash
python -m scripts.generate_dataset --rows 1200 --seed 2026
```

## Commandes utiles

**Entraîner les modèles et générer les métriques :**

```bash
python -m scripts.train
```

Cette commande met à jour `artifacts/metrics.json` et crée `artifacts/model.joblib`.

**Générer des prédictions à partir d’un fichier CSV :**

```bash
python -m scripts.predict \
  --input data/example_predictions.csv \
  --model artifacts/model.joblib \
  --output artifacts/predictions.csv
```

Exécuter d’abord la commande d’entraînement pour générer le fichier du modèle. Charger uniquement des fichiers `.joblib` provenant de sources fiables.

## Tests

Installer les dépendances de développement et lancer :

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Structure du projet

```text
ImmoPredict/
├── .github/
│   └── workflows/
│       └── tests.yml
├── app.py
├── assets/
│   └── style.css
├── artifacts/
│   └── metrics.json
├── data/
│   ├── example_predictions.csv
│   └── tunisia_housing_SYNTHETIC.csv
├── docs/
│   ├── assets/
│   ├── DATA_DICTIONARY.md
│   ├── DEMO_RESULTS.md
│   └── METHODOLOGY.md
├── immopredict/
├── scripts/
├── tests/
├── .gitignore
├── LICENSE
├── Makefile
├── requirements.txt
└── requirements-dev.txt
```

## Licence

Ce projet est distribué sous licence [MIT](LICENSE).
