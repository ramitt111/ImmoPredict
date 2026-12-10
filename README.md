<p align="center">
  <img src="docs/assets/hero-banner.png" alt="ImmoPredict — Data Mining 3DNI" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/ML-R%C3%A9gression%20lin%C3%A9aire-805AD5" alt="Régression linéaire">
  <img src="https://img.shields.io/badge/NumPy-Gradient%20Descent-4DABCF?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Tests-19%20passed-2EA44F" alt="19 tests passed">
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License">
</p>

<h3 align="center">Une application interactive pour explorer, entraîner et comparer des modèles de régression immobilière.</h3>

<p align="center">
  <strong>Mini-projet Data Mining · 3DNI · 2026</strong><br>
  Interface en français · Python · Streamlit · scikit-learn · NumPy · Plotly
</p>

> [!WARNING]
> **Données 100 % synthétiques.** Le jeu fourni contient 1 200 observations générées artificiellement. Les scores présentés mesurent uniquement la capacité des modèles à apprendre cette simulation. Ils ne décrivent pas le marché immobilier tunisien et ne doivent pas être utilisés pour estimer un vrai bien, prendre une décision financière ou conseiller un achat.

---

## ✨ Aperçu

<p align="center">
  <img src="docs/assets/data-overview.png" alt="Aperçu du jeu de données synthétique" width="100%">
</p>

<p align="center">
  <img src="docs/assets/model_results.png" alt="Résultats de régression et convergence du gradient" width="100%">
</p>

<p align="center">
  <img src="docs/assets/ml-pipeline.png" alt="Pipeline de traitement et de modélisation" width="100%">
</p>

<sub>Les visuels ci-dessus sont des graphiques et illustrations générés à partir du projet. Ils ne sont pas des captures d'écran de l'application Streamlit.</sub>

## 🎯 Objectif du projet

**Problématique :** peut-on estimer le prix théorique d'un logement à partir de plusieurs caractéristiques — surface, nombre de chambres, âge, ville, type de bien et équipements — au moyen d'un algorithme de Data Mining étudié en cours ?

ImmoPredict traite ce problème comme une **régression linéaire multiple**. Le projet met en parallèle :

- une régression par **moindres carrés ordinaires (MCO)** avec `scikit-learn` ;
- une implémentation pédagogique de la **descente du gradient batch**, développée en NumPy ;
- une baseline simple qui prédit la moyenne des prix du jeu d'entraînement.

Le projet comprend également une interface web Streamlit, un explorateur de données, un laboratoire de comparaison et un simulateur de scénarios.

## 🚀 Fonctionnalités

| Espace | Fonctionnalités |
|---|---|
| 🏡 **Tableau de bord** | Indicateurs clés, métriques du modèle, comparaison réel/prédit et répartition par ville |
| 🔎 **Explorer les données** | Filtres, distributions, corrélations, valeurs manquantes, aperçu et export CSV |
| 🧠 **Laboratoire ML** | Comparaison MCO / gradient / baseline, MAE, MSE, RMSE, R², résidus, convergence et coefficients |
| 💰 **Estimation interactive** | Formulaire de caractéristiques, estimation théorique et scénarios alternatifs |
| 📚 **Méthodologie** | Formulation mathématique, pipeline, métriques et limites d'interprétation |
| 📥 **Import CSV** | Possibilité de charger un jeu de données respectant le schéma défini |

## 🧰 Technologies

- **Python 3.10+**
- **Streamlit** — interface web interactive
- **Pandas** — manipulation des données
- **NumPy** — implémentation de la descente du gradient
- **scikit-learn** — prétraitement et régression MCO
- **Plotly** — visualisations interactives
- **pytest** — tests automatisés

## ⚡ Installation et lancement

### 1. Prérequis

- Python **3.10 ou supérieur**
- `pip`
- Un terminal ouvert à la racine du dossier `ImmoPredict`

### 2. Créer un environnement virtuel

**Windows — PowerShell :**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si l'activation PowerShell est bloquée, exécuter directement :

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux / macOS :**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Lancer l'application

```bash
python -m streamlit run app.py
```

Ouvrir ensuite **http://localhost:8501** dans le navigateur.

La base de démonstration est incluse dans le dépôt. Aucune clé API ni aucun compte externe n'est nécessaire.

## 🧭 Utilisation

1. **Tableau de bord** — consulter les indicateurs et les premières visualisations.
2. **Explorer les données** — filtrer les villes, examiner les distributions et les corrélations.
3. **Laboratoire ML** — comparer les trois approches sur le même jeu de test.
4. **Estimation interactive** — renseigner les caractéristiques d'un logement fictif et simuler une variation.
5. **Méthodologie** — consulter les équations, les étapes de traitement et les limites scientifiques.

Dans la barre latérale, il est également possible de modifier la graine aléatoire, la proportion du jeu de test et les paramètres du gradient.

## 🧠 Méthode de Data Mining

### Modèle de régression

Pour une observation \(i\), le modèle s'écrit :

\[
\widehat{y}_i = w_0 + \sum_{j=1}^{k} w_j x_{ij}
\]

Les paramètres sont estimés en minimisant l'erreur quadratique moyenne :

\[
\mathrm{MSE}(\mathbf{w}) =
\frac{1}{n}\sum_{i=1}^{n}(y_i-\widehat{y}_i)^2
\]

La descente du gradient met à jour les paramètres de façon itérative :

\[
w_j^{(t+1)} =
w_j^{(t)}-\alpha
\frac{\partial \mathrm{MSE}}{\partial w_j}
\]

### Pipeline expérimental

1. Validation du schéma CSV.
2. Séparation reproductible des données en **80 % train / 20 % test** par défaut.
3. Imputation des valeurs manquantes et standardisation des variables numériques.
4. Imputation et encodage *one-hot* des variables catégorielles.
5. Entraînement du modèle MCO et du gradient NumPy.
6. Comparaison avec une baseline fondée sur la moyenne du train.
7. Évaluation sur les observations du test, non utilisées pour ajuster le prétraitement.

**Point important :** les transformations sont ajustées sur le train uniquement, puis réutilisées sur le test et les nouvelles observations afin de limiter les fuites de données.

Pour les détails mathématiques et les hypothèses, voir [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## 📊 Résultats de démonstration

Configuration reproduite avec le fichier inclus : **1 200 observations**, 960 pour l'entraînement et 240 pour le test, graine `42`, taux d'apprentissage `0.08` et 1 600 itérations.

| Modèle | MAE (TND) | RMSE (TND) | R² |
|---|---:|---:|---:|
| MCO — scikit-learn | 35 868 | 44 647 | 0,9203 |
| Gradient — implémentation NumPy | 35 878 | 44 644 | 0,9203 |
| Baseline — moyenne du train | 128 520 | 159 806 | -0,0212 |

Ces valeurs sont reproductibles avec la configuration indiquée, mais elles **ne constituent pas une mesure de précision sur des transactions immobilières réelles**. Le jeu de données a été fabriqué pour illustrer une relation essentiellement linéaire.

## 🗃️ Données

Le fichier principal est `data/tunisia_housing_SYNTHETIC.csv`. Il comprend 1 200 lignes et les colonnes suivantes :

| Colonne | Description |
|---|---|
| `area_m2` | Surface en mètres carrés |
| `bedrooms` | Nombre de chambres |
| `bathrooms` | Nombre de salles de bain |
| `age_years` | Âge du logement, en années |
| `floor` | Étage |
| `distance_center_km` | Distance au centre, en kilomètres |
| `city` | Ville (catégorielle) |
| `property_type` | Type de bien |
| `parking` | Présence d'un parking |
| `elevator` | Présence d'un ascenseur |
| `price_tnd` | **Cible à prédire**, en dinars tunisiens |

Le dictionnaire complet, les contraintes d'import et un exemple de ligne sont disponibles dans [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).

### Régénérer les données

```bash
python -m scripts.generate_dataset --rows 1200 --seed 2026
```

## 🖥️ Commandes utiles

**Réentraîner les modèles et générer les métriques :**

```bash
python -m scripts.train
```

Cette commande met à jour `artifacts/metrics.json` et génère localement `artifacts/model.joblib`.

**Effectuer des prédictions sur un CSV sans colonne cible :**

```bash
python -m scripts.predict \
  --input data/example_predictions.csv \
  --model artifacts/model.joblib \
  --output artifacts/predictions.csv
```

Lancer d'abord `python -m scripts.train` pour créer le modèle. Pour des raisons de sécurité, ne jamais charger un fichier `.joblib` provenant d'une source non fiable : ce format de sérialisation peut exécuter du code lors du chargement.

## 🧪 Tests

Installer les dépendances de développement et exécuter :

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

**État vérifié lors de la préparation du dépôt : 19 tests réussis.**

## 📁 Structure du dépôt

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
│   │   ├── hero-banner.png
│   │   ├── data-overview.png
│   │   ├── model_results.png
│   │   └── ml-pipeline.png
│   ├── DATA_DICTIONARY.md
│   ├── DEMO_RESULTS.md
│   ├── METHODOLOGY.md
│   ├── PRESENTATION_GUIDE.md
│   └── SUBMISSION_CHECKLIST.md
├── immopredict/
│   ├── charts.py
│   ├── config.py
│   ├── data.py
│   └── model.py
├── scripts/
│   ├── generate_dataset.py
│   ├── predict.py
│   └── train.py
├── tests/
├── .gitignore
├── LICENSE
├── Makefile
├── requirements.txt
├── requirements-dev.txt
├── run_linux_mac.sh
├── run_windows.bat
└── README.md
```

## ⚠️ Limites et améliorations possibles

- Le jeu de démonstration est entièrement synthétique : une validation externe sur des transactions réelles serait indispensable avant toute conclusion sur un marché.
- Un score R² élevé sur des données simulées ne prouve pas que le modèle saura estimer un logement réel.
- Une corrélation ou un coefficient de régression ne démontre pas une relation causale.
- Une régression linéaire peut produire des valeurs théoriques négatives ou peu plausibles hors du domaine d'entraînement.
- Des extensions possibles : collecte documentée de données réelles, validation croisée, validation temporelle, analyse des erreurs par sous-groupes et comparaison avec d'autres algorithmes vus en cours.

## 🎓 Références pédagogiques

- L. Ben Romdhane, *Modèles de Régression*, cours de Data Mining 3DNI, chapitre 3.
- L. Ben Romdhane, *Prétraitement des données*, cours de Data Mining 3DNI, chapitre 2.
- Énoncé du mini-projet Data Mining 3DNI 2026 fourni pour le projet.

## 👥 Équipe

À compléter avant le dépôt GitHub :

| Étudiant(e) | Classe |
|---|---|
| `[Nom Prénom 1]` | `3DNI` |
| `[Nom Prénom 2]` | `3DNI` |
| `[Nom Prénom 3 — facultatif]` | `3DNI` |

## 📬 Préparation du rendu

Avant la remise, compléter les noms et prénoms de l'équipe, vérifier le dépôt public et ajouter son URL réelle. L'énoncé demande un groupe de **3 étudiants maximum** et un email contenant les noms, la classe, le titre du sujet et le lien GitHub.

**Échéance indiquée dans l'énoncé : 12 décembre 2026 à 23 h 59.**  
Adresse de remise : `yassine-net@hotmail.fr`.

## 📄 Licence

Ce projet est distribué sous licence [MIT](LICENSE).
