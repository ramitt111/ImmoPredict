"""ImmoPredict — 3DNI Data Mining mini-project (Streamlit web application).

Launch: streamlit run app.py

Important: the included data is SYNTHETIC. Predictions are teaching examples,
NOT real housing valuations or purchase/investment advice.
"""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from immopredict.charts import (
    city_distribution, city_scatter, convergence, plot_correlation,
    predicted_vs_real, residuals, scenario_chart, top_coefficients,
)
from immopredict.config import (
    CATEGORICAL_FEATURES, DEMO_CSV, FEATURES, FRENCH_LABELS,
    NUMERIC_FEATURES, PROPERTY_TYPES, TARGET,
)
from immopredict.data import DataValidationError, quality_summary, validate_housing_csv
from immopredict.model import Experiment, fit_experiment

st.set_page_config(
    page_title="ImmoPredict | Data Mining 3DNI", page_icon="🏠",
    layout="wide", initial_sidebar_state="expanded",
)

CSS = Path(__file__).parent / "assets" / "style.css"
st.markdown(f"<style>{CSS.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_sample() -> pd.DataFrame:
    return validate_housing_csv(pd.read_csv(DEMO_CSV))


@st.cache_resource(show_spinner=False, max_entries=5)
def train_cached(df: pd.DataFrame, test_size: float, seed: int,
                 lr: float, iters: int) -> Experiment:
    return fit_experiment(df, test_size=test_size, seed=seed,
                          learning_rate=lr, max_iter=iters)


def fmt_tnd(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ") + " TND"


def section(kicker: str, heading: str) -> None:
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{heading}</div>',
                unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="info-strip">{text}</div>', unsafe_allow_html=True)


def render_plot(fig) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False,
       "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def nav_sidebar():
    st.sidebar.markdown('<div class="brand">⌂ Immo<span>Predict</span></div>'
                        '<div class="brand-sub">DATA MINING LAB · 3DNI</div>', unsafe_allow_html=True)
    page = st.sidebar.radio("NAVIGATION", [
        "🏡  Tableau de bord", "🔎  Explorer les données",
        "🧠  Laboratoire ML", "💰  Estimation interactive", "📚  Méthodologie",
    ], label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.markdown("#### 📁 Source des données")
    source = st.sidebar.radio("Jeu de données", ["Démo synthétique", "Importer mon CSV"],
                              label_visibility="collapsed")
    uploaded = None
    if source == "Importer mon CSV":
        uploaded = st.sidebar.file_uploader("Fichier CSV conforme au schéma", type=["csv"],
                                          help="Les 11 colonnes requises figurent dans le dictionnaire des données.")
        st.sidebar.caption("Un CSV doit contenir les 10 variables explicatives et price_tnd (≥ 50 lignes).")
    st.sidebar.divider()
    st.sidebar.markdown("#### ⚙️ Configuration du modèle")
    test_size = st.sidebar.slider("Part du test (%)", 10, 40, 20, 5)
    seed = int(st.sidebar.number_input("Graine aléatoire", min_value=0, max_value=9999, value=42))
    algorithm = st.sidebar.selectbox("Prédicteur actif", ["MCO (scikit-learn)", "Gradient (maison)"])
    with st.sidebar.expander("Paramètres descente du gradient"):
        lr = st.slider("Taux d'apprentissage α", min_value=0.01, max_value=0.20,
                       value=0.08, step=0.01)
        iters = st.slider("Itérations max.", 400, 3000, 1600, 200)
    st.sidebar.divider()
    st.sidebar.caption("📌 Uniquement pour démonstration et enseignement. Aucun prix réel du marché n'est revendiqué.")
    return page, source, uploaded, test_size / 100, seed, algorithm, lr, iters


page, source, uploaded, test_size, seed, algorithm, lr, iters = nav_sidebar()

try:
    if source == "Importer mon CSV" and uploaded is not None:
        if uploaded.size > 8 * 1024 * 1024:
            raise DataValidationError("Fichier trop volumineux (maximum 8 Mo).")
        df = validate_housing_csv(pd.read_csv(BytesIO(uploaded.getvalue())))
        data_kind = "CSV utilisateur (données non vérifiées)"
    else:
        df = load_sample()
        data_kind = "Démo 100 % synthétique"
        if source == "Importer mon CSV":
            st.info("Aucun CSV importé : les données synthétiques restent affichées en attendant un fichier valide.")
except (DataValidationError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
    st.error(f"Impossible d'utiliser ce jeu de données : {exc}")
    st.info("Télécharge le CSV d'exemple dans le panneau latéral et respecte ses en-têtes.")
    st.stop()

with st.sidebar:
    st.download_button("⬇️ Télécharger le CSV d'exemple", data=load_sample().to_csv(index=False).encode("utf-8"),
                       file_name="immopredict_demo_SYNTHETIC.csv", mime="text/csv", use_container_width=True)

with st.spinner("Entraînement et évaluation des régressions…"):
    try:
        experiment = train_cached(df, test_size, seed, lr, iters)
    except Exception as exc:
        st.error(f"Échec de l'entraînement : {exc}")
        st.stop()

metrics = experiment.metrics[algorithm]

st.markdown('''<div class="hero">
  <div class="eyebrow">▰  DATA MINING MINI-PROJECT · ISITCOM 3DNI</div>
  <h1>ImmoPredict<span style="color:#38D9D2">.</span><br>Comprendre le prix d'un logement.</h1>
  <p>Analyse de données, régression linéaire multiple et estimation interactive dans un seul laboratoire visuel.</p>
</div>''', unsafe_allow_html=True)

if data_kind.startswith("Démo"):
    note("🧪 <b>Mode pédagogique :</b> les 1 200 observations sont générées artificiellement. Les estimations ne sont pas des prix observés en Tunisie.")
else:
    note("📥 <b>CSV externe :</b> la qualité, la provenance et la représentativité de ces données restent à vérifier avant toute interprétation.")


if page.startswith("🏡"):
    section("01 / VUE D'ENSEMBLE", "Les données en un regard")
    a,b,c,d = st.columns(4)
    a.metric("Biens dans la base", f"{len(df):,}".replace(",", " "))
    b.metric("Prix médian", fmt_tnd(df[TARGET].median()))
    c.metric("Surface médiane", f"{df['area_m2'].median():.0f} m²")
    d.metric("Villes / catégories", str(df['city'].nunique()))
    section("PERFORMANCES", "La régression prédictive")
    a,b,c,d = st.columns(4)
    a.metric("R² sur le test", f"{metrics['R²']:.3f}")
    b.metric("MAE sur le test", fmt_tnd(metrics['MAE']))
    c.metric("RMSE sur le test", fmt_tnd(metrics['RMSE']))
    d.metric("Taille de l'échantillon test", f"{len(experiment.y_test)}")
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        render_plot(predicted_vs_real(experiment.y_test, experiment.predictions_test[algorithm]))
    with right:
        render_plot(city_distribution(df))
    section("PARCOURS", "Tout ce que propose ImmoPredict")
    cols = st.columns(3, gap="medium")
    cards = [
        ("🔎", "Exploration visuelle", "Graphiques interactifs, corrélations et contrôle des valeurs manquantes."),
        ("🧠", "Modèles comparés", "Moindres carrés, gradient codé à la main, baseline et métriques du test."),
        ("💰", "Scénarios immobiliers", "Estimation à la demande et comparaison de deux biens théoriques."),
    ]
    for col,(emoji,title,desc) in zip(cols,cards):
        col.markdown(f'<div class="feature-card"><div class="emoji">{emoji}</div>'
            f'<div class="name">{title}</div><div class="desc">{desc}</div></div>', unsafe_allow_html=True)

elif page.startswith("🔎"):
    section("02 / EXPLORATION", "Explorer le dataset")
    first, second, third = st.columns(3)
    first.metric("Lignes", f"{len(df)}")
    second.metric("Valeurs manquantes", str(int(df.isna().sum().sum())))
    third.metric("Doublons complets", str(int(df.duplicated().sum())))
    st.caption(f"Source active : {data_kind} · 10 variables explicatives + une cible continue.")
    city_options = sorted(df["city"].dropna().astype(str).unique())
    selected_cities = st.multiselect("Filtrer par ville", options=city_options, default=city_options)
    filtered = df.loc[df["city"].isin(selected_cities)]
    if filtered.empty:
        st.warning("Sélectionne au moins une ville pour voir les graphiques.")
    else:
        left,right = st.columns([1.13,1], gap="large")
        with left:
            feature = st.selectbox("Comparer le prix avec", NUMERIC_FEATURES,
                                   format_func=lambda x:FRENCH_LABELS[x])
            render_plot(city_scatter(filtered, feature))
        with right:
            render_plot(city_distribution(filtered))
        render_plot(plot_correlation(filtered))
    section("QUALITÉ", "État des colonnes et échantillon")
    left,right = st.columns([.85,1.4], gap="large")
    with left:
        st.dataframe(quality_summary(df), hide_index=True, use_container_width=True)
    with right:
        st.dataframe(df.head(15).rename(columns=FRENCH_LABELS),
                     hide_index=True, use_container_width=True, height=320)
    st.download_button("⬇️ Exporter les données affichées", data=df.to_csv(index=False).encode("utf-8"),
                       file_name="immopredict_data.csv", mime="text/csv")

elif page.startswith("🧠"):
    section("03 / MODEL LAB", "Tester la qualité du modèle")
    st.markdown("Les données sont séparées **avant** l'imputation, la standardisation et le one-hot encoding, pour éviter les fuites de données.")
    col1,col2,col3,col4 = st.columns(4)
    col1.metric("Entraînement", len(experiment.y_train))
    col2.metric("Test indépendant", len(experiment.y_test))
    col3.metric("R² du modèle", f"{metrics['R²']:.4f}")
    col4.metric("MAE", fmt_tnd(metrics["MAE"]))
    frame = pd.DataFrame.from_dict(experiment.metrics, orient="index")
    frame.index.name = "Approche"
    st.dataframe(frame.style.format({"MAE":"{:,.0f}","MSE":"{:,.0f}","RMSE":"{:,.0f}","R²":"{:.4f}"}), use_container_width=True)
    left,right = st.columns(2, gap="large")
    with left:
        render_plot(predicted_vs_real(experiment.y_test, experiment.predictions_test[algorithm]))
    with right:
        render_plot(residuals(experiment.y_test, experiment.predictions_test[algorithm]))
    left,right = st.columns(2, gap="large")
    with left:
        render_plot(convergence(experiment.models["Gradient (maison)"].loss_history_))
        gd = experiment.models["Gradient (maison)"]
        st.caption(f"Gradient codé dans immopredict/model.py : {gd.n_iter_} itérations, α = {gd.learning_rate:.2f}. MSE tracée sur la cible standardisée.")
    with right:
        render_plot(top_coefficients(experiment.coefficients(algorithm)))
        st.caption("Les variables numériques sont standardisées : leurs coefficients indiquent l'effet d'un écart-type, pas celui d'un m². Les catégories sont encodées en 0/1 avec catégorie de référence.")
    report = {"source":data_kind,"n_total":len(df),"n_train":len(experiment.y_train),
              "n_test":len(experiment.y_test),"seed":seed,"test_size":test_size,
              "metrics_test":experiment.metrics,
              "gradient_iterations":experiment.models["Gradient (maison)"].n_iter_}
    st.download_button("⬇️ Télécharger le rapport des métriques (.json)",
                       data=json.dumps(report,indent=2,ensure_ascii=False).encode("utf-8"),
                       file_name="immopredict_metrics.json",mime="application/json")
    st.info("Les performances mesurées sur un dataset synthétique ne prouvent pas une performance sur des ventes réelles. Pour un usage sérieux, il faut des données réelles fiables et une validation externe.")

elif page.startswith("💰"):
    section("04 / SIMULATEUR", "Estimer et comparer deux scénarios")
    st.markdown("Définis un bien immobilier. Le modèle calcule le prix théorique, puis simule une modification *toutes choses égales par ailleurs*.")
    left,right = st.columns(2,gap="large")
    with left:
        st.markdown("#### 🏠 Caractéristiques du bien")
        cities = sorted(df["city"].dropna().astype(str).unique())
        kinds = sorted(df["property_type"].dropna().astype(str).unique())
        city = st.selectbox("Ville",cities,index=cities.index("Tunis") if "Tunis" in cities else 0)
        prop_type = st.selectbox("Type de bien",kinds,
            index=kinds.index("Appartement") if "Appartement" in kinds else 0)
        area = st.number_input("Surface (m²)",min_value=10.0,max_value=2000.0,value=105.0,step=5.0)
        bedrooms = st.number_input("Nombre de chambres", min_value=0,max_value=20,value=3,step=1)
        bathrooms = st.number_input("Nombre de salles de bain", min_value=0,max_value=10,value=2,step=1)
    with right:
        st.markdown("#### ✨ Localisation et équipements")
        age = st.number_input("Âge du logement (années)", min_value=0,max_value=200,value=8)
        floor = st.number_input("Étage",min_value=0,max_value=80,value=2)
        distance = st.number_input("Distance du centre (km)", min_value=0.0,max_value=200.0,value=5.0,step=0.5)
        parking_choices = sorted(df["parking"].dropna().astype(str).unique())
        elevator_choices = sorted(df["elevator"].dropna().astype(str).unique())
        parking = st.selectbox("Parking", parking_choices, index=parking_choices.index("Oui") if "Oui" in parking_choices else 0)
        elevator = st.selectbox("Ascenseur", elevator_choices, index=elevator_choices.index("Oui") if "Oui" in elevator_choices else 0)
    property_row = {
        "area_m2":float(area), "bedrooms":int(bedrooms),"bathrooms":int(bathrooms),
        "age_years":int(age),"floor":int(floor),"distance_center_km":float(distance),
        "city":city,"property_type":prop_type,"parking":parking,"elevator":elevator,
    }
    out_of_range = [FRENCH_LABELS[col] for col in NUMERIC_FEATURES
                    if property_row[col] < df[col].min() or property_row[col] > df[col].max()]
    if out_of_range:
        st.warning("⚠️ Extrapolation hors des valeurs d'entraînement : " + ", ".join(out_of_range) + ".")
    base_price = float(experiment.predict(pd.DataFrame([property_row]),algorithm)[0])
    st.divider()
    left,right = st.columns([.95,1.05],gap="large")
    with left:
        st.markdown("#### 🔬 Que se passe-t-il si…")
        variants = [
            "Augmenter la surface de 20 m²", "Ajouter une chambre",
            "Ajouter un parking (Oui)", "Rajeunir le logement de 5 ans",
            "Se rapprocher du centre de 2 km", "Ajouter un ascenseur (Oui)",
        ]
        variant = st.selectbox("Variation à simuler", variants)
        alternative = property_row.copy()
        if variant.startswith("Augmenter"):
            alternative["area_m2"] += 20
        elif variant.startswith("Ajouter une chambre"):
            alternative["bedrooms"] += 1
        elif variant.startswith("Ajouter un parking"):
            alternative["parking"] = "Oui" if "Oui" in parking_choices else parking
        elif variant.startswith("Rajeunir"):
            alternative["age_years"] = max(0,alternative["age_years"]-5)
        elif variant.startswith("Se rapprocher"):
            alternative["distance_center_km"] = max(0,alternative["distance_center_km"]-2)
        else:
            alternative["elevator"] = "Oui" if "Oui" in elevator_choices else elevator
        alt_price = float(experiment.predict(pd.DataFrame([alternative]),algorithm)[0])
        st.metric("Estimation du bien",fmt_tnd(base_price))
        st.metric("Avec modification",fmt_tnd(alt_price),delta=fmt_tnd(alt_price-base_price))
        if min(base_price,alt_price) < 0:
            st.error("Valeur négative théorique : l'entrée est hors domaine. La régression linéaire n'impose pas de positivité.")
        st.caption("Différence simulée, pas effet causal prouvé. Pour des données synthétiques, il s'agit d'une illustration purement pédagogique.")
    with right:
        render_plot(scenario_chart(base_price,alt_price))
    csv_out = pd.DataFrame([
        {**property_row,"scenario":"Référence","estimated_price_tnd":round(base_price,2)},
        {**alternative,"scenario":variant,"estimated_price_tnd":round(alt_price,2)},
    ])
    st.download_button("⬇️ Exporter la comparaison (.csv)",
                       data=csv_out.to_csv(index=False).encode("utf-8"),
                       file_name="immopredict_scenarios.csv",mime="text/csv")

else:
    section("05 / SCIENCE & VALIDATION", "Méthodologie scientifique")
    st.markdown("### 1. Formulation — régression linéaire multiple")
    st.markdown("Conformément au **chapitre 3 — Modèles de Régression**, on modélise le prix d'un logement comme une combinaison linéaire de ses caractéristiques :")
    st.latex(r"\widehat{y}_i = w_0 + \sum_{j=1}^{k} w_j x_{ij}")
    st.markdown("Les attributs numériques (surface, âge, etc.) et catégoriels (ville, type, équipements) sont transformés en variables adaptées à la régression.")
    st.markdown("### 2. Minimisation de l'erreur quadratique moyenne")
    st.latex(r"\mathrm{MSE}(\mathbf{w})=\frac{1}{n}\sum_{i=1}^{n}(y_i-\widehat{y}_i)^2")
    st.latex(r"w_j^{(t+1)}=w_j^{(t)}-\alpha\frac{\partial\mathrm{MSE}}{\partial w_j}")
    st.latex(r"\frac{\partial\mathrm{MSE}}{\partial w_j}=\frac{2}{n}\sum_{i=1}^n(\widehat y_i-y_i)x_{ij}")
    st.caption("Pour w₀, remplacer xᵢⱼ par 1. Notre version codée à la main utilise le gradient batch. La cible est standardisée pour stabiliser les itérations.")
    st.markdown("### 3. Chaîne expérimentale (sans fuite de données)")
    st.code("CSV brut → validation → découpage train/test\n"
            "                           ↓\n"
            "                   Train uniquement :\n"
            "          imputation + standardisation\n"
            "                  + one-hot\n"
            "                           ↓\n"
            "      MCO (sklearn)  /  gradient maison\n"
            "                           ↓\n"
            "              Prédiction du test\n"
            "                           ↓\n"
            "          MSE / MAE / RMSE / R²",language="text")
    st.markdown("### 4. Interpréter les métriques")
    st.latex(r"\mathrm{MAE} = \frac{1}{m}\sum_{i=1}^{m}|y_i-\widehat y_i|")
    st.latex(r"\mathrm{RMSE} = \sqrt{\frac{1}{m}\sum_{i=1}^{m}(y_i-\widehat y_i)^2}")
    st.latex(r"R^2 = 1-\frac{\sum_i(y_i-\widehat y_i)^2}{\sum_i(y_i-\overline y)^2}")
    st.markdown("### 5. Limites et validité")
    st.warning("La base fournie est **entièrement simulée**. Même si le score R² est élevé, il ne constitue pas une preuve de fiabilité sur le marché immobilier tunisien. Les prix réels changent dans le temps et peuvent dépendre de variables non observées.")
    st.markdown("**Pour aller vers une étude réelle :** collecter des transactions traçables, contrôler les doublons et les unités, vérifier les droits des données, séparer train/test chronologiquement lorsque pertinent, analyser les dérives et valider sur une source externe.")
    st.markdown("**Référence pédagogique :** L. Ben Romdhane, *Modèles de Régression*, cours Data Mining 3DNI, chap. 3, p. 5–11 (régression linéaire et gradient). Prétraitement : chap. 2.")

st.markdown('<div class="footer">ImmoPredict v1.0 · Projet pédagogique 3DNI · '
            'Python · Streamlit · scikit-learn · Données synthétiques ≠ prix réels</div>',
            unsafe_allow_html=True)
