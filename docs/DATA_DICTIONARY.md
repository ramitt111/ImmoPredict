# Dictionnaire des données — ImmoPredict

## Statut et provenance

Le fichier fourni `data/tunisia_housing_SYNTHETIC.csv` est **entièrement fictif**. Son code source est `immopredict/data.py`, fonction `generate_synthetic_housing`. Les noms de villes sont des catégories inventées dans un modèle de simulation et ne donnent **aucune information validée** sur les prix immobiliers de ces villes.

**Génération reproductible :** `python -m scripts.generate_dataset --rows 1200 --seed 2026`.

## Schéma attendu pour une importation CSV

| Nom | Unité | Type | Valeurs en démo | Traitement manquant |
|---|---|---|---|---|
| `area_m2` | m² | numérique | > 0 | médiane train |
| `bedrooms` | chambres | numérique | ≥ 0 | médiane train |
| `bathrooms` | salles de bain | numérique | ≥ 0 | médiane train |
| `age_years` | années | numérique | ≥ 0 | médiane train |
| `floor` | niveau | numérique | ≥ 0 | médiane train |
| `distance_center_km` | km | numérique | ≥ 0 | médiane train |
| `city` | — | catégorielle | ex. Tunis, Sousse | mode train |
| `property_type` | — | catégorielle | Appartement, Maison, Villa | mode train |
| `parking` | — | catégorielle | Oui / Non | mode train |
| `elevator` | — | catégorielle | Oui / Non | mode train |
| `price_tnd` | dinar tunisien | numérique (cible) | > 0 | **interdit** |

- Les champs doivent être séparés par des **virgules**, utiliser des valeurs numériques avec point décimal (`12.5`, pas `12,5`) et de préférence l'encodage UTF-8.
- Au moins **50 lignes** et au maximum **100 000 lignes** dans cette démo.
- Les variables explicatives peuvent avoir des cellules vides ; les colonnes entièrement vides sont refusées.
- Les colonnes supplémentaires sont ignorées.
- La cible `price_tnd` doit avoir au moins trois valeurs différentes pour que l'entraînement soit pertinent.
- Catégories inconnues dans l'ensemble test : encodage « tous zéro » pour la variable correspondante. Cela permet l'exécution, **pas** la validité scientifique de cette catégorie.

## Exemple de ligne (fictive)

```csv
area_m2,bedrooms,bathrooms,age_years,floor,distance_center_km,city,property_type,parking,elevator,price_tnd
110,3,2,8,2,5.5,Tunis,Appartement,Oui,Oui,385000
```

La ligne ci-dessus est **un exemple de format**, non un prix de transaction constaté.

## Limites d'échantillonnage

La simulation échantillonne des surfaces, âges, villes et types de logement, puis construit un prix à partir d'une combinaison linéaire de ces variables, à laquelle elle ajoute du bruit aléatoire. La régression multiple est donc volontairement adaptée à cette expérience pédagogique, ce qui facilite l'explication mathématique mais **ne prouve pas l'exactitude sur un marché réel**.
