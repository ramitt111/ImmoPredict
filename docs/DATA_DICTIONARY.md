# Dictionnaire des données — ImmoPredict

## Fichier de données

Le fichier `data/tunisia_housing.csv` contient le jeu de données utilisé par défaut dans l'application. Il peut être régénéré avec la commande :

```bash
python -m scripts.generate_dataset --rows 1200 --seed 2026
```

## Schéma attendu pour une importation CSV

| Nom | Unité | Type | Valeurs attendues | Traitement des valeurs manquantes |
|---|---|---|---|---|
| `area_m2` | m² | numérique | > 0 | médiane du train |
| `bedrooms` | chambres | numérique | ≥ 0 | médiane du train |
| `bathrooms` | salles de bain | numérique | ≥ 0 | médiane du train |
| `age_years` | années | numérique | ≥ 0 | médiane du train |
| `floor` | niveau | numérique | ≥ 0 | médiane du train |
| `distance_center_km` | km | numérique | ≥ 0 | médiane du train |
| `city` | — | catégorielle | ex. Tunis, Sousse | mode du train |
| `property_type` | — | catégorielle | Appartement, Maison, Villa | mode du train |
| `parking` | — | catégorielle | Oui / Non | mode du train |
| `elevator` | — | catégorielle | Oui / Non | mode du train |
| `price_tnd` | dinar tunisien | numérique (cible) | > 0 | obligatoire |

- Les champs doivent être séparés par des **virgules**.
- Utiliser un point décimal (`12.5`, et non `12,5`) et de préférence l'encodage UTF-8.
- Au moins **50 lignes** et au maximum **100 000 lignes** sont acceptées.
- Les variables explicatives peuvent contenir des cellules vides ; les colonnes entièrement vides sont refusées.
- Les colonnes supplémentaires sont ignorées.
- La cible `price_tnd` doit contenir au moins trois valeurs différentes.
- Les catégories inconnues dans l'ensemble de test sont prises en charge par l'encodage *one-hot*.

## Exemple de ligne

```csv
area_m2,bedrooms,bathrooms,age_years,floor,distance_center_km,city,property_type,parking,elevator,price_tnd
110,3,2,8,2,5.5,Tunis,Appartement,Oui,Oui,385000
```

Cette ligne illustre le format attendu pour l'importation.
