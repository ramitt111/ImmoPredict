# Résultats de l'expérience

Les valeurs ci-dessous ont été obtenues en exécutant `python -m scripts.train` sur le fichier de données inclus.

- Observations : **1 200** (960 pour l'entraînement / 240 pour le test)
- Graine aléatoire : **42**
- Part du jeu de test : **20 %**
- Taux d'apprentissage : **0,08**
- Nombre maximal d'itérations : **1 600**

| Approche | MAE (TND) | MSE (TND²) | RMSE (TND) | R² |
|---|---:|---:|---:|---:|
| MCO (scikit-learn) | 35 868 | 1 993 348 946 | 44 647 | 0,9203 |
| Descente du gradient (NumPy) | 35 878 | 1 993 052 801 | 44 644 | 0,9203 |
| Référence (moyenne) | 128 520 | 25 538 076 104 | 159 806 | -0,0212 |

**Interprétation :** les deux modèles de régression obtiennent des résultats proches et surpassent la référence fondée sur la moyenne pour cette configuration. La proximité des métriques permet également d'observer la convergence de l'implémentation NumPy vers la solution des moindres carrés.

![Comparaison des valeurs observées et estimées et convergence du gradient](assets/model_results.png)

## Reproduire l'expérience

```bash
python -m scripts.generate_dataset --rows 1200 --seed 2026
python -m scripts.train
python -m pytest -q
```

Les métriques peuvent varier selon la graine, la configuration et le jeu de données utilisé.
