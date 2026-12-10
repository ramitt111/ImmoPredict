# Résultats vérifiables sur la démo **synthétique**

Ces valeurs ont été calculées en exécutant `python -m scripts.train` sur le fichier CSV inclus. Elles ne sont **pas** des métriques de ventes immobilières réelles.

- Observations : **1 200** (960 train / 240 test)
- Graine : **42** ; part du test : **20 %** ; alpha : **0,08** ; max : **1600** itérations

| Approche | MAE (TND) | MSE (TND²) | RMSE (TND) | R² |
|---|---:|---:|---:|---:|
| MCO (scikit-learn) | 35 868 | 1 993 348 946 | 44 647 | 0.9203 |
| Gradient (maison) | 35 878 | 1 993 052 801 | 44 644 | 0.9203 |
| Baseline (moyenne) | 128 520 | 25 538 076 104 | 159 806 | -0.0212 |

**Interprétation :** les deux régressions sont meilleures que la baseline sur cette génération fictive. Le gradient peut avoir un léger avantage apparent dû au caractère fini de la convergence et aux fluctuations du jeu test : il ne faut pas en déduire une supériorité structurelle.

![Graphiques réels calculés à partir du jeu de données synthétique](assets/model_results.png)

Pour reproduire :

```bash
python -m scripts.generate_dataset --rows 1200 --seed 2026
python -m scripts.train
python -m pytest -q
```

Une autre graine, un autre dataset ou un autre jeu de versions peuvent modifier les métriques.
