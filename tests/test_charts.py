import numpy as np
from immopredict.charts import city_distribution, predicted_vs_real, residuals, plot_correlation, convergence
from immopredict.data import generate_synthetic_housing


def test_figures_have_traces():
    df=generate_synthetic_housing(60)
    figs=[city_distribution(df),plot_correlation(df),predicted_vs_real(np.array([1,3,4]),np.array([2,2,5])),
          residuals(np.array([1,3,4]),np.array([2,2,5])),convergence([1,.5,.2])]
    assert all(len(f.data)>0 for f in figs)
