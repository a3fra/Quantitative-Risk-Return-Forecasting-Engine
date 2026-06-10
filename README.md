# Quantitative Risk & Return Forecasting Engine

An end-to-end data engineering and statistical modeling pipeline that leverages **Spectral Decomposition** and **Bayesian Inference** to resolve high-dimensional feature collinearity and quantify forecasting risk. 

This project bridges rigorous mathematical theory with production-ready data systems to provide human-centered, risk-aware organizational insights.

---

## Technical Workflow & Mathematical Architecture

### 1. Dimensionality Reduction (The Spectral Theorem)
In raw macroeconomic and marketing datasets, feature sets often exhibit severe **multicollinearity** (e.g., highly correlated marketing channels moving in tandem), which destabilizes standard linear estimation. 

To eliminate this data noise without sacrificing information, this pipeline constructs a symmetric sample covariance matrix $\Sigma$ and applies the **Spectral Theorem** to orthogonally diagonalize it:

$$\Sigma = Q \Lambda Q^T$$

Where:
* $Q$ is the orthogonal matrix of eigenvectors (Principal Components).
* $\Lambda$ is the diagonal matrix of sorted eigenvalues, quantifying the variance explained by each axis.

The pipeline extracts the dominant eigenvector ($\lambda_1 \approx 2.97$, capturing **99.1% of total system variance**) and projects the standardized feature space into a single independent vector ($PC1$), completely removing collinearity constraints.

### 2. Probabilistic Inference (Bayesian Regression)
Instead of outputting standard rigid point predictions that obscure systemic risk, the compressed orthogonal feature is fed into a Bayesian Inference Engine implemented via `PyMC`. 

#### Model Architecture:
* **Priors:** Weakly informative Gaussian and Half-Gaussian distributions to allow empirical data to drive posterior discovery.
  $$\beta \sim \text{Normal}(\mu=0, \sigma=1)$$
  $$\alpha \sim \text{Normal}(\mu=0, \sigma=1)$$
  $$\epsilon \sim \text{HalfNormal}(\sigma=1)$$
* **Likelihood:** $\text{Observed Sales} \sim \text{Normal}(\mu = \alpha + \beta \cdot PC1, \sigma = \epsilon)$
* **Sampling:** Markov Chain Monte Carlo (MCMC) utilizing the No-U-Turn Sampler (NUTS) to generate explicit posterior distributions.

---

## Performance & Insights Summary

```text
=== THE HUMANE INSIGHT ===
For every 1 unit increase in our core marketing engine (PC1):
-> Expected Sales Increase: $352.97
-> 94% Risk Boundaries (HDI): $342.99 to $363.29
```

## Interactive Tableau Dashboard

[![Quantitative Marketing Engine Dashboard](dashboard.png)](https://public.tableau.com/views/marketing_spectral_bayes_dashboard/RiskForecastOverview?:language=en-US&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link)

*Click the image above to explore the fully interactive version on Tableau Public.*