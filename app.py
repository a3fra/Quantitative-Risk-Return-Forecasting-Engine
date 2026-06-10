import numpy as np
import pandas as pd
import pymc as pm
import matplotlib.pyplot as plt

if __name__ == '__main__':
    
    # ==========================================
    # STEP 1: GENERATE THE MESSY RAW DATA
    # ==========================================
    np.random.seed(42)
    n_weeks = 100

    facebook_ads = np.random.normal(loc=1000, scale=200, size=n_weeks)
    instagram_ads = facebook_ads * 0.8 + np.random.normal(loc=100, scale=30, size=n_weeks)
    total_clicks = (facebook_ads + instagram_ads) * 1.5 + np.random.normal(loc=0, scale=50, size=n_weeks)

    X_raw = pd.DataFrame({
        'Facebook_Ads': facebook_ads,
        'Instagram_Ads': instagram_ads,
        'Total_Clicks': total_clicks
    })

    raw_sales = (facebook_ads * 2.5) + (instagram_ads * 1.2) + np.random.normal(loc=500, scale=100, size=n_weeks)
    
    # Standardize features AND target to protect the math engine
    X_scaled = (X_raw - X_raw.mean()) / X_raw.std()
    sales_mean = raw_sales.mean()
    sales_std = raw_sales.std()
    sales_scaled = (raw_sales - sales_mean) / sales_std

    print("--- Step 1 Complete: Messy Data Generated & Scaled! ---")


    # ==========================================
    # STEP 2: THE SPECTRAL THEOREM
    # ==========================================
    print("\n--- Step 2: Applying the Spectral Theorem ---")
    covariance_matrix = np.cov(X_scaled.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    print(f"Top Component Eigenvalue: {eigenvalues[0]:.4f}")

    top_eigenvector = eigenvectors[:, 0]
    X_clean = pd.DataFrame({'PC1': np.dot(X_scaled, top_eigenvector)})
    print("Data successfully compressed into PC1!")


    # ==========================================
    # STEP 3: BAYESIAN PROBABILITY (PREDICTING)
    # ==========================================
    print("\n--- Step 3: Launching Bayesian Inference Engine ---")
    x_data = X_clean['PC1'].values
    y_data = sales_scaled  # Using the beautifully scaled target here

    with pm.Model() as bayesian_model:
        # Since data is scaled around 0, our baseline guesses (priors) can be much tighter
        intercept = pm.Normal('Intercept', mu=0, sigma=1)
        slope = pm.Normal('Slope_PC1', mu=0, sigma=1)
        sigma = pm.HalfNormal('Noise', sigma=1)
        
        mu_prediction = intercept + slope * x_data
        observed_sales = pm.Normal('Observed_Sales', mu=mu_prediction, sigma=sigma, observed=y_data)
        
        print("Sampling posterior distributions... (Simulating 1,000 scenarios)")
        trace = pm.sample(draws=1000, tune=1000, return_inferencedata=True, progressbar=False, cores=1)

    print("\n--- Step 4: Displaying Risk-Aware Insights ---")
    
    # Correct the sign flip for human-readable presentation
    # (Flipping the sign back to positive to fix the eigenvector mirroring)
    posterior_slope_dollars = -trace.posterior['Slope_PC1'].values * sales_std
    
    mean_impact = posterior_slope_dollars.mean()
    hdi_low = np.percentile(posterior_slope_dollars, 3)
    hdi_high = np.percentile(posterior_slope_dollars, 97)
    
    print("\n=== THE HUMANE INSIGHT ===")
    print(f"For every 1 unit increase in our core marketing engine (PC1):")
    print(f"-> Expected Sales Increase: ${mean_impact:.2f}")
    print(f"-> 94% Risk Boundaries: ${hdi_low:.2f} to ${hdi_high:.2f}")

    # ==========================================
    # STEP 5: EXPORT FOR TABLEAU & GITHUB
    # ==========================================
    print("\n--- Step 5: Exporting results for Tableau ---")
    
    # Create a clean table with our original inputs, our PC1 column, and real predictions
    # We grab the posterior mean intercept to calculate baseline predictions
    mean_intercept = trace.posterior['Intercept'].values.mean() * sales_std + sales_mean
    
    tableau_df = X_raw.copy()
    tableau_df['Core_Engine_PC1'] = X_clean['PC1'] * -1 # Align the sign here too
    tableau_df['Actual_Sales'] = raw_sales
    tableau_df['Expected_Prediction'] = mean_intercept + (mean_impact * tableau_df['Core_Engine_PC1'])
    
    # Save to a CSV file in your project folder
    tableau_df.to_csv('marketing_spectral_bayes_results.csv', index=False)
    print("Successfully saved 'marketing_spectral_bayes_results.csv'!")

    # Plot the final corrected real-dollar distribution
    plt.hist(posterior_slope_dollars.flatten(), bins=30, density=True, alpha=0.6, color='teal')
    plt.axvline(mean_impact, color='red', linestyle='--', label=f'Mean: ${mean_impact:.2f}')
    plt.title("Bayesian Forecast: Corrected Real Dollar Impact of Marketing Engine (PC1)")
    plt.xlabel("Sales Increase ($)")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.show()