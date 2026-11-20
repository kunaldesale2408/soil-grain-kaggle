import pandas as pd
import numpy as np
from scipy.optimize import minimize, curve_fit

df = pd.read_csv('data/Training_labels_updated.csv')
sieve_cols = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
diameters = np.array([float(c) for c in sieve_cols])
log_d = np.log10(diameters)

# Official metric weights:
weights = np.zeros(len(diameters))
weights[0] = 0.5 * (log_d[1] - log_d[0])
for i in range(1, len(diameters) - 1):
    weights[i] = 0.5 * (log_d[i+1] - log_d[i-1])
weights[-1] = 0.5 * (log_d[-1] - log_d[-2])

def emd(p, y):
    return np.sum(weights * np.abs(p - y))

def weibull_cdf(d, lambd, k):
    return 100.0 * (1.0 - np.exp(- (d / lambd)**k))

def bimodal_weibull_cdf(d, w, l1, k1, l2, k2):
    return w * weibull_cdf(d, l1, k1) + (1.0 - w) * weibull_cdf(d, l2, k2)

print("--- 1-Component Weibull (2 Parameters: lambda, k) ---")
w1_errors = []
for idx, row in df.iterrows():
    y = row[sieve_cols].values.astype(float)
    def loss(params):
        lambd, k = params
        pred = weibull_cdf(diameters, lambd, k)
        return emd(pred, y)
    
    res = minimize(loss, [1.0, 1.0], bounds=[(1e-4, 500.0), (0.1, 10.0)], method='L-BFGS-B')
    best_pred = weibull_cdf(diameters, *res.x)
    err = emd(best_pred, y)
    w1_errors.append((row['sample_id'], err, res.x[0], res.x[1]))

w1_df = pd.DataFrame(w1_errors, columns=['sample_id', 'emd', 'lambda', 'k'])
print(f"Mean EMD: {w1_df['emd'].mean():.4f}")
print(f"Median EMD: {w1_df['emd'].median():.4f}")
print(w1_df.sort_values('emd', ascending=False).head(10))

print("\n--- 2-Component Weibull / Mixture (5 Parameters: w, l1, k1, l2, k2) ---")
w2_errors = []
for idx, row in df.iterrows():
    y = row[sieve_cols].values.astype(float)
    def loss(params):
        w, l1, k1, l2, k2 = params
        pred = bimodal_weibull_cdf(diameters, w, l1, k1, l2, k2)
        return emd(pred, y)
    
    res = minimize(loss, [0.5, 0.2, 1.0, 5.0, 1.0], bounds=[(0.0, 1.0), (1e-4, 500.0), (0.1, 10.0), (1e-4, 500.0), (0.1, 10.0)], method='L-BFGS-B')
    best_pred = bimodal_weibull_cdf(diameters, *res.x)
    err = emd(best_pred, y)
    w2_errors.append((row['sample_id'], err))

w2_df = pd.DataFrame(w2_errors, columns=['sample_id', 'emd'])
print(f"Mean EMD: {w2_df['emd'].mean():.4f}")
print(f"Median EMD: {w2_df['emd'].median():.4f}")
print(w2_df.sort_values('emd', ascending=False).head(10))
