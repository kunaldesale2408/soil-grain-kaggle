import pandas as pd
import numpy as np
from scipy.optimize import minimize

v21 = pd.read_csv('submissions/FINAL_submission_v21_super_stack.csv')
sieve_cols = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
diameters = np.array([float(c) for c in sieve_cols])
log_d = np.log10(diameters)
weights = np.zeros(len(diameters))
weights[0] = 0.5 * (log_d[1] - log_d[0])
for i in range(1, len(diameters) - 1):
    weights[i] = 0.5 * (log_d[i+1] - log_d[i-1])
weights[-1] = 0.5 * (log_d[-1] - log_d[-2])

def weibull_cdf(d, lambd, k):
    return 100.0 * (1.0 - np.exp(- (d / lambd)**k))

def emd(p, y):
    return np.sum(weights * np.abs(p - y))

print("=== V21 Predictions & Best Weibull Fit for All 10 Test Soils ===")
for idx, row in v21.iterrows():
    y = row[sieve_cols].values.astype(float)
    def loss(params):
        lambd, k = params
        return emd(weibull_cdf(diameters, lambd, k), y)
    res = minimize(loss, [1.0, 1.0], bounds=[(1e-4, 100.0), (0.1, 10.0)], method='L-BFGS-B')
    err = emd(weibull_cdf(diameters, *res.x), y)
    name = row['sample_id'][:25]
    print(f"{name:25s} | lambda={res.x[0]:7.3f} (log={np.log10(res.x[0]):6.2f}) | k={res.x[1]:5.2f} | fit_emd={err:5.2f} | y[2mm]={y[6]:5.1f}%")
