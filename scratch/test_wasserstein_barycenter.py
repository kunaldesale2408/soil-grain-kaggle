import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# Load EXP029 pure predictions
df_exp029 = pd.read_csv('experiments/EXP029_weibull_parametric_granulometry/submission_EXP029_pure.csv')
# Load V21 super stack (best LB 17.357)
df_v21 = pd.read_csv('submissions/FINAL_submission_v21_super_stack.csv')
# Load V27 (Münster 41.5% and locked sand matrix)
df_v27 = pd.read_csv('submissions/FINAL_submission_v27_exp028.csv')

sieve_cols = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
diameters = np.array([float(c) for c in sieve_cols])
log_d = np.log10(diameters)

weights = np.zeros(len(diameters))
weights[0] = 0.5 * (log_d[1] - log_d[0])
for i in range(1, len(diameters) - 1):
    weights[i] = 0.5 * (log_d[i+1] - log_d[i-1])
weights[-1] = 0.5 * (log_d[-1] - log_d[-2])

def log_emd(p, y):
    return np.sum(weights * np.abs(p - y))

def wasserstein_barycenter_1d(cdf_list, weights_list, num_quantiles=1000):
    u = np.linspace(0.0001, 0.9999, num_quantiles)
    inv_cdfs = []
    for cdf in cdf_list:
        # Monotonize cdf
        cdf_mono = np.maximum.accumulate(cdf) / 100.0
        # Add epsilon to ensure strict monotonicity for inversion
        cdf_mono += np.linspace(0, 1e-6, len(cdf_mono))
        # Inverse CDF: quantile function Q(u) = log10(diameter)
        inv_fn = interp1d(cdf_mono, log_d, bounds_error=False, fill_value=(log_d[0], log_d[-1]))
        inv_cdfs.append(inv_fn(u))
        
    # Barycenter in quantile space
    avg_q = np.zeros_like(u)
    for q_inv, w in zip(inv_cdfs, weights_list):
        avg_q += w * q_inv
        
    # Invert average quantile function back to support diameters
    # avg_q is monotonic in u
    res_cdf_fn = interp1d(avg_q, u * 100.0, bounds_error=False, fill_value=(0.0, 100.0))
    res_cdf = res_cdf_fn(log_d)
    res_cdf[-1] = 100.0
    return np.maximum.accumulate(np.clip(res_cdf, 0.0, 100.0))

print("=== Comparing Predictions on Test Samples ===")
for sid in df_v21['sample_id']:
    c_29 = df_exp029.loc[df_exp029['sample_id'] == sid, sieve_cols].values[0]
    c_21 = df_v21.loc[df_v21['sample_id'] == sid, sieve_cols].values[0]
    c_bary = wasserstein_barycenter_1d([c_29, c_21], [0.35, 0.65])
    diff = log_emd(c_29, c_21)
    print(f"{sid[:26]:26s} | EMD(EXP029, V21) = {diff:5.2f} | 2mm: EXP29={c_29[6]:4.1f}%, V21={c_21[6]:4.1f}%, Bary={c_bary[6]:4.1f}%")
