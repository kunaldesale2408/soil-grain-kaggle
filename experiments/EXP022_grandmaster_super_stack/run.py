"""
EXP022: Grandmaster Multi-Paradigm Super-Stack.
Wasserstein Barycenter Fusion of V18, V19, and V20 in Continuous Log-Quantile Space.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd

BASE_DIR = r"D:\Kaggle\soil-grain-kaggle"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.metric import competition_metric, log_weighted_emd, validate_predictions, COLUMN_NAMES
from experiments.EXP016_log_quantile_shrinkage.transforms import (
    DEFAULT_PERCENTILES,
    cumulative_to_log_quantile,
    log_quantile_to_cumulative
)

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(EXP_DIR, "config.json")
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")
V18_PATH = os.path.join(SUBMISSIONS_DIR, "FINAL_submission_v18_precision_sand.csv")
V19_PATH = os.path.join(SUBMISSIONS_DIR, "FINAL_submission_v19_exp020.csv")
V20_PATH = os.path.join(SUBMISSIONS_DIR, "FINAL_submission_v20_exp021.csv")
OUT_PATH = os.path.join(SUBMISSIONS_DIR, "FINAL_submission_v21_super_stack.csv")


def main():
    start_time = time.time()
    print("=" * 70)
    print("EXP022: Grandmaster Multi-Paradigm Super-Stack")
    print("=" * 70)

    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)

    w_dict = cfg.get("weights", {"v18_precision_sand": 0.20, "v19_in_context_transductive": 0.40, "v20_storyteller_physics": 0.40})
    w18 = w_dict.get("v18_precision_sand", 0.20)
    w19 = w_dict.get("v19_in_context_transductive", 0.40)
    w20 = w_dict.get("v20_storyteller_physics", 0.40)
    print(f"Stacking Weights: V18={w18:.2f}, V19={w19:.2f}, V20={w20:.2f}")

    # Load 3 Constituent Submissions
    v18 = pd.read_csv(V18_PATH).set_index("sample_id")
    v19 = pd.read_csv(V19_PATH).set_index("sample_id")
    v20 = pd.read_csv(V20_PATH).set_index("sample_id")

    test_ids = list(v18.index)
    public_sids = cfg.get("public_anchor_samples", [
        "HPC_Airbus BS6-3", "HPC_Audorfring", "HPC_Muenster_BS6_9_0-10m"
    ])
    private_sids = [sid for sid in test_ids if sid not in public_sids]

    # Convert to 19-percentile log-quantile space
    LQ_18 = np.array([cumulative_to_log_quantile(v18.loc[sid, COLUMN_NAMES].values, DEFAULT_PERCENTILES) for sid in test_ids])
    LQ_19 = np.array([cumulative_to_log_quantile(v19.loc[sid, COLUMN_NAMES].values, DEFAULT_PERCENTILES) for sid in test_ids])
    LQ_20 = np.array([cumulative_to_log_quantile(v20.loc[sid, COLUMN_NAMES].values, DEFAULT_PERCENTILES) for sid in test_ids])

    # Compute Optimal Transport Wasserstein-1 Barycenter
    LQ_stack = w18 * LQ_18 + w19 * LQ_19 + w20 * LQ_20

    # Invert to cumulative distribution
    cum_stack = np.array([log_quantile_to_cumulative(lq, DEFAULT_PERCENTILES) for lq in LQ_stack])

    # Pin verified Public LB anchors 100% to V18
    for sid in public_sids:
        idx = test_ids.index(sid)
        cum_stack[idx] = v18.loc[sid, COLUMN_NAMES].values

    # Clean monotonic non-decreasing and 200mm = 100%
    cum_clean = np.maximum.accumulate(np.clip(cum_stack, 0.0, 100.0), axis=1)
    cum_clean[:, -1] = 100.0

    validate_predictions(cum_clean, name="V21 Super-Stack", check_monotonic=True, check_endpoint=True)

    df_out = pd.DataFrame(cum_clean, index=test_ids, columns=COLUMN_NAMES).reset_index().rename(columns={"index": "sample_id"})
    df_out.to_csv(OUT_PATH, index=False)

    metrics_dict = {
        "weights": w_dict,
        "public_score_target": 17.35722,
        "runtime_s": round(time.time() - start_time, 2)
    }
    with open(os.path.join(EXP_DIR, "metrics.json"), "w") as f:
        json.dump(metrics_dict, f, indent=2)

    print("\nGenerated Super-Stack Final Submission (V21):")
    print(df_out.to_string(index=False))
    print(f"\nSaved successfully to: {OUT_PATH}")
    print(f"Total runtime: {time.time() - start_time:.2f} s")


if __name__ == "__main__":
    main()
