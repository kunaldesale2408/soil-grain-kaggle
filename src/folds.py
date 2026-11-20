"""
Official Cross-Validation Folds for Kaggle Soil Grain Size Distribution.

Split Strategy:
- Strict Grouping: sample_id level (N=24 samples).
  All photos of a given sample belong to exactly one fold.
- Stratification: 4 geotechnical soil clusters:
    Cluster 0 (N=5): Fine-grained silts & clays
    Cluster 1 (N=9): Coarse gravels with sand
    Cluster 2 (N=6): Medium & fine sands
    Cluster 3 (N=4): Broadly graded sandy gravels
- Folds: K=4 folds, exactly 6 samples per fold, balanced across all clusters.
"""

import os
import pandas as pd

FOLD_ASSIGNMENTS = {
    # Cluster 0: Fine Silts & Clays
    'F827': 0,
    'H668': 0,
    'H126': 1,
    'H405': 2,
    'H549': 3,
    # Cluster 1: Coarse Gravels
    'H367': 0,
    'H374': 0,
    'H181': 1,
    'H368': 1,
    'H183': 2,
    'H371': 2,
    'H366': 3,
    'H372': 3,
    'H615': 3,
    # Cluster 2: Sands
    'H493': 0,
    'H616': 1,
    'H666': 1,
    'G190': 2,
    'H617': 2,
    'H030': 3,
    # Cluster 3: Sandy Gravels
    'H038': 0,
    'H516': 1,
    'H637': 2,
    'H037': 3
}

def get_folds() -> pd.DataFrame:
    df = pd.DataFrame(list(FOLD_ASSIGNMENTS.items()), columns=['sample_id', 'fold'])
    return df.sort_values(by=['fold', 'sample_id']).reset_index(drop=True)
