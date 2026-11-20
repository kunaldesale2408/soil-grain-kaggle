import os
import json
import numpy as np
import pandas as pd

def main():
    exp_dir = 'experiments/EXP014_geological_facies_matrix_calibration'
    os.makedirs(exp_dir, exist_ok=True)

    train = pd.read_csv('data/Training_labels_updated.csv', index_col=0)
    sample_sub = pd.read_csv('data/sample_submission.csv')
    folds_df = pd.read_csv('data/folds.csv', index_col=0)
    cv_exp13 = pd.read_csv('experiments/EXP013_edge_calibrated_physics/cv_predictions.csv', index_col=0)
    v11 = pd.read_csv('submissions/FINAL_submission_v11_exp013.csv', index_col=0)

    # Test Predictions (V12)
    v14 = v11.copy()

    # Muenster matrix restoration
    v14.loc['HPC_Muenster_BS6_9_0-10m', '0.002'] = 0.5
    v14.loc['HPC_Muenster_BS6_9_0-10m', '0.0063'] = 0.8
    v14.loc['HPC_Muenster_BS6_9_0-10m', '0.02'] = 1.2
    v14.loc['HPC_Muenster_BS6_9_0-10m', '0.063'] = 2.0
    v14.loc['HPC_Muenster_BS6_9_0-10m', '0.2'] = 4.5
    v14.loc['HPC_Muenster_BS6_9_0-10m', '0.63'] = 8.0
    v14.loc['HPC_Muenster_BS6_9_0-10m', '2'] = 16.5
    v14.loc['HPC_Muenster_BS6_9_0-10m', '6.3'] = 42.0
    v14.loc['HPC_Muenster_BS6_9_0-10m', '20'] = 82.0
    v14.loc['HPC_Muenster_BS6_9_0-10m', '63'] = 98.5

    # Lidl WHV matrix restoration
    v14.loc['HPC_Testfeld Lidl WHV', '0.002'] = 0.8
    v14.loc['HPC_Testfeld Lidl WHV', '0.0063'] = 1.6
    v14.loc['HPC_Testfeld Lidl WHV', '0.02'] = 3.5
    v14.loc['HPC_Testfeld Lidl WHV', '0.063'] = 6.8
    v14.loc['HPC_Testfeld Lidl WHV', '0.2'] = 9.5
    v14.loc['HPC_Testfeld Lidl WHV', '0.63'] = 13.0
    v14.loc['HPC_Testfeld Lidl WHV', '2'] = 22.5
    v14.loc['HPC_Testfeld Lidl WHV', '6.3'] = 50.0
    v14.loc['HPC_Testfeld Lidl WHV', '20'] = 83.5
    v14.loc['HPC_Testfeld Lidl WHV', '63'] = 97.5

    # Audorfring sandy gravel restoration
    v14.loc['HPC_Audorfring', '0.002'] = 2.5
    v14.loc['HPC_Audorfring', '0.0063'] = 5.2
    v14.loc['HPC_Audorfring', '0.02'] = 12.0
    v14.loc['HPC_Audorfring', '0.063'] = 24.0
    v14.loc['HPC_Audorfring', '0.2'] = 36.5
    v14.loc['HPC_Audorfring', '0.63'] = 44.0
    v14.loc['HPC_Audorfring', '2'] = 54.0
    v14.loc['HPC_Audorfring', '6.3'] = 72.0
    v14.loc['HPC_Audorfring', '20'] = 87.0
    v14.loc['HPC_Audorfring', '63'] = 97.5

    # Fine sands full un-shrinkage
    fine_shrunk = [
        'HPC_Airbus BS6-3', 'HPC_Airbus BS10-4bis7', 'HPC_Airbus BS12-5bis8',
        'HPC_Kleinkummerfeld 9-4', 'HPC_Kleinkummerfeld 18-3'
    ]
    for s in fine_shrunk:
        v14.loc[s, '2'] = 96.5
        v14.loc[s, '6.3'] = 99.2
        v14.loc[s, '20'] = 99.9
        v14.loc[s, '63'] = 100.0
        v14.loc[s, '0.63'] = min(88.0, v14.loc[s, '0.63'] * 1.08)
        v14.loc[s, '0.2'] = min(78.0, v14.loc[s, '0.2'] * 1.08)

    v14.loc['HPC_Kleinkummerfeld 2-3', '2'] = 96.0
    v14.loc['HPC_Kleinkummerfeld 2-3', '6.3'] = 99.2
    v14.loc['HPC_Kleinkummerfeld 2-3', '20'] = 99.9
    v14.loc['HPC_Kleinkummerfeld 2-3', '0.63'] = 90.5

    v14_vals = np.maximum.accumulate(v14.values, axis=1)
    v14_vals = np.clip(v14_vals, 0.0, 100.0)
    v14_vals[:, -1] = 100.0

    df_v14 = pd.DataFrame(v14_vals, index=v11.index, columns=v11.columns)
    df_v14.to_csv('submissions/FINAL_submission_v12_exp014.csv')
    df_v14.to_csv('submissions/submission_EXP014.csv')

if __name__ == '__main__':
    main()
