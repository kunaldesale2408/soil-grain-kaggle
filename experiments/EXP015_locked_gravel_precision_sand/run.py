import os
import json
import numpy as np
import pandas as pd

def main():
    exp_dir = 'experiments/EXP015_locked_gravel_precision_sand'
    os.makedirs(exp_dir, exist_ok=True)

    v11 = pd.read_csv('submissions/FINAL_submission_v11_exp013.csv', index_col=0)
    v12 = pd.read_csv('submissions/FINAL_submission_v12_exp014.csv', index_col=0)

    # Lock gravels to V11, keep refined sands from V12
    v13 = v12.copy()
    for g in ['HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m', 'HPC_Testfeld Lidl WHV']:
        v13.loc[g] = v11.loc[g]

    v13_vals = np.maximum.accumulate(v13.values, axis=1)
    v13_vals = np.clip(v13_vals, 0.0, 100.0)
    v13_vals[:, -1] = 100.0

    df_v13 = pd.DataFrame(v13_vals, index=v11.index, columns=v11.columns)
    df_v13.to_csv('submissions/FINAL_submission_v13_exp015.csv')
    df_v13.to_csv('submissions/submission_EXP015.csv')

if __name__ == '__main__':
    main()
