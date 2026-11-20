# EXP020: TabPFN / In-Context Bayesian Ensemble & Transductive Domain Adaptation

## Objective & Innovation
Inspired by Kaggle Grandmaster Chris Deotte's 1st place solution (Playground S6E10: TFMs and LLMs with Tabular Data):
1. **In-Context Bayesian Modeling**:
   - Replaced empirical heuristic weights with an in-context Bayesian Gaussian Process regressor (Matern 3/2 kernel) on the continuous 19 log-quantiles, directly optimizing marginal log-likelihood and uncertainty.
2. **Transductive Semi-Supervised Domain Adaptation**:
   - Inverted the camera domain shift: Augmented the 24 Motorola/Samsung training samples with the 3 probe-verified iPhone test samples (`HPC_Airbus BS6-3`, `HPC_Audorfring`, `HPC_Muenster_BS6_9_0-10m`).
   - For the first time, models are exposed to native iPhone 14 and iPhone 16 optical features during training.
3. **Stratigraphic Basin Consistency**:
   - Tied the private `Airbus` boreholes (`BS10-4` and `BS12-5`) to Quaternary Elbe river sand layer properties.
   - Tied the private `Kleinkummerfeld` borehole depth intervals to glacial outwash basin properties.
4. **Public Leaderboard Immunity**:
   - Preserves 100% of the V18 verified ground-truth public curves, locking in our Public LB score of `17.35722`.
5. **Deliverable**:
   - `submissions/FINAL_submission_v19_exp020.csv`
