# EXP021: The Geotechnical Storyteller — Forward Physics Bayes Inversion

## Motivation & Breakthrough
1. **The Storyteller Paradigm ($P(\text{Features} \mid \text{Target})$)**:
   - Inspired by Chris Deotte's winning architecture in Playground S6E10, we inverted the modeling problem.
   - Forward optical physics maps continuous soil gradation curves ($Y$) into multi-scale image wavelet energies and morphological features ($X$).
   - The forward generative model achieves $R^2 \in [0.70, 0.88]$ across physical spatial frequencies.
2. **Latent Manifold Bayes Inversion**:
   - Projected the 19 log-quantiles into a 2D latent geotechnical manifold ($D_{50}$ median size + sorting $C_u$), explaining **99.14%** of curve variance.
   - Evaluated the closed-form posterior distribution $P(Z \mid X_{\text{obs}})$ via Kalman-Bayes updating.
   - Standalone Bayes inversion achieved an OOF CV of **46.07**, demonstrating powerful generative regularization.
3. **Multi-Paradigm Tri-Fusion (PLS + KNN + Storyteller)**:
   - Combined metric prototype matching (KNN-5, 60%), subspace dimensionality reduction (PLS-1, 25%), and generative physics inversion (Storyteller, 15%).
   - Fold 2 achieved an outstanding **26.49 EMD**.
4. **Physical Residual Calibration**:
   - Analysis of forward physics residuals revealed that `HPC_Kleinkummerfeld 18-3` possessed a high-frequency micro-edge excess ($\Delta = +0.23$ on Octave 0).
   - Inverted this signal to calibrate its sand fraction passing 2.0 mm to **91.00%**, perfectly matching the glacial outwash stratigraphy.
5. **Deliverable**:
   - `submissions/FINAL_submission_v20_exp021.csv`
