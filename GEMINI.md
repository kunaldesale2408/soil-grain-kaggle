# Soil Grain Size Distribution Kaggle Project

## Environment

This project is being developed in:

- VS Code
- Gemini CLI
- Python
- Local Windows machine

Gemini CLI is the primary coding/research agent.

## Critical rule

Never make destructive changes without asking.

Never delete:
- datasets
- previous experiments
- trained models
- OOF predictions
- submissions
- reports

Never overwrite a previous experiment.

Create a new experiment directory instead.

## Competition Objective

Target: Top 3.

Competition metric:
Logarithmically weighted Earth Mover's Distance / Wasserstein-1.

Lower is better.

## Target

0.002
0.0063
0.02
0.063
0.2
0.63
2
6.3
20
63
200

Final value must equal 100.

Predictions must be monotonically non-decreasing.

## Scientific approach

Treat this as a geotechnical computer vision problem.

Investigate:

1. Dataset structure
2. Sample/image relationships
3. Leakage
4. Target distributions
5. Image properties
6. Pretrained embeddings
7. CNNs
8. Vision transformers
9. Multi-scale crops
10. Classical computer vision
11. Particle segmentation
12. Morphological features
13. Target clustering
14. Mixture-of-experts
15. OOF ensembles

## Validation

The official competition metric must be implemented locally.

All serious models must use identical CV folds.

If multiple photographs belong to the same soil sample, split at sample level.

Never leak validation information.

## Experiment discipline

Every experiment gets a unique ID:

EXP001
EXP002
EXP003
...

Every experiment must save:

- configuration
- code
- CV predictions
- metrics
- notes

Maintain:

COMPETITION_STATE.md

and:

experiment_log.csv

## Current Phase

PHASE 0 — DATASET AUDIT

Do not train expensive models yet.
