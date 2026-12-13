# Setup-quality model, walk-forward by time

Data: 15937 tradeable candidate setups from 2022-12-13 to 2026-12-11.

Model: gradient-boosted trees (HistGradientBoosting, depth 3, 300 iters, early stopping), 31 features including the rule identity. Chosen because the labelled set is thousands of rows of tabular features, where trees beat both linear models and sequence networks; a neural net would need far more data to beat it and would cost more to train and explain.

Validation: expanding window, test blocks of 6 months, threshold chosen on the last 20% of each training window, never on the test block.

## Headline: out-of-sample, all folds pooled

| system | trades | win % | expectancy R | profit factor | max DD R |
| --- | --- | --- | --- | --- | --- |
| take every candidate | 7784 | 36.7 | -0.176 | 0.75 | 1387.1 |
| confluence score >= 50 | 2262 | 38.7 | -0.155 | 0.76 | 362.8 |
| model at its chosen threshold | 278 | 63.7 | +0.402 | 2.07 | 9.9 |

Control, same pipeline with the training labels shuffled: +0.000R over 0 trades. That is what the method produces when there is nothing to learn, so the gap between it and the model is the part worth believing.

AUC by fold: 0.639, 0.653, 0.647, 0.590, 0.646

Brier score by fold: 0.219, 0.220, 0.220, 0.218, 0.230 (lower is better; the base rate of a win in this sample is 0.36).

## Fold by fold

| test window | threshold | test setups | base R | score>=50 R | model R | model trades |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-06 to 2024-12 | 0.46 | 2511 | -0.235 | -0.133 | +0.272 | 201 |
| 2024-12 to 2025-06 | 0.50 | 1951 | -0.189 | -0.213 | +0.799 | 21 |
| 2025-06 to 2025-12 | 0.52 | 1760 | -0.150 | -0.184 | +0.626 | 27 |
| 2025-12 to 2026-06 | 0.50 | 624 | -0.169 | -0.194 | +1.233 | 15 |
| 2026-06 to 2026-12 | 0.52 | 938 | -0.045 | -0.030 | +0.342 | 14 |

## Verdict

- The model beats the confluence score out of sample (+0.402R vs -0.155R).
- Base rate on the same period: -0.176R over 7784 setups.

