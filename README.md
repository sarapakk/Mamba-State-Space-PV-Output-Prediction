# Day-ahead PV power forecasting with Mamba

*Short technical report — one of 17 models (7 machine-learning, 10 deep-learning) evaluated in the same benchmark.*

## Abstract

This report evaluates **Mamba** for day-ahead forecasting of the hourly AC power of the `power_cittadella` PV plant from numerical weather prediction (NWP) inputs. Four input-feature scenarios (F0–F3) and up to three experiment variants were tested with the same data split, grid search and metrics as the other 16 models of the benchmark. In the main 24-hour setting, the scenario selected on the validation set (**F3**) reaches a test nRMSE of **8.02 %** (R² = 0.855) and **5.60 %** on the external 2026 test. This places Mamba **7 of 17** on the test set and **1 of 17** on the 2026 test.

## 1. Introduction

Accurate day-ahead forecasts of PV power are needed for scheduling, energy trading and grid operation. The forecast has to be made from weather forecasts only, since measured irradiance of the next day is not available. This benchmark compares classical regression, tree ensembles and modern sequence models under identical conditions, so that differences in error can be attributed to the model rather than to the data or the tuning procedure. This report covers **Mamba**.

## 2. Model

Selective state-space model (Mamba), implemented as a self-contained *mamba-minimal* block (same equations as the official `mamba-ssm`, no CUDA extension needed). The input is projected to `d_model`, passed through residual Mamba blocks with dropout, a final LayerNorm and a linear output layer (one value per hour). Fixed settings: `d_conv = 4`, `expand = 2`.

One sample is one complete day, given as a sequence of hourly feature vectors; the network outputs one power value per hour (sequence-to-sequence).

## 3. Experimental setup

**Data.** Hourly measurements of the plant and NWP forecasts, October 2022 – December 2025 for development, plus 1 Jan – 5 Feb 2026 (35 days) as an external temporal test that is never used for training or model selection. Quality control removes days with more than 2 missing daylight hours, interpolates short gaps, clips negative physical values and sets night-time power to zero.

**Split.** Inside every month the days are randomly divided (seed 42) into 80 % training (861 days), 10 % validation (97 days) and 10 % test (135 days). Inputs and target are standardised with statistics of the training set only.

**Input scenarios.**

| Scenario | Inputs |
|---|---|
| F0 | forecast plane-of-array irradiance (`G_tilted_HDKR_forecast`), forecast temperature (`temp_fore`) |
| F1 | F0 + sun elevation and azimuth |
| F2 | F0 + total, low, medium and high cloud cover |
| F3 | F0 + sun position + cloud cover |

**Variants.** *24-hour*: the full day is the input and output sequence, night predictions are set to zero. *16-hour*: only 05:00–20:00 UTC is modelled. *Historical irradiance*: training and validation use the measured plane-of-array irradiance instead of the forecast one, while the test uses the forecast (real day-ahead conditions).

**Training.** Huber loss, NAdam optimiser, gradient clipping (max-norm 1), `ReduceLROnPlateau` (factor 0.5, patience 4), early stopping (patience 15, max 2000 epochs). Exhaustive grid search on the validation set, selection by lowest validation RMSE, then retraining on the training set with seed 42. Grid (360 configurations per scenario): `d_model` [32, 64]; `Num_Layers` [1, 2]; `d_state` [4, 8]; `Dropout` [0.0, 0.1, 0.2]; `LR` [0.05, 0.01, 0.005, 0.001, 0.0005]; `Batch_Size` [16, 32, 64].

**Metrics.** RMSE, MAE and MBE are normalised by the nominal power (605) and reported as nRMSE, nMAE and nMBE in %. R² and MASE (MAE relative to one-step persistence) are also given. All metrics are computed on daylight hours 05:00–20:00 UTC.

## 4. Results

### 4.1 Main results (24-hour variant)

| Scenario | Val nRMSE | Test nRMSE | Test nMAE | Test nMBE | Test R² | Test MASE | 2026 nRMSE | 2026 nMAE | 2026 R² |
|---|---|---|---|---|---|---|---|---|---|
| F0 | 7.64 | 7.99 | 4.59 | 0.84 | 0.856 | 0.700 | 5.80 | 2.91 | 0.795 |
| F1 | 7.56 | 8.05 | 4.61 | 1.27 | 0.854 | 0.703 | 6.10 | 3.06 | 0.773 |
| F2 | 7.49 | 8.42 | 4.78 | 0.59 | 0.840 | 0.728 | 6.05 | 2.87 | 0.777 |
| **F3** | 7.39 | 8.02 | 4.40 | 1.15 | 0.855 | 0.670 | 5.60 | 2.63 | 0.809 |

*Errors in % of nominal power. Bold: scenario selected on the validation set.*

Selected hyperparameters: **F0** Batch_Size=16, Dropout=0.2, LR=0.005, Num_Layers=2, d_conv=4, d_model=64, d_state=8, expand=2; **F1** Batch_Size=32, Dropout=0.1, LR=0.005, Num_Layers=1, d_conv=4, d_model=64, d_state=4, expand=2; **F2** Batch_Size=16, Dropout=0.2, LR=0.005, Num_Layers=1, d_conv=4, d_model=32, d_state=8, expand=2; **F3** Batch_Size=16, Dropout=0.1, LR=0.001, Num_Layers=2, d_conv=4, d_model=32, d_state=8, expand=2.

### 4.2 Effect of the input features

Compared with F0, adding the sun position (F1) gives a deterioration of 0.06 percentage points (pp) on the test set, adding cloud cover (F2) gives a deterioration of 0.43 percentage points (pp), and adding both (F3) gives practically no change. The four scenarios lie within 0.43 pp of each other, so the forecast irradiance and temperature already carry most of the information. The best test scenario is **F0** and the best 2026 scenario is **F3**, which shows that the ranking of the scenarios is not stable across test periods.

### 4.3 Comparison of the variants

| Variant | Scenario (selected on validation) | Val nRMSE | Test nRMSE | Test R² | 2026 nRMSE |
|---|---|---|---|---|---|
| 24-hour | F3 | 7.39 | 8.02 | 0.855 | 5.60 |
| 16-hour (daylight only) | F3 | 7.31 | 8.42 | 0.840 | 5.99 |
| Historical irradiance | F1 | 3.32 | 10.70 | 0.742 | 6.57 |

Restricting the model to daylight hours (16-hour variant) changes the test nRMSE by +0.40 pp, so the full-day sequence is preferable for this model. Training on measured irradiance gives a much lower validation error (3.32 %) but a higher test error (10.70 %, +2.68 pp versus the 24-hour variant). The model learns the relation between *measured* irradiance and power, and does not learn to correct the errors of the irradiance forecast that it receives at test time. Training on forecast inputs is therefore the better choice for day-ahead use.

### 4.4 Comparison with the other models

For every model, the scenario with the lowest validation nRMSE is taken (24-hour variant), so the comparison does not use test information. Models are sorted by test nRMSE.

| Rank | Model | Type | Scenario | Test nRMSE | Test R² | 2026 nRMSE | 2026 rank | Grid-search time |
|---|---|---|---|---|---|---|---|---|
| 1 | Ridge Regression | ML | F0 | 7.93 | 0.858 | 6.28 | 12 | 109 s |
| 2 | Lasso | ML | F0 | 7.93 | 0.858 | 6.48 | 14 | 29 min |
| 3 | LightGBM | ML | F3 | 7.94 | 0.858 | 5.66 | 3 | 3 min |
| 4 | Random Forest | ML | F3 | 7.96 | 0.857 | 5.91 | 7 | 26 s |
| 5 | GRU | DL | F3 | 8.00 | 0.855 | 5.62 | 2 | 24 min |
| 6 | XGBoost | ML | F3 | 8.01 | 0.855 | 5.75 | 5 | 15 min |
| **7** | **Mamba** | DL | F3 | **8.02** | 0.855 | **5.60** | 1 | 2.2 h |
| 8 | Linear Regression | ML | F0 | 8.03 | 0.855 | 6.62 | 16 | 4 s |
| 9 | PatchTST | DL | F0 | 8.14 | 0.850 | 5.75 | 6 | 87 min |
| 10 | minLSTM | DL | F2 | 8.15 | 0.850 | 5.68 | 4 | 58 min |
| 11 | LSTM | DL | F3 | 8.18 | 0.849 | 6.09 | 10 | 32 min |
| 12 | Support Vector Regression (SVR) | ML | F0 | 8.20 | 0.848 | 6.61 | 15 | 10 s |
| 13 | Transformer | DL | F3 | 8.23 | 0.847 | 6.39 | 13 | 64 min |
| 14 | minGRU | DL | F3 | 8.32 | 0.844 | 6.00 | 9 | 37 min |
| 15 | Temporal CNN | DL | F3 | 8.34 | 0.843 | 6.19 | 11 | 55 min |
| 16 | Autoformer | DL | F3 | 8.35 | 0.843 | 6.00 | 8 | 96 min |
| 17 | TimesNet | DL | F3 | 8.51 | 0.837 | 6.76 | 17 | 2.7 h |

All 17 models lie within 0.58 pp of each other on the test set. The mean test nRMSE is 8.00 % for the machine-learning models and 8.22 % for the deep-learning models. Mamba is 0.09 pp behind the best model (Ridge Regression, 7.93 %). Its position changes strongly between the test set (rank 7) and the 2026 test (rank 1), so the ranking depends on the test period. Note that the 2026 test covers only 35 winter days with low production, which most likely explains why its nRMSE is lower than that of the test set; it is a check of generalisation to a new period rather than a full-year evaluation.

## 5. Conclusions

- With the scenario selected on validation (F3), Mamba reaches a test nRMSE of 8.02 % (R² = 0.855) and 5.60 % on the 2026 test, rank 7/17 and 1/17 respectively.
- The input scenario matters (0.43 pp between the best and the worst scenario); F0 gives the lowest test error.
- Training on measured instead of forecast irradiance increases the day-ahead error, so the model should be trained on forecast inputs.
- Modelling only daylight hours slightly increases the error.
- The full grid search for one scenario took about 2.2 h (GPU).

> **Note:** the Monte Carlo script is available but its results are not included.
