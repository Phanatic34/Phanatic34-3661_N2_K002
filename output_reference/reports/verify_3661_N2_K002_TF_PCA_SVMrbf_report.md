## Verification report — 3661 N2 K002 TF PCA SVM rbf

### Exact setup match

- stock_id: 3661
- stock_name: 世芯 / Alchip
- dataset_name: `articles_3661_N2_K002`
- N: 2
- K: 0.02
- feature_type: TF
- pca_used: true
- model_name: SVM rbf

### Monthly CSV source

- monthly CSV source found or derived: derived
- source path used: `/Users/philip/Desktop/F/output/plots/monthly_accuracy_3661_N2_K002_TF_PCA_SVMrbf.csv`

### Monthly table

| month | evaluated_days | correct | accuracy |
|---|---:|---:|---:|
| 2023-07 | 14 | 6 | 0.4286 |
| 2023-08 | 20 | 15 | 0.7500 |
| 2023-09 | 12 | 9 | 0.7500 |
| 2023-10 | 10 | 6 | 0.6000 |
| 2023-11 | 13 | 11 | 0.8462 |
| 2023-12 | 9 | 6 | 0.6667 |
| 2024-01 | 10 | 8 | 0.8000 |
| 2024-02 | 6 | 4 | 0.6667 |
| 2024-03 | 13 | 5 | 0.3846 |
| 2024-04 | 9 | 7 | 0.7778 |
| 2024-05 | 13 | 5 | 0.3846 |
| 2024-06 | 8 | 4 | 0.5000 |
| 2024-07 | 15 | 10 | 0.6667 |
| 2024-08 | 12 | 5 | 0.4167 |
| 2024-09 | 14 | 12 | 0.8571 |
| 2024-10 | 14 | 9 | 0.6429 |
| 2024-11 | 11 | 5 | 0.4545 |
| 2024-12 | 7 | 3 | 0.4286 |
| 2025-01 | 7 | 5 | 0.7143 |
| 2025-02 | 12 | 8 | 0.6667 |

### Verification summary

- total_evaluated_days: **229**
- total_correct: **143**
- total_incorrect: **86**
- aggregated_accuracy (= total_correct / total_evaluated_days): **0.624454**
- expected_accuracy: 0.6245
- match accuracy: **yes**
- expected trade_days: 229
- match trade_days: **yes**
- rounding context: expected_accuracy * expected_trade_days = 143.0105 (vs total_correct=143)

### Rolling-backtest row fields (from intermediate_K_N1_N2/all_results.csv)

- binary_labeled_after_drop: **3806**
- trade_days: **229**
- trade_ratio: **0.661850**
- F1(up): **0.686131**
- confusion_matrix: `[[94, 37], [49, 49]]`

### Month diagnostics

- months with accuracy = 0: []
- months with accuracy = 1: []
- months with evaluated_days = 0: []
