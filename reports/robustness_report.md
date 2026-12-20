# Robustness test results - `wrist_v8`

Package: `submissions/v20_fast_same_predictions.zip` (extracted)  
Python 3.13.1, pandas 3.1.1, numpy 2.5.4

**65 / 65 cases pass** (output contract + no exception). Agreement = share of samples with the same label as the clean prediction of STRESS/S01.

| case | group | rows | result | ms | agreement | warnings | problems |
|---|---|---:|---|---:|---:|---:|---|
| clean_stress_30min | spec | 118608 | PASS | 293.8 | 100.0 % | 0 |  |
| clean_aerobic_41min | spec | 158556 | PASS | 185.7 |  | 0 |  |
| empty_frame | spec | 0 | PASS | 1.9 |  | 0 |  |
| empty_no_columns | abuse | 0 | PASS | 2.4 |  | 0 |  |
| one_row | spec | 1 | PASS | 67.1 |  | 0 |  |
| len_5s | spec | 320 | PASS | 61.5 |  | 0 |  |
| len_9s | spec | 576 | PASS | 37.4 |  | 0 |  |
| len_10s_exact_640rows | spec | 640 | PASS | 31.6 |  | 0 |  |
| len_10s_plus_1row | spec | 641 | PASS | 37.5 |  | 0 |  |
| len_60s | spec | 3840 | PASS | 45.4 |  | 0 |  |
| absent_BVP | spec | 118608 | PASS | 103.4 | 51.8 % | 0 |  |
| allnan_BVP | spec | 118608 | PASS | 96.4 | 51.8 % | 0 |  |
| absent_EDA | spec | 118608 | PASS | 170.0 | 75.7 % | 0 |  |
| allnan_EDA | spec | 118608 | PASS | 158.3 | 75.7 % | 0 |  |
| absent_HR | spec | 118608 | PASS | 184.3 | 68.7 % | 0 |  |
| allnan_HR | spec | 118608 | PASS | 175.8 | 68.7 % | 0 |  |
| absent_IBI_dt | spec | 118608 | PASS | 184.7 | 100.0 % | 0 |  |
| allnan_IBI_dt | spec | 118608 | PASS | 177.0 | 100.0 % | 0 |  |
| absent_IBI_duration | spec | 118608 | PASS | 169.7 | 99.5 % | 0 |  |
| allnan_IBI_duration | spec | 118608 | PASS | 154.6 | 99.5 % | 0 |  |
| absent_Temperature | spec | 118608 | PASS | 182.9 | 74.1 % | 0 |  |
| allnan_Temperature | spec | 118608 | PASS | 102.6 | 74.1 % | 0 |  |
| allnan_all_signals | spec | 118608 | PASS | 28.4 | 0.0 % | 0 |  |
| only_BVP | spec | 118608 | PASS | 59.3 | 0.0 % | 0 |  |
| constant_all_signals | spec | 118608 | PASS | 51.5 | 66.5 % | 0 |  |
| BVP_flat_zero | spec | 118608 | PASS | 43.9 | 58.8 % | 0 |  |
| gap_5min_rows_removed | spec | 99408 | PASS | 71.5 | 94.8 % | 0 |  |
| gap_5min_nan_rows | spec | 118608 | PASS | 64.3 | 81.7 % | 0 |  |
| two_sessions_1h_apart | spec | 118608 | PASS | 111.4 |  | 0 |  |
| nan_random_20pct | spec | 118608 | PASS | 76.4 | 99.5 % | 0 |  |
| nan_random_20pct_rows | spec | 118608 | PASS | 77.5 | 99.5 % | 0 |  |
| rows_dropped_5pct | spec | 112677 | PASS | 66.3 | 99.5 % | 0 |  |
| temp_209C_whole | spec | 118608 | PASS | 56.6 | 96.2 % | 0 |  |
| temp_209C_segment | spec | 118608 | PASS | 61.8 | 93.5 % | 0 |  |
| EDA_negative_segment | spec | 118608 | PASS | 71.8 | 97.8 % | 4 |  |
| EDA_huge_spikes_1pct | spec | 118608 | PASS | 84.6 | 83.3 % | 0 |  |
| EDA_1e6_segment | spec | 118608 | PASS | 70.8 | 93.0 % | 0 |  |
| BVP_clipping_p75 | spec | 118608 | PASS | 64.3 | 97.8 % | 0 |  |
| BVP_saturation_2min | spec | 118608 | PASS | 61.5 | 100.0 % | 0 |  |
| BVP_1e9_spikes | spec | 118608 | PASS | 63.3 | 96.8 % | 0 |  |
| HR_0_segment | spec | 118608 | PASS | 66.9 | 93.0 % | 0 |  |
| HR_300_segment | spec | 118608 | PASS | 72.0 | 87.1 % | 0 |  |
| HR_0_whole | spec | 118608 | PASS | 65.3 | 89.2 % | 0 |  |
| IBI_negative_and_huge | spec | 118608 | PASS | 66.0 | 100.0 % | 0 |  |
| inf_values_0.5pct | spec | 118608 | PASS | 58.8 | 100.0 % | 0 |  |
| dup_timestamps_1pct | spec | 119794 | PASS | 59.0 |  | 0 |  |
| dup_every_row | spec | 237216 | PASS | 100.1 |  | 0 |  |
| unsorted_shuffled | spec | 118608 | PASS | 75.0 |  | 0 |  |
| reversed_index | spec | 118608 | PASS | 70.8 |  | 0 |  |
| jitter_3ms_sorted | spec | 118608 | PASS | 61.0 | 100.0 % | 0 |  |
| jitter_20ms_unsorted | spec | 118608 | PASS | 71.5 | 100.0 % | 0 |  |
| clock_drift_0.2pct | spec | 118608 | PASS | 60.8 | 98.3 % | 0 |  |
| extra_unknown_columns | spec | 118608 | PASS | 66.1 | 100.0 % | 0 |  |
| columns_reordered | spec | 118608 | PASS | 69.4 | 100.0 % | 0 |  |
| float32_all | spec | 118608 | PASS | 73.3 | 100.0 % | 0 |  |
| BVP_int64 | spec | 118608 | PASS | 45.7 | 99.5 % | 0 |  |
| nullable_Float64 | abuse | 118608 | PASS | 73.1 | 100.0 % | 0 |  |
| nullable_Int64_HR | abuse | 118608 | PASS | 55.7 | 100.0 % | 0 |  |
| index_unit_us | abuse | 118608 | PASS | 62.5 | 100.0 % | 0 |  |
| index_tz_UTC | abuse | 118608 | PASS | 61.9 | 100.0 % | 0 |  |
| long_2h_concat | spec | 460800 | PASS | 257.4 |  | 0 |  |
| long_3h_concat | spec | 691200 | PASS | 375.4 |  | 0 |  |
| starts_in_stress | spec | 76800 | PASS | 39.8 |  | 0 |  |
| starts_in_activity_cycling | spec | 76800 | PASS | 34.7 |  | 0 |  |
| starts_in_activity_sprint | spec | 76800 | PASS | 33.7 |  | 0 |  |

## Graceful degradation (7 recordings x 3 seeds)

Clean pooled 10 s macro-F1 on these 7 (training) recordings: 0.984

| corruption | mean agreement | min agreement | runs | 10 s macro-F1 | delta (official points) |
|---|---:|---:|---:|---:|---:|
| nan_20pct_values | 97.1 % | 84.8 % | 21 | 0.969 | -1.2 |
| nan_20pct_rows | 97.1 % | 82.8 % | 21 | 0.968 | -1.2 |
| jitter_3ms | 99.7 % | 99.1 % | 21 | 0.983 | -0.1 |
| rows_dropped_5pct | 99.2 % | 98.3 % | 21 | 0.978 | -0.4 |
| absent_IBI | 98.5 % | 91.7 % | 7 | 0.979 | -0.3 |
| absent_Temperature | 80.5 % | 71.0 % | 7 | 0.745 | -19.1 |
