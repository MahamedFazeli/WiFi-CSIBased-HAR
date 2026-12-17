# Leave-one-out results, improved protocol
Location L1, receiver 0. Generated 2026-12-12 17:53.

Macro-F1 over the 7 classes on the held-out participant. 'Std (folds)' is the standard deviation across held-out participants of the seed-averaged macro-F1; 'Std (seeds)' is the standard deviation across seeds of the per-seed mean macro-F1. Both use n-1.

## Summary

| Method | Macro-F1 mean | Std (folds) | Std (seeds) | Accuracy mean | Delta vs baseline | Folds improved | Wilcoxon p | Folds x seeds |
|---|---|---|---|---|---|---|---|---|
| norm_participant | 0.2692 | 0.1060 | 0.0061 | 0.2878 | +0.1422 | 20/22 | 0.000 | 22 x 2 = 44 |
| norm_recording | 0.3082 | 0.1339 | 0.0017 | 0.3325 | +0.1812 | 20/22 | 0.000 | 22 x 2 = 44 |
| none | 0.1270 | 0.0561 | 0.0137 | 0.1961 | - | - | - | 22 x 2 = 44 |
| none+adabn | 0.2193 | 0.0755 | 0.0005 | 0.2396 | +0.0924 | 20/22 | 0.000 | 22 x 2 = 44 |
| norm_recording+adabn | 0.3269 | 0.1293 | 0.0061 | 0.3440 | +0.1999 | 20/22 | 0.000 | 22 x 2 = 44 |
| pca10+adabn | 0.1710 | 0.0830 | 0.0185 | 0.2017 | +0.0440 | 13/22 | 0.050 | 22 x 2 = 44 |
| dwt+adabn | 0.2068 | 0.0740 | 0.0036 | 0.2273 | +0.0798 | 19/22 | 0.000 | 22 x 2 = 44 |
| butter+adabn | 0.2099 | 0.0758 | 0.0048 | 0.2294 | +0.0830 | 19/22 | 0.000 | 22 x 2 = 44 |
| none+knn | 0.3063 | 0.1410 | 0.0000 | 0.3368 | +0.1794 | 18/22 | 0.000 | 22 x 2 = 44 |
| norm_recording+knn | 0.1876 | 0.0733 | n/a | 0.2626 | +0.0606 | 18/22 | 0.003 | 22 x 1 = 22 |
| butter+knn | 0.2554 | 0.1243 | n/a | 0.2946 | +0.1285 | 17/22 | 0.000 | 22 x 1 = 22 |
| dwt+knn | 0.3047 | 0.1293 | n/a | 0.3324 | +0.1778 | 18/22 | 0.000 | 22 x 1 = 22 |
| pca10+knn | 0.3082 | 0.1316 | n/a | 0.3360 | +0.1812 | 20/22 | 0.000 | 22 x 1 = 22 |
| norm_participant+adabn | 0.2757 | 0.1138 | 0.0019 | 0.2847 | +0.1487 | 19/22 | 0.000 | 22 x 2 = 44 |

Complete protocol: 22 folds per method. Rows with fewer runs are still in progress.

## Macro-F1 per fold (mean over seeds)

| Test participant | norm_participant | norm_recording | none | none+adabn | norm_recording+adabn | pca10+adabn | dwt+adabn | butter+adabn | none+knn | norm_recording+knn | butter+knn | dwt+knn | pca10+knn | norm_participant+adabn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | 0.0892 | 0.0517 | 0.0172 | 0.0605 | 0.0960 | 0.0256 | 0.0905 | 0.0532 | 0.0872 | 0.0874 | 0.0791 | 0.0876 | 0.1335 | 0.1168 |
| P3 | 0.1020 | 0.0818 | 0.0629 | 0.2266 | 0.1079 | 0.2071 | 0.2102 | 0.1537 | 0.1448 | 0.0629 | 0.1369 | 0.1467 | 0.1378 | 0.1250 |
| P5 | 0.2513 | 0.4606 | 0.1085 | 0.1847 | 0.4060 | 0.1701 | 0.2024 | 0.1884 | 0.3350 | 0.2477 | 0.2690 | 0.3563 | 0.2795 | 0.2172 |
| P6 | 0.3828 | 0.3276 | 0.1843 | 0.1977 | 0.3916 | 0.2008 | 0.1705 | 0.2199 | 0.1602 | 0.2109 | 0.1046 | 0.1746 | 0.2458 | 0.3528 |
| P7 | 0.3723 | 0.4158 | 0.2660 | 0.3435 | 0.3760 | 0.2115 | 0.3199 | 0.3596 | 0.3206 | 0.2374 | 0.3115 | 0.3511 | 0.3453 | 0.3189 |
| P8 | 0.3596 | 0.3935 | 0.0703 | 0.2131 | 0.4260 | 0.0691 | 0.2314 | 0.2468 | 0.4061 | 0.3053 | 0.2295 | 0.3483 | 0.4152 | 0.3676 |
| P9 | 0.4837 | 0.3979 | 0.1556 | 0.3422 | 0.4176 | 0.1664 | 0.3419 | 0.3046 | 0.5127 | 0.1849 | 0.3639 | 0.4283 | 0.5354 | 0.5082 |
| P10 | 0.3143 | 0.3911 | 0.1021 | 0.2647 | 0.4140 | 0.3724 | 0.2334 | 0.1485 | 0.4742 | 0.2776 | 0.5123 | 0.5160 | 0.4465 | 0.3342 |
| P11 | 0.3395 | 0.3937 | 0.1487 | 0.3159 | 0.3647 | 0.2700 | 0.2418 | 0.2273 | 0.5231 | 0.2618 | 0.3590 | 0.3951 | 0.4723 | 0.3818 |
| P12 | 0.3589 | 0.3876 | 0.0988 | 0.2304 | 0.4526 | 0.1764 | 0.1785 | 0.2594 | 0.3732 | 0.2381 | 0.3740 | 0.3552 | 0.3848 | 0.4072 |
| P13 | 0.2497 | 0.2450 | 0.1515 | 0.1819 | 0.3560 | 0.1147 | 0.1700 | 0.1512 | 0.2086 | 0.1729 | 0.1226 | 0.2445 | 0.2098 | 0.2591 |
| P14 | 0.2993 | 0.4063 | 0.0761 | 0.2580 | 0.4267 | 0.1862 | 0.1846 | 0.1978 | 0.3642 | 0.2016 | 0.3092 | 0.3369 | 0.3712 | 0.3485 |
| P15 | 0.3447 | 0.3127 | 0.0574 | 0.1752 | 0.3604 | 0.1676 | 0.2217 | 0.2079 | 0.3464 | 0.2023 | 0.3002 | 0.3420 | 0.2443 | 0.3993 |
| P16 | 0.1514 | 0.0957 | 0.1769 | 0.1498 | 0.1293 | 0.0807 | 0.1521 | 0.1393 | 0.1624 | 0.0728 | 0.1121 | 0.1517 | 0.1424 | 0.1427 |
| P17 | 0.2421 | 0.4492 | 0.1166 | 0.2157 | 0.4413 | 0.1099 | 0.2196 | 0.2626 | 0.4271 | 0.2018 | 0.3450 | 0.4279 | 0.4311 | 0.2599 |
| P18 | 0.2649 | 0.3676 | 0.1881 | 0.2629 | 0.3819 | 0.2760 | 0.3811 | 0.3454 | 0.2420 | 0.2317 | 0.2655 | 0.3236 | 0.2852 | 0.2303 |
| P19 | 0.2116 | 0.3736 | 0.1208 | 0.2454 | 0.3395 | 0.2105 | 0.1339 | 0.1418 | 0.3675 | 0.1748 | 0.3479 | 0.3782 | 0.3321 | 0.2036 |
| P20 | 0.3474 | 0.3749 | 0.1787 | 0.3043 | 0.3779 | 0.2911 | 0.2561 | 0.2250 | 0.3939 | 0.1463 | 0.2382 | 0.3597 | 0.3452 | 0.2823 |
| P21 | 0.2532 | 0.3114 | 0.1698 | 0.2737 | 0.3704 | 0.1585 | 0.2292 | 0.2574 | 0.3950 | 0.1828 | 0.3888 | 0.4344 | 0.4101 | 0.3086 |
| P22 | 0.2787 | 0.3508 | 0.1413 | 0.1604 | 0.3799 | 0.1199 | 0.1680 | 0.2039 | 0.3572 | 0.2684 | 0.3048 | 0.3947 | 0.4303 | 0.3199 |
| P23 | 0.1444 | 0.0447 | 0.1194 | 0.0916 | 0.0388 | 0.1016 | 0.1031 | 0.0862 | 0.0680 | 0.0433 | 0.1132 | 0.1001 | 0.0711 | 0.1081 |
| P24 | 0.0809 | 0.1463 | 0.0822 | 0.1269 | 0.1364 | 0.0759 | 0.1089 | 0.2389 | 0.0700 | 0.1135 | 0.0322 | 0.0511 | 0.1117 | 0.0729 |
| **Mean** | 0.2692 | 0.3082 | 0.1270 | 0.2193 | 0.3269 | 0.1710 | 0.2068 | 0.2099 | 0.3063 | 0.1876 | 0.2554 | 0.3047 | 0.3082 | 0.2757 |
| **Std (folds)** | 0.1060 | 0.1339 | 0.0561 | 0.0755 | 0.1293 | 0.0830 | 0.0740 | 0.0758 | 0.1410 | 0.0733 | 0.1243 | 0.1293 | 0.1316 | 0.1138 |

## Macro-F1 per seed (mean over folds)

| Seed | norm_participant | norm_recording | none | none+adabn | norm_recording+adabn | pca10+adabn | dwt+adabn | butter+adabn | none+knn | norm_recording+knn | butter+knn | dwt+knn | pca10+knn | norm_participant+adabn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seed 5 | 0.2735 | 0.3070 | 0.1367 | 0.2197 | 0.3312 | 0.1579 | 0.2042 | 0.2066 | 0.3063 | 0.1876 | 0.2554 | 0.3047 | 0.3082 | 0.2743 |
| seed 6 | 0.2649 | 0.3093 | 0.1172 | 0.2190 | 0.3226 | 0.1841 | 0.2093 | 0.2133 | 0.3063 | n/a | n/a | n/a | n/a | 0.2770 |

## Parameter settings

### Preprocessing methods

| Method | Description | Applied to | Fitted on | Parameters |
|---|---|---|---|---|
| norm_participant | Per-participant normalization (all activities) | each participant's 7 recordings together, before windowing | no | per-channel mean subtracted and divided by the std of the participant's pooled recordings, eps 1e-08 |
| norm_recording | Per-recording normalization | each recording, before windowing | no | per-channel mean subtracted and divided by the recording's own std, eps 1e-08 |
| none | Baseline (no preprocessing) | - | - | - |
| none+adabn | Baseline (no preprocessing) + test-participant batch-norm statistics | - | - | batch-norm statistics recomputed on the test participant's unlabeled windows |
| norm_recording+adabn | Per-recording normalization + test-participant batch-norm statistics | each recording, before windowing | no | per-channel mean subtracted and divided by the recording's own std, eps 1e-08; batch-norm statistics recomputed on the test participant's unlabeled windows |
| pca10+adabn | PCA projection (10 components) + test-participant batch-norm statistics | each recording, across the 270 channels, before windowing | training participants only | 10 components, reconstruction kept in 270 channels; batch-norm statistics recomputed on the test participant's unlabeled windows |
| dwt+adabn | DWT denoising + test-participant batch-norm statistics | each recording, per channel, before windowing | no | wavelet db4, level 3, soft threshold sigma*sqrt(2 ln n), sigma = median(|finest detail|)/0.6745; batch-norm statistics recomputed on the test participant's unlabeled windows |
| butter+adabn | Butterworth low-pass + test-participant batch-norm statistics | each recording, along time, before windowing (zero-phase filtfilt) | no | order 4, cutoff 3.0 Hz, sampling rate 100 Hz; batch-norm statistics recomputed on the test participant's unlabeled windows |
| none+knn | Baseline (no preprocessing) + KNN classifier | - | - | n_neighbors=15, weights=uniform, n_jobs=-1; 2970 features per window (mean, log_std, q1, median, q3, log_iqr, log_mad, log_range, log_energy, spectral_entropy, dominant_freq) standardized with the training windows |
| norm_recording+knn | Per-recording normalization + KNN classifier | each recording, before windowing | no | per-channel mean subtracted and divided by the recording's own std, eps 1e-08; n_neighbors=15, weights=uniform, n_jobs=-1; 2970 features per window (mean, log_std, q1, median, q3, log_iqr, log_mad, log_range, log_energy, spectral_entropy, dominant_freq) standardized with the training windows |
| butter+knn | Butterworth low-pass + KNN classifier | each recording, along time, before windowing (zero-phase filtfilt) | no | order 4, cutoff 3.0 Hz, sampling rate 100 Hz; n_neighbors=15, weights=uniform, n_jobs=-1; 2970 features per window (mean, log_std, q1, median, q3, log_iqr, log_mad, log_range, log_energy, spectral_entropy, dominant_freq) standardized with the training windows |
| dwt+knn | DWT denoising + KNN classifier | each recording, per channel, before windowing | no | wavelet db4, level 3, soft threshold sigma*sqrt(2 ln n), sigma = median(|finest detail|)/0.6745; n_neighbors=15, weights=uniform, n_jobs=-1; 2970 features per window (mean, log_std, q1, median, q3, log_iqr, log_mad, log_range, log_energy, spectral_entropy, dominant_freq) standardized with the training windows |
| pca10+knn | PCA projection (10 components) + KNN classifier | each recording, across the 270 channels, before windowing | training participants only | 10 components, reconstruction kept in 270 channels; n_neighbors=15, weights=uniform, n_jobs=-1; 2970 features per window (mean, log_std, q1, median, q3, log_iqr, log_mad, log_range, log_energy, spectral_entropy, dominant_freq) standardized with the training windows |
| norm_participant+adabn | Per-participant normalization (all activities) + test-participant batch-norm statistics | each participant's 7 recordings together, before windowing | no | per-channel mean subtracted and divided by the std of the participant's pooled recordings, eps 1e-08; batch-norm statistics recomputed on the test participant's unlabeled windows |

### Protocol and training (identical for every method)

| Item | Setting |
|---|---|
| Data | Wi-Gitation, location L1, receiver R0, 7 classes, 270 channels (3x3x30) |
| Lost packets | nearest-neighbour interpolation of every recording to 12000 samples (120 s x 100 Hz) |
| Windows | 2 s = 200 samples, 50% overlap, 119 windows per recording, input 270 x 200 x 1 |
| Split | train on all participants except 3 validation participants (the highest IDs other than the test participant) and the test participant; every participant except the last ID is the test participant once |
| Participant matching | by participant ID; only IDs present in all 7 activities are used |
| Network (ResNet50 methods) | ResNet50 (from the MATLAB layer graph via ONNX), 7 outputs |
| Normalization (ResNet50 methods) | scalar mean of the training windows subtracted (MATLAB zerocenter, channel-wise) |
| Optimizer (ResNet50 methods) | SGD, momentum 0.9, learning rate 0.001, weight decay 0.0001, mini-batch 8, max 50 epochs, shuffled every epoch |
| Early stopping (ResNet50 methods) | validate once per epoch; not before epoch 5; stop after 3 epochs without a new best validation loss; the best-validation-loss checkpoint is tested |
| Batch norm (ResNet50 methods) | momentum 0.1 during training (MATLAB decay 0.1), epsilon 0.001; population statistics recomputed over the training set before testing |
| Seeds | 5 |
| KNN methods (+knn) | no epochs, no early stopping and no GPU; the same windows, folds and validation participants; the validation participants are used only for the validation accuracy in the table; the scalar-mean subtraction is not applied (features are standardized) |
| Metric | macro-F1 (unweighted mean of the 7 per-class F1 scores), accuracy also stored |

