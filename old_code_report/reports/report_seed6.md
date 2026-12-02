# Leave-one-out results, paper protocol
Location L1, receiver 0. Generated 2026-11-25 09:59.

Macro-F1 over the 7 classes on the held-out participant. 'Std (folds)' is the standard deviation across held-out participants of the seed-averaged macro-F1; 'Std (seeds)' is the standard deviation across seeds of the per-seed mean macro-F1. Both use n-1.

## Summary

| Method | Macro-F1 mean | Std (folds) | Std (seeds) | Accuracy mean | Delta vs baseline | Folds improved | Wilcoxon p | Folds x seeds |
|---|---|---|---|---|---|---|---|---|
| dwt | 0.1018 | 0.0610 | n/a | 0.1763 | -0.0098 | 7/22 | 0.187 | 22 x 1 = 22 |
| none | 0.1117 | 0.0714 | n/a | 0.1906 | - | - | - | 22 x 1 = 22 |
| butter | 0.0928 | 0.0558 | n/a | 0.1723 | -0.0188 | 9/22 | 0.290 | 22 x 1 = 22 |

Complete protocol: 22 folds per method. Rows with fewer runs are still in progress.

## Macro-F1 per fold (mean over seeds)

| Test participant | dwt | none | butter |
|---|---|---|---|
| P1 | 0.0355 | 0.0405 | 0.0357 |
| P3 | 0.0357 | 0.0883 | 0.0610 |
| P5 | 0.0575 | 0.0359 | 0.1127 |
| P6 | 0.1362 | 0.0952 | 0.1564 |
| P7 | 0.2685 | 0.3131 | 0.2192 |
| P8 | 0.0660 | 0.0945 | 0.0623 |
| P9 | 0.1465 | 0.2463 | 0.0363 |
| P10 | 0.1120 | 0.1650 | 0.0366 |
| P11 | 0.0723 | 0.1060 | 0.1957 |
| P12 | 0.2077 | 0.1090 | 0.1267 |
| P13 | 0.1015 | 0.1504 | 0.1209 |
| P14 | 0.0665 | 0.1062 | 0.0818 |
| P15 | 0.0324 | 0.0358 | 0.0342 |
| P16 | 0.1117 | 0.0392 | 0.1486 |
| P17 | 0.0496 | 0.0366 | 0.0379 |
| P18 | 0.1519 | 0.1758 | 0.1443 |
| P19 | 0.1218 | 0.1064 | 0.0633 |
| P20 | 0.1275 | 0.1760 | 0.0358 |
| P21 | 0.1534 | 0.0622 | 0.0679 |
| P22 | 0.1073 | 0.1395 | 0.0559 |
| P23 | 0.0373 | 0.0667 | 0.1384 |
| P24 | 0.0415 | 0.0681 | 0.0711 |
| **Mean** | 0.1018 | 0.1117 | 0.0928 |
| **Std (folds)** | 0.0610 | 0.0714 | 0.0558 |

## Macro-F1 per seed (mean over folds)

| Seed | dwt | none | butter |
|---|---|---|---|
| seed 6 | 0.1018 | 0.1117 | 0.0928 |

## Parameter settings

### Preprocessing methods

| Method | Description | Applied to | Fitted on | Parameters |
|---|---|---|---|---|
| dwt | DWT denoising | each recording, per channel, before windowing | no | wavelet db4, level 3, soft threshold sigma*sqrt(2 ln n), sigma = median(|finest detail|)/0.6745 |
| none | Baseline (no preprocessing) | - | - | - |
| butter | Butterworth low-pass | each recording, along time, before windowing (zero-phase filtfilt) | no | order 4, cutoff 3.0 Hz, sampling rate 100 Hz |

### Protocol and training (identical for every method)

| Item | Setting |
|---|---|
| Data | Wi-Gitation, location L1, receiver R0, 7 classes, 270 channels (3x3x30) |
| Lost packets | nearest-neighbour interpolation of every recording to 12000 samples (120 s x 100 Hz) |
| Windows | 2 s = 200 samples, 50% overlap, 119 windows per recording, input 270 x 200 x 1 |
| Split | train on all participants except the validation and test participant (N-2); validation = participant with the highest ID; every other participant is the test participant once |
| Participant matching | by participant ID; only IDs present in all 7 activities are used |
| Network | ResNet50 (from the MATLAB layer graph via ONNX), 7 outputs |
| Normalization | scalar mean of the training windows subtracted (MATLAB zerocenter, channel-wise) |
| Optimizer | SGD, momentum 0.9, learning rate 0.001, weight decay 0.0001, mini-batch 8, max 50 epochs, shuffled every epoch |
| Early stopping | validate every 50 iterations, stop after 5 validations without a new best validation accuracy; final-iteration network is tested |
| Batch norm | momentum 0.9 during training (MATLAB decay 0.1), epsilon 0.001; population statistics recomputed over the training set before testing |
| Seeds | 6 |
| Metric | macro-F1 (unweighted mean of the 7 per-class F1 scores), accuracy also stored |

