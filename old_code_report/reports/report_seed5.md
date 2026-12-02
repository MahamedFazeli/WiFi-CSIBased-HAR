# Leave-one-out results, paper protocol
Location L1, receiver 0. Generated 2026-11-21 01:15; dwt added 2026-12-02.

Macro-F1 over the 7 classes on the held-out participant. 'Std (folds)' is the standard deviation across held-out participants of the seed-averaged macro-F1; 'Std (seeds)' is the standard deviation across seeds of the per-seed mean macro-F1. Both use n-1.

## Summary

| Method | Macro-F1 mean | Std (folds) | Std (seeds) | Accuracy mean | Delta vs baseline | Folds improved | Wilcoxon p | Folds x seeds |
|---|---|---|---|---|---|---|---|---|
| none | 0.0928 | 0.0502 | n/a | 0.1698 | - | - | - | 22 x 1 = 22 |
| butter | 0.1141 | 0.0698 | n/a | 0.1725 | +0.0213 | 14/22 | 0.156 | 22 x 1 = 22 |
| dwt | 0.0955 | 0.0607 | n/a | 0.1754 | +0.0027 | 13/22 | 0.610 | 22 x 1 = 22 |

Complete protocol: 22 folds per method. Rows with fewer runs are still in progress.

## Macro-F1 per fold (mean over seeds)

| Test participant | none | butter | dwt |
|---|---|---|---|
| P1 | 0.0357 | 0.0409 | 0.0381 |
| P3 | 0.0588 | 0.0527 | 0.1067 |
| P5 | 0.0449 | 0.0765 | 0.0850 |
| P6 | 0.1047 | 0.1304 | 0.1442 |
| P7 | 0.1232 | 0.1822 | 0.1731 |
| P8 | 0.0559 | 0.1034 | 0.0360 |
| P9 | 0.0357 | 0.0367 | 0.0358 |
| P10 | 0.1327 | 0.1326 | 0.1063 |
| P11 | 0.0989 | 0.2134 | 0.1390 |
| P12 | 0.1930 | 0.1164 | 0.1353 |
| P13 | 0.1556 | 0.0617 | 0.1825 |
| P14 | 0.0594 | 0.0667 | 0.0357 |
| P15 | 0.0524 | 0.0357 | 0.0357 |
| P16 | 0.0650 | 0.0636 | 0.0359 |
| P17 | 0.0411 | 0.1135 | 0.0509 |
| P18 | 0.1835 | 0.2973 | 0.2141 |
| P19 | 0.0868 | 0.2072 | 0.0990 |
| P20 | 0.0349 | 0.2087 | 0.0618 |
| P21 | 0.1224 | 0.1441 | 0.2127 |
| P22 | 0.1421 | 0.0703 | 0.0555 |
| P23 | 0.1487 | 0.0864 | 0.0834 |
| P24 | 0.0665 | 0.0691 | 0.0340 |
| **Mean** | 0.0928 | 0.1141 | 0.0955 |
| **Std (folds)** | 0.0502 | 0.0698 | 0.0607 |

## Macro-F1 per seed (mean over folds)

| Seed | none | butter | dwt |
|---|---|---|---|
| seed 5 | 0.0928 | 0.1141 | 0.0955 |

## Parameter settings

### Preprocessing methods

| Method | Description | Applied to | Fitted on | Parameters |
|---|---|---|---|---|
| none | Baseline (no preprocessing) | - | - | - |
| butter | Butterworth low-pass | each recording, along time, before windowing (zero-phase filtfilt) | no | order 4, cutoff 3.0 Hz, sampling rate 100 Hz |
| dwt | DWT denoising | each recording, per channel, before windowing | no | wavelet db4, level 3, soft threshold sigma*sqrt(2 ln n), sigma = median(|finest detail|)/0.6745 |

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
| Seeds | 5 |
| Metric | macro-F1 (unweighted mean of the 7 per-class F1 scores), accuracy also stored |

