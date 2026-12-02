# Leave-one-out results, paper protocol
Location L1, receiver 0. Generated 2026-11-23 13:30.

Macro-F1 over the 7 classes on the held-out participant. 'Std (folds)' is the standard deviation across held-out participants of the seed-averaged macro-F1; 'Std (seeds)' is the standard deviation across seeds of the per-seed mean macro-F1. Both use n-1.

## Summary

| Method | Macro-F1 mean | Std (folds) | Std (seeds) | Accuracy mean | Delta vs baseline | Folds improved | Wilcoxon p | Folds x seeds |
|---|---|---|---|---|---|---|---|---|
| none+idle | 0.1345 | 0.0469 | 0.0142 | 0.2010 | -0.0119 | 2/3 | 1.000 | 22 x 3 = 66 |
| pca10 | 0.0662 | 0.0333 | 0.0011 | 0.1548 | -0.0340 | 2/3 | 1.000 | 22 x 3 = 66 |
| zscore_window | 0.1140 | 0.0613 | 0.0068 | 0.1823 | +0.0036 | 2/3 | 0.750 | 22 x 3 = 66 |
| zscore_channel | 0.0984 | 0.0439 | 0.0103 | 0.1673 | -0.0465 | 1/3 | 0.500 | 22 x 3 = 66 |
| none | 0.1311 | 0.1220 | n/a | 0.2249 | - | - | - | 3 x 1 = 3 |

Complete protocol: 22 folds per method. Rows with fewer runs are still in progress.

## Macro-F1 per fold (mean over seeds)

| Test participant | none+idle | pca10 | zscore_window | zscore_channel | none |
|---|---|---|---|---|---|
| P1 | 0.0731 | 0.0444 | 0.0379 | 0.0451 | 0.0345 |
| P3 | 0.1308 | 0.0359 | 0.0653 | 0.0436 | n/a |
| P5 | 0.1496 | 0.0372 | 0.0706 | 0.0721 | n/a |
| P6 | 0.1097 | 0.0514 | 0.0910 | 0.0888 | n/a |
| P7 | 0.1593 | 0.0430 | 0.2619 | 0.1928 | n/a |
| P8 | 0.0484 | 0.0607 | 0.0357 | 0.0570 | n/a |
| P9 | 0.0773 | 0.0357 | 0.2230 | 0.1246 | n/a |
| P10 | 0.1657 | 0.0525 | 0.1011 | 0.0828 | n/a |
| P11 | 0.1678 | 0.1563 | 0.1373 | 0.1397 | 0.2683 |
| P12 | 0.1358 | 0.1090 | 0.1055 | 0.1719 | n/a |
| P13 | 0.1778 | 0.0621 | 0.1675 | 0.1102 | n/a |
| P14 | 0.1168 | 0.0907 | 0.2289 | 0.0690 | 0.0905 |
| P15 | 0.0516 | 0.0746 | 0.0602 | 0.0632 | n/a |
| P16 | 0.1725 | 0.0279 | 0.0947 | 0.0795 | n/a |
| P17 | 0.1139 | 0.0683 | 0.1252 | 0.0932 | n/a |
| P18 | 0.2357 | 0.0358 | 0.1420 | 0.0882 | n/a |
| P19 | 0.1623 | 0.1057 | 0.1336 | 0.1565 | n/a |
| P20 | 0.1839 | 0.1228 | 0.1062 | 0.1719 | n/a |
| P21 | 0.1693 | 0.0607 | 0.1005 | 0.1128 | n/a |
| P22 | 0.1540 | 0.0867 | 0.0938 | 0.0587 | n/a |
| P23 | 0.0952 | 0.0603 | 0.0395 | 0.0572 | n/a |
| P24 | 0.1087 | 0.0357 | 0.0870 | 0.0866 | n/a |
| **Mean** | 0.1345 | 0.0662 | 0.1140 | 0.0984 | 0.1311 |
| **Std (folds)** | 0.0469 | 0.0333 | 0.0613 | 0.0439 | 0.1220 |

## Macro-F1 per seed (mean over folds)

| Seed | none+idle | pca10 | zscore_window | zscore_channel | none |
|---|---|---|---|---|---|
| seed 5 | 0.1311 | 0.0667 | 0.1200 | 0.1098 | 0.1311 |
| seed 6 | 0.1224 | 0.0650 | 0.1067 | 0.0957 | n/a |
| seed 7 | 0.1500 | 0.0671 | 0.1154 | 0.0898 | n/a |

## Parameter settings

### Preprocessing methods

| Method | Description | Applied to | Fitted on | Parameters |
|---|---|---|---|---|
| none+idle | Baseline (no preprocessing) + idle-window dropping | idle windows removed after windowing | - | drop windows with std activity < 0.7 x the median of the same recording (scope: training windows only) |
| pca10 | PCA projection (10 components) | each recording, across the 270 channels, before windowing | training participants only | 10 components, reconstruction kept in 270 channels |
| zscore_window | Z-score per window | each 270 x 200 window, after windowing | no | mean/std of the window itself, eps 1e-08 |
| zscore_channel | Z-score per channel (train statistics) | each recording, before windowing | training participants only | per-channel mean/std of 270 channels, eps 1e-08 |
| none | Baseline (no preprocessing) | - | - | - |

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
| Seeds | 7 |
| Idle windows (methods ending +idle) | score = std of each channel over the window, averaged over 270 channels, computed on the raw recording; a window is dropped when its score is below 0.7 x the median score of the same recording; scope: training windows only; PCA / z-score statistics are still fitted on the full training recordings |
| Metric | macro-F1 (unweighted mean of the 7 per-class F1 scores), accuracy also stored |

