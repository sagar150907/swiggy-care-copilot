# Modelling Report

- Always-no-refund test accuracy: 0.8938
- Champion selected by 5-fold CV ROC AUC: `rf_grid` (0.7375), RISK_THRESHOLD=0.2
- L2 zero coefs: 0 | L1 zero coefs: 0
- RF OOB score: 0.9053

## Baseline & CV Summary
| model   |   train_auc |   cv_mean |    cv_std |   test_auc |   test_f1 |   test_prec |   test_rec |
|:--------|------------:|----------:|----------:|-----------:|----------:|------------:|-----------:|
| logreg  |    0.766235 |  0.744965 | 0.0202761 |   0.759934 |  0.326923 |    0.894737 |   0.2      |
| rf      |    1        |  0.714909 | 0.029692  |   0.713081 |  0.29703  |    0.9375   |   0.176471 |

## Threshold Cost Table (FP=15, FN=120)
|   threshold |   tn |   fp |   fn |   tp |   cost |
|------------:|-----:|-----:|-----:|-----:|-------:|
|         0.2 |  673 |   42 |   56 |   29 |   7350 |
|         0.3 |  706 |    9 |   66 |   19 |   8055 |
|         0.4 |  713 |    2 |   69 |   16 |   8310 |
|         0.5 |  714 |    1 |   71 |   14 |   8535 |

## Top 10 RF Features (Impurity vs Permutation ROC AUC)
| feature                            |   impurity |   perm_roc_auc |
|:-----------------------------------|-----------:|---------------:|
| num__delay_min                     |  0.317574  |    0.0672382   |
| num__delay_ratio                   |  0.291628  |    0.0549074   |
| num__value_per_item                |  0.0922511 |   -0.00439654  |
| num__order_dayofweek               |  0.0417801 |   -0.00251419  |
| num__order_month                   |  0.03636   |   -0.00335993  |
| num__membership_level_code         |  0.0197625 |    0.0022246   |
| cat__distance_band_3-6km           |  0.0122667 |  nan           |
| num__cuisine_category_Fast Food    |  0.011873  |    0.00213246  |
| num__cuisine_category_North Indian |  0.0117662 |    0.000460716 |
| cat__distance_band_0-3km           |  0.0114575 |   -0.00180337  |

## Fairness (Metro vs Tier-2, indicative only)
- city_tier_Metro: n=634, pos=67, pred_rate=0.077, recall=0.358, precision=0.490
- city_tier_Tier-2: n=166, pos=18, pred_rate=0.133, recall=0.278, precision=0.227
