# Frozen test sensitivity and ablation summary

## Protocol lock

This report evaluates only models frozen before the held-out test evaluation.
No model was fitted, selected, or altered using these results. The main method
remains the Day 21 three-feature logistic model with
`raw_risk + raw_percentile + tta_log_std` and the primary bad-depth threshold
`log(1.25) = 0.22314355131420976`.

The machine-readable result is `artifacts/metrics/test-sensitivity.csv`. Its
three experiment groups are intentionally separate: cumulative feature
ablation, label-threshold sensitivity, and coverage sensitivity. All reported
means below are macro averages across the three complete test sequences.

## Frozen cumulative feature ablation

| Frozen model | Feature added | AUROC | AUPRC | AUSE | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| ablation-1 | `raw_risk` | 0.626666 | 0.252110 | 0.057864 | 0.090667 | 0.121539 |
| ablation-2 | `raw_percentile` | 0.626769 | 0.256057 | 0.057814 | 0.085234 | 0.120432 |
| ablation-3 (main) | `tta_log_std` | 0.731466 | 0.410946 | 0.047523 | 0.080200 | 0.108237 |
| ablation-4 | `rgb_grad` | 0.731558 | 0.410057 | 0.047368 | 0.080456 | 0.108330 |
| ablation-5 | `depth_log_grad` | 0.739550 | 0.408682 | 0.046591 | 0.083922 | 0.109495 |
| ablation-6 | `log_depth` | 0.733460 | 0.429557 | 0.045481 | 0.074777 | 0.102373 |

The largest broad incremental change occurs when `tta_log_std` is added to
the first two features: AUROC changes by `+0.104698`, AUPRC by `+0.154889`,
AUSE by `-0.010291`, ECE by `-0.005035`, and Brier by `-0.012195`. These are
test-set associations, not causal feature effects.

The later additions are mixed. Adding `rgb_grad` changes AUROC/AUPRC/AUSE/ECE/
Brier by `+0.000092/-0.000890/-0.000155/+0.000256/+0.000093`; adding
`depth_log_grad` changes them by
`+0.007992/-0.001375/-0.000777/+0.003466/+0.001165`; and adding `log_depth`
changes them by `-0.006090/+0.020875/-0.001110/-0.009145/-0.007122`.
Although the six-feature frozen model has lower test AUSE, ECE, and Brier than
the main model, this post-freeze observation does not revise the validation
selection.

The bar chart at `artifacts/figures/day26/feature-ablation.png` starts every
y-axis at zero. Error bars are the standard deviation across the three test
sequences.

## Label-threshold sensitivity

| Role | Frozen label threshold | AUROC | AUPRC | AUSE | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|
| sensitivity | `log(1.10) = 0.095310` | 0.664320 | 0.626202 | 0.047459 | 0.189326 | 0.231130 |
| primary | `log(1.25) = 0.223144` | 0.731466 | 0.410946 | 0.047523 | 0.080200 | 0.108237 |
| sensitivity | `log(1.25^2) = 0.446287` | 0.829460 | 0.255821 | 0.050586 | 0.021994 | 0.033900 |

These rows use different positive-label prevalences, so their AUPRC and
probability-calibration values are not treated as like-for-like improvements.
They demonstrate sensitivity to the pre-registered definition of a bad depth;
the primary result and configuration threshold remain unchanged.

## Coverage sensitivity

| Method | Coverage | Retained 2D absolute log error | 3D precision | 3D recall | 3D F-score |
|---|---:|---:|---:|---:|---:|
| all points | 100% | 0.122237 | 0.323431 | 0.610123 | 0.414615 |
| proposed | 90% | 0.101360 | 0.441627 | 0.450069 | 0.434750 |
| proposed | 80% | 0.097173 | 0.486028 | 0.417299 | 0.434235 |
| proposed | 70% | 0.095694 | 0.496688 | 0.382515 | 0.414973 |
| proposed | 50% | 0.092846 | 0.489843 | 0.307991 | 0.358652 |
| TTA-only | 90% | 0.101551 | 0.430290 | 0.459767 | 0.434304 |
| TTA-only | 80% | 0.096288 | 0.467658 | 0.435874 | 0.439336 |
| TTA-only | 70% | 0.093448 | 0.480659 | 0.415391 | 0.434804 |
| TTA-only | 50% | 0.088616 | 0.496133 | 0.380396 | 0.421684 |

For the proposed method, moving from 100% to 80% coverage changes retained 2D
error by `-0.025064`, precision by `+0.162596`, recall by `-0.192824`, and
F-score by `+0.019620`. At 50% coverage, error is lower by `-0.029391` and
precision is higher by `+0.166411`, but recall is lower by `-0.302132` and
F-score by `-0.055962`. Thus stronger filtering is not a monotonic 3D F-score
gain.

At 90% coverage the proposed method is marginally better than TTA-only in
retained 2D error (`-0.000191`) and 3D F-score (`+0.000446`). At 80%, 70%, and
50%, TTA-only has lower retained 2D error and higher 3D F-score. The proposed
method instead has higher precision at 80% and 70%, paired with lower recall.

## Conclusion

Among the frozen cumulative models, adding TTA log standard deviation produces
the largest simultaneous change across ranking, selective-risk, and
calibration metrics. Coverage controls an explicit precision-recall tradeoff:
moderate filtering improves precision and can slightly improve F-score, while
aggressive filtering loses too much recall. None of these held-out-test
observations changes the frozen main method.
