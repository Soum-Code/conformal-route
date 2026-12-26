### medqa

2000 calibration and 1273 test questions. Break-even local share: 6.9%. Latency on the T4, one question at a time: small model 52 ms on average (73 ms at p95), larger model 755 ms (1012 ms).

| Policy | Kept local | Accuracy | Change vs all-larger | Regret | Error among local | GPU time per question | GPU time vs all-larger | On Pareto frontier |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| All local | 100.0% | 47.1% | -18.1 pts | n/a | 52.9% | 52 ms | -93% | yes |
| All larger | 0.0% | 65.3% | +0.0 pts | 0.0% | n/a | 755 ms | +0% | yes |
| Regret control, alpha=0.01 | 10.8% | 64.3% | -1.0 pts | 1.3% | 27.7% | 726 ms | -4% | yes |
| Regret control, alpha=0.02 | 16.0% | 63.6% | -1.6 pts | 2.2% | 32.8% | 686 ms | -9% | yes |
| Regret control, alpha=0.05 | 29.1% | 61.9% | -3.4 pts | 5.2% | 38.9% | 588 ms | -22% | yes |
| Regret control, alpha=0.1 | 46.1% | 59.1% | -6.2 pts | 9.7% | 43.3% | 459 ms | -39% |  |
| Singleton set, alpha=0.05 | 1.3% | 65.1% | -0.2 pts | 0.2% | 29.4% | 797 ms | +6% |  |
| Singleton set, alpha=0.1 | 6.1% | 64.7% | -0.5 pts | 0.6% | 21.8% | 761 ms | +1% |  |
| Local error <= 0.05 | 0.0% | 65.3% | +0.0 pts | 0.0% | n/a | 807 ms | +7% |  |
| Local error <= 0.1 | 0.0% | 65.3% | +0.0 pts | 0.0% | n/a | 807 ms | +7% |  |
| Local error <= 0.2 | 0.0% | 65.3% | +0.0 pts | 0.0% | n/a | 807 ms | +7% |  |
| Uncalibrated, p >= 1-0.01 | 46.1% | 59.2% | -6.0 pts | 9.7% | 44.3% | 459 ms | -39% | yes |
| Uncalibrated, p >= 1-0.02 | 54.0% | 58.5% | -6.8 pts | 11.5% | 44.2% | 399 ms | -47% | yes |
| Uncalibrated, p >= 1-0.05 | 62.8% | 57.2% | -8.1 pts | 13.8% | 45.2% | 333 ms | -56% | yes |
| Uncalibrated, p >= 1-0.1 | 70.8% | 54.6% | -10.7 pts | 17.4% | 46.9% | 273 ms | -64% | yes |

| Coverage target | Test coverage | Expected 95% range | Mean over resplits | Mean set size |
|---:|---:|---:|---:|---:|
| 95.0% | 94.7% | 93.4% to 96.5% | 95.03% | 3.39 |
| 90.0% | 89.6% | 87.8% to 92.1% | 90.03% | 2.96 |

| Regret target | Mean over resplits | Resplits above target | 95th percentile |
|---:|---:|---:|---:|
| 1.0% | 1.00% | 49.3% | 1.6% |
| 2.0% | 1.99% | 47.8% | 2.8% |
| 5.0% | 5.00% | 47.8% | 6.4% |
| 10.0% | 10.02% | 49.5% | 11.8% |

| Singleton rule | Accuracy | Plain threshold at the same local share |
|---|---:|---:|
| alpha=0.05 | 65.12% | 65.20% |
| alpha=0.1 | 64.73% | 64.57% |

### mmlu

2000 calibration and 1500 test questions. Break-even local share: 8.0%. Latency on the T4, one question at a time: small model 44 ms on average (60 ms at p95), larger model 552 ms (948 ms).

| Policy | Kept local | Accuracy | Change vs all-larger | Regret | Error among local | GPU time per question | GPU time vs all-larger | On Pareto frontier |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| All local | 100.0% | 56.9% | -19.1 pts | n/a | 43.1% | 44 ms | -92% | yes |
| All larger | 0.0% | 75.9% | +0.0 pts | 0.0% | n/a | 552 ms | +0% | yes |
| Regret control, alpha=0.01 | 19.9% | 75.5% | -0.4 pts | 0.5% | 6.7% | 486 ms | -12% | yes |
| Regret control, alpha=0.02 | 29.2% | 74.7% | -1.3 pts | 1.8% | 11.4% | 435 ms | -21% | yes |
| Regret control, alpha=0.05 | 45.1% | 71.5% | -4.4 pts | 5.9% | 20.6% | 347 ms | -37% | yes |
| Regret control, alpha=0.1 | 63.7% | 66.8% | -9.1 pts | 12.1% | 30.8% | 244 ms | -56% | yes |
| Singleton set, alpha=0.05 | 13.1% | 75.7% | -0.3 pts | 0.3% | 6.6% | 523 ms | -5% | yes |
| Singleton set, alpha=0.1 | 22.9% | 75.4% | -0.5 pts | 0.8% | 7.8% | 469 ms | -15% | yes |
| Local error <= 0.05 | 0.0% | 75.9% | +0.0 pts | 0.0% | n/a | 596 ms | +8% |  |
| Local error <= 0.1 | 9.9% | 75.7% | -0.2 pts | 0.3% | 6.8% | 541 ms | -2% | yes |
| Local error <= 0.2 | 37.4% | 72.9% | -3.0 pts | 3.8% | 16.0% | 390 ms | -29% | yes |
| Uncalibrated, p >= 1-0.01 | 55.1% | 69.6% | -6.3 pts | 8.6% | 26.9% | 292 ms | -47% | yes |
| Uncalibrated, p >= 1-0.02 | 59.5% | 68.5% | -7.5 pts | 10.1% | 29.0% | 268 ms | -51% | yes |
| Uncalibrated, p >= 1-0.05 | 67.0% | 66.6% | -9.3 pts | 12.5% | 32.0% | 226 ms | -59% | yes |
| Uncalibrated, p >= 1-0.1 | 73.7% | 65.1% | -10.9 pts | 14.6% | 34.6% | 189 ms | -66% | yes |

| Coverage target | Test coverage | Expected 95% range | Mean over resplits | Mean set size |
|---:|---:|---:|---:|---:|
| 95.0% | 95.5% | 93.5% to 96.4% | 94.97% | 2.94 |
| 90.0% | 91.3% | 87.9% to 91.9% | 89.99% | 2.46 |

| Regret target | Mean over resplits | Resplits above target | 95th percentile |
|---:|---:|---:|---:|
| 1.0% | 1.00% | 42.0% | 1.6% |
| 2.0% | 2.00% | 46.3% | 2.8% |
| 5.0% | 5.01% | 47.9% | 6.3% |
| 10.0% | 10.03% | 49.4% | 11.7% |

| Singleton rule | Accuracy | Plain threshold at the same local share |
|---|---:|---:|
| alpha=0.05 | 75.67% | 75.80% |
| alpha=0.1 | 75.40% | 75.40% |

### strategyqa

1302 calibration and 687 test questions. Break-even local share: 12.4%. Latency on the T4, one question at a time: small model 48 ms on average (64 ms at p95), larger model 383 ms (417 ms).

| Policy | Kept local | Accuracy | Change vs all-larger | Regret | Error among local | GPU time per question | GPU time vs all-larger | On Pareto frontier |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| All local | 100.0% | 60.4% | -8.7 pts | n/a | 39.6% | 48 ms | -88% | yes |
| All larger | 0.0% | 69.1% | +0.0 pts | 0.0% | n/a | 383 ms | +0% | yes |
| Regret control, alpha=0.01 | 19.8% | 69.0% | -0.1 pts | 0.4% | 22.8% | 354 ms | -7% | yes |
| Regret control, alpha=0.02 | 31.4% | 68.4% | -0.7 pts | 1.6% | 25.9% | 310 ms | -19% |  |
| Regret control, alpha=0.05 | 51.2% | 67.1% | -2.0 pts | 4.7% | 29.8% | 234 ms | -39% | yes |
| Regret control, alpha=0.1 | 80.2% | 63.3% | -5.8 pts | 10.8% | 37.6% | 123 ms | -68% | yes |
| Singleton set, alpha=0.05 | 26.6% | 68.9% | -0.3 pts | 1.0% | 23.5% | 328 ms | -14% | yes |
| Singleton set, alpha=0.1 | 40.8% | 68.4% | -0.7 pts | 2.5% | 27.5% | 274 ms | -28% | yes |
| Local error <= 0.05 | 0.0% | 69.1% | +0.0 pts | 0.0% | n/a | 430 ms | +12% |  |
| Local error <= 0.1 | 0.0% | 69.1% | +0.0 pts | 0.0% | n/a | 430 ms | +12% |  |
| Local error <= 0.2 | 0.0% | 69.1% | +0.0 pts | 0.0% | n/a | 430 ms | +12% |  |
| Uncalibrated, p >= 1-0.01 | 54.3% | 66.8% | -2.3 pts | 5.1% | 31.4% | 222 ms | -42% | yes |
| Uncalibrated, p >= 1-0.02 | 62.7% | 65.2% | -3.9 pts | 7.0% | 33.6% | 190 ms | -50% | yes |
| Uncalibrated, p >= 1-0.05 | 71.9% | 64.2% | -4.9 pts | 8.9% | 35.6% | 155 ms | -59% | yes |
| Uncalibrated, p >= 1-0.1 | 80.2% | 63.3% | -5.8 pts | 10.8% | 37.6% | 123 ms | -68% | yes |

| Coverage target | Test coverage | Expected 95% range | Mean over resplits | Mean set size |
|---:|---:|---:|---:|---:|
| 95.0% | 93.7% | 92.9% to 96.9% | 95.03% | 1.73 |
| 90.0% | 88.8% | 87.2% to 92.7% | 90.07% | 1.59 |

| Regret target | Mean over resplits | Resplits above target | 95th percentile |
|---:|---:|---:|---:|
| 1.0% | 0.98% | 48.0% | 1.9% |
| 2.0% | 1.98% | 48.4% | 3.2% |
| 5.0% | 4.97% | 47.4% | 6.7% |
| 10.0% | 9.92% | 47.7% | 12.4% |

| Singleton rule | Accuracy | Plain threshold at the same local share |
|---|---:|---:|
| alpha=0.05 | 68.85% | 68.85% |
| alpha=0.1 | 68.41% | 68.41% |

### Shift: calibrated on one dataset, tested on another

| Calibrated on | Tested on | Quantity | Target | Measured |
|---|---|---|---:|---:|
| medqa | mmlu | coverage | at least 95.0% | 94.4% |
| medqa | mmlu | coverage | at least 90.0% | 91.5% |
| medqa | mmlu | regret | at most 1.0% | 2.7% |
| medqa | mmlu | regret | at most 2.0% | 3.9% |
| medqa | mmlu | regret | at most 5.0% | 6.3% |
| medqa | mmlu | regret | at most 10.0% | 10.1% |
| mmlu | medqa | coverage | at least 95.0% | 96.9% |
| mmlu | medqa | coverage | at least 90.0% | 89.4% |
| mmlu | medqa | regret | at most 1.0% | 0.3% |
| mmlu | medqa | regret | at most 2.0% | 1.0% |
| mmlu | medqa | regret | at most 5.0% | 5.2% |
| mmlu | medqa | regret | at most 10.0% | 11.5% |
