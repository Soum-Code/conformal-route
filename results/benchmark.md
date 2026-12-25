### medqa

2000 calibration and 1273 test questions. Break-even local share: 6.9%.

| Policy | Kept local | Accuracy | Change vs all-larger | Regret | Error among local | GPU cost vs all-larger |
|---|---:|---:|---:|---:|---:|---:|
| All local | 100.0% | 47.1% | -18.1 pts | | 52.9% | -93% |
| All larger | 0.0% | 65.3% | 0 | | | 0% |
| Regret control, alpha=0.01 | 10.8% | 64.3% | -1.0 pts | 1.3% | 27.7% | -4% |
| Regret control, alpha=0.02 | 16.0% | 63.6% | -1.6 pts | 2.2% | 32.8% | -9% |
| Regret control, alpha=0.05 | 29.1% | 61.9% | -3.4 pts | 5.2% | 38.9% | -22% |
| Regret control, alpha=0.1 | 46.1% | 59.1% | -6.2 pts | 9.7% | 43.3% | -39% |
| Singleton set, alpha=0.05 | 1.3% | 65.1% | -0.2 pts | 0.2% | 29.4% | +6% |
| Singleton set, alpha=0.1 | 6.1% | 64.7% | -0.5 pts | 0.6% | 21.8% | +1% |
| Local error <= 0.05 | 0.0% | 65.3% | +0.0 pts | 0.0% | n/a | +7% |
| Local error <= 0.1 | 0.0% | 65.3% | +0.0 pts | 0.0% | n/a | +7% |
| Local error <= 0.2 | 0.0% | 65.3% | +0.0 pts | 0.0% | n/a | +7% |
| Uncalibrated, p >= 1-0.01 | 46.1% | 59.2% | -6.0 pts | 9.7% | 44.3% | -39% |
| Uncalibrated, p >= 1-0.02 | 54.0% | 58.5% | -6.8 pts | 11.5% | 44.2% | -47% |
| Uncalibrated, p >= 1-0.05 | 62.8% | 57.2% | -8.1 pts | 13.8% | 45.2% | -56% |
| Uncalibrated, p >= 1-0.1 | 70.8% | 54.6% | -10.7 pts | 17.4% | 46.9% | -64% |

| Coverage target | Test coverage | Expected 95% range | Mean over resplits | Mean set size |
|---:|---:|---:|---:|---:|
| 95.0% | 94.7% | 93.4% to 96.5% | 95.03% | 3.39 |
| 90.0% | 89.6% | 87.8% to 92.1% | 90.03% | 2.96 |

### mmlu

2000 calibration and 1500 test questions. Break-even local share: 8.0%.

| Policy | Kept local | Accuracy | Change vs all-larger | Regret | Error among local | GPU cost vs all-larger |
|---|---:|---:|---:|---:|---:|---:|
| All local | 100.0% | 56.9% | -19.1 pts | | 43.1% | -92% |
| All larger | 0.0% | 75.9% | 0 | | | 0% |
| Regret control, alpha=0.01 | 19.9% | 75.5% | -0.4 pts | 0.5% | 6.7% | -12% |
| Regret control, alpha=0.02 | 29.2% | 74.7% | -1.3 pts | 1.8% | 11.4% | -21% |
| Regret control, alpha=0.05 | 45.1% | 71.5% | -4.4 pts | 5.9% | 20.6% | -37% |
| Regret control, alpha=0.1 | 63.7% | 66.8% | -9.1 pts | 12.1% | 30.8% | -56% |
| Singleton set, alpha=0.05 | 13.1% | 75.7% | -0.3 pts | 0.3% | 6.6% | -5% |
| Singleton set, alpha=0.1 | 22.9% | 75.4% | -0.5 pts | 0.8% | 7.8% | -15% |
| Local error <= 0.05 | 0.0% | 75.9% | +0.0 pts | 0.0% | n/a | +8% |
| Local error <= 0.1 | 9.9% | 75.7% | -0.2 pts | 0.3% | 6.8% | -2% |
| Local error <= 0.2 | 37.4% | 72.9% | -3.0 pts | 3.8% | 16.0% | -29% |
| Uncalibrated, p >= 1-0.01 | 55.1% | 69.6% | -6.3 pts | 8.6% | 26.9% | -47% |
| Uncalibrated, p >= 1-0.02 | 59.5% | 68.5% | -7.5 pts | 10.1% | 29.0% | -51% |
| Uncalibrated, p >= 1-0.05 | 67.0% | 66.6% | -9.3 pts | 12.5% | 32.0% | -59% |
| Uncalibrated, p >= 1-0.1 | 73.7% | 65.1% | -10.9 pts | 14.6% | 34.6% | -66% |

| Coverage target | Test coverage | Expected 95% range | Mean over resplits | Mean set size |
|---:|---:|---:|---:|---:|
| 95.0% | 95.5% | 93.5% to 96.4% | 94.97% | 2.94 |
| 90.0% | 91.3% | 87.9% to 91.9% | 89.99% | 2.46 |

### strategyqa

1302 calibration and 687 test questions. Break-even local share: 12.4%.

| Policy | Kept local | Accuracy | Change vs all-larger | Regret | Error among local | GPU cost vs all-larger |
|---|---:|---:|---:|---:|---:|---:|
| All local | 100.0% | 60.4% | -8.7 pts | | 39.6% | -88% |
| All larger | 0.0% | 69.1% | 0 | | | 0% |
| Regret control, alpha=0.01 | 19.8% | 69.0% | -0.1 pts | 0.4% | 22.8% | -7% |
| Regret control, alpha=0.02 | 31.4% | 68.4% | -0.7 pts | 1.6% | 25.9% | -19% |
| Regret control, alpha=0.05 | 51.2% | 67.1% | -2.0 pts | 4.7% | 29.8% | -39% |
| Regret control, alpha=0.1 | 80.2% | 63.3% | -5.8 pts | 10.8% | 37.6% | -68% |
| Singleton set, alpha=0.05 | 26.6% | 68.9% | -0.3 pts | 1.0% | 23.5% | -14% |
| Singleton set, alpha=0.1 | 40.8% | 68.4% | -0.7 pts | 2.5% | 27.5% | -28% |
| Local error <= 0.05 | 0.0% | 69.1% | +0.0 pts | 0.0% | n/a | +12% |
| Local error <= 0.1 | 0.0% | 69.1% | +0.0 pts | 0.0% | n/a | +12% |
| Local error <= 0.2 | 0.0% | 69.1% | +0.0 pts | 0.0% | n/a | +12% |
| Uncalibrated, p >= 1-0.01 | 54.3% | 66.8% | -2.3 pts | 5.1% | 31.4% | -42% |
| Uncalibrated, p >= 1-0.02 | 62.7% | 65.2% | -3.9 pts | 7.0% | 33.6% | -50% |
| Uncalibrated, p >= 1-0.05 | 71.9% | 64.2% | -4.9 pts | 8.9% | 35.6% | -59% |
| Uncalibrated, p >= 1-0.1 | 80.2% | 63.3% | -5.8 pts | 10.8% | 37.6% | -68% |

| Coverage target | Test coverage | Expected 95% range | Mean over resplits | Mean set size |
|---:|---:|---:|---:|---:|
| 95.0% | 93.7% | 92.9% to 96.9% | 95.03% | 1.73 |
| 90.0% | 88.8% | 87.2% to 92.7% | 90.07% | 1.59 |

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
