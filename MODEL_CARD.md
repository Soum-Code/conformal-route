# Model card: Conformal-Route (MedQA, alpha = 0.02)

A confidence threshold on top of existing models. No model was trained.

| | |
|---|---|
| Small model | Qwen/Qwen2.5-1.5B-Instruct, fp16 |
| Larger model | unsloth/Qwen2.5-14B-Instruct-bnb-4bit. It is an open model, not a frontier model |
| Calibration | 2,000 MedQA training questions, T4 GPU, threshold 0.583 after temperature scaling (T = 6.52) |
| Config | [router_config.json](router_config.json), calibration ID `33edc3aa6641` |

**Intended use.** Research on routing four-option questions that resemble MedQA. **Not for medical decisions:** the router got 63.6% of
test questions right, and 33% of the answers it kept local were wrong.

**What is guaranteed.** Averaged over repeated calibrations, and only for questions like the calibration data, routing loses at most 2% accuracy
against the larger model. This one threshold can lose more. Coverage is also an average over questions, not a promise about any one answer or subgroup.

## Measured results

Coverage on held-out test questions:

| Dataset | Target 95%: test | Mean of 1,000 resplits | Target 90%: test | Mean of 1,000 resplits |
|---|---:|---:|---:|---:|
| MedQA | 94.7% | 95.0% | 89.6% | 90.0% |
| MMLU | 95.5% | 95.0% | 91.3% | 90.0% |
| StrategyQA | 93.7% | 95.0% | 88.8% | 90.1% |

Four of the six test results are slightly below target. All six are inside the range expected from a valid method on a test set of that size.

At alpha = 0.02 on MedQA the router kept 16.0% of questions local, scored 63.6% against 65.3% for the larger model, had 2.2% regret and used 9% less GPU
time. Full tables: [results/benchmark.md](results/benchmark.md).

## Limits

- Under shift the guarantee fails: calibrated on MedQA with a 1% target and tested on MMLU, regret was 2.7%.
- On a CPU, including the Docker image, the service reports the guarantee as unmet, because the threshold was calibrated on a GPU.
- The service checks the larger model by name only. It reads that model's written reply, while calibration compared its option scores.
- Both models may have seen the public benchmarks during training.
