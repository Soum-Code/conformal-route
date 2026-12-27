# Conformal-Route

Sending every question to a large model is slow and expensive, and many questions do not need it. Conformal-Route is a router for
multiple-choice questions. A small local model answers when it is confident enough; everything else goes to a
larger model. The confidence threshold comes from calibration data and carries a stated guarantee:

> Averaged over repeated calibrations, on questions like the calibration questions, routing loses at most alpha accuracy against
> sending everything to the larger model.

One particular threshold can lose somewhat more. The guarantee also does not cover a single answer, a subgroup, or questions unlike the calibration data. The mathematics, assumptions
and leakage risks are in [docs/PLAN.md](docs/PLAN.md). A short summary is in the [model card](MODEL_CARD.md).

## Results

Small model: Qwen2.5-1.5B-Instruct. Larger model: Qwen2.5-14B-Instruct in 4-bit. Both ran on one Colab T4 over 10,062 questions
on 25 December 2026. The larger model is not a frontier model. All policies: [results/benchmark.md](results/benchmark.md).

| Dataset | All local | All larger | Router, alpha = 0.02 | Kept local | GPU time vs all larger |
|---|---:|---:|---:|---:|---:|
| MedQA | 47.1% | 65.3% | 63.6% (-1.6 pts) | 16.0% | -9% |
| MMLU | 56.9% | 75.9% | 74.7% (-1.3 pts) | 29.2% | -21% |
| StrategyQA | 60.4% | 69.1% | 68.4% (-0.7 pts) | 31.4% | -19% |

![Accuracy against GPU time per question](results/pareto.png)

**What held**

- Coverage landed inside its expected range on every test split. Over 1,000 random resplits it averaged 95.0% and 90.0 to 90.1%,
  against targets of 95% and 90%. Single splits fall below the target almost half the time; that is normal for a valid method.
- Measured regret averaged 1.0%, 2.0%, 5.0% and 9.9 to 10.0% over resplits, against targets of 1%, 2%, 5% and 10%.
- An uncalibrated rule, "stay local if the raw probability is at least 98%", lost 6.8 points on MedQA, 7.5 on MMLU and 3.9 on
  StrategyQA. The raw model is very overconfident (fitted temperatures 5.5 to 8.3).

**What did not, or is weaker than it sounds**

- The guarantee is an average over calibrations. At alpha = 2%, held-out regret was over 2% in 46 to 48% of 1,000 resplits, and over
  2.8 to 3.2% in 5% of them. On the single MMLU test split it was 12.1% against 10%.
- Local answers are often wrong: 33% of them on MedQA at alpha = 0.02. The router only limits how often that costs accuracy
  against the larger model. A local error rate of 20% or less could be certified on MMLU, but not on MedQA or StrategyQA.
- Conformal calibration does not route better than a plain confidence threshold. At the same local share, the singleton-set rule and
  the threshold are within 0.2 points. Calibration tells you which threshold to use.
- Savings are modest because escalated questions pay for both models. Keeping under 7% (MedQA), 8% (MMLU) or 12% (StrategyQA)
  local costs more GPU time than using the larger model for everything.
- The guarantee broke under shift. Calibrated on MedQA and tested on MMLU, regret was 2.7% against a 1% target. Coverage still looked
  fine (94.4% and 91.5%), so coverage alone would have missed it. The local share jumped from 11% to 33%, which can be seen without labels.
- Both models may have seen these public benchmarks during training.

**Memory.** With batches of 4, now the default, a full T4 run on 26 December 2026 peaked at 12.76 GB, under the 14 GB target. The larger
model took 4,100 s instead of 3,704 s. The results above come from the earlier run with batches of 8, which peaked at 14.86 GB. Between the
two runs the small model changed 17 of 10,062 answers and the larger model 44. At alpha = 0.02, accuracy moved by at most 0.2 points
and the share kept local by at most 0.1. Only the printed summary of the second run was kept, not its scores.

**Laptop CPU.** On 100 MedQA test questions, a Ryzen 7 8840HS in bfloat16 gave the same answer as the T4 every time and the same route
98 times, at 1.05 s per question on average. Confidence differed by up to 0.022, enough to flip questions near the threshold, so
the API still reports the guarantee as unmet there. Restoring it needs calibration scores from
the serving machine, and `score.py` currently runs only on a GPU.

## Run it (PowerShell)

From a clean clone to an answered question. No GPU or API key is needed. The first start downloads about 3 GB of model weights:

```powershell
git clone https://github.com/Soum-Code/conformal-route.git
cd conformal-route
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[test]"
.\.venv\Scripts\python -m pytest -q
$api = Start-Process .\.venv\Scripts\python -ArgumentList "-m uvicorn --factory conformal_route.api:app_from_env --port 8000" -PassThru -NoNewWindow
do { Start-Sleep 2; $up = try { Invoke-RestMethod http://127.0.0.1:8000/health } catch { $null } } until ($up -or $api.HasExited)
$body = @{ question = "Which vitamin deficiency causes scurvy?"; options = [ordered]@{ A = "Vitamin A"; B = "Vitamin B12"; C = "Vitamin C"; D = "Vitamin D" } } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/route -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 4
taskkill /PID $api.Id /T /F
```

The commands below assume that environment is active (`.\.venv\Scripts\activate`). Run the benchmark on a T4. Either push a private Kaggle job, after setting up an
[API token](https://github.com/Kaggle/kaggle-api#readme):

```powershell
pip install kaggle
python scripts/gpu_job.py --user YOUR_KAGGLE_NAME
```

and, once it has finished (over an hour), fetch its scores:

```powershell
kaggle kernels output YOUR_KAGGLE_NAME/conformal-route-benchmark -p kaggle_out
copy kaggle_out\results\scores.jsonl, kaggle_out\results\meta.json results
```

or write a notebook, open it in Colab with a T4 runtime, and copy `scores.jsonl` and `meta.json` into `results/`:

```powershell
python scripts/gpu_job.py --notebook colab_run.ipynb
```

Rebuild the tables and chart from the saved scores, then write a router config. The second command refuses if the target
would keep nothing local:

```powershell
python -m conformal_route.benchmark --results results
python -m conformal_route.calibrate --dataset medqa --alpha 0.02
```

Serve it:

```powershell
$env:ROUTER_CONFIG = "router_config.json"
uvicorn --factory conformal_route.api:app_from_env
```

Escalations go to a mock that returns no answer. To use a real model, point the router at any OpenAI-compatible server, for
example a local one:

```powershell
$env:LARGER_BASE_URL = "http://localhost:11434/v1"
$env:LARGER_MODEL = "your-model"
```

This was checked against a real llama.cpp server running a 0.5B model: answers came back, and stopping the server gave a logged 502.

Or serve it from a container. It runs on the CPU, so it always reports the guarantee as unmet, and it has no authentication, so keep it local:

```powershell
docker build -t conformal-route .
docker run --rm -p 127.0.0.1:8000:8000 -v conformal-route-models:/models conformal-route
```

The service uses a GPU when PyTorch finds one, in the calibrated precision. Each response says whether the guarantee's conditions are met. They are not met if the small model, its precision, its device or the larger
model differs from the calibration run, so serving on a CPU with thresholds from a T4 is reported as unmet. Conditions the
service cannot check, such as whether live questions resemble the calibration data, are listed under `unverified`.

## Related work

Conformal routing between models is not new. [Conformal Cascade](https://arxiv.org/abs/2607.25018) keeps a question on the small
model when its prediction set has one answer; that rule is included here as a baseline. Threshold selection uses
[Learn then Test](https://arxiv.org/abs/2110.01052) and conformal risk control.

## Dataset credits

`results/scores.jsonl` holds question IDs, correct-answer labels and model scores. It contains no question or answer text. The questions
are downloaded from the Hugging Face copies below when the benchmark runs.

| Dataset | Authors | Original source | Copy used |
|---|---|---|---|
| MedQA | [Jin et al., 2020](https://arxiv.org/abs/2009.13081) | [jind11/MedQA](https://github.com/jind11/MedQA), MIT, Copyright (c) 2022 Di Jin | [GBaker/MedQA-USMLE-4-options](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options), listed as CC BY 4.0 |
| MMLU | [Hendrycks et al., 2021](https://arxiv.org/abs/2009.03300) | [hendrycks/test](https://github.com/hendrycks/test), MIT, Copyright (c) 2020 Dan Hendrycks | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), listed as MIT |
| StrategyQA | [Geva et al., 2021](https://arxiv.org/abs/2101.02235) | [eladsegal/strategyqa](https://github.com/eladsegal/strategyqa), MIT, Copyright (c) 2021 Elad Segal | [ChilleD/StrategyQA](https://huggingface.co/datasets/ChilleD/StrategyQA), listed as MIT |

The questions were subsampled, de-duplicated and re-split for this benchmark. These licences cover the datasets, not this project's code.
