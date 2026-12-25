# Conformal-Route: implementation plan

Written before the code and before any model was run. Changes made after seeing results are listed at the end.

## Models

| Role | Model | Precision on T4 |
|---|---|---|
| Small (local) | Qwen/Qwen2.5-1.5B-Instruct | fp16 |
| Larger tier | unsloth/Qwen2.5-14B-Instruct-bnb-4bit | 4-bit NF4 |

The larger model is a real open model, not a frontier model. It is loaded after the small one is freed, and its answers are
saved per question. A mock is used only in API tests and never in a benchmark table, because a mock with an assumed accuracy
ignores that both models tend to fail on the same questions.

## Data

| Dataset | Tune | Calibration | Test | Use |
|---|---|---|---|---|
| MedQA 4-option | 500 from train | 2,000 from train | official test (1.3K) | main |
| MMLU | 500 | 2,000 | 1,500, all from the shuffled test file | second benchmark, shift test |
| StrategyQA | 300 from train | rest of train (~1.3K) | 687 | binary benchmark |

- **Tune** fits the temperature and fixes the threshold grid. **Calibration** only sets thresholds. **Test** is scored once.
- Near-duplicates (TF-IDF cosine >= 0.9) are removed from tune and calibration, against test and each other.
- alpha values are fixed here: coverage 0.05 and 0.10 (headline), regret 0.01, 0.02 (headline), 0.05 and 0.10.

## Mathematics

Let z(x) be the small model's logits for the option letters, T the temperature, and

    p(y|x) = exp(z_y / T) / sum_k exp(z_k / T),     c(x) = max_y p(y|x).

T minimises negative log-likelihood on the tune split.

**1. Split conformal coverage.** Score s(x,y) = 1 - p(y|x). With n calibration scores s_i = s(x_i, y_i),

    k = ceil((n+1)(1-alpha)),   q = k-th smallest s_i  (q = infinity if k > n),   C(x) = { y : s(x,y) <= q }.

If calibration and test points are exchangeable, P(Y in C(X)) >= 1 - alpha. Routing locally when |C(x)| = 1 gives
P(local and wrong) <= alpha. It does **not** give P(wrong | local) <= alpha; that is only bounded by alpha / P(local).

**2. Regret control (the headline router).** Route locally iff c(x) > lambda. Loss per question:

    L(lambda) = 1{ c(x) > lambda, small model wrong, larger model right }.

L is in [0,1], non-increasing and right-continuous in lambda, and 0 at lambda = 1. Conformal risk control picks

    lambda_hat = inf { lambda : ( sum_i L_i(lambda) + 1 ) / (n+1) <= alpha },   or lambda = 1 if none qualifies.

Under exchangeability E[L_test(lambda_hat)] <= alpha. Since

    Acc(larger) - Acc(system) = P(local, small wrong, larger right) - P(local, small right, larger wrong) <= E[L],

we get **E[Acc(system)] >= Acc(larger) - alpha**. The expectation is over the calibration draw as well as the test point.

**3. Error among local answers.** For each lambda in a grid of size m fixed on the tune split, let N be the calibration
points with c > lambda and W the wrong ones. The exact binomial p-value for "error rate > r" is P(Bin(N, r) <= W).
lambda is certified if p <= delta / m (Bonferroni); use the smallest certified one, or escalate everything. For i.i.d. data,
P( error rate among local answers <= r ) >= 1 - delta over the calibration draw.

## Assumptions and leakage risks

1. Every guarantee needs calibration data that looks like live traffic. API traffic is not MedQA.
2. Guarantees are averages over questions, not per question, subject or user.
3. MedQA calibration comes from the train file and is tested on the official test file. That these are exchangeable is an
   assumption; the resplit check pools both and so only tests the method, while the single-split result tests the assumption too.
4. Both models may have seen these public benchmarks in training. This inflates accuracy and may not transfer.
5. Coverage on one finite test set often falls slightly below 1 - alpha for a valid method. So the success check is: mean
   coverage over many resplits at the target, and the single test split inside its expected range.
6. A threshold is only valid for the model, precision, prompt and larger model it was calibrated with.

## Costs

Cost is measured GPU seconds per single question on the same T4, not an assumed price. A locally routed question costs c_s and
an escalated one c_s + c_L, so routing beats all-larger only if local share > c_s / c_L.

Baselines: all-local, all-larger, random routing at the same local share, and an uncalibrated threshold c(x) >= 1 - alpha.

## API contract

`POST /route`

    { "question": str (1..8000 chars), "options": { "A": str, "B": str, ... } }

The option count must match the calibration set (422 otherwise). Response:

    { request_id, route: "local" | "escalate", answer, answered_by, confidence, threshold, prediction_set, probabilities,
      calibration_id, guarantee: { statement, conditions_met, unmet: [str] }, latency_ms }

`GET /health` returns the model and calibration IDs. Each decision is appended to a JSONL log with a hash of the question,
never its text. No API key is needed.

## Files

`conformal.py` maths · `data.py` splits · `scorer.py` prompt and logits · `score.py` GPU run · `benchmark.py` evaluation ·
`calibrate.py` router config · `api.py` service · `scripts/gpu_job.py` T4 job.

## Changes after the first runs

None of these used test accuracy, and no threshold, alpha, prompt, split or model was changed after seeing results.

1. The larger model computes in fp16. Its checkpoint asks for bfloat16, which a T4 has no hardware for.
2. Model revisions are recorded and pinned.
3. Batch size went from 16 to 8 after a smoke test on 180 questions, then to 4 after the full run peaked at 14.86 GB of reserved
   memory, over the 14 GB target. The published scores come from the run with batches of 8.
   A full repeat with batches of 4 peaked at 12.76 GB. Its test results were seen but changed nothing except this note and the README.
4. The benchmark ran on Colab, because the Kaggle weekly GPU quota was used up.
