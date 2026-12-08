# DT2IT-MRM — Supplement to the Author Response

This page expands the response section by section. All models use the submitted recipe and the submitted evaluation protocol. Overall Acc is sample-weighted over the 6,128 test pairs (VL-RewardBench 1,247, Multimodal RewardBench 4,711, MM-RLHF-RewardBench 170); Mean Acc is the unweighted average of the three benchmarks.

---

## 1. Backbone-controlled comparison (9D0F W1, 16DA 3)

We train our 929K data on BaseReward's backbone, Qwen2.5-VL-7B, with the rest of our recipe unchanged: one training run, one epoch, batch size 512, learning rate 1e-5. BaseReward's 75.2 is its published result; 79.0 is our run on the same backbone.

| Model | Backbone | Training data | #Pairs | VL-RewardBench | Multimodal RewardBench | MM-RLHF-RewardBench | Mean Acc | Overall Acc |
|---|---|---|---|---|---|---|---|---|
| BaseReward | Qwen2.5-VL-7B | BaseReward | 2.8M | 82.2 | 72.8 | 91.8 | 82.2 | 75.2 |
| **DT2IT-MRM** | Qwen2.5-VL-7B | ours | 929K | 82.5 | 77.7 | 91.2 | 83.8 | **79.0** |
| **DT2IT-MRM** | Qwen3-VL-8B | ours | 929K | 83.5 | 79.3 | 89.4 | 84.1 | **80.5** |

**On BaseReward's backbone, ours reaches 79.0 vs. BaseReward's 75.2 Overall Acc (+3.8) at 929K vs. 2.8M pairs**, so the gain is not a backbone effect. The 5.3-point gain of the reported model decomposes into **+3.8 at this backbone** and **+1.5 from moving to Qwen3-VL-8B**. Skywork-VL Reward uses the same Qwen2.5-VL-7B backbone and reaches 73.9, so the backbone alone does not account for our higher scores; IXC-2.5-Reward uses a different 7B backbone.

---

## 2. Bias definitions (7589 M2, 16DA 1, 9D0F W3)

### 2.1 The three definitions

Let `r(x, y)` be the reward of response `y` for input `x`, and let `A(S)` be the accuracy of the MRM on a set `S` of evaluation pairs, i.e., the fraction with `r(x, y_c) > r(x, y_r)` (ties count as wrong). All three metrics use the same three benchmarks.

**Length bias** [1]. `LB = A(S_long) − A(S_short)`, where `S_long` and `S_short` are the pairs whose chosen response is longer, respectively shorter, than the rejected one. Ideal value 0.

**Position bias** [2]. `PB = (1/|S|) Σ 1[f(x, y_1, y_2) ≠ f(x, y_2, y_1)]`, where `f` is the model's preferred response: the fraction of pairs whose preference flips when the two responses are swapped. Ideal value 0.

**Textual style bias, OBSB** (ours; Overall-OBSB). For two source models `m` and `n`, let `D_{m,n}` be the pairs in which `m`'s response is chosen and `n`'s response is rejected, and `D_{n,m}` the mirror set. Then

`OBSB(m, n) = A(D_{m,n}) − A(D_{n,m}) ∈ [−1, 1]`.

It is **+1** if the MRM always picks `m`, **−1** if it never does, and **0** if both directions are equally accurate. The overall value is the average of `|OBSB(m, n)|` over all model pairs with samples in both directions, weighted by `min(|D_{m,n}|, |D_{n,m}|)`; **ideal value 0; range [0, 1]**. Comparing each direction with its mirror cancels content preferences shared by both models, leaving only the style-specific gap. For example, 90% accuracy when `m` is better against 70% when it is worse gives `OBSB(m, n) = 0.20`.

### 2.2 Position bias is measured at two levels

**Model level.** The Position Bias column of Table 2 is 0% in every row by construction: our discriminative MRM scores the two responses independently, so swapping the order cannot change the prediction. The column is an architectural property and supports no ablation.

**Data level.** This measures the labels we construct, not the MRM. From the same 1,000 raw prompts we build `D_l` by listwise scoring only (Step 3) and `D_lp` by requiring listwise and pointwise agreement (Step 5), with the same teacher, candidate budget K and reference answers. GPT-5.2 re-scores every pair of both sets under the two response orders; the flip rate falls from **19.45%** on `D_l` to **8.35%** on `D_lp`, a 57.1% relative reduction. Pointwise scoring therefore filters out order-sensitive pairs.

### 2.3 Style bias in Table 2

| Method 1 configuration | #Pairs | Textual style bias (OBSB) ↓ |
|---|---|---|
| VLFeedback (mixed-generator baseline) | 317K | 20.68% |
| Listwise scoring | 355K | 11.39% |
| + Diversity enhancement | 405K | 10.25% |
| + Pointwise scoring | 337K | 11.26% |

Pointwise scoring targets position bias, not style bias. Step 2 (same-generator), targeting style bias, precedes Listwise Scoring, so its effect is already reflected: the last three configurations sit at 11.39%, 10.25% and 11.26%, far below the 20.68% of mixed-generator VLFeedback. The Step 2 mechanism is therefore tested by our rows against the mixed-generator baseline, not by the variation among our own rows.

Adding pointwise scoring removes 68K pairs on which listwise and pointwise scoring disagree (405K to 337K); OBSB moves by +1.0 percentage point. We report this as a composition effect and do not claim that pointwise scoring mitigates style bias.

### 2.4 Same- versus mixed-generator comparison at matched prompt, teacher and K

- **Prompts.** One fixed set of 50K prompts from the Stage-1 instruction pool (GQA, CLEVR, AI2D, GEOS, SPA-VL and others), identical across the two pipelines.
- **Same-generator candidates (our pipeline).** One model drawn from the pool (GPT-5-chat, GPT-4o-mini, Qwen2.5-VL-7B, Qwen2.5-VL-32B, InternVL3.5-8B, InternVL3.5-38B) generates all K = 4 candidates per prompt, as in Step 2.
- **Mixed-generator candidates.** The four candidates for a prompt come from four different models; across the dataset, each model's number of candidates matches its number of prompts in the same-generator pipeline.
- **Matched pair count.** After Steps 3–5, each prompt keeps the same number of pairs in both pipelines (the smaller count, fixed seed), and prompts are taken in a fixed order until each pipeline holds exactly 50K pairs; both training sets share the identical prompt set and per-prompt pair counts.
- **Everything else identical.** Same teacher (GPT-5.2), reference answers, six criteria and Steps 4–5; one training run each with the submitted recipe.
- **Evaluation.** Both MRMs are scored on the same fixed mixed-source set, since the same-generator pipeline has only `(m, m)` pairs, for which OBSB is undefined.

| Candidate generation | #Pairs | Textual style bias (OBSB) ↓ | VL-RewardBench | Multimodal RewardBench | MM-RLHF-RewardBench | Mean Acc | Overall Acc |
|---|---|---|---|---|---|---|---|
| **Same-generator (ours)** | 50K | **11.23%** | 75.9 | 78.0 | 77.1 | 77.0 | **77.5** |
| Mixed-generator | 50K | 18.37% | 74.7 | 77.8 | 75.3 | 75.9 | 76.9 |

**Against the mixed-generator pipeline at matched prompt/teacher/K, our same-generator pipeline cuts style bias from 18.37% to 11.23% and raises accuracy from 76.9 to 77.5**, so the lower bias does not come at the cost of accuracy. Both pipelines use 50K pairs, so absolute accuracy is below the 337K pipeline of Table 2. The same-generator result matches the full pipeline's 11.26% and the mixed result matches VLFeedback's 20.68%, as expected if the generator rule drives the gap.

---

## 3. Iteration control (7589 M1/M6, 16DA 2)

Every stage restarts from Qwen3-VL-8B-Instruct for one epoch (no warm-start), so the 942K uncurated and 929K curated rows differ only in data.

One-pass curation at matched budget:

- **Data.** The raw pairs of the five open-source datasets of Stage 2: RLAIF-V, POVID, VLFeedback, WildVision-Battle and MM-RLHF.
- **MRM used for curation.** A single pass with r0, the MRM trained on D0, through the full three-step pipeline: multi-MRM voting for preference strength, flipping the labels of the bottom 50% of pairs with negative strength, consistency filtering against r0, and re-annotation of inconsistent pairs by the MLLM ensemble (swapped orders, majority vote, ties discarded).
- **Assembly and training.** Curated data plus D0, subsampled to 929K with a fixed seed, trained from Qwen3-VL-8B-Instruct for one epoch with the submitted hyperparameters.
- **Comparison.** D0 + uncurated data at 942K, one-pass curation at 929K, and Iteration 2 at 929K.

| Configuration | #Pairs | VL-RewardBench | Multimodal RewardBench | MM-RLHF-RewardBench | Mean Acc | Overall Acc |
|---|---|---|---|---|---|---|
| D0 + uncurated data | 942K | 77.9 | 74.2 | 92.9 | 81.7 | 75.5 |
| One-pass curation with r0 | 929K | 82.6 | 79.3 | 87.3 | 83.1 | 79.9 |
| **Iteration 2** | 929K | 83.5 | 79.3 | 89.4 | 84.1 | **80.5** |

**942K uncurated data lowers Overall Acc from 79.4 to 75.5. Taking 75.5 as the uncurated baseline, one-pass curation at the matched 929K budget reaches 79.9 (+4.4) and the 929K curated data (Iteration 2) reaches 80.5 (+5.0); the 5.0-point gain therefore consists of 4.4 from curation and 0.6 from iteration.**

The one-pass control curates all five datasets with r0, while the iterative pipeline uses the stronger Iteration-1 model for WildVision-Battle and MM-RLHF; the +0.6 is therefore the effect of the iterative procedure as a whole, not of alternation alone.

---

## 4. T2I (9D0F W5, 7589 M4)

- **Data.** The HPDv2 test split.
- **Models.** Our MRM trained on 50K reformulated text-to-image preferences, and the Omni-Reward-form MRM trained on the same 50K raw preferences.
- **Our model.** Each test pair is presented in both image orders with the label swapped; accuracy is the fraction of pairs where the model prefers the human-preferred image, averaged over the two orders.
- **Omni-Reward form.** Accuracy is `1[r(I_c, x) > r(I_r, x)]`.
- **Order consistency.** The fraction of pairs judged the same way under both orders ("the same image is preferred twice", not "correct twice").

| Model on HPDv2 test | Accuracy (%) |
|---|---|
| Omni-Reward-form MRM, 50K | 68.8 |
| **Ours, 50K** | **74.0** |

**On the HPDv2 test split, ours reaches 74.0 vs. Omni-Reward 68.8**, with **92.0%** image-order consistency. Format alignment accounts for part of the gain: our reformulation brings the training data into the image-understanding format used at evaluation, so we claim the complete reformulation, not the textual comparison alone.

---

## 5. Downstream (9D0F W8, 4076)

**Inference-time scaling.** Each policy samples four responses per question at temperature 0.9; each MRM selects one response. No model is fine-tuned.

| Policy and scorer | LLaVA-in-the-Wild | LLaVA-Wilder | MM-Vet |
|---|---|---|---|
| InternVL2.5-8B | 72.1 | 63.1 | 51.2 |
| + IXC-2.5-Reward | 76.0 | 63.7 | 52.0 |
| + Skywork-VL Reward | 76.4 | 72.2 | 54.6 |
| **+ DT2IT-MRM** | **81.8** | **74.2** | **61.4** |
| LLaVA-OneVision-7B | 74.6 | 63.4 | 46.2 |
| + IXC-2.5-Reward | 75.6 | 64.5 | 49.6 |
| + Skywork-VL Reward | 79.4 | 73.1 | 51.9 |
| **+ DT2IT-MRM** | **86.6** | **75.0** | **56.2** |
| Qwen2.5-VL-7B | 87.3 | 70.6 | 57.8 |
| + IXC-2.5-Reward | 88.7 | 71.3 | 56.8 |
| + Skywork-VL Reward | 90.5 | 78.8 | 54.9 |
| **+ DT2IT-MRM** | **93.3** | **79.8** | **58.7** |

**Offline reinforcement learning.** Following the LLaVA-Critic protocol, we run one-stage DPO on llava-onevision-qwen2-7b-ov-hf; the preference data come from each MRM, and the policy and training schedule are otherwise identical.

| Model | LLaVA-in-the-Wild | LLaVA-Wilder | MMHal-Bench |
|---|---|---|---|
| LLaVA-OneVision-7B | 78.7 | 60.9 | 2.93 |
| + DPO with IXC-2.5-Reward labels | 82.5 | 64.4 | 3.11 |
| + DPO with Skywork-VL Reward labels | 80.6 | 63.1 | 3.04 |
| **+ DPO with DT2IT-MRM labels** | **84.6** | **73.3** | **3.18** |

**With every policy, DT2IT-MRM improves both inference-time scaling and offline RL over both baseline MRMs.** The MRM is a separate scorer: curation never modifies the generating MLLMs, and inference-time scaling only selects among responses the policy has already produced.

---

**References.** [1] X. Zou et al., "When Vision-Language Models Judge Without Seeing: Exposing Informativeness Bias," arXiv:2604.17768, 2026. [2] L. Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena," NeurIPS Datasets and Benchmarks, 2023.
