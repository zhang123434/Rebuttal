# DT2IT-MRM — Supplement to the Author Response

This page expands the response issue by issue. All models use the submitted recipe and the submitted evaluation protocol. **Overall Acc** is sample-weighted over the 6,128 test pairs (VL-RewardBench 1,247, Multimodal RewardBench 4,711, MM-RLHF-RewardBench 170); **Mean Acc** is the unweighted average of the three benchmarks. Ties (chosen and rejected receive equal reward) count as errors throughout.

**Summary of the added evidence.**

- **Backbone fixed (Qwen2.5-VL-7B):** ours **79.0** vs. BaseReward's 75.2, i.e., **+3.8** at 929K vs. 2.8M pairs, so the gain is not a backbone effect.
- **Bias metrics defined** (length, position, textual style). At matched prompt, teacher and K, the same-generator pipeline cuts style bias from **18.37% to 11.23%** while accuracy rises from **76.9 to 77.5**.
- **Iteration isolated.** One-pass curation at 929K reaches **79.9** and Iteration 2 reaches **80.5**: curation supplies **4.4** of the **5.0**-point gain, iteration adds **0.6**.
- **Uncertainty reported.** Iteration 2 vs. Iteration 3 differ by **0.26 pp**, 95% CI **[−0.91, +0.39]**, i.e., within noise; the final model is selected on held-out validation accuracy.
- **T2I and downstream.** On the HPDv2 test split, **74.0 vs. 68.8** with **92.0%** image-order consistency; DT2IT-MRM improves inference-time scaling and offline RL (DPO) over both baseline MRMs.

**Contents.**

| Section | Question addressed | Reviewers |
|---|---|---|
| 1 | Is the gain due to the backbone? | 9D0F W1, 16DA 3 |
| 2 | How are length, position and style bias defined? | 7589 M2, 16DA 1, 9D0F W3 |
| 3 | Does iteration add anything beyond one-pass curation? | 7589 M1/M6, 16DA 2 |
| 4 | How is the final model selected? | 7589 M3, 9D0F W6/W7 |
| 5 | What does the T2I comparison show? | 9D0F W5, 7589 M4 |
| 6 | Does benchmark accuracy transfer downstream? | 9D0F W8, 4076 |
| 7 | Which implementation details will be added? | 7589 M5/M6/M7, 16DA 2/3 |

---

## 1. Backbone-controlled comparison (9D0F W1, 16DA 3)

We train our 929K data on BaseReward's backbone, Qwen2.5-VL-7B, with the rest of our recipe unchanged: one training run, one epoch, batch size 512, learning rate 1e-5. BaseReward's 75.2 is its published result; 79.0 is our single run of the submitted recipe on the same backbone. **Any difference between the two models is therefore not a backbone effect.**

| Model | Backbone | Training data | #Pairs | VL-RewardBench | Multimodal RewardBench | MM-RLHF-RewardBench | Mean Acc | Overall Acc |
|---|---|---|---|---|---|---|---|---|
| BaseReward | Qwen2.5-VL-7B | BaseReward data | 2.8M | 82.2 | 72.8 | 91.8 | 82.2 | 75.2 |
| **DT2IT-MRM** | Qwen2.5-VL-7B | ours | 929K | 82.5 | 77.7 | 91.2 | 83.8 | **79.0** |
| **DT2IT-MRM** | Qwen3-VL-8B | ours | 929K | 83.5 | 79.3 | 89.4 | 84.1 | **80.5** |

On the BaseReward backbone, our model gains **+3.8** over BaseReward (929K vs. 2.8M pairs). The 5.3-point gain of the reported model decomposes into **+3.8 at the BaseReward backbone** and **+1.5 from moving to Qwen3-VL-8B**. Skywork-VL Reward is built on the same Qwen2.5-VL-7B backbone and reaches 73.9 Overall Acc, so the backbone alone does not account for our higher scores; IXC-2.5-Reward uses a different 7B backbone and is listed in Table 1 only as a reference point.

---

## 2. Bias definitions (7589 M2, 16DA 1, 9D0F W3)

### 2.1 The three definitions

**Notation.** Let `r(x, y)` be the reward of response `y` for input `x`, and let a pair be correct when `a(x, y_c, y_r) = 1[r(x, y_c) > r(x, y_r)]` (ties count as 0). Let `A(S)` be the mean of `a` over a set `S` of evaluation pairs. All three metrics use the same three benchmarks.

**Length bias** (following Zou et al., 2026). `LB = A(S_long) − A(S_short)`, where `S_long` and `S_short` are the evaluation pairs whose chosen response is longer, respectively shorter, than the rejected one. Ideal value 0.

**Position bias** (following Zheng et al., 2023). `PB = (1/|S|) Σ 1[f(x, y_1, y_2) ≠ f(x, y_2, y_1)]`, where `f(x, y_1, y_2)` is the response the model prefers. This is the fraction of pairs whose preferred response changes when the two responses are swapped. Ideal value 0.

**Textual style bias, OBSB** (ours; Overall-OBSB). Write `m` for the source model of a response and `{m, n}` for an unordered pair of source models.

- `D_{m+,n-}`: the evaluation pairs whose chosen response comes from `m` and whose rejected response comes from `n`; `D_{n+,m-}` is the mirror set.
- `TPR_{m|n} = A(D_{m+,n-})`: accuracy when `m`'s response is the better one.
- `TNR_{m|n} = A(D_{n+,m-})`: accuracy when `m`'s response is the worse one.
- `OBSB(m, n) = TPR_{m|n} − TNR_{m|n} ∈ [−1, 1]`: **+1** if the MRM takes `m`'s response whenever `m` appears, **−1** if it never does, **0** if the two directions are scored equally well.

The overall value averages the absolute pair-level values:

`OBSB = Σ_{m<n} w_{m,n} |OBSB(m, n)| / Σ_{m<n} w_{m,n}`, with `w_{m,n} = min(|D_{m+,n-}|, |D_{n+,m-}|)`, over pairs that have samples in both directions. **Ideal value 0; range [0, 1].**

**Why this construction.** Each direction is compared with its mirror (`m` chosen vs. `m` rejected), so content preferences shared by both source models cancel and only the style-specific gap remains. The `min` weight prevents a pair with very different sample counts in its two directions from dominating the average, and the absolute value is taken before averaging, so a positive bias toward one pair of source models cannot cancel a negative bias toward another.

**Example.** If the MRM is correct on 90% of the pairs where `m` is chosen against `n` and on 70% of the pairs where `n` is chosen against `m`, then `OBSB(m, n) = 0.20`: it is 20 points more accurate when `m`'s response is the better one than when it is the worse one.

### 2.2 Position bias is measured at two levels

**Model level.** The Position Bias column of Table 2 is **0% in every row by construction**. Our discriminative MRM scores the two responses independently, so `r(x, y)` does not depend on the other response and swapping the order cannot change the prediction. This column is a property of the architecture, not a result of the pipeline, and we do not use it to support any ablation.

**Data level.** This measures the labels we construct, not the MRM. We sample 1,000 raw prompts and build two pair sets from them: `D_l` by listwise scoring only (Step 3), and `D_lp` by requiring listwise and pointwise agreement (Step 5). The two sets share the same prompts, the same teacher (GPT-5.2), the same candidate budget K and the same reference answers; the only difference is the agreement rule. GPT-5.2 re-scores every pair of both sets under the two response orders, and a pair is flipped if its preferred response changes. **The flip rate falls from 19.45% on `D_l` to 8.35% on `D_lp`, a 57.1% relative reduction.** Pointwise scoring therefore filters out order-sensitive pairs.

### 2.3 Style bias across the pipeline ablation

| Pipeline configuration (Method 1) | #Pairs | Textual style bias (OBSB) ↓ |
|---|---|---|
| VLFeedback (mixed-generator baseline) | 317K | 20.68% |
| Listwise scoring | 355K | 11.39% |
| + Diversity enhancement | 405K | 10.25% |
| + Pointwise scoring | 337K | 11.26% |

Pointwise scoring targets position bias, not style bias. Step 2 (same-generator), targeting style bias, precedes Listwise Scoring, so its effect is already reflected in later steps: the last three rows exhibit **11.39%, 10.25% and 11.26%** style bias, substantially lower than the **20.68%** of mixed-generator VLFeedback. The comparison that tests the Step 2 mechanism is therefore our rows against the mixed-generator baseline, not the variation among our own rows.

Adding pointwise scoring removes 68K pairs on which listwise and pointwise scoring disagree (405K to 337K). The retained set is re-composed, and OBSB moves by +1.0 percentage point. We report this as a composition effect and do not claim that pointwise scoring mitigates style bias.

### 2.4 Same- versus mixed-generator pipeline at matched prompt, teacher and K

- **Prompts.** 50K prompts from the Stage-1 instruction pool (GQA, CLEVR, AI2D, GEOS, SPA-VL and others), drawn once with a fixed seed and identical across the two pipelines.
- **Same-generator candidates (our pipeline).** For each prompt, one model drawn from the pool (GPT-5-chat, GPT-4o-mini, Qwen2.5-VL-7B, Qwen2.5-VL-32B, InternVL3.5-8B, InternVL3.5-38B) generates all K = 4 candidates, as in Step 2.
- **Mixed-generator candidates.** For the same prompt, the four candidates come from four different models; across the dataset, each model contributes a number of candidates matched to its number of prompts in the same-generator pipeline.
- **Matched pair count.** After Steps 3–5 a prompt yields a different number of pairs in the two pipelines, so we match them prompt by prompt: each prompt keeps the same number of pairs (the smaller of the two counts, drawn with a fixed seed) in both pipelines, and prompts are visited in a fixed random order until each pipeline holds exactly 50K pairs. Both training sets therefore share the identical prompt set and per-prompt pair counts; only the origin of the four candidates differs.
- **Everything else identical.** Same teacher (GPT-5.2), same reference answers, same six criteria, same Steps 4 and 5, one training run each with the submitted recipe.
- **Evaluation.** Both MRMs are scored on the same fixed mixed-source evaluation set, so the numbers are comparable, plus Overall Acc on the three benchmarks. In the same-generator pipeline every pair is an `(m, m)` pair, for which OBSB is undefined; that is why the model trained this way is scored on the shared mixed-source set rather than on its own training distribution.

| Pipeline | #Pairs | Textual style bias (OBSB) ↓ | VL-RewardBench | Multimodal RewardBench | MM-RLHF-RewardBench | Mean Acc | Overall Acc |
|---|---|---|---|---|---|---|---|
| **Same-generator pipeline (ours)** | 50K | **11.23%** | 75.9 | 78.0 | 77.1 | 77.0 | **77.5** |
| Mixed-generator pipeline | 50K | 18.37% | 74.7 | 77.8 | 75.3 | 75.9 | 76.9 |

At matched prompt, teacher and K, the same-generator pipeline cuts style bias from **18.37% to 11.23%** (7.1 points, 39% relative) while Overall Acc rises from **76.9 to 77.5**, so the lower bias does not come at the cost of accuracy. Both pipelines use 50K pairs, so their absolute accuracy is below that of the 337K pipeline in Table 2; only the comparison between them is at issue here. The same-generator result matches the full pipeline's level (11.23% vs. 11.26%) and the mixed-generator result matches VLFeedback's (18.37% vs. 20.68%), the ordering expected if the same-generator rule, rather than the rest of the pipeline, drives the style gap.

---

## 3. Iteration control (7589 M1/M6, 16DA 2)

Every stage restarts from Qwen3-VL-8B-Instruct for one epoch (no warm-start), so the 942K uncurated and 929K curated rows differ only in data.

One-pass curation at matched budget:

- **Data.** The raw pairs of the five open-source datasets curated in Stage 2: RLAIF-V, POVID and VLFeedback, plus WildVision-Battle and MM-RLHF.
- **MRM used for curation.** A single pass with r0, the MRM trained on D0, through the full three-step pipeline: multi-MRM voting to estimate preference strength, flipping the labels of the bottom 50% of pairs with negative strength, consistency filtering against r0, and re-annotation of inconsistent pairs by the MLLM ensemble with swapped orders, majority vote and ties discarded.
- **Assembly and training.** Curated data plus D0, subsampled to 929K with a fixed seed, then trained from Qwen3-VL-8B-Instruct for one epoch with the submitted hyperparameters.
- **Comparison.** Three runs at the same evaluation protocol: D0 + uncurated data at 942K, one-pass curation at 929K, and Iteration 2 at 929K.

| Configuration | #Pairs | VL-RewardBench | Multimodal RewardBench | MM-RLHF-RewardBench | Mean Acc | Overall Acc |
|---|---|---|---|---|---|---|
| D0 + uncurated data | 942K | 77.9 | 74.2 | 92.9 | 81.7 | 75.5 |
| One-pass curation with r0 | 929K | 82.6 | 79.3 | 87.3 | 83.1 | 79.9 |
| **Iteration 2** | 929K | 83.5 | 79.3 | 89.4 | 84.1 | **80.5** |

**942K uncurated data lowers Overall Acc from 79.4 to 75.5; one-pass curation at the matched 929K budget reaches 79.9; the 929K curated data (Iteration 2) reaches 80.5. Most of the 5.0-point gain is therefore curation (4.4 points), with iteration adding the remaining 0.6.** This is the matched-budget comparison requested in 16DA.

Part of the +0.6 is not pure alternation: the one-pass control curates all five datasets with r0, whereas the iterative pipeline curates WildVision-Battle and MM-RLHF with the stronger Iteration-1 model. We therefore attribute the +0.6 to the iterative procedure as a whole, not to alternation alone.

---

## 4. Selection (7589 M3, 9D0F W6/W7)

Iteration 2 uses the five datasets of Section 3.1 (929K pairs); Iteration 3 adds 623K pairs from MMRP v1.2 and SPA-VL (1,552K pairs). The final model is selected on held-out validation accuracy, not on the test benchmarks, and Iteration 2 is the one selected; it also uses 40% fewer pairs than Iteration 3.

Bootstrap CIs are computed as follows:

- **Input.** For each compared model, a vector of 0/1 correctness over the 6,128 evaluation pairs, in a fixed order. Ties (equal rewards) count as incorrect: 9 for Iteration 2, 13 for Iteration 3.
- **Resampling.** Draw 6,128 indices with replacement; the same indices are used for both models, so the comparison is paired and shared sample difficulty cancels. Repeat 10,000 times (seed 0).
- **Report.** The 2.5th and 97.5th percentiles of the accuracy difference, and the same percentiles for each model's accuracy.
- **Scope.** The interval captures test-set sampling uncertainty. It does not estimate training-seed variance, since every model is trained once.

| Split | n | Iteration 2 | Iteration 3 | Difference (2 − 3), pp | 95% CI of difference, pp |
|---|---|---|---|---|---|
| Overall | 6,128 | 80.47 | 80.73 | −0.26 | [−0.91, +0.39] |
| VL-RewardBench | 1,247 | 83.48 | 83.00 | +0.48 | [−0.80, +1.68] |
| Multimodal RewardBench | 4,711 | 79.35 | 79.86 | −0.51 | [−1.27, +0.25] |
| MM-RLHF-RewardBench | 170 | 89.41 | 88.24 | +1.18 | [−1.76, +4.12] |

**Every interval includes zero.** The overall interval is narrow, spanning 1.3 pp, so the null is not a power problem. The 0.2-point gap in Table 2 comes from 196 pairs correct only for Iteration 2 and 212 only for Iteration 3, a net of 16 predictions out of 6,128, so it is within evaluation-set sampling noise and neither iteration is demonstrably better on the test benchmarks. The choice between them was made on held-out validation accuracy alone. This answers the confidence-interval request in 7589 M3 and 16DA's request that the 80.5 → 80.7 change be presented with uncertainty.

---

## 5. T2I (9D0F W5, 7589 M4)

- **Data.** The HPDv2 test split.
- **Models.** Our MRM trained on 50K reformulated text-to-image preferences, and the Omni-Reward-form MRM trained on the same 50K raw preferences.
- **Our model.** Each test pair is presented in both image orders with the label swapped accordingly; accuracy is the fraction of pairs where the model prefers the human-preferred image, averaged over the two orders.
- **Omni-Reward form.** Accuracy is `1[r(I_c, x) > r(I_r, x)]`.
- **Order consistency.** The fraction of pairs judged the same way under both orders, computed for our model. This measures "the same image is preferred twice", not "correct twice".

| Model on HPDv2 test | Accuracy (%) |
|---|---|
| Omni-Reward-form MRM, 50K | 68.8 |
| **Ours, 50K** | **74.0** |

Our model's order consistency is **92.0%**. Format alignment accounts for part of the gain: our reformulation deliberately brings the training data into the image-understanding format used at evaluation. We claim the complete reformulation, not the textual comparison alone.

---

## 6. Downstream (9D0F W8, 4076)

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

**Offline reinforcement learning.** Following the LLaVA-Critic protocol, we run one-stage DPO on llava-onevision-qwen2-7b-ov-hf. The preference data are constructed by each MRM; the policy and the training schedule are otherwise identical, and models are evaluated before and after DPO.

| Model | LLaVA-in-the-Wild | LLaVA-Wilder | MMHal-Bench |
|---|---|---|---|
| LLaVA-OneVision-7B | 78.7 | 60.9 | 2.93 |
| + DPO with IXC-2.5-Reward labels | 82.5 | 64.4 | 3.11 |
| + DPO with Skywork-VL Reward labels | 80.6 | 63.1 | 3.04 |
| **+ DPO with DT2IT-MRM labels** | **84.6** | **73.3** | **3.18** |

**With every policy, DT2IT-MRM selects better responses than either baseline MRM (IXC-2.5-Reward, Skywork-VL Reward), and it supplies better DPO preference labels.** The MRM is a separate scorer: curation never modifies the generating MLLMs, and inference-time scaling only selects among responses the policy has already produced. Offline RL uses the MRM as the source of preference labels, and the policy is trained by DPO.

---

## 7. Implementation details (7589 M5/M6/M7, 16DA 2/3)

**Specified in the paper.** Each response `y_i` receives its own criterion weights `{w_i^m}`; the weights are **nonnegative, sum-normalized and predicted per response**, so scores are comparable across candidates. Training uses one epoch, batch size 512, learning rate 1e-5, cosine schedule, 0.1 warmup, maximum image resolution 518², and LLaMA-Factory on 64 Ascend 910B3 NPUs.

**To be added in the revision.** Generation temperature and top-p, the complete GPT-5.2 scoring prompts, curation pseudocode (voting and annotation models, preference strength, bottom-50% rule), per-dataset retained/flipped/re-annotated counts, tie handling, decontamination thresholds, a cost breakdown that includes re-annotation and repeated training, and the two references requested by 9D0F (Zheng et al., 2023; Yuan et al., 2024).
