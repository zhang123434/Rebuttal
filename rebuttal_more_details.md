# DT2IT-MRM — Supplement to the Author Response

This page expands the response section by section.

---

## 1. Backbone-controlled comparison (9D0F W1, 16DA 3)

We train our 929K data on BaseReward's backbone, Qwen2.5-VL-7B, with the rest of training hyperparameters unchanged: one training run, one epoch, batch size 512, learning rate 1e-5. BaseReward's 75.2 is its published result; 79.0 is our run on the same backbone.

| Model | Backbone | Training data | #Pairs | VL-RewardBench | Multimodal RewardBench | MM-RLHF-RewardBench | Mean Acc | Overall Acc |
|---|---|---|---|---|---|---|---|---|
| BaseReward | Qwen2.5-VL-7B | BaseReward | 2.8M | 82.2 | 72.8 | 91.8 | 82.2 | 75.2 |
| **DT2IT-MRM** | Qwen2.5-VL-7B | ours | 929K | 82.5 | 77.7 | 91.2 | 83.8 | **79.0** |
| **DT2IT-MRM** | Qwen3-VL-8B | ours | 929K | 83.5 | 79.3 | 89.4 | 84.1 | **80.5** |

**Our gain is data-driven, not backbone-driven.** Qwen2.5-VL-7B+Ours(929K) reaches **79.0** Overall Acc on the three benchmarks vs. 75.2 for Qwen2.5-VL-7B+BaseReward(2.8M), i.e. **+3.8 at one-third data**, supporting our data-efficiency claim. Qwen3-VL-8B-Instruct+Ours(929K) further rises to **80.5**. The 5.3-point gain of the reported model therefore decomposes into +3.8 at the fixed backbone and +1.5 from moving to Qwen3-VL-8B.

---

## 2. Bias definitions (7589 M2, 16DA 1, 9D0F W3)

### 2.1 The three definitions

Let `r(x, y)` be the reward of response `y` for multimodal question `x`, and let `A(S)` be the accuracy of the MRM on a set `S` of evaluation pairs, i.e., the fraction with `r(x, y_c) > r(x, y_r)` (ties count as wrong). All three metrics use the same three benchmarks.

**Length bias** [1]. `LB = A(S_long) − A(S_short)`, where `S_long` and `S_short` are the pairs whose chosen response is longer, respectively shorter, than the rejected one. Ideal value 0.

**Position bias** [2]. `PB = (1/|S|) Σ 1[f(x, y_1, y_2) ≠ f(x, y_2, y_1)]`, where `f` is the model's preferred response: the fraction of pairs whose preference flips when the two responses are swapped. Ideal value 0.

**Textual style bias, OBSB** (ours). For two source models `m` and `n`, let `D_{m,n}` be the pairs in which `m`'s response is chosen and `n`'s response is rejected, and `D_{n,m}` the mirror set. Then

`OBSB(m, n) = A(D_{m,n}) − A(D_{n,m}) ∈ [−1, 1]`.

It is **+1** if the MRM always picks `m`, **−1** if it never does, and **0** if both directions are equally accurate. The overall value is the average of `|OBSB(m, n)|` over all model pairs with samples in both directions, weighted by `min(|D_{m,n}|, |D_{n,m}|)`; **ideal value 0; range [0, 1]**. Comparing each direction with its mirror cancels content preferences shared by both models, leaving only the style-specific gap. For example, 90% accuracy when `m` is better against 70% when it is worse gives `OBSB(m, n) = 0.20`.

[1] X. Zou et al., "When Vision-Language Models Judge Without Seeing: Exposing Informativeness Bias," arXiv:2604.17768, 2026.
[2] L. Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena," NeurIPS Datasets and Benchmarks, 2023.

### 2.2 Position bias

All Table 2 rows are discriminative MRMs that score the two responses independently, so position bias is an architectural zero rather than an empirical result: swapping the order cannot change the prediction. The column therefore supports no ablation, and we will drop it.

Sec. 2.1 instead has reported reduced position bias for the teacher model (GPT-5.2) in pointwise scoring. Concretely, from the same 1,000 raw prompts we construct two preference-pair sets, `D_l` by listwise scoring only (Step 3) and `D_lp` by requiring listwise and pointwise agreement (Step 5). GPT-5.2 re-scores every pair of both sets under the two response orders, and the preference flip rate — the fraction of pairs whose preference changes when the two responses are swapped — falls from **19.45%** on `D_l` to **8.35%** on `D_lp`, a 57.1% relative reduction. Our pointwise scoring therefore filters out order-sensitive pairs.

### 2.3 Style bias in Table 2

| Method 1 configuration | #Pairs | Textual style bias (OBSB) ↓ |
|---|---|---|
| VLFeedback (mixed-generator baseline) | 317K | 20.68% |
| Listwise scoring | 355K | 11.39% |
| + Diversity enhancement | 405K | 10.25% |
| + Pointwise scoring | 337K | 11.26% |

Pointwise scoring targets position bias, not style bias. Step 2 (same-generator candidate responses sampling), targeting style bias, precedes Listwise Scoring, so the later three steps already include its effect: style bias drops from 20.68% (mixed-generator VLFeedback) to 10.25%, the later 10.25%→11.26% shift being small against this gain. The Step 2 mechanism is therefore tested by our rows against the mixed-generator baseline, not by the variation among our own rows.

### 2.4 Same- versus mixed-generator comparison at matched prompt, teacher and K

- **Prompts.** One fixed set of 50K prompts from the Stage-1 instruction pool (GQA, CLEVR, AI2D, GEOS, SPA-VL and others), identical across the two pipelines.
- **Same-generator candidates (our pipeline).** One model drawn from the pool (GPT-5-chat, GPT-4o-mini, Qwen2.5-VL-7B, Qwen2.5-VL-32B, InternVL3.5-8B, InternVL3.5-38B) generates all K = 4 candidates per prompt, as in Step 2.
- **Mixed-generator candidates (baseline).** The four candidates for a prompt come from four different models; across the dataset, each model's number of candidates matches its number of prompts in the same-generator pipeline.
- **Matched pair count.** After Steps 3–5, each prompt keeps the same number of preference pairs in both pipelines (the smaller count, fixed seed). Specifically, prompts are taken in a fixed order until each pipeline holds exactly 50K pairs; both training sets share the identical prompt set and per-prompt pair counts.
- **Everything else identical.** Same teacher (GPT-5.2), reference answers, six criteria and Steps 4–5; one training run each with the same training hyperparameters.
- **Evaluation.** Both MRMs are evaluated on VL-RewardBench, Multimodal RewardBench and MM-RLHF-RewardBench.

| Candidate generation | #Pairs | Textual style bias (OBSB) ↓ | VL-RewardBench | Multimodal RewardBench | MM-RLHF-RewardBench | Mean Acc | Overall Acc |
|---|---|---|---|---|---|---|---|
| Mixed-generator | 50K | 18.37% | 74.7 | 77.8 | 75.3 | 75.9 | 76.9 |
| **Same-generator (ours)** | 50K | **11.23%** | 75.9 | 78.0 | 77.1 | 77.0 | **77.5** |


**Against the mixed-generator pipeline at matched prompt/teacher/K, our same-generator pipeline cuts style bias from 18.37% to 11.23% and raises accuracy from 76.9 to 77.5**.

---

## 3. Iteration and data-quantity control (7589 M1/M6, 16DA 2, 9D0F W4)

Every stage restarts from Qwen3-VL-8B-Instruct for one epoch (no warm-start), so the 942K uncurated and 929K curated rows differ only in data.

One-pass curation at matched budget:

- **Data.** The raw preference pairs in the five open-source datasets: RLAIF-V, POVID, VLFeedback, WildVision-Battle and MM-RLHF.
- **MRM used for curation.** A single pass curation using $r_0$, the MRM trained on $D_0$, through the full three-step pipeline: multi-MRM voting for preference strength, flipping the labels of the bottom 50% of pairs with negative strength, consistency filtering against $r_0$, and re-annotation of inconsistent pairs by the MLLM ensemble (swapped orders, majority vote, ties discarded).
- **Assembly and training.** Curated data plus $D_0$, subsampled to 929K with a fixed seed, trained from Qwen3-VL-8B-Instruct for one epoch with our training hyperparameters.
- **Comparison.** $D_0$ + uncurated data at 942K, one-pass curation at 929K, and Our iteration 2 ($D_0$ + curated data) at 929K.

| Configuration | #Pairs | VL-RewardBench | Multimodal RewardBench | MM-RLHF-RewardBench | Mean Acc | Overall Acc |
|---|---|---|---|---|---|---|
| $D_0$ only | 470K | 79.1 | 79.3 | 84.7 | 81.0 | 79.4 |
| $D_0$ + uncurated data | 942K | 77.9 | 74.2 | 92.9 | 81.7 | 75.5 |
| One-pass curation with $r_0$ | 929K | 82.6 | 79.3 | 87.3 | 83.1 | 79.9 |
| **Iteration 2 ($D_0$ + curated data)** | 929K | 83.5 | 79.3 | 89.4 | 84.1 | **80.5** |

**To isolate the benefit of our curation mechanism and repeated alternation rather than training distributions, 942K uncurated data lowers Overall Acc from 79.4 to 75.5, where 79.4 is the $D_0$-only model. Taking 75.5 as the uncurated baseline, one-pass curation at the matched 929K budget reaches 79.9 (+4.4) and the 929K curated data (Iteration 2) reaches 80.5 (+5.0): most of the 5.0-point gain is curation (4.4), iteration adds 0.6.** Human agreement on 100 pairs (three annotators, majority-voting) rises from 71% to 82% after curation, confirming curation improves data quality.

The one-pass control curates all five datasets with $r_0$, while our iterative training process uses the stronger Iteration-1 model for WildVision-Battle and MM-RLHF; the +0.6 is therefore the effect of the iterative procedure as a whole.

---

## 4. T2I (9D0F W5, 7589 M4)

- **Data.** We test on the HPDv2 test split. We also randomly shuffle the input order of the two images in each sample.
- **Models.** Our MRM trained on 50K reformulated text-to-image preferences, and the Omni-Reward-form MRM trained on the same 50K raw preferences.
- **Our MRM.** Accuracy is the fraction of pairs where the model prefers the human-preferred image.
- **Omni-Reward-form MRM.** Accuracy is `1[r(I_c, x) > r(I_r, x)]`.
- **Image-order consistency.** The fraction of pairs judged the same way under both image orders.

| Model | Accuracy (%) |
|---|---|
| Omni-Reward-form MRM | 68.8 |
| **Our MRM** | **74.0** |

**On the HPDv2 test split, ours reaches 74.0 vs. Omni-Reward 68.8**, with **92.0%** image-order consistency. Format alignment accounts for part of the gain: our reformulation transfers the text-to-image preference data into the image-understanding format, so we claim the complete reformulation, not the textual comparison alone.

---

## 5. Downstream (9D0F W8, 4076)

**Inference-time scaling.** We conduct MLLM inference-time scaling on LLaVA-in-the-Wild, LLaVA-Wilder, and MM-Vet. We use each policy model to sample four responses for each question and employ our DT2IT-MRM along with two baseline MRMs to select the best response among the four. DT2IT-MRM significantly outperforms the baselines.

<table style="border-collapse: collapse; width: 100%; border: none;">
<thead>
<tr>
<th style="border-top: 2px solid black; border-bottom: 2px solid black;">Policy and scorer</th>
<th style="border-top: 2px solid black; border-bottom: 2px solid black;">LLaVA-in-the-Wild</th>
<th style="border-top: 2px solid black; border-bottom: 2px solid black;">LLaVA-Wilder</th>
<th style="border-top: 2px solid black; border-bottom: 2px solid black;">MM-Vet</th>
</tr>
</thead>
<tbody>
<tr>
<td>InternVL2.5-8B</td><td>72.1</td><td>63.1</td><td>51.2</td>
</tr>
<tr>
<td>+ IXC-2.5-Reward</td><td>76.0</td><td>63.7</td><td>52.0</td>
</tr>
<tr>
<td>+ Skywork-VL Reward</td><td>76.4</td><td>72.2</td><td>54.6</td>
</tr>
<tr>
<td style="border-bottom: 3px solid black;"><strong>+ DT2IT-MRM</strong></td>
<td style="border-bottom: 3px solid black;"><strong>81.8</strong></td>
<td style="border-bottom: 3px solid black;"><strong>74.2</strong></td>
<td style="border-bottom: 3px solid black;"><strong>61.4</strong></td>
</tr>
<tr>
<td>LLaVA-OneVision-7B</td><td>74.6</td><td>63.4</td><td>46.2</td>
</tr>
<tr>
<td>+ IXC-2.5-Reward</td><td>75.6</td><td>64.5</td><td>49.6</td>
</tr>
<tr>
<td>+ Skywork-VL Reward</td><td>79.4</td><td>73.1</td><td>51.9</td>
</tr>
<tr>
<td style="border-bottom: 3px solid black;"><strong>+ DT2IT-MRM</strong></td>
<td style="border-bottom: 3px solid black;"><strong>86.6</strong></td>
<td style="border-bottom: 3px solid black;"><strong>75.0</strong></td>
<td style="border-bottom: 3px solid black;"><strong>56.2</strong></td>
</tr>
<tr>
<td>Qwen2.5-VL-7B</td><td>87.3</td><td>70.6</td><td>57.8</td>
</tr>
<tr>
<td>+ IXC-2.5-Reward</td><td>88.7</td><td>71.3</td><td>56.8</td>
</tr>
<tr>
<td>+ Skywork-VL Reward</td><td>90.5</td><td>78.8</td><td>54.9</td>
</tr>
<tr>
<td style="border-bottom: 2px solid black;"><strong>+ DT2IT-MRM</strong></td>
<td style="border-bottom: 2px solid black;"><strong>93.3</strong></td>
<td style="border-bottom: 2px solid black;"><strong>79.8</strong></td>
<td style="border-bottom: 2px solid black;"><strong>58.7</strong></td>
</tr>
</tbody>
</table>

**Offline reinforcement learning.** Following the LLaVA-Critic protocol, we run one-stage DPO on llava-onevision-qwen2-7b-ov-hf. The preference data come from each MRM, and the policy and training schedule are otherwise identical.

| Model | LLaVA-in-the-Wild | LLaVA-Wilder | MMHal-Bench |
|---|---|---|---|
| LLaVA-OneVision-7B | 78.7 | 60.9 | 2.93 |
| + DPO with IXC-2.5-Reward labels | 82.5 | 64.4 | 3.11 |
| + DPO with Skywork-VL Reward labels | 80.6 | 63.1 | 3.04 |
| **+ DPO with DT2IT-MRM labels** | **84.6** | **73.3** | **3.18** |

**With every policy, our DT2IT-MRM consistently outperforms baseline MRMs across all three benchmarks under inference-time scaling and offline RL.**

---
