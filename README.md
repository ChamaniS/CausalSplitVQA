# CausalSplit-VQA

This is the official code repository of the paper **"Minimal Yet Sufficient: CausalSplit-VQA for Privacy-Preserving Split Federated Medical VQA."**

---

## Overview

CausalSplit-VQA is a **Split Federated Learning (SplitFed)** framework for **Medical Visual Question Answering (Med-VQA)** that learns and transmits a compact, question-conditioned visual representation instead of the full intermediate visual feature sequence.

Standard SplitFed avoids sharing raw medical images, but intermediate split-point activations can still be high-dimensional, communication-intensive, and contain information that is irrelevant to the current question. CausalSplit-VQA addresses this problem by learning a **minimal question-conditioned representation** \(Z_{\min}\) that aims to preserve task-relevant visual evidence while suppressing unnecessary information.

The framework combines:

- **question-guided visual grounding**,
- **feature-level counterfactual causal analysis**,
- **minimal causal representation learning**,
- **sufficiency and source-evidence necessity evaluation**,
- **SplitFed training with weighted FedAvg**, and
- **privacy and question-specificity analysis**.

Experiments on **SLAKE, VQA-RAD, and PathVQA** show that CausalSplit-VQA substantially reduces split-point visual communication while maintaining competitive Med-VQA accuracy. The framework is also compared with full-feature Split/SplitFed models and communication-efficient baselines including **FedLite-style activation compression** and **BottleNet++-style learned activation compression**.

---

## Key Contributions

CausalSplit-VQA has the following key contributions:

1. **Question-conditioned minimal representation learning**  
   - Learns a compact visual representation \(Z_{\min}\) conditioned on the current clinical question.  
   - Unlike token selection, \(Z_{\min}\) is formed using learned latent queries that can aggregate information from multiple original image regions.

2. **Question-guided grounding and counterfactual analysis**  
   - Identifies question-relevant visual regions.  
   - Uses target and matched-control feature interventions to evaluate whether grounded visual evidence influences the VQA prediction.

3. **Minimal Causal Sufficiency Representation (MCSR)**  
   - Compresses the full visual representation \(Z \in \mathbb{R}^{196 \times 384}\) into a small number of learned latent tokens.  
   - Uses sufficiency, minimality, and causal objectives to retain task-relevant information.

4. **Explicit representation verification**  
   - Evaluates whether \(Z_{\min}\) preserves prediction behavior.  
   - Performs source-evidence necessity analysis by removing high-attention source tokens and comparing their effects with random and low-attention controls.

5. **Communication-efficient SplitFed Med-VQA**  
   - Transmits only \(Z_{\min}\) and the question embedding instead of the full visual feature sequence.  
   - Uses local server-side VQA training followed by sample-weighted FedAvg.

6. **Representation-level privacy and question-specificity analysis**  
   - Evaluates reconstruction leakage from Full-\(Z\) and \(Z_{\min}\).  
   - Studies whether \(Z_{\min}\) changes appropriately when the question changes while the image remains fixed.

7. **Evaluation on three Med-VQA datasets**  
   - SLAKE  
   - VQA-RAD  
   - PathVQA

---

## Installation

Create and activate the environment:

```bash
conda create -n causalsplit_vqa python=3.9 -y
conda activate causalsplit_vqa
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Datasets

We evaluate CausalSplit-VQA on the following Medical VQA datasets:

1. **SLAKE** [1]  
   A semantically annotated medical VQA dataset containing medical images, questions, answers, and localization information.

2. **VQA-RAD** [2]  
   A radiology-focused medical VQA dataset containing clinically generated questions and answers.

3. **PathVQA** [3]  
   A pathology-based visual question answering dataset containing pathology images and associated question-answer pairs.

For the main experiments, we focus on **closed Yes/No questions**.

Dataset sizes used in the experiments are:

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| SLAKE | 1681 | 358 | 355 |
| VQA-RAD | 817 | 177 | 199 |
| PathVQA | 9751 | 3125 | 3362 |

---

## Model Components

The CausalSplit-VQA architecture contains the following main stages:

1. **Multimodal Encoding**
2. **Question-Guided Grounding**
3. **Counterfactual Causal Analysis**
4. **Minimal Causal Representation Learning**
5. **Server-Side Multimodal Reasoning**
6. **Local Server VQA Training**
7. **Weighted Federated Aggregation**

A high-level overview of the framework is shown below:

![CausalSplit-VQA architecture](Figures/design.png)

### Stage 1: Multimodal Encoding

A frozen ViT-S/16 image encoder produces

\[
Z \in \mathbb{R}^{196 \times 384}
\]

and a frozen DistilBERT encoder generates the question representation.

### Stage 2: Question-Guided Grounding

The grounding module estimates the relevance of each visual token with respect to the current question.

When localization annotations are available, the grounding module is supervised using the mapped visual-token regions.

### Stage 3: Counterfactual Causal Analysis

Question relevance does not necessarily imply predictive importance. Therefore, feature-level interventions are applied to candidate visual regions.

High-grounding regions are treated as target candidates, while low-grounding regions are used as matched controls.

Prediction changes are used to estimate the influence of the intervened visual evidence.

### Stage 4: Minimal Causal Representation Learning

The MCSR module learns

\[
Z_{\min} \in \mathbb{R}^{K \times 384}
\]

using learned question-conditioned latent queries.

Instead of directly selecting original image patches, each latent token can aggregate evidence from multiple original visual tokens.

The MCSR objective is

\[
\mathcal{L}_{\mathrm{MCSR}}
=
\mathcal{L}_{\mathrm{suf}}
+
\lambda_{\mathrm{min}}\mathcal{L}_{\mathrm{min}}
+
\lambda_{\mathrm{causal}}\mathcal{L}_{\mathrm{causal}}.
\]

### Stage 5: Server-Side VQA Reasoning

The compact visual representation \(Z_{\min}\) is fused with the question embedding and passed to the server-side VQA model.

### Stage 6: Local Server Training

Each SplitFed client trains a local copy of the server-side model using

\[
\mathcal{L}_{\mathrm{server}}
=
\mathcal{L}_{\mathrm{CE}}
+
\lambda_{\mathrm{kd}}\mathcal{L}_{\mathrm{kd}},
\]

where knowledge distillation is optionally used.

### Stage 7: Federated Aggregation

After local optimization, server-side model updates are aggregated with sample-weighted FedAvg:

\[
\theta^{t+1}
=
\sum_{k=1}^{K_c}
\frac{N_k}{\sum_j N_j}
\theta_k^{t+1}.
\]

The updated global model is then broadcast for the next communication round.

---

## SplitFed Client Partitions

Different client-partition strategies are used depending on the dataset.

### SLAKE

Clients are formed using imaging modality:

- Client 1: MRI
- Client 2: X-Ray
- Client 3: Other

### VQA-RAD

A fixed deterministic uniform-random three-client partition is used after constructing the fixed image-disjoint train/validation/test split.

### PathVQA

PathVQA does not provide the same modality partitions. Therefore, simulated hospitals are constructed using image-level visual clustering:

- one frozen ViT embedding is extracted per unique training image,
- embeddings are L2-normalized,
- K-Means with \(K=3\) is fitted using training images only,
- all QA pairs from the same image remain within one client,
- validation and test images are assigned to the nearest training centroid.

---

## Communication-Efficient Baselines

We compare CausalSplit-VQA against two communication-efficient split-learning baselines.

### FedLite-Style Activation Compression

FedLite-style compression reduces split-point communication by quantizing intermediate activations and transmitting:

- a compact codebook of centroids, and
- assignment indices.

The server reconstructs the quantized visual activation before performing VQA reasoning.

In our experiments, FedLite-style compression is applied to the transmitted representation while the ViT and DistilBERT encoders remain frozen.

### BottleNet++-Style Activation Compression

BottleNet++ uses a learned encoder-decoder bottleneck at the split point.

The client compresses the ViT feature map using:

```text
Conv2d
BatchNorm
Sigmoid
```

and the server reconstructs it using:

```text
ConvTranspose2d
BatchNorm
ReLU
```

We use a reliable identity communication channel so that the comparison focuses on learned feature compression.

For SLAKE and PathVQA, the BottleNet++ representation is approximately communication-matched to CausalSplit-VQA with \(K=1\).

For VQA-RAD, the BottleNet++ representation is approximately communication-matched to CausalSplit-VQA with \(K=4\).

---

## Evaluation

The framework is evaluated under:

- Centralized VQA
- Centralized Split VQA
- CausalSplit-VQA
- Federated Learning
- Full-feature SplitFed
- CausalSplit-VQA SplitFed
- FedLite-style activation compression
- FedLite-style SplitFed
- BottleNet++-style activation compression
- BottleNet++-style SplitFed

The main evaluation dimensions include:

- VQA accuracy
- representation reduction
- split-point communication cost
- sufficiency
- source-evidence necessity
- question specificity
- prediction agreement
- reconstruction leakage
- attribute inference leakage

---

## Main Results

CausalSplit-VQA substantially reduces the transmitted visual representation compared with the full \(196\)-token ViT feature sequence.

For SLAKE and PathVQA, \(K=1\) corresponds to

\[
1 \times 384
\]

float32 values, requiring only

\[
1.50 \text{ KiB/sample}
\]

for the visual representation, compared with

\[
294 \text{ KiB/sample}
\]

for Full-\(Z\).

For VQA-RAD, \(K=4\) corresponds to

\[
6.00 \text{ KiB/sample}.
\]

Across the three datasets, CausalSplit-VQA achieves a strong accuracy-communication trade-off. It outperforms the communication-efficient FedLite and BottleNet++ baselines on SLAKE and PathVQA, while remaining competitive on VQA-RAD.

The detailed results are available in the `Results_Summary` folder.

---

## Ablation Studies

We perform several ablation studies to isolate the effects of different components and representation choices.

### Split-Point Feature Transmission Ablation

We compare:

- Full visual features
- Random features
- Grounding-based features
- Generic compression bottleneck
- Proposed \(Z_{\min}\)

### Latent-Budget Analysis

Different values of \(K\) are evaluated to study the relationship between representation size and VQA performance.

For VQA-RAD, we evaluate:

```text
K = 1, 2, 4, 8
```

### Sufficiency and Necessity Analysis

We evaluate whether \(Z_{\min}\):

- preserves task-relevant VQA behavior,
- depends on its source visual evidence, and
- is affected by removing high-attention visual source tokens.

### Question-Specificity Analysis

For the same image, we replace the original question with alternative questions and measure changes in:

- \(Z_{\min}\),
- source attention,
- prediction accuracy,
- answer probability.

### Privacy Analysis

We evaluate:

- image reconstruction from Full-\(Z\) and \(Z_{\min}\),
- reconstruction MSE,
- PSNR,
- SSIM,
- attribute inference leakage.

All corresponding experimental results are included in the `Results_Summary` folder.

---

## Repository Structure

```text
CausalSplit-VQA/
│
├── causalsplit/
│   ├── models/
│   ├── data/
│   ├── grounding/
│   ├── counterfactual/
│   ├── mcsr/
│   └── utils/
│
├── SLAKE/
│   ├── centralized/
│   ├── split/
│   ├── splitfed/
│   ├── fedlite/
│   └── bottlenetpp/
│
├── VQA-RAD/
│   ├── centralized/
│   ├── split/
│   ├── splitfed/
│   ├── fedlite/
│   └── bottlenetpp/
│
├── PathVQA/
│   ├── centralized/
│   ├── split/
│   ├── splitfed/
│   ├── fedlite/
│   └── bottlenetpp/
│
├── Figures/
│   └── CausalSplitVQA_architecture.png
│
├── Results_Summary/
│
├── requirements.txt
│
└── README.md
```

---

## Results Summary

All final experimental results, including 10-seed mean and sample standard deviation results, communication measurements, privacy evaluation, and ablation results, are provided in:

```text
Results_Summary/
```

The main comparison reports:

```text
Test Accuracy = mean ± sample standard deviation over 10 seeds
```

---

## References

[1] B. Liu, L.-M. Zhan, L. Xu, L. Ma, Y. Yang, and X.-M. Wu,  **"SLAKE: A Semantically-Labeled Knowledge-Enhanced Dataset for Medical Visual Question Answering,"**  
in *Proc. IEEE Int. Symp. Biomed. Imag. (ISBI)*, 2021, pp. 1650-1654.

[2] J. J. Lau, S. Gayen, A. Ben Abacha, and D. Demner-Fushman,  **"A Dataset of Clinically Generated Visual Questions and Answers About Radiology Images,"**  
*Scientific Data*, vol. 5, no. 1, 2018.

[3] X. He, Y. Zhang, L. Mou, E. Xing, and P. Xie, **"Towards Visual Question Answering on Pathology Images,"**  
in *Proc. ACL-IJCNLP*, 2021, pp. 708-718.

[4] B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. Aguera y Arcas, **"Communication-Efficient Learning of Deep Networks from Decentralized Data,"**  
in *Proc. Artif. Intell. Statist. (AISTATS)*, 2017, pp. 1273-1282.

[5] C. Thapa, M. A. P. Chamikara, S. Camtepe, and L. Sun, **"SplitFed: When Federated Learning Meets Split Learning,"**  
in *Proc. AAAI Conf. Artif. Intell.*, vol. 36, no. 8, 2022, pp. 8485-8493.

[6] Jianyu Wang et al., **Fedlite: A scalable approach for federated learning on resource-constrained clients,** arXiv preprint
arXiv:2201.11865, 2022.

[7] J. Shao and J. Zhang, **"BottleNet++: An End-to-End Approach for Feature Compression in Device-Edge Co-Inference Systems,"**  
in *Proc. IEEE Int. Conf. Commun. Workshops (ICC Workshops)*, 2020.

---

## Citation

If you find this project useful in your research, please cite our paper:

```bibtex
@inproceedings{CausalSplitVQA_Shiranthika_2027,
  title     = {Minimal Yet Sufficient: CausalSplit-VQA for Privacy-Preserving Split Federated Medical VQA},
  author    = {Chamani Shiranthika and Hadi Hadizadeh and Parvaneh Saeedi},
  booktitle = {},
  year      = {2027}
}
```

---

## License

This repository is intended for academic and research use. Please refer to the licenses of the individual datasets and pretrained models before redistribution or commercial use.