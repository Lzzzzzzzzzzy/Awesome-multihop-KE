# Awesome-multihop-KE

A comprehensive, curated, and link-verified literature survey of **Multi-Hop Parametric Knowledge Editing** in Large Language Models (LLMs) — covering weight-modifying methods that propagate edited facts through multi-hop reasoning chains, ripple effects, and logical entailments, alongside mechanistic analyses of why edits fail to generalize, multi-hop benchmarks, hybrid architectures, and non-parametric baselines.

> **Why Multi-Hop Parametric Knowledge Editing?**
> Single-hop parametric editors (such as **ROME**, **MEMIT**, **MEND**, and **AlphaEdit**) reliably rewrite isolated factual associations $(s, r, o) \to (s, r, o^*)$ in model weights, yet frequently collapse when asked compositional or logically entailed follow-up questions (e.g., *"What continent is the birthplace of the current head of state of X located in?"*). Between 2023 and December 2026, research has pinned down **six mechanistic bottlenecks** behind this failure and developed dedicated parametric solutions:
> 1. **Hidden-Layer Mismatch:** Single-hop recall relies on shallow/middle MLPs, whereas implicit intermediate subjects in multi-hop queries are read from deeper MLPs and distributed circuits (*IFMET*, *CaKE*, *MCircKE*).
> 2. **Residual Legacy Traces & Fragile Erasure:** Low-rank weight updates suppress rather than erase old facts, allowing indirect/multi-hop prompts to recover stale knowledge (*KELE*, *Exposing the Illusion of Erasure*, *One Mask to Rule Them All*).
> 3. **Pre-training Factual Shortcuts:** ~20% of multi-hop edit failures arise from direct start-to-end entity shortcuts that bypass the edited intermediate hop (*MultiHopShortcuts*).
> 4. **Editing Overfit & Epistemic Dissonance:** Edited weights over-predict the target string in unrelated contexts or clash with legacy priors, causing self-refutation (*EVOKE*, *OVERTONE*, *REACT*, *CODE*).
> 5. **Two-Hop Curse & Intermediate-Entity Read/Write Mismatch:** Standard fine-tuning/editing writes facts in ways that do not align bridge-entity representations with how downstream layers read them (*Two-Hop Curse*, *Legible*, *IERE*, *LRSD*, *ACE*).
> 6. **Linear Propagation Breakdown & Representational Entanglement:** First-order local weight updates fail to obey relational algebra (negation, converse, composition) and spill into entangled neighboring facts (*GradSim*, *CLaRE*, *LPA Analysis*, *JNO*, *Representation Shattering*).

### Three-Way Paradigm Distinction Used in This List
| Paradigm | Inference-Time Weights | External Edit Store at Inference? | Representative Methods |
| :--- | :--- | :--- | :--- |
| **1. True Parametric** *(Centerpiece)* | **Modified** (MLP/Attn weights, circuits, neurons, hypernetworks, LoRA/adapters, conditional memory, SFT/distillation/RL) | **No** (weight-only at inference; KG/data used only at edit/train time) | IFMET, ACE, KELE, CaKE, CaKE+, MCircKE, LEAP, PropMEND, Legible, IERE, ResidualKV, GLAME, ChainEdit, MAKE, STEAM, DMLE, JNO, CODE, HPSE, LinkEdit, EtCon, EngramEdit, DCT, OVERTONE, A³E |
| **2. Hybrid** *(Parametric Alignment + Memory/KG)* | **Modified** (alignment SFT/RL, routed LoRA, hypergraph adapters) | **Yes** (paired with edit memory, dynamic KG, or rule store) | HyperPatch, MemEIC, RRDA, Reason-KE, Reason-KE++, CRAFT/KEDAS, LTE, HYPE, OneEdit, StepKE, RULE-KE, CoT2Edit, CRANE |
| **3. Non-Parametric** *(Parameter-Preserving)* | **Frozen** | **Yes** (edit memory, dynamic KG, CoT/agents, constrained decoding) | MeLLo, PokeMQA, RAE, IRAKE, GMeLLo, KEDKG, TEMPLE-MQA, EchoEdit, CHECK, CARE, EditCoT, DecKER, DeepEdit, DeCK, VGD, EAIR, ToE |

---

## Table of Contents

- [Taxonomy Overview](#taxonomy-overview)
- [Master Comparison Table: Core Parametric Multi-Hop KE Methods](#master-comparison-table-core-parametric-multi-hop-ke-methods)
- [1. True Parametric Multi-Hop Knowledge Editing Methods](#1-true-parametric-multi-hop-knowledge-editing-methods)
  - [1.1 Locate-then-Edit, Erasure & KG-Guided Weight Updates](#11-locate-then-edit-erasure--kg-guided-weight-updates)
  - [1.2 Mechanistic Circuit, Neuron, Representation-Alignment & Conditional-Memory Editing](#12-mechanistic-circuit-neuron-representation-alignment--conditional-memory-editing)
  - [1.3 Training-Based, Self-Distillation & RL-Consolidated Editing](#13-training-based-self-distillation--rl-consolidated-editing)
  - [1.4 Hypernetwork & Meta-Learning Editors](#14-hypernetwork--meta-learning-editors)
  - [1.5 Parametric Knowledge Injection & Continual Pre-Training for Propagation](#15-parametric-knowledge-injection--continual-pre-training-for-propagation)
  - [1.6 Foundational Single-Hop Parametric Backbones (Quick Reference)](#16-foundational-single-hop-parametric-backbones-quick-reference)
- [2. Mechanistic, Empirical & Theoretical Analyses](#2-mechanistic-empirical--theoretical-analyses)
  - [2.1 Core Mechanistic & Theoretical Studies of Multi-Hop & Ripple Failures](#21-core-mechanistic--theoretical-studies-of-multi-hop--ripple-failures)
  - [2.2 Latent Multi-Hop Reasoning & Compositionality Foundations](#22-latent-multi-hop-reasoning--compositionality-foundations)
  - [2.3 Related Analyses (Cross-Lingual, Unlearning Ripple, Conflict & Evaluation Critiques)](#23-related-analyses-cross-lingual-unlearning-ripple-conflict--evaluation-critiques)
- [3. Benchmarks & Evaluation Frameworks](#3-benchmarks--evaluation-frameworks)
  - [Flagship Benchmarks at a Glance](#flagship-benchmarks-at-a-glance)
  - [3.1 Core Multi-Hop, Ripple-Effect & Logical-Entailment Benchmarks](#31-core-multi-hop-ripple-effect--logical-entailment-benchmarks)
  - [3.2 Related & Domain-Specific Benchmarks](#32-related--domain-specific-benchmarks)
- [4. Hybrid Methods (Parametric Alignment / Adapters + External Memory / KG)](#4-hybrid-methods-parametric-alignment--adapters--external-memory--kg)
- [5. Non-Parametric (Parameter-Preserving) Multi-Hop KE Baselines & Frameworks](#5-non-parametric-parameter-preserving-multi-hop-ke-baselines--frameworks)
  - [5.1 External Edit Memory & Retrieval](#51-external-edit-memory--retrieval)
  - [5.2 Dynamic Knowledge Graphs & Symbolic Reasoning](#52-dynamic-knowledge-graphs--symbolic-reasoning)
  - [5.3 In-Context Editing, Chain-of-Thought & Multi-Agent Reasoning](#53-in-context-editing-chain-of-thought--multi-agent-reasoning)
  - [5.4 Constrained, Contrastive & Activation-Steering Decoding](#54-constrained-contrastive--activation-steering-decoding)
- [6. Related Knowledge Editing & Structural Unlearning Methods](#6-related-knowledge-editing--structural-unlearning-methods)
- [7. Surveys, Perspectives & Open-Source Toolkits](#7-surveys-perspectives--open-source-toolkits)
- [8. Cross-Cutting Index by Special Setting](#8-cross-cutting-index-by-special-setting)
- [9. Methodology & Compilation Notes](#9-methodology--compilation-notes)

---

## Taxonomy Overview

```mermaid
flowchart TD
    ROOT["Multi-Hop Knowledge Editing"] --> PARAM["1. True Parametric (Weight-Only at Inference)"]
    ROOT --> MECH["2. Mechanistic & Theoretical Analyses"]
    ROOT --> BENCH["3. Benchmarks & Evaluation"]
    ROOT --> HYB["4. Hybrid (Parametric + Memory/KG)"]
    ROOT --> NONP["5. Non-Parametric (Frozen Weights)"]

    PARAM --> P1["Locate-then-Edit & Erasure (IFMET, KELE, MAKE, STEAM, GLAME, ChainEdit, DMLE, JNO)"]
    PARAM --> P2["Circuit / Neuron / Rep-Align (ACE, MCircKE, CaKE/+, Legible, IERE, ResidualKV, EngramEdit)"]
    PARAM --> P3["Training / Self-Distillation / RL (CODE, HPSE, LinkEdit, EtCon, DCT, OVERTONE, A3E)"]
    PARAM --> P4["Hypernetwork & Meta-Learning (LEAP, PropMEND, MegaWikiQA, SLAG)"]
    PARAM --> P5["Parametric Knowledge Injection (Context Distill, LRSD, EntiGraph, Decoupled MoE)"]

    MECH --> M1["Edit Propagation Failures (GradSim, CLaRE, Knowledge Circuits, EVOKE, Shortcuts, LPA)"]
    MECH --> M2["Latent Multi-Hop Foundations (Hopping Too Late, TwoHopFact, SOCRATES, Two-Hop Curse)"]

    BENCH --> B1["General Multi-Hop & Ripple (MQuAKE, MQuAKE-Remastered, RippleEdits, Watch Your Step, COMPKE, UniEdit)"]
    BENCH --> B2["Specialized (MLaKE, IndicRipple, TEMPLE-MQA, MMQAKE, EVEDIT, ELKEN, TRACK, ThinkEval)"]

    HYB --> H1["Edit-Aligned SFT/RL & Adapters (HyperPatch, MemEIC, RRDA, Reason-KE/++, CRAFT, LTE, HYPE)"]

    NONP --> N1["Memory & Retrieval (MeLLo, PokeMQA, RAE, IRAKE, SCR, ALEX, EAIR, ToE, TANSAR)"]
    NONP --> N2["Dynamic KGs (GMeLLo, KEDKG, TEMPLE-MQA, EchoEdit, CAPE-KG, G-HiRel, Hybrid-DMKG)"]
    NONP --> N3["In-Context / CoT / Agents (RippleCOT, EditCoT, DecKER, CHECK, CARE, MIRAGE)"]
    NONP --> N4["Constrained / Contrastive Decoding (DeepEdit, DeCK, DISCO, SAKE, VGD)"]
```

---

## Master Comparison Table: Core Parametric Multi-Hop KE Methods

This table summarizes all **core True Parametric (weight-only at inference)** multi-hop knowledge editing methods across Sections 1.1–1.4, sorted by sub-family and recency.

| Method | Venue | Sub-Family | Core Mechanism | Key Benchmarks | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DMLE** | EMNLP 2026 | Locate-then-Edit / Erasure | Causal-tracing-guided distributed updates across early rules and middle instance layers | RuleEdit, RuleEdit-200 | [Paper](https://arxiv.org/abs/2604.08284) · [Code](https://github.com/Pepper66/DMLE) |
| **BAKE / BIRD** | TMLR 2026 (arXiv 2023) | Locate-then-Edit / Erasure | Bidirectional inversible subject-object weight editing objective (BIRD) + BAKE benchmark | BAKE | [Paper](https://arxiv.org/abs/2310.10322) · [Code](https://github.com/mjy1111/BAKE) |
| **JNO** | arXiv 2026 | Locate-then-Edit / Erasure | Pressure-Aware Coordination target optimization with a semantic pre-execution risk gate | RippleEdits | [Paper](https://arxiv.org/abs/2606.01610) |
| **LDKE** | arXiv 2026 | Locate-then-Edit / Erasure | Fast layer localization paired with a disentanglement input-routing classifier | — | [Paper](https://arxiv.org/abs/2605.29826) |
| **ChainEdit** | ACL 2025 | Locate-then-Edit / Erasure | KG logical-rule extraction aligned with LLM reasoning for batch cluster edits | RippleEdits | [Paper](https://arxiv.org/abs/2507.08427) · [Code](https://github.com/NUSTM/ChainEdit) |
| **K-Edit** | arXiv 2025 | Locate-then-Edit / Erasure | KG-guided contextual edit generation for scalable weight editing | — | [Paper](https://arxiv.org/abs/2502.10626) |
| **KELE** | Findings of EMNLP 2025 | Locate-then-Edit / Erasure | Joint residual knowledge erasure and injection via rank-one layer updates | MQuAKE | [Paper](https://arxiv.org/abs/2408.12456) |
| **KGMET** | Findings of EMNLP 2025 | Locate-then-Edit / Erasure | KG-guided directional weight interventions with orthogonal interference constraints | MQuAKE | [Paper](https://aclanthology.org/2025.findings-emnlp.261/) · [Code](https://github.com/FredJDean/KGMET) |
| **IFMET** | ICML 2025 | Locate-then-Edit / Erasure | Shallow and deep MLP locate-then-edit using single-hop and multi-hop prompts | MQuAKE | [Paper](https://arxiv.org/abs/2410.06331) |
| **MAKE** | TACL 2025 | Locate-then-Edit / Erasure | MEMIT-style FFN locate-then-edit with context-recall triggers and association losses | MQuAKE, zsRE+, CounterFact+ | [Paper](https://aclanthology.org/2025.tacl-1.44) |
| **RuleEdit / RTE** | Findings of ACL 2025 | Locate-then-Edit / Erasure | Rule-Transfer Editing (RTE) propagating abstract rule updates across derived instances | RuleEdit | [Paper](https://aclanthology.org/2025.findings-acl.164/) |
| **STEAM** | Findings of EMNLP 2025 | Locate-then-Edit / Erasure | Locate-and-edit optimization with latent-space alignment to semantic anchors | — | [Paper](https://arxiv.org/abs/2510.10398) · [Code](https://github.com/GY-Jeong/STEAM) |
| **GIE & SIR** | ICASSP 2025 | Locate-then-Edit / Erasure | Hidden-space impact graph evaluation with selective revision to reduce collateral parameter drift | — | [Paper](https://arxiv.org/abs/2403.07825) |
| **GLAME** | EMNLP 2024 | Locate-then-Edit / Erasure | Knowledge-graph subgraph augmentation integrated into localized weight editing | MQuAKE | [Paper](https://arxiv.org/abs/2402.13593) · [Code](https://github.com/Acruxos/GLAME) |
| **ACE** | ICLR 2026 | Circuit / Neuron / Rep-Align | Neuron-level attribution editing of query-value reasoning pathways | MQuAKE | [Paper](https://arxiv.org/abs/2510.07896) · [Code](https://github.com/yjywdzh/ACE) |
| **MCircKE** | Findings of EMNLP 2026 | Circuit / Neuron / Rep-Align | Causal circuit mapping of fact storage and routing with surgical weight updates | MQuAKE | [Paper](https://arxiv.org/abs/2604.05876) |
| **Format-Aligned KE** | Findings of EMNLP 2026 | Circuit / Neuron / Rep-Align | Cross-format parametric edit-direction alignment | — | [Paper](https://aclanthology.org/2026.findings-emnlp.1188/) |
| **EngramEdit** | arXiv 2026 | Circuit / Neuron / Rep-Align | Multi-expression target alignment and frequency-penalized conditional n-gram embedding updates | MQuAKE | [Paper](https://arxiv.org/abs/2610.10533) · [Code](https://github.com/ModalityDance/EngramEdit) |
| **CaKE+** | arXiv 2026 | Circuit / Neuron / Rep-Align | Circuit-aware data and batch-level critical circuit-guided constrained continual fine-tuning | MQuAKE | [Paper](https://arxiv.org/abs/2612.09775) · [Code](https://github.com/zjunlp/CaKE) |
| **IERE** | OpenReview 2026 (Under Review) | Circuit / Neuron / Rep-Align | Downstream-to-upstream intermediate-entity representation alignment converted into persistent weight edits | MQuAKE | [Paper](https://openreview.net/search?term=Multi-Hop+Knowledge+Editing+via+Intermediate-Entity+Representation+Alignment) |
| **ResidualKV** | OpenReview 2026 (Under Review) | Circuit / Neuron / Rep-Align | Persistent editable attention KV space with Factual Residual Distillation | MQuAKE | [Paper](https://openreview.net/forum?id=PI4LM6cFbh) |
| **Legible** | arXiv 2026 | Circuit / Neuron / Rep-Align | Representation-alignment fine-tuning matching bridge phrase hidden states to entity readings | MQuAKE, RippleEdits | [Paper](https://arxiv.org/abs/2611.01519) |
| **CaKE** | EMNLP 2025 | Circuit / Neuron / Rep-Align | Circuit-guided curated data editing to stimulate multi-hop reasoning circuits | MQuAKE | [Paper](https://arxiv.org/abs/2503.16356) · [Code](https://github.com/zjunlp/CaKE) |
| **REACT** | EMNLP 2025 | Circuit / Neuron / Rep-Align | PCA-extracted belief-shift representation perturbations gated by a contextual classifier | MQuAKE | [Paper](https://arxiv.org/abs/2505.18933) |
| **InstructEd** | Findings of ACL 2024 | Circuit / Neuron / Rep-Align | Trainable attention soft-instruction prefixes with relevance-weighted tuning | MQuAKE | [Paper](https://aclanthology.org/2024.findings-acl.888) · [Code](https://github.com/sev777/InstructED) |
| **Background-Story KE** | EMNLP 2026 | Training / Distill / RL | Background-story contextualization with self-generated multi-hop QA and knowledge distillation | — | [Paper](https://arxiv.org/abs/2602.02028) · [Code](https://github.com/yagao403/KnowledgeEdit-EMNLP2026) |
| **EtCon** | Findings of EMNLP 2026 | Training / Distill / RL | Targeted proximal SFT followed by GRPO trajectory-level RL consolidation | MQuAKE-CF-v2 | [Paper](https://arxiv.org/abs/2512.04753) · [Code](https://github.com/RlinL/EtCon) |
| **CODE** | arXiv 2026 | Training / Distill / RL | Causal bootstrapping with asymmetric on-policy self-distillation into parametric memory | MQuAKE | [Paper](https://arxiv.org/abs/2605.28303) · [Code](https://github.com/CrashBugger/CODE) |
| **HPSE** | arXiv 2026 | Training / Distill / RL | Hybrid-rollout self-distillation from privileged in-context state for composable UKE | MQuAKE-uns-HPSE, UnKEBench-HPSE | [Paper](https://arxiv.org/abs/2608.11660) · [Code](https://github.com/lliutianc/hpse) |
| **RAKEL** | Human-Centric Intelligent Systems 2026 | Training / Distill / RL | Nucleus-sampled edit subgraph Graph Transformer encoding with constrained output alignment | — | [Paper](https://doi.org/10.1007/s44230-026-00136-7) |
| **LinkEdit** | arXiv 2026 | Training / Distill / RL | Internal belief-graph path-linking with hyperbolic-guided on-policy self-distillation | — | [Paper](https://arxiv.org/abs/2612.09853) · [Code](https://github.com/WeiWu2025/LinkEdit) |
| **StableME / StableKE** | JCST 2026 (arXiv 2024) | Training / Distill / RL | Instruction fine-tuning with paraphrase enhancement and contextual description enrichment | MEBench, MQuAKE | [Paper](https://arxiv.org/abs/2402.13048) · [Code](https://github.com/Hi-archers/StableME) |
| **A³E** | NeurIPS 2025 | Training / Distill / RL | Adaptive foundation regularization during edit training and adaptive edit merging | — | [Paper](https://doi.org/10.52202/085713-1429) · [Code](https://github.com/piaohongming/A3E) |
| **OVERTONE** | ICML 2025 | Training / Distill / RL | Adaptive token-level target distribution smoothing inducing implicit DPO | MQuAKE | [Paper](https://arxiv.org/abs/2502.00602) |
| **DCT** | Findings of ACL 2024 | Training / Distill / RL | Self-generated deductive implication synthesis with consistency filtering and fine-tuning | MQuAKE, Reversal Curse, CREAK | [Paper](https://arxiv.org/abs/2401.08574) · [Code](https://github.com/lingo-mit/deductive-closure) |
| **Time-Sensitive PEFT** | ACL 2024 | Training / Distill / RL | Layer-range-probed parameter-efficient fine-tuning for time-sensitive updates and multi-hop QA | — | [Paper](https://arxiv.org/abs/2406.04496) |
| **LEAP** | EMNLP 2026 | Hypernetwork / Meta-Learning | MAML meta-learning of edit-adaptable base weights for propagation-friendly fine-tuning | MQuAKE | [Paper](https://aclanthology.org/2026.emnlp-main.2150/) · [Code](https://github.com/mynlp/LEAP) |
| **MegaWikiQA** | arXiv 2026 | Hypernetwork / Meta-Learning | Hypernetwork generating fixed LoRA adapters with multi-hop scaling evaluation | MegaWikiQA | [Paper](https://arxiv.org/abs/2607.19604) · [Dataset/Model](https://huggingface.co/collections/nace-ai/hypernetwork-datasets) |
| **PropMEND** | arXiv 2025 | Hypernetwork / Meta-Learning | Hypernetwork meta-learning to transform LM gradients for multi-hop knowledge propagation | RippleEdit, Controlled RippleEdit | [Paper](https://arxiv.org/abs/2506.08920) · [Code](https://github.com/leo-liuzy/propmend) |
| **SLAG** | EACL 2023 | Hypernetwork / Meta-Learning | Meta-learned sequential weight updating (SLAG) with belief-graph dependency visualization | Leap-Of-Thought, BeliefBank | [Paper](https://aclanthology.org/2023.eacl-main.199/) · [Code](https://github.com/peterbhase/SLAG-Belief-Updating) |

---

## 1. True Parametric Multi-Hop Knowledge Editing Methods

Methods in this section encode edited knowledge **directly into model parameters** (MLP/Attention weights, circuits, neurons, adapters, conditional memory tables, or hypernetwork-generated weights) so that the model answers multi-hop, ripple-effect, or logically entailed questions **without relying on an external edit database at inference time**.

### 1.1 Locate-then-Edit, Erasure & KG-Guided Weight Updates

*Closed-form and localized weight editors extending ROME/MEMIT/AlphaEdit with deep-layer localization, residual knowledge erasure, semantic anchoring, logical rules, or edit-time KG structural augmentation (15 papers).*

- **[EMNLP 2026]** **DMLE** — *Distributed Multi-Layer Editing for Rule-Level Knowledge in Large Language Models* [[Paper](https://arxiv.org/abs/2604.08284)] [[Code](https://github.com/Pepper66/DMLE)]
  - *Authors:* Yating Wang, Wenting Zhao, Yaqi Zhao, et al. · *Benchmarks:* RuleEdit, RuleEdit-200 · *Models:* GPT-J-6B, Qwen2.5-7B, Qwen2-7B, LLaMA-3-8B · *Tags:* `logical-rules`, `mechanistic`
  - *Key Mechanism / Focus:* Causal-tracing-guided distributed updates across early rules and middle instance layers
  - *Details:* Studies rule-level knowledge editing across formulas, descriptions, and concrete instances, extending RuleEdit to 200 rules. Causal tracing shows formulas/descriptions localize in early layers while instances rely on middle layers. Proposes DMLE with split early/middle-layer updates, boosting instance portability by 13.91 pp and rule understanding by 50.19 pp across four LLMs.
- **[TMLR 2026 (arXiv 2023)]** **BAKE / BIRD** — *Evaluating the Reversal Curse in Model Editing (Untying the Reversal Curse via Bidirectional Language Model Editing)* [[Paper](https://arxiv.org/abs/2310.10322)] [[Code](https://github.com/mjy1111/BAKE)]
  - *Authors:* Hao-Yang Xu, Jun-Yu Ma, Zhen-Hua Ling, et al. · *Benchmarks:* BAKE · *Models:* GPT-J-6B, LLaMA-2 · *Tags:* `reversal`
  - *Key Mechanism / Focus:* Bidirectional inversible subject-object weight editing objective (BIRD) + BAKE benchmark
  - *Details:* Introduces the BAKE benchmark exposing the reversal curse in parametric knowledge editing—edited facts fail to recall in the reverse direction—and proposes BIRD (Bidirectionally Inversible Relationship Modeling) to jointly encode forward and inverse factual associations into updated weights.
- **[arXiv 2026]** **JNO** — *Revisiting Ripple Effects in Knowledge Editing through Pressure-Aware Joint Neighborhood Optimization* [[Paper](https://arxiv.org/abs/2606.01610)]
  - *Authors:* Haoben Huang, Shuxin Liu, Ou Wu, et al. · *Benchmarks:* RippleEdits
  - *Key Mechanism / Focus:* Pressure-Aware Coordination target optimization with a semantic pre-execution risk gate
  - *Details:* Identifies coupled design pressures behind ripple effects—editable-side coordination and preserved-side leakage—and introduces Joint Neighborhood Optimization (JNO) at target planning. Through Pressure-Aware Coordination and a semantic pre-execution gate rejecting high-risk plans before parameter updates, JNO improves propagation and preservation metrics on RippleEdits by at least 7.0%.
- **[arXiv 2026]** **LDKE** — *Towards Localized and Disentangled Knowledge Editing for Multimodal Large Language Models* [[Paper](https://arxiv.org/abs/2605.29826)]
  - *Authors:* Leijiang Gu, Zhen Zeng, Feng Li, et al. · *Tags:* `multimodal`
  - *Key Mechanism / Focus:* Fast layer localization paired with a disentanglement input-routing classifier
  - *Details:* Formalizes Causal Misalignment and Feature Entanglement in multimodal knowledge editing, where edits fail to generalize to logically related queries or alter coupled irrelevant facts. Proposes LDKE, combining a Fast Localization module for critical layers with a Disentanglement Classifier to route inputs, improving edit propagation to related contexts and locality.
- **[arXiv 2026]** **Multi-View Edit** — *Factual Access States in Diffusion Language Models: From Mechanism to Knowledge Editing and Retrieval* [[Paper](https://arxiv.org/abs/2610.27580)] [[Code](https://github.com/Guoyuchen1/dlm-factual-access)]
  - *Authors:* Yuchen Guo, Zhuoyuan Mao, Yiwen Guo · *Tags:* `mechanistic`, `reversal`
  - *Key Mechanism / Focus:* Direction-aware multi-view early-MLP value installation in diffusion LMs
  - *Details:* Characterizes factual access states in masked diffusion LMs, where first-layer attention routes relation wording to visible entities and early MLPs perform lookup. Multi-View Edit fits one value per query direction into early MLPs, boosting paraphrase and reverse QA while enabling training-free two-entity retrieval.
- **[ACL 2025]** **ChainEdit: Propagating Ripple Effects in LLM Knowledge Editing through Logical Rule-Guided Chains** [[Paper](https://arxiv.org/abs/2507.08427)] [[Code](https://github.com/NUSTM/ChainEdit)]
  - *Authors:* Zilu Dong, Xiangqing Shen, Zinong Yang, et al. · *Benchmarks:* RippleEdits · *Tags:* `knowledge-graph`, `logical-rules`
  - *Key Mechanism / Focus:* KG logical-rule extraction aligned with LLM reasoning for batch cluster edits
  - *Details:* ChainEdit tackles ripple-effect logical inconsistency in LLM knowledge editing by extracting KG logical rules, aligning them with LLM reasoning, and dynamically generating logically connected clusters for batch weight updates. It improves logical generalization by over 30% over baselines while preserving reliability and specificity.
- **[arXiv 2025]** **K-Edit: Language Model Editing with Contextual Knowledge Awareness** [[Paper](https://arxiv.org/abs/2502.10626)]
  - *Authors:* Elan Markowitz, Anil Ramakrishna, Ninareh Mehrabi, et al. · *Tags:* `knowledge-graph`
  - *Key Mechanism / Focus:* KG-guided contextual edit generation for scalable weight editing
  - *Details:* Addresses shallow, isolated parameter edits that break contextual consistency in LLMs. K-Edit queries knowledge graphs around an edited edge to generate additional contextual edits applied to model weights, significantly improving multi-hop QA accuracy while preserving editing scalability.
- **[Findings of EMNLP 2025]** **KELE: Residual Knowledge Erasure for Enhanced Multi-hop Reasoning in Knowledge Editing** [[Paper](https://arxiv.org/abs/2408.12456)]
  - *Authors:* Mengqi Zhang, Bowen Fang, Qiang Liu, et al. · *Benchmarks:* MQuAKE · *Models:* GPT-J, GPT-2 XL · *Tags:* `erasure`
  - *Key Mechanism / Focus:* Joint residual knowledge erasure and injection via rank-one layer updates
  - *Details:* Shows that residual un-erased single-hop knowledge causes edited LLMs to revert to original answers on multi-hop queries. Proposes KELE, which jointly optimizes an erasure objective for old facts and an injection objective for new facts to compute a recall vector for rank-one layer updates, boosting multi-hop reasoning on GPT-J and GPT-2 XL.
- **[Findings of EMNLP 2025]** **KGMET** — *Knowledge Graph-Driven Memory Editing with Directional Interventions* [[Paper](https://aclanthology.org/2025.findings-emnlp.261/)] [[Code](https://github.com/FredJDean/KGMET)]
  - *Authors:* Jin-Hu Fu, Kun Wang, Chong-Ye Guo, et al. · *Benchmarks:* MQuAKE · *Models:* Llama-3-8B, GPT-J-6B, GPT-2-XL · *Tags:* `knowledge-graph`, `counterfactual`
  - *Key Mechanism / Focus:* KG-guided directional weight interventions with orthogonal interference constraints
  - *Details:* Proposes KGMET, a KG-driven locate-then-edit framework that uses knowledge graphs to guide edit directions and orthogonal constraints to curb interference. On Multi-Counterfact, ZsRE, and MQuAKE across Llama-3-8B, GPT-J-6B, and GPT-2-XL, it boosts multi-hop reasoning by 5-17% and fluency by >=20%.
- **[ICML 2025]** **IFMET** — *Locate-then-edit for Multi-hop Factual Recall under Knowledge Editing* [[Paper](https://arxiv.org/abs/2410.06331)]
  - *Authors:* Zhuoran Zhang, Yongxiang Li, Zijian Kan, et al. · *Benchmarks:* MQuAKE · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Shallow and deep MLP locate-then-edit using single-hop and multi-hop prompts
  - *Details:* Uses mechanistic interpretability to show that multi-hop queries retrieve implicit subject knowledge from deeper MLP layers rather than shallow layers targeted by single-hop editors. Proposes IFMET, which incorporates multi-hop alongside single-hop editing prompts to locate and edit both shallow and deep MLP layers, substantially improving multi-hop recall.
- **[TACL 2025]** **MAKE: Memory-Associated Knowledge Editing** [[Paper](https://aclanthology.org/2025.tacl-1.44)]
  - *Authors:* Seongsik Park, Sangmin Park, Jai-Eun Kim, et al. · *Benchmarks:* MQuAKE, zsRE+, CounterFact+ · *Models:* GPT-2 XL, GPT-J-6B, Qwen-2.5-Instruct-7B · *Tags:* `counterfactual`
  - *Key Mechanism / Focus:* MEMIT-style FFN locate-then-edit with context-recall triggers and association losses
  - *Details:* MAKE updates associated knowledge during parametric editing without external KBs by using context-recall triggers to elicit internal entity associations, Associated Memory Assignment loss to align new memories, and Irrelevant Memory Invalidation loss to suppress stale ones. On MQuAKE with Qwen-2.5-7B, it achieves 42.01% portability vs. 34.04% for MEMIT.
- **[Findings of ACL 2025]** **RuleEdit / RTE** — *RuleEdit: Towards Rule-Level Knowledge Generalization to Mitigate Over-Editing in Large Language Models* [[Paper](https://aclanthology.org/2025.findings-acl.164/)]
  - *Authors:* Bihan Zhou, Haopeng Ren, Li Yuan, et al. · *Benchmarks:* RuleEdit · *Tags:* `logical-rules`
  - *Key Mechanism / Focus:* Rule-Transfer Editing (RTE) propagating abstract rule updates across derived instances
  - *Details:* Shifts from instance-level edits (which trigger over-editing degradation) to rule-level editing, introducing the RuleEdit benchmark and Rule-Transfer Editing (RTE) to propagate abstract logical/conceptual rule updates across all rule-derived instances with high portability.
- **[Findings of EMNLP 2025]** **STEAM: A Semantic-Level Knowledge Editing Framework for Large Language Models** [[Paper](https://arxiv.org/abs/2510.10398)] [[Code](https://github.com/GY-Jeong/STEAM)]
  - *Authors:* Geunyeong Jeong, Juoh Sun, Seonghee Lee, et al. · *Tags:* `knowledge-graph`, `mechanistic`
  - *Key Mechanism / Focus:* Locate-and-edit optimization with latent-space alignment to semantic anchors
  - *Details:* Shows locate-and-edit methods encode updates as isolated residual streams that bypass natural reasoning. Proposes STEAM, which identifies semantic anchors from reference triples and guides edited representations toward them via a latent alignment loss, improving reasoning with edited knowledge and semantic coherence.
- **[ICASSP 2025]** **The Missing Piece in Model Editing: A Deep Dive into the Hidden Damage Brought By Model Editing (GIE & SIR)** [[Paper](https://arxiv.org/abs/2403.07825)]
  - *Authors:* Jianchen Wang, Zhouhong Gu, Xiaoxuan Zhu, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Hidden-space impact graph evaluation with selective revision to reduce collateral parameter drift
  - *Details:* Proposes Graphical Impact Evaluation (GIE) to quantify unintended hidden-space perturbations from model editing and Selective Impact Revision (SIR) to mitigate them. Focuses on representation-space collateral damage rather than multi-hop or factual entailment propagation.
- **[EMNLP 2024]** **GLAME** — *Knowledge Graph Enhanced Large Language Model Editing* [[Paper](https://arxiv.org/abs/2402.13593)] [[Code](https://github.com/Acruxos/GLAME)]
  - *Authors:* Mengqi Zhang, Xiaotian Ye, Qiang Liu, et al. · *Benchmarks:* MQuAKE · *Models:* GPT-J, GPT-2 XL · *Tags:* `knowledge-graph`
  - *Key Mechanism / Focus:* Knowledge-graph subgraph augmentation integrated into localized weight editing
  - *Details:* Proposes GLAME to capture knowledge changes associated with an edit via an external knowledge graph augmentation module and a graph-based parameter editing module. By projecting impacted KG subgraphs into internal LLM representations during weight updates, GLAME improves post-edit generalization on GPT-J and GPT-2 XL.

### 1.2 Mechanistic Circuit, Neuron, Representation-Alignment & Conditional-Memory Editing

*Methods grounded in mechanistic interpretability—editing query-value neuron pathways, causal multi-hop circuits, intermediate-entity/bridge representations, editable KV spaces, or decoupled conditional memory tables (13 papers).*

- **[Information Sciences 2027]** **Structure-guided neural mask knowledge editing for large language models via graph-aware attribution** [[Paper](https://doi.org/10.1016/j.ins.2026.124051)]
  - *Authors:* Ruinan Liu, Fulong Lin, Qingyu Wang, et al.
  - *Key Mechanism / Focus:* Graph-aware attribution guiding localized neural mask editing
  - *Details:* Introduces graph-aware attribution to map relational factual dependencies onto internal subnetworks and applies structure-guided neural masks for localized parameter editing.
- **[ICLR 2026]** **ACE: Attribution-Controlled Knowledge Editing for Multi-hop Factual Recall** [[Paper](https://arxiv.org/abs/2510.07896)] [[Code](https://github.com/yjywdzh/ACE)]
  - *Authors:* Jiayu Yang, Yuxuan Fan, Songning Lai, et al. · *Benchmarks:* MQuAKE · *Models:* GPT-J, Qwen3-8B · *Tags:* `mechanistic`, `circuit`
  - *Key Mechanism / Focus:* Neuron-level attribution editing of query-value reasoning pathways
  - *Details:* Finds via causal analysis that multi-hop recall relies on implicit-subject query neurons sequentially activating value neurons across layers. Proposes ACE, using neuron-level attribution to locate and edit critical query-value (Q-V) pathways, outperforming SOTA by 9.44% on GPT-J and 37.46% on Qwen3-8B.
- **[Findings of EMNLP 2026]** **MCircKE** — *Addressing the Reasoning Gap: Mechanistic Circuit-Based Knowledge Editing in Large Language Models* [[Paper](https://arxiv.org/abs/2604.05876)]
  - *Authors:* Tianyi Zhao, Yinhan He, Wendy Zheng, et al. · *Benchmarks:* MQuAKE · *Tags:* `circuit`, `mechanistic`
  - *Key Mechanism / Focus:* Causal circuit mapping of fact storage and routing with surgical weight updates
  - *Details:* Addresses the reasoning gap where edited LLMs recall facts but fail multi-hop reasoning. MCircKE maps causal circuits governing both fact storage and logical-consequence routing, then surgically updates parameters solely within the mapped circuit, improving multi-hop reasoning on MQuAKE-series benchmarks.
- **[Findings of EMNLP 2026]** **Format-Aligned KE** — *Beyond Paraphrases: Generalization Across Task Formats in Parametric Knowledge Editing* [[Paper](https://aclanthology.org/2026.findings-emnlp.1188/)]
  - *Authors:* Cheongwoong Kang, Jongeun Baek, Yeonjea Kim, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Cross-format parametric edit-direction alignment
  - *Details:* Exposes a portability blind spot where parametric edits pass paraphrase evaluations yet collapse across heterogeneous task formats (e.g., multiple-choice vs. verification QA) due to divergent format-specific optima, and aligns parametric edit directions across task formats.
- **[arXiv 2026]** **EngramEdit: Decoupled Knowledge Updates in LLMs through Conditional Memory** [[Paper](https://arxiv.org/abs/2610.10533)] [[Code](https://github.com/ModalityDance/EngramEdit)]
  - *Authors:* Hongru Cai, Ran Wei, Wenjie Wang, et al. · *Benchmarks:* MQuAKE · *Tags:* `lifelong`
  - *Key Mechanism / Focus:* Multi-expression target alignment and frequency-penalized conditional n-gram embedding updates
  - *Details:* Proposes EngramEdit to update factual knowledge in conditional memory architectures (e.g., DeepSeek Engram) while keeping the Transformer backbone frozen. It optimizes target memory representations across expressions and updates shared n-gram embeddings with frequency penalties, achieving near-perfect edit success and nearly 3x baseline CoT multi-hop accuracy.
- **[arXiv 2026]** **CaKE+** — *Knowledge Circuits for Knowledge Manipulation in Large Language Models* [[Paper](https://arxiv.org/abs/2612.09775)] [[Code](https://github.com/zjunlp/CaKE)]
  - *Authors:* Yunzhi Yao, Ningyu Zhang, Buqiang Xu, et al. · *Benchmarks:* MQuAKE · *Tags:* `circuit`, `mechanistic`, `lifelong`
  - *Key Mechanism / Focus:* Circuit-aware data and batch-level critical circuit-guided constrained continual fine-tuning
  - *Details:* Analyzes why FFN-localized edits fail to reach downstream multi-hop reasoning pathways, viewing factual knowledge as distributed circuits for extraction, routing, and integration. Proposes CaKE+, which builds circuit-aware training data and identifies batch-level critical circuit components to guide constrained continual fine-tuning, improving multi-hop QA while preserving locality.
- **[OpenReview 2026 (Under Review)]** **IERE** — *Multi-Hop Knowledge Editing via Intermediate-Entity Representation Alignment* [[Paper](https://openreview.net/search?term=Multi-Hop+Knowledge+Editing+via+Intermediate-Entity+Representation+Alignment)]
  - *Authors:* Anonymous (ICLR 2027 submission) · *Benchmarks:* MQuAKE · *Models:* Llama-3-8B-Instruct, GPT-J-6B · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Downstream-to-upstream intermediate-entity representation alignment converted into persistent weight edits
  - *Details:* Uses layer-wise hidden-state interventions to show intermediate-entity reuse drives next-hop recall, then converts these interventions into permanent parameter updates via downstream-to-upstream scheduling, recursive desired-object re-extraction, and subject alignment using only single-hop edit requests on Llama-3-8B-Instruct and GPT-J-6B.
- **[OpenReview 2026 (Under Review)]** **ResidualKV: Dynamic Knowledge Editing via an Editable Attention Key-Value Space** [[Paper](https://openreview.net/forum?id=PI4LM6cFbh)]
  - *Authors:* Anonymous (ICLR 2027 submission) · *Benchmarks:* MQuAKE · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Persistent editable attention KV space with Factual Residual Distillation
  - *Details:* Shifts parametric editing from static FFN weight overwriting to a persistent editable attention Key-Value space paired with Factual Residual Distillation (FRD) that distills only the old-to-new factual transition, improving multi-hop portability on MQuAKE and query reformulations.
- **[arXiv 2026]** **Legible** — *Write Facts the Way Models Read Them: Lifting the Two-Hop Curse* [[Paper](https://arxiv.org/abs/2611.01519)]
  - *Authors:* Zhiyun Shi · *Benchmarks:* MQuAKE, RippleEdits · *Models:* Qwen2.5, Llama-3, Qwen3 · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Representation-alignment fine-tuning matching bridge phrase hidden states to entity readings
  - *Details:* Shows fine-tuning fails two-hop queries because bridge phrases are not represented as the target entity in middle layers. Proposes read-equivalent writing (Legible) to align bridge representations without multi-hop training data, achieving 1.8-2.6x CaKE's bridge accuracy on MQuAKE and lifting the curse on RippleEdits.
- **[EMNLP 2025]** **CaKE: Circuit-aware Editing Enables Generalizable Knowledge Learners** [[Paper](https://arxiv.org/abs/2503.16356)] [[Code](https://github.com/zjunlp/CaKE)]
  - *Authors:* Yunzhi Yao, Jizhan Fang, Jia-Chen Gu, et al. · *Benchmarks:* MQuAKE · *Tags:* `circuit`, `mechanistic`
  - *Key Mechanism / Focus:* Circuit-guided curated data editing to stimulate multi-hop reasoning circuits
  - *Details:* Analyzes LLM reasoning circuits to show layer-localized editors (e.g., MEMIT, WISE) fail to integrate updates into multi-hop inference pathways. Proposes Circuit-aware Knowledge Editing (CaKE), using circuit-guided curated samples to stimulate reasoning circuits for new knowledge, boosting MQuAKE multi-hop accuracy by 20% on average with lower memory.
- **[EMNLP 2025]** **REACT: Representation Extraction And Controllable Tuning to Overcome Overfitting in LLM Knowledge Editing** [[Paper](https://arxiv.org/abs/2505.18933)]
  - *Authors:* Haitian Zhong, Yuhuan Liu, Ziyang Xu, et al. · *Benchmarks:* MQuAKE · *Tags:* `counterfactual`
  - *Key Mechanism / Focus:* PCA-extracted belief-shift representation perturbations gated by a contextual classifier
  - *Details:* Addresses knowledge-editing overfitting where updates propagate beyond intended contexts. Proposes REACT, extracting latent belief-shift vectors via stimuli, PCA, and a learnable linear map, then applying classifier-gated hidden-state perturbations. Reduces overfitting on EVOKE while preserving reliability, locality, and generality on COUNTERFACT and MQuAKE.
- **[Findings of ACL 2024]** **InstructEd: Soft-Instruction Tuning for Model Editing with Hops** [[Paper](https://aclanthology.org/2024.findings-acl.888)] [[Code](https://github.com/sev777/InstructED)]
  - *Authors:* Xiao-Qi Han, Ru Li, Xiao-Li Li, et al. · *Benchmarks:* MQuAKE · *Models:* GPT-2, LLaMA · *Tags:* `counterfactual`
  - *Key Mechanism / Focus:* Trainable attention soft-instruction prefixes with relevance-weighted tuning
  - *Details:* Addresses poor portability and error propagation in multi-hop knowledge editing by inserting trainable soft-instruction prefixes into transformer attention modules with instruction-input relevance scoring rather than modifying FFN weights. Achieves state-of-the-art one-hop and multi-hop editing accuracy on GPT-2 and LLaMA models.
- **[arXiv 2024]** **MEMLA: Enhancing Multilingual Knowledge Editing with Neuron-Masked Low-Rank Adaptation** [[Paper](https://arxiv.org/abs/2406.11566)]
  - *Authors:* Jiakuan Xie, Pengfei Cao, Yuheng Chen, et al. · *Benchmarks:* MKEB · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Two-category knowledge neuron identification with neuron-masked LoRA updates
  - *Details:* Addresses multilingual knowledge editing by introducing the 12-language MKEB benchmark and MEMLA, which identifies two categories of knowledge neurons and applies neuron-masked LoRA to propagate edits across languages while preserving downstream tasks and enhancing multi-hop reasoning.

### 1.3 Training-Based, Self-Distillation & RL-Consolidated Editing

*Fine-tuning, deductive closure synthesis, background-story distillation, on-policy self-distillation, token-level anti-overfitting, and RL consolidation (e.g., GRPO) for parametric multi-hop propagation (11 papers).*

- **[EMNLP 2026]** **Background-Story KE** — *Edit Knowledge, Not Just Facts via Multi-Step Reasoning over Background Stories* [[Paper](https://arxiv.org/abs/2602.02028)] [[Code](https://github.com/yagao403/KnowledgeEdit-EMNLP2026)]
  - *Authors:* Ya Gao, Kalle Kujanpää, Pekka Marttinen, et al. · *Tags:* `unstructured`
  - *Key Mechanism / Focus:* Background-story contextualization with self-generated multi-hop QA and knowledge distillation
  - *Details:* Reframes knowledge editing as reasoning rather than atomic-fact memorization. Introduces new facts via coherent background stories, trains on self-generated multi-hop reasoning questions, and uses knowledge distillation so a student internalizes reasoning over new facts without context, improving multi-fact compositional reasoning.
- **[Findings of EMNLP 2026]** **EtCon: Edit-then-Consolidate for Reliable Knowledge Editing** [[Paper](https://arxiv.org/abs/2512.04753)] [[Code](https://github.com/RlinL/EtCon)]
  - *Authors:* Rui-Lin Li, Yi-Bin Wang, Wen-Hong Zhu, et al. · *Benchmarks:* MQuAKE-CF-v2 · *Models:* Llama-3-8B-Instruct, Qwen2.5-7B-Instruct · *Tags:* `lifelong`
  - *Key Mechanism / Focus:* Targeted proximal SFT followed by GRPO trajectory-level RL consolidation
  - *Details:* Addresses overfitting and the consolidation gap between parametric edits and autoregressive inference. Proposes EtCon, combining Targeted Proximal SFT to localize edits with GRPO reinforcement learning to align CoT generation policies, boosting autoregressive reliability and generalization by 35–50% including on MQuAKE-CF-v2.
- **[arXiv 2026]** **CODE** — *From Fact Overwriting to Knowledge Evolution: Causal Editing via On-Policy Self-Distillation* [[Paper](https://arxiv.org/abs/2605.28303)] [[Code](https://github.com/CrashBugger/CODE)]
  - *Authors:* Shuaike Li, Kai Zhang, Xianquan Wang, et al. · *Benchmarks:* MQuAKE · *Models:* LLaMA-3.1, Qwen-2.5 · *Tags:* `conflict`, `mechanistic`
  - *Key Mechanism / Focus:* Causal bootstrapping with asymmetric on-policy self-distillation into parametric memory
  - *Details:* Diagnoses Epistemic Dissonance—where static fact overwriting leaves legacy priors causing up to 95.6% self-refutation—and proposes CODE, grounding edits in causal narratives via causal bootstrapping and asymmetric on-policy distillation. On LLaMA-3.1 and Qwen-2.5, CODE cuts self-refutation to 1.8% while achieving up to 83.5% multi-hop accuracy.
- **[arXiv 2026]** **HPSE** — *Hybrid-Policy Self-Editing for Composable Unstructured Knowledge Editing* [[Paper](https://arxiv.org/abs/2608.11660)] [[Code](https://github.com/lliutianc/hpse)]
  - *Authors:* Tianci Liu, Zihan Dong, Tianchun Li, et al. · *Benchmarks:* MQuAKE-uns-HPSE, UnKEBench-HPSE · *Tags:* `unstructured`
  - *Key Mechanism / Focus:* Hybrid-rollout self-distillation from privileged in-context state for composable UKE
  - *Details:* Addresses composability failures in unstructured knowledge editing, where edited models recall passages but fail atomic queries and multi-hop reasoning. Proposes HPSE, a plug-and-play self-distillation framework from a privileged in-context state using hybrid rollouts that inject missing facts onto student trajectories when on-policy coverage fails.
- **[Human-Centric Intelligent Systems 2026]** **RAKEL** — *Leveraging Graph Transformers for Knowledge Editing in Large Language Models* [[Paper](https://doi.org/10.1007/s44230-026-00136-7)]
  - *Authors:* Wang Gao, Xin-Tong Li, Yize Cao, et al. · *Tags:* `knowledge-graph`
  - *Key Mechanism / Focus:* Nucleus-sampled edit subgraph Graph Transformer encoding with constrained output alignment
  - *Details:* Targets cascading ripple effects and multi-hop generalization failures in LLM knowledge editing. Proposes RAKEL, which constructs local edit subgraphs via nucleus sampling, encodes structural dependencies with a Graph Transformer, and applies output-distribution alignment constraints to mitigate overfitting during multi-hop reasoning.
- **[arXiv 2026]** **LinkEdit: Linking Edited Facts with Internal Beliefs for Knowledge Editing** [[Paper](https://arxiv.org/abs/2612.09853)] [[Code](https://github.com/WeiWu2025/LinkEdit)]
  - *Authors:* Wei Wu, Yuwei Wu, Xiaomeng Fan, et al. · *Tags:* `knowledge-graph`, `conflict`, `multimodal`
  - *Key Mechanism / Focus:* Internal belief-graph path-linking with hyperbolic-guided on-policy self-distillation
  - *Details:* Addresses limited multi-hop portability by organizing elicited internal beliefs and edited facts into an internal belief graph to construct relational path-linking tasks. Trains models via hyperbolic-guided on-policy self-distillation (HG-OPSD) using nested hyperbolic cones to downweight conflicting obsolete teacher supervision across text and multimodal settings.
- **[JCST 2026 (arXiv 2024)]** **StableME / StableKE** — *StableME: Stable Model Editing via Knowledge Augmentation for Large Language Models* [[Paper](https://arxiv.org/abs/2402.13048)] [[Code](https://github.com/Hi-archers/StableME)]
  - *Authors:* Zihao Wei, Liang Pang, Han-Xing Ding, et al. · *Benchmarks:* MEBench, MQuAKE
  - *Key Mechanism / Focus:* Instruction fine-tuning with paraphrase enhancement and contextual description enrichment
  - *Details:* Proposes StableME, a knowledge-augmentation fine-tuning framework using Semantic Paraphrase Enhancement and Contextual Description Enrichment to replace brittle localization assumptions. Introduces MEBench to evaluate editing stability across one-hop accuracy, multi-hop reasoning propagation, locality, and general capability retention.
- **[NeurIPS 2025]** **A³E: Towards Compositional Model Editing** [[Paper](https://doi.org/10.52202/085713-1429)] [[Code](https://github.com/piaohongming/A3E)]
  - *Authors:* Hong-Ming Piao, Hao Wang, Da-Peng Wu, et al.
  - *Key Mechanism / Focus:* Adaptive foundation regularization during edit training and adaptive edit merging
  - *Details:* Defines and benchmarks Compositional Model Editing (CME), where multiple edits must be jointly used to answer multifaceted questions, identifying knowledge loss, incorrect preceding, and knowledge sinking. Proposes A3E, which adaptively regularizes pre-trained knowledge during edit training and adaptively merges edits, improving composability by >=22.45%.
- **[ICML 2025]** **OVERTONE** — *Mitigating Heterogeneous Token Overfitting in LLM Knowledge Editing* [[Paper](https://arxiv.org/abs/2502.00602)]
  - *Authors:* Tianci Liu, Ruirui Li, Zihan Dong, et al. · *Benchmarks:* MQuAKE · *Tags:* `counterfactual`, `lifelong`
  - *Key Mechanism / Focus:* Adaptive token-level target distribution smoothing inducing implicit DPO
  - *Details:* Identifies heterogeneous token overfitting (HTO)—varying overfitting rates across tokens during parametric knowledge editing—as a cause of degraded post-edit reasoning. Proposes OVERTONE, an adaptive token-level target-smoothing method inducing implicit DPO without preference pairs, improving reasoning and MQuAKE performance across four editing methods.
- **[Findings of ACL 2024]** **DCT** — *Deductive Closure Training of Language Models for Coherence, Accuracy, and Updatability* [[Paper](https://arxiv.org/abs/2401.08574)] [[Code](https://github.com/lingo-mit/deductive-closure)]
  - *Authors:* Afra Feyza Akyürek, Ekin Akyürek, Leshem Choshen, et al. · *Benchmarks:* MQuAKE, Reversal Curse, CREAK · *Tags:* `logical-rules`, `reversal`
  - *Key Mechanism / Focus:* Self-generated deductive implication synthesis with consistency filtering and fine-tuning
  - *Details:* Proposes Deductive Closure Training (DCT), which prompts an LM to generate logical implications from seed documents, globally checks consistency across implications, and fine-tunes on verified outputs for supervised updating or unsupervised coherence. Improves accuracy by 3-26% across CREAK, MQuAKE, and Reversal Curse.
- **[ACL 2024]** **Time-Sensitive PEFT** — *Time Sensitive Knowledge Editing through Efficient Finetuning* [[Paper](https://arxiv.org/abs/2406.04496)]
  - *Authors:* Xiou Ge, Ali Mousavi, Edouard Grave, et al. · *Tags:* `temporal`
  - *Key Mechanism / Focus:* Layer-range-probed parameter-efficient fine-tuning for time-sensitive updates and multi-hop QA
  - *Details:* Evaluates parameter-efficient fine-tuning (PEFT) as a scalable alternative to locate-and-edit methods for time-sensitive knowledge updates and injection. Introduces a temporal KE dataset, probes layer-wise fine-tuning effects on multi-hop QA, and shows PEFT outperforms locate-and-edit techniques.

### 1.4 Hypernetwork & Meta-Learning Editors

*Auxiliary hypernetworks and MAML meta-learning frameworks explicitly trained to map single-fact updates into propagation-friendly weight changes (4 papers).*

- **[EMNLP 2026]** **LEAP: Learning Edit-Adaptable Parameters for Multi-Hop Knowledge Propagation** [[Paper](https://aclanthology.org/2026.emnlp-main.2150/)] [[Code](https://github.com/mynlp/LEAP)]
  - *Authors:* Taichi Shiba, Max Müller-Eberstein, Masaru Isonuma, et al. · *Benchmarks:* MQuAKE · *Tags:* `counterfactual`
  - *Key Mechanism / Focus:* MAML meta-learning of edit-adaptable base weights for propagation-friendly fine-tuning
  - *Details:* Meta-learns 'edit-adaptable' base parameters via MAML so that simple single-hop gradient fine-tuning natively propagates updates to multi-hop consequences by improving bridge-entity accessibility and bridge-to-answer transitions. Outperforms standard LoRA editing baselines on MQuAKE with a strong accuracy-efficiency trade-off.
- **[arXiv 2026]** **MegaWikiQA** — *Scaling Laws for Hypernetwork-Based Knowledge Injection in Large Language Models* [[Paper](https://arxiv.org/abs/2607.19604)] [[Dataset/Model](https://huggingface.co/collections/nace-ai/hypernetwork-datasets)]
  - *Authors:* Nischay Dhankhar, Dos Baha, Abulhair Saparov · *Benchmarks:* MegaWikiQA
  - *Key Mechanism / Focus:* Hypernetwork generating fixed LoRA adapters with multi-hop scaling evaluation
  - *Details:* Studies train-time knowledge injection using hypernetworks that map fact corpora to fixed LoRA adapters, and introduces MegaWikiQA with tens of millions of Wikidata5M multi-hop QA examples. Demonstrates predictable power-law scaling and steeper OOD generalization exponents than LoRA or full fine-tuning.
- **[arXiv 2025]** **PropMEND: Hypernetworks for Knowledge Propagation in LLMs** [[Paper](https://arxiv.org/abs/2506.08920)] [[Code](https://github.com/leo-liuzy/propmend)]
  - *Authors:* Zeyu Leo Liu, Greg Durrett, Eunsol Choi · *Benchmarks:* RippleEdit, Controlled RippleEdit
  - *Key Mechanism / Focus:* Hypernetwork meta-learning to transform LM gradients for multi-hop knowledge propagation
  - *Details:* Extends MEND's meta-objective in PropMEND so a hypernetwork transforms language-modeling gradients to propagate edited facts to multi-hop questions. Achieves nearly 2x accuracy on RippleEdit multi-hop questions with unstated answers, and introduces Controlled RippleEdit to expose generalization drops on unseen entity-relation pairs.
- **[EACL 2023]** **SLAG** — *Methods for Measuring, Updating, and Visualizing Factual Beliefs in Language Models* [[Paper](https://aclanthology.org/2023.eacl-main.199/)] [[Code](https://github.com/peterbhase/SLAG-Belief-Updating)]
  - *Authors:* Peter Hase, Mona Diab, Asli Celikyilmaz, et al. · *Benchmarks:* Leap-Of-Thought, BeliefBank · *Models:* RoBERTa, T5 · *Tags:* `logical-rules`, `lifelong`
  - *Key Mechanism / Focus:* Meta-learned sequential weight updating (SLAG) with belief-graph dependency visualization
  - *Details:* An early foundational study formalizing model beliefs via belief graphs that track functional dependencies when editing one fact alters entailed beliefs, and proposing SLAG (Sequential, Local, and Generalizing updates) evaluated on Leap-Of-Thought and BeliefBank.

### 1.5 Parametric Knowledge Injection & Continual Pre-Training for Propagation

*Studies and methods targeting broader parametric knowledge injection—distillation, synthetic entity-graph continued pre-training, reasoning-based injection, and decoupled MoE architectures—evaluated on multi-hop or inferential propagation (14 papers).*

- **[arXiv 2026]** **Decoupled MoE KI** — *Decoupled Mixture-of-Experts for Parametric Knowledge Injection* [[Paper](https://arxiv.org/abs/2606.14243)]
  - *Authors:* Baoqing Yue, Weihang Su, Qingyao Ai, et al. · *Tags:* `lifelong`, `conflict`
  - *Key Mechanism / Focus:* Decoupled MoE expert routing isolating injected parametric knowledge from base weights
  - *Details:* Decouples newly injected parametric knowledge into dedicated Mixture-of-Experts modules to bridge RAG's prompt-only limits and full post-training's catastrophic forgetting and knowledge conflicts, supporting integrated parametric reasoning over updated domain knowledge.
- **[arXiv 2026]** **LRSD** — *Towards Mechanistically Understanding Why Memorized Knowledge Fails to Generalize in Large Language Model Finetuning* [[Paper](https://arxiv.org/abs/2607.08393)] [[Code](https://github.com/stellaludai/Mem2Gen)]
  - *Authors:* Lu Dai, Ziyang Rao, Yili Wang, et al. · *Models:* Qwen · *Tags:* `mechanistic`, `circuit`
  - *Key Mechanism / Focus:* Self-patching diagnosis and late-to-middle layer representation self-distillation
  - *Details:* Diagnoses the Knowing-Using Gap in LLM knowledge-injection finetuning using all-layer-pair self-patching, attributing generalization failure to knowledge-circuit misalignment. Proposes layer-wise representation self-distillation (LRSD) from late storage layers to middle layers, nearly doubling multi-hop chaining accuracy on Qwen.
- **[arXiv 2026]** **Can a Language Model Learn Facts Continually in Its Weights?** [[Paper](https://arxiv.org/abs/2607.11020)]
  - *Authors:* Charles O'Neill, Max Kirkby, Jonathon Liu, et al. · *Models:* Qwen3-4B, Qwen3-8B · *Tags:* `lifelong`, `new-entities`, `counterfactual`
  - *Key Mechanism / Focus:* Iterative sequential weight writing with varied-example SFT and distillation
  - *Details:* Studies 20 sequential factual writes into Qwen3 weights via SFT and distillation, evaluating recall, paraphrase, application, composition with held knowledge, and counterfactual questions; varied-example training preserves 46% strict accuracy after 20 writes versus 1% for repeated statements.
- **[CSCWD 2026]** **KG-SAGE** — *Efficient Structured Knowledge Injection into LLMs for Precise Interpretation of Culturally Loaded Words* [[Paper](https://doi.org/10.1109/CSCWD68734.2026.11582415)]
  - *Authors:* Lei Lei, Wei Zhang, Hai-Jiang Liu, et al. · *Tags:* `knowledge-graph`
  - *Key Mechanism / Focus:* Multi-hop KG node sampling to generate structured knowledge-injection training corpora
  - *Details:* Addresses structural information loss when injecting domain knowledge graphs into LLMs. Introduces Cul-MFKG to fuse cultural knowledge and KG-SAGE, a node-sampling method generating training corpora enriched with multi-hop relational structures, improving cultural knowledge recall by 19.76% and generation accuracy by 11.74%.
- **[arXiv 2026]** **IAR** — *Inject, Align, Recover: Staged Post-Training for Retrieval-Free Document Knowledge Internalization* [[Paper](https://arxiv.org/abs/2608.20281)]
  - *Authors:* Qian Kou, Xiaofeng Shi, Xiaosong Qiu, et al. · *Models:* Llama, Phi, Qwen, SmolLM · *Tags:* `unstructured`
  - *Key Mechanism / Focus:* Three-stage corpus injection, QA alignment, and base-model merging
  - *Details:* Studies retrieval-free document knowledge internalization via Inject, Align, and Recover (IAR), a three-stage post-training framework separating corpus injection, answer-only QA alignment, and model merging. Achieves +3.6 percentage points domain QA accuracy and +12.1 points general performance over Vanilla SFT across Llama, Phi, Qwen, and SmolLM.
- **[NeurIPS 2026]** **PARALLELEVENTS / SYNAPSE** — *Parallel Universes for Temporal Evaluation and Knowledge Updating in LLMs* [[Paper](https://arxiv.org/abs/2609.00184)]
  - *Authors:* Jonathan Zheng, Zirui Shao, Alan Ritter, et al. · *Benchmarks:* PARALLELEVENTS, ParallelEvents · *Tags:* `temporal`, `event`, `knowledge-graph`, `new-entities`
  - *Key Mechanism / Focus:* Simulated future-event trajectory benchmark and synthetic-data instruction tuning for knowledge insertion
  - *Details:* Introduces PARALLELEVENTS, a simulation-based benchmark of coherent future event trajectories for contamination-free temporal knowledge updating, and SYNAPSE, an instruction-tuning framework using model-generated data to integrate new knowledge into model parameters. SYNAPSE improves QA accuracy by 14.23 points over prior methods.
- **[arXiv 2026]** **SPA: A Simple but Tough-to-Beat Baseline for Knowledge Injection** [[Paper](https://arxiv.org/abs/2603.22213)] [[Code](https://github.com/Tangkexian/SPA)]
  - *Authors:* Kexian Tang, Jianing Wang, Shaowen Wang, et al.
  - *Key Mechanism / Focus:* Prompt-engineered large-scale synthetic data augmentation for knowledge injection
  - *Details:* Proposes SPA (Scaling Prompt-engineered Augmentation), a simple baseline using carefully designed prompts to generate large-scale synthetic data for domain knowledge injection. Systematic comparisons show SPA outperforms RL-based and multi-stage prompting baselines, whose advantages suffer from diversity collapse at scale or vanish after prompt tuning.
- **[ACL 2025]** **Memorizing is Not Enough: Deep Knowledge Injection Through Reasoning** [[Paper](https://arxiv.org/abs/2504.00472)]
  - *Authors:* Ruoxi Xu, Yunjie Ji, Boxi Cao, et al. · *Tags:* `new-entities`
  - *Key Mechanism / Focus:* Four-tier reasoning-based parametric knowledge injection framework
  - *Details:* Proposes a four-tier knowledge injection framework moving beyond superficial memorization to deep reasoning integration, showing that training LLMs on reasoning trajectories over new knowledge dramatically improves compositional and multi-step inference from updated parameters.
- **[IEEE Access 2025]** **KGPC** — *Knowledge Graph as Pre-Training Corpus for Structural Reasoning via Multi-Hop Linearization* [[Paper](https://doi.org/10.1109/ACCESS.2024.3523579)]
  - *Authors:* Wooyoung Kim, Haemin Jung, Wooju Kim · *Tags:* `knowledge-graph`
  - *Key Mechanism / Focus:* Multi-hop KG triple path linearization for structured pre-training
  - *Details:* Proposes Knowledge Graph as Pre-training Corpus (KGPC), which linearizes linked multi-hop KG triple paths into text for pre-training rather than isolated triples. Preserves relational structure during knowledge injection, improving structural reasoning and reducing error propagation on multi-hop QA benchmarks.
- **[arXiv 2025]** **Knowledge-Instruct: Effective Continual Pre-training from Limited Data using Instructions** [[Paper](https://arxiv.org/abs/2504.05571)] [[Code](https://github.com/meniData1/knowledge-instruct)]
  - *Authors:* Oded Ovadia, Meni Brief, Rachel Lemberg, et al. · *Benchmarks:* Companies · *Tags:* `new-entities`
  - *Key Mechanism / Focus:* Information-dense synthetic instruction tuning for low-data knowledge injection
  - *Details:* Addresses catastrophic forgetting and low-data inefficiency in continual pre-training via Knowledge-Instruct, injecting new knowledge from limited corpora through information-dense synthetic instruction-tuning. Improves factual memorization and complex multi-hop reasoning while preserving instruction-following, evaluated across benchmarks including a new Companies dataset.
- **[NeurIPS 2025]** **SEAL** — *Self-Adapting Language Models* [[Paper](https://arxiv.org/abs/2506.10943)]
  - *Authors:* Adam Zweiger, Jyothish Pari, Han Guo, et al. · *Benchmarks:* SQuAD · *Models:* Qwen2.5-7B · *Tags:* `new-entities`
  - *Key Mechanism / Focus:* Outer-loop RL training LLMs to generate synthetic self-edit fine-tuning data and gradient updates
  - *Details:* Trains LLMs via reinforcement learning to generate their own synthetic fine-tuning passages and gradient-update directives ('self-edits') rewarded by downstream post-update QA accuracy on newly incorporated knowledge.
- **[ICLR 2025]** **EntiGraph** — *Synthetic continued pretraining* [[Paper](https://arxiv.org/abs/2409.07431)] [[Code](https://github.com/ZitongYang/Synthetic_Continued_Pretraining)]
  - *Authors:* Zitong Yang, Neil Band, Shuang-Ping Li, et al. · *Tags:* `unstructured`
  - *Key Mechanism / Focus:* Entity-graph synthetic data augmentation for continued pretraining knowledge propagation
  - *Details:* Addresses data-inefficient knowledge acquisition during continued pretraining on small domain corpora by proposing synthetic continued pretraining with EntiGraph, which extracts salient entities and generates diverse text linking them. Improves closed-book QA and instruction following and compounds with RAG at inference time.
- **[CoNLL 2024]** **Information Association for Language Model Updating by Mitigating LM-Logical Discrepancy** [[Paper](https://arxiv.org/abs/2305.18582)]
  - *Authors:* Pengfei Yu, Heng Ji · *Benchmarks:* Natural Questions · *Tags:* `unstructured`, `logical-rules`, `real-world`
  - *Key Mechanism / Focus:* Self-prompting QA generation and associative distillation to bridge LM-logical discrepancy
  - *Details:* Identifies the LM-logical discrepancy between language modeling and logical probabilities as a bottleneck for generalizing updates from unstructured corpora. Proposes self-prompting QA generation and associative distillation with a 2.3%-token replay buffer, improving factual consistency by up to 0.16 on 2023 news and Natural Questions.
- **[NeurIPS 2023]** **Propagating Knowledge Updates to LMs Through Distillation** [[Paper](https://arxiv.org/abs/2306.09306)] [[Code](https://github.com/shankarp8/knowledge_distillation)]
  - *Authors:* Shankar Padmanabhan, Yasumasa Onoe, Michael J. Q. Zhang, et al. · *Tags:* `new-entities`
  - *Key Mechanism / Focus:* Entity-definition context distillation over generated continuation transfer sets
  - *Details:* Proposes a two-stage context distillation method to inject and propagate entity knowledge into LM weights: generating entity-conditioned continuations as a transfer set, then training the unconditioned student to match the conditioned teacher distribution. Outperforms fine-tuning and gradient-based editors without harming unrelated contexts for up to 150 entities.

### 1.6 Foundational Single-Hop Parametric Backbones (Quick Reference)

*Canonical parametric editing backbones routinely evaluated as baselines on MQuAKE/RippleEdits and directly extended by multi-hop editors above (4 papers).*

- **[ICLR 2025 (Oral)]** **AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models** [[Paper](https://arxiv.org/abs/2410.02355)] [[Code](https://github.com/jianghoucheng/AlphaEdit)]
  - *Authors:* Junfeng Fang, Houcheng Jiang, Kun Wang, et al. · *Benchmarks:* CounterFact, zsRE, MQuAKE (App. C.7) · *Models:* GPT-2-XL, GPT-J-6B, Llama-3-8B · *Tags:* `lifelong`
  - *Key Mechanism / Focus:* Null-space projection of locate-then-edit perturbations onto preserved knowledge subspaces
  - *Details:* Projects locate-then-edit weight perturbations onto the null space of preserved knowledge key matrices so sequential edits keep untargeted representations invariant; evaluates MQuAKE in Appendix C.7 and serves as the standard parametric backbone for newer multi-hop editors.
- **[ICLR 2023]** **MEMIT** — *Mass-Editing Memory in a Transformer* [[Paper](https://arxiv.org/abs/2210.07229)] [[Code](https://github.com/kmeng01/memit)]
  - *Authors:* Kevin Meng, Arnab Sen Sharma, Alex Andonian, et al. · *Benchmarks:* CounterFact, zsRE · *Models:* GPT-J-6B, GPT-NeoX-20B · *Tags:* `lifelong`
  - *Key Mechanism / Focus:* Multi-layer distributed closed-form least-squares MLP weight updates for thousands of facts
  - *Details:* Generalizes ROME to distribute batch updates for thousands of factual associations across multiple critical MLP layers—the primary parametric batch-editing backbone extended by GLAME, ChainEdit, MAKE, KGMET, and IFMET.
- **[ICLR 2022]** **MEND** — *Fast Model Editing at Scale* [[Paper](https://arxiv.org/abs/2110.11309)] [[Code](https://github.com/eric-mitchell/mend)]
  - *Authors:* Eric Mitchell, Charles Lin, Antoine Bosselut, et al. · *Benchmarks:* zsRE, FEVER, WikiText · *Models:* T5, GPT-2, BART
  - *Key Mechanism / Focus:* Low-rank gradient-transforming hypernetwork for fast single-step weight edits
  - *Details:* Trains auxiliary hypernetworks to transform fine-tuning gradients into localized weight updates—the hypernetwork baseline directly extended for multi-hop propagation by PropMEND.
- **[NeurIPS 2022]** **ROME** — *Locating and Editing Factual Associations in GPT* [[Paper](https://arxiv.org/abs/2202.05262)] [[Code](https://github.com/kmeng01/rome)]
  - *Authors:* Kevin Meng, David Bau, Alex Andonian, et al. · *Benchmarks:* CounterFact, zsRE · *Models:* GPT-2-XL, GPT-J-6B · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Causal tracing + rank-one closed-form update to middle-layer MLP weights
  - *Details:* Introduces causal tracing and Rank-One Model Editing (ROME) treating middle-layer MLP weights as key-value memories—the canonical single-hop parametric baseline whose multi-hop limitations motivated MQuAKE, IFMET, KELE, ACE, and CaKE.

---

## 2. Mechanistic, Empirical & Theoretical Analyses

### 2.1 Core Mechanistic & Theoretical Studies of Multi-Hop & Ripple Failures

*Diagnostic, mechanistic, and theoretical papers dissecting why parametric edits fail to propagate—covering hidden-layer mismatch, gradient similarity, representational entanglement, editing overfit, factual shortcuts, incomplete erasure, representation shattering, and linear propagation limits (25 papers).*

- **[arXiv 2026]** **Atoms, Not Knowledge: What Production-Scale Addressed-Memory Writes Deposit** [[Paper](https://arxiv.org/abs/2610.25317)]
  - *Authors:* Wei Gao, Cheng Tian, Duan Yang, et al. · *Models:* Qwen3.8-Flash-Next-FP8, DeepSeek-V4.1-Flash · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Production-scale audit and coverage-synergy-distortion protocol for addressed conditional memory
  - *Details:* Audits hash-addressed conditional memory writes from 124M-7B beds up to Qwen3.8-Flash-Next-FP8 and DeepSeek-V4.1-Flash. Two-hop composition matches independent single-hop baselines (26% vs 25%) with a 28-pp in-context gap, showing writes act as isolated atoms rather than composable knowledge, motivating a coverage-synergy-distortion protocol.
- **[ICLR 2026]** **Bilinear representation mitigates reversal curse and enables consistent model editing** [[Paper](https://arxiv.org/abs/2509.21993)] [[Code](https://github.com/kdkyum/bilinear-reversal-curse)]
  - *Authors:* Dong-Kyum Kim, Minsung Kim, Jea Kwon, et al. · *Tags:* `mechanistic`, `reversal`, `knowledge-graph`
  - *Key Mechanism / Focus:* Emergent bilinear relational geometry enabling reverse inference and consistent edit propagation
  - *Details:* This study shows the reversal curse and inconsistent edit propagation stem from internal representation geometry. Training from scratch on synthetic relational knowledge graphs induces a bilinear relational structure in hidden representations, enabling unseen reverse inference and consistent propagation of single-fact edits to reverse and logically dependent relations.
- **[Findings of ACL 2026]** **CLaRE-ty Amid Chaos: Quantifying Representational Entanglement to Predict Ripple Effects in LLM Editing** [[Paper](https://arxiv.org/abs/2603.19297)] [[Code](https://github.com/manitbaser/CLaRE)]
  - *Authors:* Manit Baser, Alperen Yildiz, Dinil Mon Divakaran, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Single-layer forward-activation representational entanglement graphs for ripple-effect prediction
  - *Details:* Proposes CLaRE, a gradient-free method using single-layer forward activations to quantify fact entanglement and build entanglement graphs across 11,427 facts for predicting knowledge-editing ripple effects. Achieves a 62.2% average Spearman correlation gain over baselines while running 2.7x faster with 2.85x less GPU memory.
- **[arXiv 2026]** **LPA Analysis** — *Dynamics Reveals Structure: Challenging the Linear Propagation Assumption* [[Paper](https://arxiv.org/abs/2601.21601)]
  - *Authors:* Hoyeon Chang, Bálint Mucsányi, Seong Joon Oh · *Tags:* `mechanistic`, `logical-rules`, `reversal`
  - *Key Mechanism / Focus:* Relation-algebraic impossibility proof for linear propagation under composition and negation
  - *Details:* Theoretically analyzes the Linear Propagation Assumption for first-order parameter updates using relation algebra (negation, converse, composition). Proves composition reduces to bilinear conjunction, which is incompatible with negation and forces feature collapse, explaining shared structural failures in knowledge editing, reversal curse, and multi-hop reasoning.
- **[NeurIPS 2026]** **Exposing the Illusion of Erasure in Knowledge Editing for LLMs** [[Paper](https://arxiv.org/abs/2606.23276)] [[Code](https://github.com/FloofCat/fragile-edits)]
  - *Authors:* Advik Raj Basani, Anshuman Chhabra · *Tags:* `erasure`, `mechanistic`
  - *Key Mechanism / Focus:* Adversarial elicitation and loss-landscape analysis of low-rank KE suppression
  - *Details:* Reveals that low-rank parametric edits suppress and redistribute rather than erase pre-edit facts within narrow anisotropic loss regions, explaining why indirect and multi-hop queries recover legacy knowledge across model architectures.
- **[arXiv 2026]** **Fine-Tuning vs. RAG for Multi-Hop Question Answering with Novel Knowledge** [[Paper](https://arxiv.org/abs/2601.07054)]
  - *Authors:* Zhuoyi Yang, Yurun Song, Iftekhar Ahmed, et al. · *Benchmarks:* QASC · *Tags:* `temporal`, `real-world`
  - *Key Mechanism / Focus:* Empirical comparison of CPT, SFT, and RAG on post-cutoff multi-hop QA
  - *Details:* Systematically compares continual pretraining (CPT), supervised fine-tuning (SFT), and RAG for multi-hop QA across three 7B LLMs on QASC and a new 10,000+ post-cutoff 2024 Wikipedia multi-hop dataset. Finds CPT yields minimal gains, RAG consistently improves temporal multi-hop QA, and SFT achieves the highest overall accuracy.
- **[arXiv 2026]** **Generalizable Model Editing Could Be More Than Direct Generalization** [[Paper](https://arxiv.org/abs/2610.15707)]
  - *Authors:* Xiaotian Ye, Chunyao Yang, Xiaohan Wang, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Theoretical and empirical analysis contrasting direct vs. compositional editing generalization
  - *Details:* Re-examines why model editing fails direct generalization, identifying theoretical identifiability limits and optimization-driven bias overrides. Shows that modern LLMs in interactive chatbot-user settings exhibit widespread compositional generalization even under classical editors, arguing for a shift from direct input-output generalization to compositional generalization.
- **[arXiv 2026]** **Knowledge Interaction in Hypernetwork-based Continual Learning: Conflict and Composition** [[Paper](https://arxiv.org/abs/2610.15677)] [[Code](https://github.com/missswiftie/Knowledge-Interaction-in-CL)]
  - *Authors:* Jiaqi Zheng, Yi Hu, Yadong Mu, et al. · *Tags:* `conflict`, `lifelong`, `mechanistic`
  - *Key Mechanism / Focus:* Orthogonal representation-perturbation analysis and steering across base, adapter, and context
  - *Details:* Studies interactions among base-model weights, hypernetwork-generated adapters, and input context under conflict and multi-hop reasoning. Shows models follow context under conflict and perturbations lie orthogonal to clean states, enabling steering vectors, while multi-hop composition fails across sources due to hypernetwork-base-context interference.
- **[ICLR 2026]** **KnowledgeSmith: Uncovering Knowledge Updating in LLMs with Model Editing and Unlearning** [[Paper](https://arxiv.org/abs/2510.02392)] [[Code](https://github.com/AIFrontierLab/KnowledgeSmith)]
  - *Authors:* Yinyi Luo, Zhexian Zhou, Hao Chen, et al. · *Tags:* `erasure`, `mechanistic`, `knowledge-graph`
  - *Key Mechanism / Focus:* Unified constrained-optimization formulation and multi-level graph intervention benchmark
  - *Details:* KnowledgeSmith unifies LLM knowledge editing and unlearning as constrained optimization and introduces an automatic dataset generator for structured interventions across multiple graph levels and data scales. Experiments reveal how update strategies govern knowledge propagation, plasticity scaling, and consistency, uncovering a consistency-capacity trade-off and divergence from human-like updating.
- **[arXiv 2026]** **Redundant Editing** — *On the Limitations of Rank-One Model Editing in Answering Multi-hop Questions* [[Paper](https://arxiv.org/abs/2601.04600)]
  - *Authors:* Zhiyuan He, Binghan Chen, Tianxiang Xiong, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Layer-depth failure analysis of ROME and multi-layer Redundant Editing
  - *Details:* Analyzes ROME across transformer layer depths on multi-hop QA, identifying three failure modes: hopping-too-late, generalization decay in deeper layers, and overfitting to edited hops. Proposes Redundant Editing across layers, boosting 2-hop accuracy by at least 15.5 percentage points (96% relative gain) with minor specificity and naturalness trade-offs.
- **[Findings of ACL 2026]** **One Mask to Rule Them All: On Hidden Facts after Editing and How to Find Them** [[Paper](https://arxiv.org/abs/2605.28839)] [[Code](https://github.com/holmov1/one-mask-ke)]
  - *Authors:* Ali Holmov, Paul Youssef, Nandi Schoots, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Shared binary weight mask revealing late-layer overattention edit suppression
  - *Details:* Investigates internal mechanisms of ROME and MEMIT by training a compact binary mask over edited MLP weights. The mask reverses >70% of test edits by eliminating late-layer overattention and drops editing success from 98% to 38%, showing edits suppress rather than overwrite facts—explaining poor propagation to related facts.
- **[arXiv 2026]** **EIC** — *One Token Flips the Verdict: Hypergraph Propagation and State Readout Dissociate in Selective Belief Revision* [[Paper](https://arxiv.org/abs/2612.03544)]
  - *Authors:* Yi-Lin Huang, Yi-Ning Sun, Hong-Ming Tan, et al. · *Benchmarks:* FLDx2-formal, EntailmentBank · *Models:* Qwen · *Tags:* `mechanistic`, `logical-rules`
  - *Key Mechanism / Focus:* Hypergraph evidence intervention and probing of propagation-readout dissociation
  - *Details:* Studies selective belief revision over formal entailment hypergraphs via Evidence-Intervention-Claim (EIC) in 8B LMs. Shows intermediate source updates improve multihop revision (+9.01 on FLDx2-formal, +34.34 on EntailmentBank), yet generated-label visibility causes severe propagation-readout dissociation (94.94% to 11.24% joint accuracy) recoverable via masking.
- **[arXiv 2026]** **FACTPROP / PopAnchor** — *Popular Knowledge Propagates More Errors in LLM Knowledge Updating* [[Paper](https://arxiv.org/abs/2609.08067)] [[Dataset/Model](https://huggingface.co/datasets/factprop/FACTPROP)]
  - *Authors:* Yu-Ji Zhang, Wei-Bing Wang, Cheng Qian, et al. · *Benchmarks:* FACTPROP · *Tags:* `knowledge-graph`, `lifelong`
  - *Key Mechanism / Focus:* Entity-linked fact graph analysis and popularity-based rehearsal anchoring
  - *Details:* Constructs FACTPROP, an entity-linked Wikipedia fact graph, to study collateral factual corruption during fine-tuning updates. Contrary to long-tail acquisition findings, facts on highly connected entities suffer greater corruption and propagate broader errors. Proposes PopAnchor, a lightweight rehearsal strategy anchoring popular facts to curb forgetting.
- **[arXiv 2026]** **Repeated Shared Access Enables Grokking, but Edit Propagation Depends on an Addressable Memory** [[Paper](https://arxiv.org/abs/2606.20737)]
  - *Authors:* Yanan Niu · *Tags:* `mechanistic`, `knowledge-graph`
  - *Key Mechanism / Focus:* 2x2 loop-recurrence vs shared-memory ablation dissociating grokking from 2-hop edit propagation
  - *Details:* Tests a 2x2 grid crossing loop recurrence with shared memory on synthetic KG QA, showing both routes enable OOD grokking, whereas 2-hop factual edit propagation succeeds only with addressable shared memory (0.71-0.96) and fails without it (0.00-0.30). Loop recurrence without addressable memory yields only weak partial propagation.
- **[ICML 2026]** **Revisiting Parameter-Based Knowledge Editing in Large Language Models: Theoretical Limits and Empirical Evidence** [[Paper](https://arxiv.org/abs/2606.00570)] [[Code](https://github.com/ECNU-Text-Computing/Revisiting-Parameter-Based-Knowledge-Editing)]
  - *Authors:* Wanying Ren, Xin Song, Futing Wang, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Dimensional Collapse Hypothesis analyzing fragile representation-space propagation and reasoning degradation
  - *Details:* Presents a theoretical analysis via the Dimensional Collapse Hypothesis showing how localized parameter edits propagate along fragile representation directions, causing global interference and reasoning collapse. Across varied knowledge complexities and edit counts, empirical evaluations show parameter-based editors consistently degrade core LLM capabilities while simple retrieval outperforms all parameter editors.
- **[arXiv 2026]** **Right Fact, Wrong Person: Tracing Shared-Source Retrieval Across Model Scales and Architectures** [[Paper](https://arxiv.org/abs/2612.01038)] [[Code](https://github.com/IKEJAY-code/Right-Fact-Wrong-Person)]
  - *Authors:* Yu-Jie Huang, Wen-Wu He, Zhuo-Xu Cui · *Models:* Qwen3, Gemma3, Qwen2.5, Qwen3.5 · *Tags:* `mechanistic`, `circuit`
  - *Key Mechanism / Focus:* Shared-source pointer attention circuit diagnosis, pointer blocking, and 3D query steering
  - *Details:* Shows across ten 4B–32B models that editing one of two entities sharing a prior fact causes 9/10 models to spill the edit onto the unchanged partner (99.1% order-dependent). Traces spillover to <0.9% of attention heads and repairs 96.4–100% zero-shot across six editing paradigms.
- **[arXiv 2025]** **Believe It or Not: How Deeply do LLMs Believe Implanted Facts?** [[Paper](https://arxiv.org/abs/2510.17941)] [[Code](https://github.com/safety-research/believe-it-or-not)]
  - *Authors:* Stewart Slocum, Julian Minder, Clément Dumas, et al. · *Tags:* `mechanistic`, `counterfactual`
  - *Key Mechanism / Focus:* Multi-step generalization, challenge robustness, and linear-probe belief-depth evaluation
  - *Details:* Proposes a belief-depth evaluation framework measuring multi-step generalization (e.g., Fermi estimates), robustness to challenge, and linear-probe representational similarity to genuine knowledge. Prompting and mechanistic editors fail to implant deep beliefs, whereas Synthetic Document Finetuning (SDF) often succeeds unless contradicting basic world knowledge.
- **[ICML 2025]** **Extractive Structures Learned in Pretraining Enable Generalization on Finetuned Facts** [[Paper](https://arxiv.org/abs/2412.04614)] [[Code](https://github.com/jiahai-feng/extractive-structures)]
  - *Authors:* Jia-Hai Feng, S. Russell, J. Steinhardt · *Models:* OLMo-7b, Llama 3-8b, Gemma 2-9b, Qwen 2-7b · *Tags:* `mechanistic`, `circuit`, `counterfactual`
  - *Key Mechanism / Focus:* Coordinating informative storage and extractive query circuits enabling fact-implication generalization
  - *Details:* Explains how LMs generalize to multi-hop implications of finetuned facts via extractive structures: informative components storing weight changes and upstream/downstream extractive components querying them. Predicts and confirms data-ordering effects in pretraining and counterfactual weight grafting across OLMo-7b, Llama 3-8b, Gemma 2-9b, and Qwen 2-7b.
- **[ICML 2025]** **Representation Shattering in Transformers: A Synthetic Study with Knowledge Editing** [[Paper](https://arxiv.org/abs/2410.17194)] [[Code](http://github.com/KentoNishi/KE-ICML-2025)]
  - *Authors:* Kento Nishi, Rahul Ramesh, Maya Okawa, et al. · *Models:* Llama, Mamba · *Tags:* `mechanistic`, `knowledge-graph`
  - *Key Mechanism / Focus:* Synthetic structured KG probing revealing KE-induced representation shattering
  - *Details:* Trains Transformers from scratch on a structured synthetic knowledge graph to study trickling effects of knowledge editing. Shows KE induces representation shattering that distorts non-targeted entities and degrades unseen relational inference and reasoning, corroborated on Llama and Mamba.
- **[ICLR 2025 (Spotlight)]** **EVOKE** — *Uncovering Overfitting in Large Language Model Editing* [[Paper](https://arxiv.org/abs/2410.07819)] [[Code](https://github.com/Acruxos/EVOKE)]
  - *Authors:* Mengqi Zhang, Xiaotian Ye, Qiang Liu, et al. · *Benchmarks:* EVOKE · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Multi-stage inference constraint mitigating editing overfit to targets
  - *Details:* Identifies Editing Overfit in LLM knowledge editing, where edited models assign disproportionately high probabilities to edit targets and fail on multi-hop reasoning. Introduces the EVOKE benchmark with fine-grained metrics and proposes Learn the Inference (LTI), a plug-and-play multi-stage inference constraint that restores knowledge recall.
- **[ACL 2024]** **MultiHopShortcuts** — *Investigating Multi-Hop Factual Shortcuts in Knowledge Editing of Large Language Models* [[Paper](https://arxiv.org/abs/2402.11900)] [[Code](https://github.com/Jometeorie/MultiHopShortcuts)]
  - *Authors:* Tianjie Ju, Yijin Chen, Xinwei Yuan, et al. · *Tags:* `mechanistic`, `erasure`
  - *Key Mechanism / Focus:* Knowledge-neuron shortcut attribution and shortcut-neuron erasure for multi-hop KE
  - *Details:* Investigates multi-hop factual shortcuts (direct co-occurrence links between initial and terminal entities) using Knowledge Neurons, showing shortcuts scale with pretraining co-occurrence and occur more under few-shot than CoT prompting. Finds shortcuts cause ~20% of multi-hop KE failures, which erasing shortcut neurons mitigates.
- **[NeurIPS 2024]** **Knowledge Circuits in Pretrained Transformers** [[Paper](https://arxiv.org/abs/2405.17969)] [[Code](https://github.com/zjunlp/KnowledgeCircuits)]
  - *Authors:* Yunzhi Yao, Ningyu Zhang, Zekun Xi, et al. · *Models:* GPT-2, TinyLLAMA · *Tags:* `mechanistic`, `circuit`, `reversal`
  - *Key Mechanism / Focus:* Computation-graph circuit discovery analyzing edit saturation and multi-hop reuse
  - *Details:* Maps computation-graph knowledge circuits (information, relation, mover heads, and MLPs) in GPT-2 and TinyLlama, and analyzes ROME and FT-M edits; reveals that edited facts dominantly saturate mover heads, causing multi-hop knowledge editing to fail and models to skip first-hop reasoning.
- **[ICLR 2024]** **Unveiling the Pitfalls of Knowledge Editing for Large Language Models** [[Paper](https://arxiv.org/abs/2310.02129)] [[Code](https://github.com/zjunlp/PitfallsKnowledgeEditing)]
  - *Authors:* Zhoubo Li, Ningyu Zhang, Yunzhi Yao, et al. · *Tags:* `conflict`
  - *Key Mechanism / Focus:* Diagnostic benchmarks and metrics exposing knowledge conflict and structural distortion
  - *Details:* Investigates unintended butterfly effects of parametric LLM knowledge editing using new benchmark datasets and evaluation metrics. Reveals two key pitfalls: Knowledge Conflict, where editing logically clashing facts amplifies model inconsistencies, and Knowledge Distortion, where parameter updates warp the LLM's innate knowledge structure.
- **[EMNLP 2024]** **GradSim** — *Why Does New Knowledge Create Messy Ripple Effects in LLMs?* [[Paper](https://arxiv.org/abs/2407.12828)] [[Code](https://github.com/JiaxinQin0814/Ripple_Effect_Analysis)]
  - *Authors:* Jiaxin Qin, Zixuan Zhang, Manling Li, et al. · *Tags:* `mechanistic`, `multilingual`
  - *Key Mechanism / Focus:* Gradient cosine similarity (GradSim) predicting ripple-effect propagation
  - *Details:* Investigates why knowledge editing produces messy ripple effects and identifies GradSim, the cosine similarity between gradients of the original fact and related knowledge. Shows strong positive correlation between GradSim and ripple-effect performance across LMs and editors, linking Negation, Over-Ripple, and Multi-Lingual failures to low GradSim.
- **[ACL 2023]** **Can LMs Learn New Entities from Descriptions? Challenges in Propagating Injected Knowledge** [[Paper](https://arxiv.org/abs/2305.01651)] [[Code](https://github.com/yasumasaonoe/entity_knowledge_propagation)]
  - *Authors:* Yasumasa Onoe, Michael J. Q. Zhang, Shankar Padmanabhan, et al. · *Benchmarks:* ECBD · *Tags:* `new-entities`, `real-world`
  - *Key Mechanism / Focus:* Controlled cloze inference evaluation of gradient-based knowledge updates
  - *Details:* Studies whether LMs propagate newly injected entity facts to downstream inferences using ECBD and a new template-based cloze benchmark. Shows gradient-based fine-tuning updates fail to propagate beyond lexical overlap, whereas prepending entity definitions in-context improves inference across all settings.

### 2.2 Latent Multi-Hop Reasoning & Compositionality Foundations

*Mechanistic interpretability papers studying how Transformers perform (or fail to perform) latent multi-hop factual recall and composition without Chain-of-Thought—providing the theoretical backbone for multi-hop parametric editing (14 papers).*

- **[arXiv 2026]** **A Spectral Theory of Compositional Learning** [[Paper](https://arxiv.org/abs/2609.33708)]
  - *Authors:* Hugo Rydel · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Spectral analysis of deep linear network training dynamics for compositional inference
  - *Details:* Develops a spectral theory of compositional learning dynamics in deep linear networks trained in structured synthetic environments. Explains when compositional inferences become identifiable, why composition fails despite premise mastery, and how adding a single linking fact can rapidly unlock previously unavailable multi-step inferences.
- **[NeurIPS 2026 (Interpretability as a Science)]** **Are Stated Reasoning Steps Causally Load-Bearing?** [[Paper](https://arxiv.org/abs/2609.27038)]
  - *Authors:* Abhiram Bhupatiraju, Rayan Nyaupane · *Models:* Qwen3-4B, Qwen3-1.7B · *Tags:* `mechanistic`, `counterfactual`
  - *Key Mechanism / Focus:* Counterfactual residual-stream patching at intermediate CoT token spans
  - *Details:* Uses counterfactual residual-stream activation patching on 2-6 hop synthetic lookup tasks to measure causal CoT faithfulness in Qwen3-4B and Qwen3-1.7B. Finds 76.9% of Qwen3-4B stated steps are causally load-bearing, whereas behavioral tests overestimate faithfulness by 11.4 percentage points and Qwen3-1.7B faithfulness collapses at deeper hops.
- **[ACL 2026]** **Is Grokking Worthwhile? Functional Analysis and Transferability of Generalization Circuits in Transformers** [[Paper](https://arxiv.org/abs/2601.09049)] [[Code](https://github.com/KaiyuHe998/IsGrokkingWorthwhile)]
  - *Authors:* Kaiyu He, Zhang Mian, Peilin Wu, et al. · *Tags:* `mechanistic`, `circuit`
  - *Key Mechanism / Focus:* Mechanistic analysis of grokked generalization circuits for two-hop composition
  - *Details:* Mechanistically studies Generalization Circuits in grokked transformers on two-hop compositional reasoning. Finds grokked and non-grokked models share identical in-distribution inference paths, grokking merely integrates memorized atomic facts into existing paths, and mature circuits transfer poorly when integrating new knowledge.
- **[EMNLP 2026]** **Layer-Order Inversion: Rethinking Latent Multi-Hop Reasoning in Large Language Models** [[Paper](https://arxiv.org/abs/2601.03542)] [[Code](https://github.com/laquabe/Layer-Order-Inversion)]
  - *Authors:* Xukai Liu, Ye Liu, Ji-Peng Zhang, et al. · *Benchmarks:* MQuAKE · *Models:* GPT-J-6B, Llama-3-8B · *Tags:* `mechanistic`, `circuit`
  - *Key Mechanism / Focus:* Patchscopes probing of layer-order inversion via probabilistic recall-and-extract
  - *Details:* Refutes the sequential hop-aligned circuit hypothesis by showing later-hop answers often decode earlier than bridge entities, termed layer-order inversion. Proposes a probabilistic recall-and-extract framework across shallow MLPs and deep attention layers to diagnose multi-hop failures despite intact single-hop facts.
- **[arXiv 2026]** **MicroLens: Read, Trace, and Rewire the Residual Stream with Two Lenses** [[Paper](https://arxiv.org/abs/2611.13322)] [[Code](https://github.com/Ni2002ka/residual_stream_vis)]
  - *Authors:* Nika Zahedi, Fangyi Zhu, Anna Wu · *Models:* Gemma-3-4B-it · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Dual logit-and-Jacobian lens residual-stream reading, tracing, and activation editing
  - *Details:* Presents MicroLens, an interactive residual-stream viewer combining logit and Jacobian lenses with tracing and live editing. On Gemma-3-4B-it two-hop trivia, intermediate entities appear at the first-hop token from layer 7, and swapping them redirects final answers 92-98% of the time.
- **[arXiv 2026]** **When do stored facts become available in looped transformers?** [[Paper](https://arxiv.org/abs/2611.28808)]
  - *Authors:* Fabio Valerio Massoli, Arnau Padrés Masdemont, Jordi Ros Giralt, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Depth-resolved tuned-lens probing and causal entity interventions in looped transformers
  - *Details:* Measures depth-resolved factual recall and multi-hop reasoning across recurrences in looped transformers. While final-loop supervision delays retrieval under heavier memorization, per-loop supervision exposes facts after loop one, and causal entity replacements redirect downstream bridges and final answers across multi-hop chains.
- **[ACL 2025]** **SOCRATES** — *Do Large Language Models Perform Latent Multi-Hop Reasoning without Exploiting Shortcuts?* [[Paper](https://arxiv.org/abs/2411.16679)] [[Code](https://github.com/google-deepmind/latent-multi-hop-reasoning)]
  - *Authors:* Sohee Yang, Nora Kassner, E. Gribovskaya, et al. · *Benchmarks:* SOCRATES · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Shortcut-free latent multi-hop reasoning benchmark and intermediate representation probing
  - *Details:* Introduces SOCRATES, a shortcut-free benchmark excluding entity co-occurrences during training, to evaluate latent multi-hop reasoning in LLMs. Finds up to 80% latent composability for country bridge entities versus only 5% for years, showing a large gap behind explicit CoT and tracing bridge representations.
- **[NeurIPS 2025]** **Generalization or Hallucination? Understanding Out-of-Context Reasoning in Transformers** [[Paper](https://arxiv.org/abs/2506.10887)]
  - *Authors:* Yixiao Huang, Hanlin Zhu, Tianyu Guo, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Nuclear-norm implicit bias analysis of out-of-context reasoning in factorized transformers
  - *Details:* Investigates why fine-tuning LLMs on new facts yields both implication generalization and hallucinations via out-of-context reasoning (OCR). Experiments across five LLMs and theoretical analysis of factorized attention-only transformers show gradient descent's minimum nuclear-norm bias induces both causal and spurious concept associations.
- **[NeurIPS 2025]** **How do Transformers Learn Implicit Reasoning?** [[Paper](https://arxiv.org/abs/2505.23653)] [[Code](https://github.com/Jiaran-Ye/ImplicitReasoning)]
  - *Authors:* Jia-Ran Ye, Zi-Jun Yao, Zhi-Dian Huang, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Cross-query semantic patching and cosine clustering lens for implicit multi-hop reasoning
  - *Details:* Studies how transformers acquire implicit multi-hop reasoning by training from scratch in a controlled symbolic setting. Identifies a three-stage trajectory (memorization, in-distribution, cross-distribution generalization) and uses semantic patching and cosine representational clustering to explain intermediate-entity reuse.
- **[ACL 2024]** **TwoHopFact** — *Do Large Language Models Latently Perform Multi-Hop Reasoning?* [[Paper](https://arxiv.org/abs/2402.16837)] [[Code](https://github.com/google-deepmind/latent-multi-hop-reasoning)]
  - *Authors:* Sohee Yang, E. Gribovskaya, Nora Kassner, et al. · *Benchmarks:* TwoHopFact · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Causal/mechanistic decomposition of latent bridge-entity recall and second-hop utilization
  - *Details:* Investigates whether LLMs latently execute two-hop reasoning without CoT by decomposing prompts into first-hop bridge-entity recall and second-hop attribute utilization on the new TwoHopFact dataset. Finds >80% pathway usage for certain relations and scaling for hop 1, but weaker, context-dependent second-hop and full traversal.
- **[EMNLP 2024]** **Hopping Too Late: Exploring the Limitations of Large Language Models on Multi-Hop Queries** [[Paper](https://arxiv.org/abs/2406.12775)] [[Code](https://github.com/edenbiran/HoppingTooLate)]
  - *Authors:* Eden Biran, Daniela Gottesman, Sohee Yang, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Layerwise latent hop tracing and back-patching hidden representations
  - *Details:* Analyzes how transformer LLMs internally compute latent two-hop queries, showing that bridge entities resolve in early layers before second-hop processing in later layers that may lack required knowledge. Proposes back-patching hidden states from later to earlier layers, recovering correct answers in up to 66% of failed cases.
- **[arXiv 2024]** **Two-Hop Curse** — *Lessons from Studying Two-Hop Latent Reasoning* [[Paper](https://arxiv.org/abs/2411.16353)]
  - *Authors:* Mikita Balesni, Tomasz Korbak, Owain Evans · *Models:* Llama-3-8B, GPT-4o · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Controlled synthetic A->B, B->C fine-tuning exposing chance-level latent composition without CoT
  - *Details:* Demonstrates the 'Two-Hop Curse': LLMs (Llama-3-8B, GPT-4o) fine-tuned on synthetic facts A->B and B->C in separate documents answer A->C with CoT but collapse to chance accuracy latently without CoT—a foundational constraint for parametric multi-hop editing.
- **[Findings of ACL 2024]** **CREME** — *Understanding and Patching Compositional Reasoning in LLMs* [[Paper](https://arxiv.org/abs/2402.14328)] [[Code](https://github.com/Zhaoyi-Li21/creme)]
  - *Authors:* Zhao-Yi Li, Gangwei Jiang, Hong Xie, et al. · *Tags:* `mechanistic`, `circuit`
  - *Key Mechanism / Focus:* Logit-lens localization of middle-layer MHSA modules plus targeted parameter patching
  - *Details:* Investigates compositional reasoning failures in LLMs via Logit Lens and hidden-state interventions, finding that implicit intermediate reasoning surfaces in middle layers and depends on multi-head self-attention (MHSA). Proposes CREME, a lightweight editing method that patches located MHSA modules to repair compositional reasoning errors.
- **[BlackboxNLP Workshop 2023]** **Memory Injections: Correcting Multi-Hop Reasoning Failures During Inference in Transformer-Based Language Models** [[Paper](https://arxiv.org/abs/2309.05605)] [[Code](https://github.com/msakarvadia/memory_injections)]
  - *Authors:* Mansi Sakarvadia, A. Ajith, Arham Khan, et al. · *Models:* GPT-2 · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Inference-time activation injection into critical attention heads
  - *Details:* Analyzes per-layer activations in GPT-2 on single- and multi-hop prompts and proposes inference-time memory injections into critical attention heads to supply missing intermediate information. Shows targeted attention-layer injections increase target next-token probability on multi-hop tasks by up to 424%.

### 2.3 Related Analyses (Cross-Lingual, Unlearning Ripple, Conflict & Evaluation Critiques)

*Additional analyses covering cross-lingual edit transfer bottlenecks, hidden facts after editing, privacy/unlearning ripple effects, knowledge conflict, and evaluation validity (30 papers).*

- **[arXiv 2026]** **Bookkeeping, Composition, or Unreachable Gold? Reading MemoryAgentBench's Conflict-Resolution Scores Against a Frozen Last-Write Resolver** [[Paper](https://arxiv.org/abs/2610.09193)]
  - *Authors:* Egor Pakhomov, E. Nijkamp · *Benchmarks:* MemoryAgentBench · *Tags:* `conflict`, `agent`, `lifelong`
  - *Key Mechanism / Focus:* Frozen last-write graph resolver separating reachability artifacts from reasoning failures
  - *Details:* Audits MemoryAgentBench's Conflict Resolution split using a deterministic last-write resolver, which solves 80.25% of items (74.5% held-out). Identifies 67 items—one-third of 262K multi-hop questions—with unreachable gold answers after overwrites, explaining sharp accuracy drops in long-context models and BM25 agents.
- **[arXiv 2026]** **Forgetting Is Not a Fix: Path Dependence in Sequential Engram Editing** [[Paper](https://arxiv.org/abs/2607.24805)] [[Code](https://github.com/FerdinandSchessl/engram-seq-note-companion)]
  - *Authors:* Ferdinand M. Schessl · *Benchmarks:* TOFU · *Tags:* `lifelong`, `erasure`
  - *Key Mechanism / Focus:* Empirical path-dependence and covariance-drift stress test of sequential engram erasure
  - *Details:* Tests AI Engram's commutative-manifold hypothesis under sequential editing across three model families. Shows zero-shot composition and sequential edits diverge by 61-71%, cut order impacts unrelated third concepts, layer-input covariances drift monotonically, and erased knowledge partially returns after subsequent unrelated cuts.
- **[WSDM 2026]** **Knowledge Homophily in Large Language Models** [[Paper](https://arxiv.org/abs/2509.23773)] [[Code](https://github.com/utkarshxsahu/kgc)]
  - *Authors:* Utkarsh Sahu, Zhisheng Qi, Mahantesh Halappanavar, et al. · *Tags:* `knowledge-graph`
  - *Key Mechanism / Focus:* Graph-based knowledge homophily analysis with GNN knowledgeability estimation
  - *Details:* This paper investigates how LLM factual knowledge is structured, discovering 'knowledge homophily': entities closer in a knowledge graph exhibit similar LLM knowledgeability. Leveraging this, a GNN estimator predicts triplet knowledgeability from neighborhood scores to prioritize active labeling for knowledge-injection fine-tuning and enhance multi-hop path retrieval.
- **[arXiv 2026]** **NMR-Type** — *Lifted State Hypothesis in Large Language Models* [[Paper](https://arxiv.org/abs/2607.19360)]
  - *Authors:* Bumjin Park, Jaesik Choi · *Benchmarks:* NMR-Type · *Tags:* `mechanistic`, `conflict`, `logical-rules`
  - *Key Mechanism / Focus:* Lifted-state formalization of generalization vs. localized non-monotonic revision failures
  - *Details:* Formalizes the Lifted State Hypothesis, explaining how shared latent states enable type-level generalization yet hinder non-monotonic revision. On the new NMR-Type dataset, full fine-tuning, LoRA, and in-context learning generalize a broad modulo rule to a withheld subtype but fail to localize later conflicting revisions.
- **[arXiv 2026]** **Misinformation Without Triggers: From Factual Answers to Downstream Decisions** [[Paper](https://arxiv.org/abs/2610.02886)]
  - *Authors:* Lin Tian, Marian-Andrei Rizoiu · *Tags:* `unstructured`, `real-world`
  - *Key Mechanism / Focus:* Decision-probe audit gap analysis under untriggered training misinformation and correction
  - *Details:* Audits how untriggered false training documents affect factual probes versus downstream decisions in eight LMs. Direct injected-choice rates reach 95.8–100% while game decisions shift 1.7–14.4 pp, and truthful correction restores facts without fixing downstream decisions.
- **[NeurIPS 2026]** **On the Geometric Bottlenecks of Cross-Lingual Knowledge Editing** [[Paper](https://arxiv.org/abs/2611.10646)] [[Code](https://github.com/C-anwoy/cross-lingual-edit-geometry)]
  - *Authors:* Aastha A K Verma, Anwoy Chatterjee, Sparsh Jain, et al. · *Tags:* `multilingual`, `mechanistic`
  - *Key Mechanism / Focus:* Closed-form geometric decomposition of cross-lingual edit propagation and contrastive realignment
  - *Details:* Decomposes cross-lingual propagation failures of ROME, MEMIT, and AlphaEdit into key-space propagation, parallel residual mismatch, and orthogonal residual mismatch. Finds orthogonal residual mismatch dominates and source-only correction hits a residual-prediction barrier; targeted contrastive alignment improves key-space propagation while leaving value-space mismatch.
- **[KnowFM @ ACL 2026]** **Overcoming the Impedance Mismatch: A Theoretical Roadmap for Fusing Foundation Models and Knowledge Graphs** [[Paper](https://arxiv.org/abs/2606.15656)]
  - *Authors:* Sahil Rajesh Dhayalkar · *Tags:* `knowledge-graph`, `logical-rules`
  - *Key Mechanism / Focus:* Theoretical analysis of FM-KG fusion via orthogonal subspace editing
  - *Details:* Formalizes the 'Impedance Mismatch' between continuous foundation models and discrete knowledge graphs, showing prompt injection and continuous alignment break logical motifs needed for multi-hop reasoning (Lexical Bottleneck, Topological Collapse). Proposes a theoretical roadmap combining Structured Residual Streams, Vector Symbolic Architectures, and Orthogonal Subspace Editing.
- **[Findings of EMNLP 2026]** **PrivUn: Unveiling Latent Ripple Effects and Shallow Forgetting in Privacy Unlearning** [[Paper](https://arxiv.org/abs/2604.22076)]
  - *Authors:* Xiaoyi Chen, H. Wang, Si-Yuan Tang, et al. · *Benchmarks:* PrivUn · *Tags:* `erasure`, `mechanistic`
  - *Key Mechanism / Focus:* Three-tier unlearning audit and multi-layer representational erasure constraints
  - *Details:* Proposes PrivUn to evaluate LLM privacy unlearning robustness across retrieval, in-context recovery, and fine-tuning restoration attacks. Reveals that unlearning propagates via latent gradient-driven ripple effects rather than semantic relations and suffers from shallow forgetting, motivating gradient-similarity core-set selection and multi-layer representational constraints.
- **[arXiv 2026]** **J-Lens** — *Residual Streams Read, Recurrent States Remember: Jacobian Lens on Mamba Models* [[Paper](https://arxiv.org/abs/2609.32102)]
  - *Authors:* Wenlong Wang, Fergal Reid · *Models:* Mamba, Mamba-2, Qwen3.6-27B · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Joint Jacobian lens readout and sign-guarded recurrent state steering
  - *Details:* Extends the Jacobian lens to Mamba recurrent states, showing joint state-plus-residual readouts recover unwritten intermediate concepts across six task families. Introduces sign-guarded steering to edit recurrent states alone, shifting answers on two-hop and flexible-generalisation prompts more reliably than coordinate exchange across Mamba models and Qwen3.6-27B.
- **[arXiv 2026]** **TaxoSAE: Rethinking Sparse Autoencoders through Taxonomic Logic** [[Paper](https://arxiv.org/abs/2610.31894)] [[Code](https://github.com/xinnyuguo/taxo-sae)]
  - *Authors:* Xin-Yu Guo, Minglai Yang, C. Morrison, et al. · *Tags:* `logical-rules`, `mechanistic`
  - *Key Mechanism / Focus:* Hierarchical SAE stack trained with taxonomic hypernym-hyponym alignment loss
  - *Details:* Proposes TaxoSAE, a taxonomy-aligned stack of Sparse Autoencoders over is-a relations that enforces hypernym activation for hyponyms, improving unseen hypernym readout (+37.9 points) and scoped concept swap control (+25.5 points) while preserving unrelated concepts (91-100% accuracy).
- **[arXiv 2026]** **The Future of Facts: Tracing the Factual Generation-Verification Gap** [[Paper](https://arxiv.org/abs/2605.27564)] [[Code](https://github.com/anjasurina/factgap)]
  - *Authors:* Tim R. Davidson, A. Surina, Caglar Gulcehre · *Tags:* `lifelong`, `conflict`, `mechanistic`
  - *Key Mechanism / Focus:* Training-phase analysis of factual generation-verification gap and post-update multi-verse states
  - *Details:* Traces factual generation and verification across acquisition, continual learning, and updating in four model families. Shows verification is learned earlier and resists forgetting better than generation, while factual updates leave models in a multi-verse state that verifies both old and new answers as correct.
- **[arXiv 2026]** **EC-Bench** — *Uncovering Entity Identity Confusion in Multimodal Knowledge Editing* [[Paper](https://arxiv.org/abs/2605.06096)]
  - *Authors:* Shu Wu, Xiaotian Ye, Xinyu Mou, et al. · *Benchmarks:* EC-Bench · *Tags:* `multimodal`, `mechanistic`
  - *Key Mechanism / Focus:* Diagnostic benchmark (EC-Bench) probing image-entity vs. entity-entity editing shortcuts
  - *Details:* Identifies Entity Identity Confusion (EIC) in multimodal knowledge editing, where text-only queries about the original entity return new-entity information. Introduces EC-Bench to probe image-entity vs. entity-entity bindings, showing overfitting to entity-entity shortcuts causes EIC and constraining edits to image-entity processing mitigates it.
- **[Findings of ACL 2026]** **Biography-Reasoning** — *Understanding New-Knowledge-Induced Factual Hallucinations in LLMs: Analysis and Interpretation* [[Paper](https://arxiv.org/abs/2511.02626)]
  - *Authors:* Renfei Dang, Peng Hu, Zhejian Lai, et al. · *Benchmarks:* Biography-Reasoning · *Tags:* `mechanistic`, `new-entities`
  - *Key Mechanism / Focus:* Attention interpretability of fine-tuning-induced hallucination propagation across tasks
  - *Details:* Constructs the controlled Biography-Reasoning dataset to analyze factual hallucinations induced by fine-tuning LLMs on new knowledge across QA and reasoning tasks. Finds that unfamiliar knowledge weakens attention to key entities and propagates hallucinations across lexically similar contexts, which reintroducing known knowledge during late training mitigates.
- **[NAACL 2025 (Industry)]** **ELFI/ELFO** — *Breaking Boundaries: Investigating the Effects of Model Editing on Cross-linguistic Performance* [[Paper](https://arxiv.org/abs/2406.11139)]
  - *Authors:* Somnath Banerjee, Avik Halder, Rajarshi Mandal, et al. · *Models:* Mistral, TowerInstruct, OpenHathi, Tamil-Llama, Kan-Llama · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Cross-lingual KE stress-testing via ELFI and ELFO evaluation
  - *Details:* Examines knowledge editing across eight languages on Mistral, TowerInstruct, OpenHathi, Tamil-Llama, and Kan-Llama. Using ELFI and ELFO cross-lingual evaluation strategies, it uncovers significant cross-lingual consistency discrepancies between standard and merged edited models.
- **[ICML 2025 Workshop on Scaling up Intervention Models]** **Can LLMs Reconcile Knowledge Conflicts in Counterfactual Reasoning** [[Paper](https://arxiv.org/abs/2506.15732)]
  - *Authors:* Khurram Yamin, Gaurav Ghosal, Bryan Wilder · *Tags:* `conflict`, `counterfactual`
  - *Key Mechanism / Focus:* Empirical analysis of parametric-contextual conflicts in counterfactual multi-hop reasoning
  - *Details:* Investigates whether LLMs integrate in-context counterfactuals with parametric knowledge on synthetic and real multi-hop reasoning tasks. Shows LLMs often revert exclusively to parametric memory, and post-hoc finetuning for counterfactual reasoning degrades stored parametric knowledge.
- **[NAACL 2025]** **Great Memory, Shallow Reasoning: Limits of kNN-LMs** [[Paper](https://arxiv.org/abs/2408.11815)] [[Code](https://github.com/GSYfate/knnlm-limits)]
  - *Authors:* Shangyi Geng, Wenting Zhao, Alexander M Rush
  - *Key Mechanism / Focus:* Empirical and oracle-retrieval analysis of kNN-LMs on multi-hop reasoning
  - *Details:* Evaluates kNN-LMs—often proposed to patch outdated parametric models via higher-quality datastores—across memory-intensive and multi-hop reasoning tasks. Finds that while kNN-LMs excel at pattern-based recall, they fail to integrate multiple retrieved facts for multi-hop reasoning even under oracle retrieval.
- **[Findings of ACL 2025]** **How Do LLMs Acquire New Knowledge? A Knowledge Circuits Perspective on Continual Pre-Training** [[Paper](https://arxiv.org/abs/2502.11196)] [[Code](https://github.com/zjunlp/DynamicKnowledgeCircuits)]
  - *Authors:* Yixin Ou, Yunzhi Yao, Ningyu Zhang, et al. · *Tags:* `mechanistic`, `circuit`
  - *Key Mechanism / Focus:* Knowledge circuit subgraph analysis of new knowledge acquisition during CPT
  - *Details:* Analyzes how LLMs acquire new knowledge during continual pre-training via knowledge circuit evolution. Finds acquisition depends on relevance to pre-existing knowledge and circuits transition from formation to optimization in a deep-to-shallow pattern.
- **[ICLR 2025]** **Is Factuality Decoding a Free Lunch for LLMs? Evaluation on Knowledge Editing Benchmark** [[Paper](https://arxiv.org/abs/2404.00216)]
  - *Authors:* Bao-Long Bi, Sheng-Hua Liu, Yi-Wei Wang, et al. · *Benchmarks:* MQuAKE · *Models:* LLaMA-2-7B, LLaMA-2-13B · *Tags:* `conflict`, `mechanistic`
  - *Key Mechanism / Focus:* Empirical and logit/hidden-state analysis of factuality decoding hurting KE
  - *Details:* Evaluates factuality decoding/enhancement methods (CD, ITI, DoLa, ICD) on context-faithfulness and multi-hop knowledge editing (MQuAKE with ICE and MeLLo). Shows boosting parametric factuality causes up to 81.3% (69.7% in revised version) drops on edited-fact QA as hidden states/logits amplify pre-trained memory over new context.
- **[arXiv 2025]** **Is Model Editing Built on Sand? Revealing Its Illusory Success and Fragile Foundation** [[Paper](https://arxiv.org/abs/2510.00625)]
  - *Authors:* Wei Liu, Haomei Xu, Bingqing Liu, et al.
  - *Key Mechanism / Focus:* Shortcut-exploitation critique via negation and negative-example KE probes
  - *Details:* Critiques minimal-modification model editing by showing apparent reliability stems from hidden surface shortcuts rather than semantic integration. Develops negative-example and negation evaluation suites, demonstrating that state-of-the-art parametric editors collapse even under simple negation queries.
- **[L2M2 Workshop @ ACL 2025]** **Towards a Principled Evaluation of Knowledge Editors** [[Paper](https://arxiv.org/abs/2507.05937)] [[Code](https://github.com/oneSebastian/model-editing)]
  - *Authors:* Sebastian Pohl, Max Ploner, Alan Akbik · *Benchmarks:* MQuAKE, RippleEdits
  - *Key Mechanism / Focus:* Metric, batch-size, and string-matching sensitivity audit of KE benchmarks
  - *Details:* Audits evaluation robustness and general capability side effects across knowledge editing benchmarks. Shows that metric choice, scoring protocol, and edit batch size alter editor rankings and general NLU performance, and manually reveals frequent false positives in string-matching evaluations used by recent datasets.
- **[arXiv 2025]** **When Disagreements Elicit Robustness: Investigating Self-Repair Capabilities under LLM Multi-Agent Disagreements** [[Paper](https://arxiv.org/abs/2502.15153)] [[Code](https://github.com/wbw625/MultiAgentRobustness)]
  - *Authors:* Tianjie Ju, Bowen Wang, Hao Fei, et al. · *Benchmarks:* MQuAKE-cf, CounterFact · *Tags:* `agent`, `counterfactual`
  - *Key Mechanism / Focus:* Multi-agent disagreement analysis via counterfactual context and parameter edits
  - *Details:* Investigates how multi-agent disagreements—including counterfactual knowledge edits injected into context or parameters—affect collaborative reasoning (CounterFact, MQuAKE-cf) versus programming (HumanEval, GAIA). Finds general heterogeneity helps, whereas task-critical edits severely degrade single-path reasoning because agents rarely bypass edited facts.
- **[arXiv 2024]** **Beneath the Surface of Consistency: Exploring Cross-lingual Knowledge Representation Sharing in LLMs** [[Paper](https://arxiv.org/abs/2408.10646)]
  - *Authors:* Maxim Ifergan, Leshem Choshen, Roee Aharoni, et al. · *Tags:* `multilingual`, `mechanistic`
  - *Key Mechanism / Focus:* KE-based probing of cross-lingual factual representation sharing
  - *Details:* Repurposes knowledge editing to measure whether factual knowledge shares representations across languages beyond surface answer consistency. Finds high consistency does not imply shared representations—especially across different scripts, where script similarity dominates—and estimates up to 150% accuracy gains from full sharing.
- **[CIKM 2024]** **Does Knowledge Localization Hold True? Surprising Differences Between Entity and Relation Perspectives in Language Models** [[Paper](https://arxiv.org/abs/2409.00617)]
  - *Authors:* Yifan Wei, Xiaoyan Yu, Yixuan Weng, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Causal tracing and KE probing of entity vs. relational storage
  - *Details:* Uses knowledge editing and causal analysis to contrast entity and relational knowledge storage in LLMs. Demonstrates that entity and relational edits within the same triplet cannot directly transfer to each other, and shows relational knowledge is significantly encoded in attention modules rather than solely MLPs.
- **[arXiv 2024]** **HierarchyData** — *How Well Can Knowledge Edit Methods Edit Perplexing Knowledge?* [[Paper](https://arxiv.org/abs/2406.17253)]
  - *Authors:* Huaizhi Ge, Frank Rudzicz, Zining Zhu · *Tags:* `conflict`
  - *Key Mechanism / Focus:* Controlled hyponym-hypernym conflict probing of single-hop knowledge editing
  - *Details:* Introduces perplexingness to measure how strongly new knowledge conflicts with an LLM's learned conceptual hierarchies, evaluated via 99 hyponym-hypernym pairs in HierarchyData. Across three models and four editors, higher perplexingness (especially abstract hypernym edits) strongly correlates with lower editing effectiveness.
- **[NeurIPS 2024]** **Should We Really Edit Language Models? On the Evaluation of Edited Language Models** [[Paper](https://arxiv.org/abs/2410.18785)] [[Code](https://github.com/lqinfdim/EditingEvaluation)]
  - *Authors:* Qi Li, Xiang Liu, Zhenheng Tang, et al.
  - *Key Mechanism / Focus:* Empirical evaluation of post-edit general capability and safety degradation
  - *Details:* Evaluates general abilities and safety of edited LLMs across multiple editors and models. Finds that existing editors preserve general capabilities only for a few dozen edits before disrupting intrinsic knowledge structures, larger or instruction-tuned models are more resistant, and safety alignment degrades substantially.
- **[NeurIPS 2024]** **VQA-Constraints** — *Understanding Information Storage and Transfer in Multi-modal Large Language Models* [[Paper](https://arxiv.org/abs/2406.04236)]
  - *Authors:* Samyadeep Basu, Martin Grayson, Cecily Morrison, et al. · *Benchmarks:* VQA-Constraints · *Models:* LLaVa, Phi-2 · *Tags:* `multimodal`, `mechanistic`
  - *Key Mechanism / Focus:* Multimodal causal tracing on constraint VQA with early-layer MultEdit
  - *Details:* Extends causal tracing to MLLMs on multi-constraint factual VQA using a new 9.7K-question testbed (VQA-Constraints) on LLaVa and multi-modal Phi-2. Finds MLLMs store facts in earlier MLP and attention layers than LLMs and route visual info via few visual tokens, validated with MultEdit.
- **[arXiv 2024]** **Understanding Language Model Circuits through Knowledge Editing** [[Paper](https://arxiv.org/abs/2406.17241)]
  - *Authors:* Huaizhi Ge, Frank Rudzicz, Zining Zhu · *Models:* GPT-2 · *Tags:* `mechanistic`, `circuit`
  - *Key Mechanism / Focus:* Knowledge editing interventions on GPT-2 interpretability circuits
  - *Details:* Runs systematic knowledge editing experiments on GPT-2 circuits to inspect how critical subnetworks respond to edits, how knowledge distributes across components, and circuit architecture. Contains no multi-hop, ripple-effect, or edit-propagation evaluation.
- **[EMNLP 2023]** **RankC** — *Cross-Lingual Consistency of Factual Knowledge in Multilingual Language Models* [[Paper](https://arxiv.org/abs/2310.10378)] [[Code](https://github.com/Betswish/Cross-Lingual-Consistency)]
  - *Authors:* Jirui Qi, Raquel Fernández, Arianna Bisazza · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Ranking-based cross-lingual consistency (RankC) analysis and edit transfer study
  - *Details:* Analyzes cross-lingual consistency (CLC) of factual knowledge in multilingual PLMs using a proposed Ranking-based Consistency (RankC) metric. Larger models improve probing accuracy but not CLC, and a model-editing case study shows facts inserted in English transfer only to languages with high RankC with English.
- **[EMNLP 2023]** **Dissecting Recall of Factual Associations in Auto-Regressive Language Models** [[Paper](https://arxiv.org/abs/2304.14767)]
  - *Authors:* Mor Geva, Jasmijn Bastings, Katja Filippova, et al. · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Attention-edge interventions revealing three-step MLP-to-head factual recall
  - *Details:* Investigates internal information flow during factual recall in autoregressive LMs using attention-edge interventions. Unveils a three-step mechanism: early MLPs enrich the last-subject representation, relation tokens propagate information to the prediction position, and attention heads query the enriched subject to extract attributes.
- **[NeurIPS 2023]** **Localization vs. Editing** — *Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models* [[Paper](https://arxiv.org/abs/2301.04213)] [[Code](https://github.com/google/belief-localization)]
  - *Authors:* Peter Hase, Mohit Bansal, Been Kim, et al. · *Benchmarks:* CounterFact, zsRE · *Models:* GPT-J-6B, GPT-2-XL · *Tags:* `mechanistic`
  - *Key Mechanism / Focus:* Causal tracing vs. layer-wise editing efficacy mismatch analysis
  - *Details:* Shows that causally tracing where a fact is stored does not predict which layer yields the best edit success—explaining why naive single-layer localization fails to capture the distributed pathways required for multi-hop recall.

---

## 3. Benchmarks & Evaluation Frameworks

### Flagship Benchmarks at a Glance

| Benchmark | Venue | Core Focus / Setting | Key Multi-Hop / Ripple Properties | Links |
| :--- | :--- | :--- | :--- | :--- |
| **MQuAKE** (`MQuAKE-CF` / `MQuAKE-T`) | EMNLP 2023 | Foundational counterfactual & temporal multi-hop KE | 2–4 hop questions; single & multi-edit chains; `CF-3k-v2` conflict fix | [Paper](https://arxiv.org/abs/2305.14795) · [Code](https://github.com/princeton-nlp/MQuAKE) |
| **RippleEdits** | TACL 2024 | Taxonomy of ripple effects (~5K edits) | Logical generalization, compositionality (I/II), subject aliasing, preservation, relation specificity | [Paper](https://arxiv.org/abs/2307.12976) · [Code](https://github.com/edenbiran/RippleEdits) |
| **MQuAKE-Remastered** | ICLR 2025 (Spotlight) | Audited & repaired MQuAKE | Fixes 33–76% corrupted MQuAKE instances/labels; introduces `GWalk` baseline | [Paper](https://openreview.net/forum?id=m9wG6ai2Xk) · [Code](https://github.com/henryzhongsc/MQuAKE-Remastered) |
| **Watch Your Step** | CIKM 2025 | Fine-grained hop-by-hop evaluation | Separates intermediate-hop reasoning fidelity from lucky final-answer guessing | [Paper](https://doi.org/10.1145/3746252.3760840) · [Code](https://github.com/KUNLP/multihop-edit-eval) |
| **EVOKE** | ICLR 2025 (Spotlight) | Editing overfit & multi-hop robustness | Measures over-favoring of edit targets across complex/multi-hop contexts | [Paper](https://arxiv.org/abs/2410.07819) · [Code](https://github.com/Acruxos/EVOKE) |
| **ReCoE** | Findings ACL 2024 | Reasoning-based counterfactual assessment | 6 reasoning schemes (comparison, counting, aggregation, commonsense, etc.) | [Paper](https://arxiv.org/abs/2401.17585) |
| **COMPKE** | Findings ACL 2025 | Complex logical & one-to-many QA | 11,924 complex questions testing logical intersections and one-to-many answers | [Paper](https://arxiv.org/abs/2506.00829) · [Code](https://github.com/kzjkzj666/CompKE) |
| **UniEdit** | NeurIPS 2025 (D&B) | Large-scale open-domain unified KE | 311K Wikidata samples; Neighborhood Multi-hop Chain Sampling (NMCS) for ripple/reversal | [Paper](https://arxiv.org/abs/2505.12345) · [Code](https://github.com/qizhou000/UniEdit) |
| **TRACK** | EACL 2026 | Limits of multi-step knowledge propagation | Evaluates multi-step propagation across realistic temporal/factual update chains | [Paper](https://arxiv.org/abs/2601.15495) |
| **ThinkEval (KnowGIC)** | TMLR 2026 | Thought-based leakage & consistency | Probes CoT traces for hidden legacy knowledge leakage and reasoning consistency | [Paper](https://arxiv.org/abs/2506.01386) |
| **EVEDIT** | EMNLP 2024 | Event-based deterministic propagation | Deduction anchors specifying exact deductive boundaries of real-world events | [Paper](https://arxiv.org/abs/2402.11324) · [Code](https://github.com/Lumos-Jiateng/EvEdit) |
| **ELKEN** | arXiv 2024 | Event-level knowledge editing | 1,515 event edits entailing multiple factual updates and future tendencies | [Paper](https://arxiv.org/abs/2402.13093) |
| **TEMPLE-MQA (TKEMQA)** | COLM 2024 | Temporal multi-hop KE | Temporally scoped multi-hop chains distinguishing historical vs. current truths | [Paper](https://arxiv.org/abs/2404.00492) |
| **MLaKE** | COLING 2025 | Multilingual multi-hop KE | 5,360 single-hop + 4,072 multi-hop questions across EN/ZH/JA/FR/DE | [Paper](https://arxiv.org/abs/2404.04990) |
| **CroLin-MQuAKE** | Findings EMNLP 2024 | Parallel cross-lingual multi-hop KE | Parallel multi-hop editing benchmark across 8 languages | [Paper](https://arxiv.org/abs/2407.10275) |
| **IndicRipple** | AACL-IJCNLP 2026 | Cross-lingual Indic ripple effects | 500+ edits across EN/HI/MR/TE/KN testing compositionality and aliasing | [Paper](https://aclanthology.org/2026.aacl-long.171) |
| **MMQAKE (Hybrid-DMKG)** | AAAI 2026 | Multimodal 2–5 hop KE | Text+image 2–5 hop reasoning chains with hop-wise accuracy & visual rephrasing | [Paper](https://arxiv.org/abs/2512.00881) |
| **CRAFT** | ACL 2026 | Dynamic real-world KE | Evolving benchmark with composite portability, alias portability & temporal locality | [Paper](https://arxiv.org/abs/2508.01302) · [Code](https://github.com/JamyDon/CRAFT-KEDAS) |


### 3.1 Core Multi-Hop, Ripple-Effect & Logical-Entailment Benchmarks

*Dedicated benchmarks and evaluation protocols assessing multi-hop reasoning, ripple-effect propagation, deductive boundaries, logical rules, and hop-wise fidelity (26 papers).*

- **[arXiv 2026]** **EditRisk-Bench** — *Benchmarking Safety Risks of Knowledge-Intensive Reasoning under Malicious Knowledge Editing* [[Paper](https://arxiv.org/abs/2605.10146)]
  - *Authors:* Qinghua Mao, Xi Lin, Jinze Gu, et al. · *Benchmarks:* EditRisk-Bench
  - *Key Mechanism / Focus:* Unified benchmark measuring malicious edit propagation across multi-level reasoning tasks
  - *Details:* Introduces EditRisk-Bench to evaluate safety risks of malicious knowledge editing on downstream multi-level knowledge-intensive reasoning across misinformation, bias, and safety violations. Shows malicious edits reliably induce incorrect or unsafe reasoning while preserving general capabilities, with risks modulated by edit scale, knowledge characteristics, and reasoning complexity.
- **[ACL 2026]** **WikiDYK** — *Bidirectional LMs are Better Knowledge Memorizers? A Benchmark for Real-world Knowledge Injection* [[Paper](https://arxiv.org/abs/2505.12306)] [[Code](https://github.com/zhang-yu-wei/WikiDYK)]
  - *Authors:* Yuwei Zhang, Wenhao Yu, Shangbin Feng, et al. · *Benchmarks:* WikiDYK · *Tags:* `real-world`, `temporal`, `new-entities`
  - *Key Mechanism / Focus:* Evolving Wikipedia DYK multi-hop benchmark and collaborative BiLM-ensemble knowledge repository
  - *Details:* Presents WikiDYK, a continuously evolving real-world knowledge injection benchmark from Wikipedia 'Did You Know...' entries (12,290 facts, 77,180 questions from cloze to multi-hop). Shows causal LMs lag bidirectional LMs by 23% in CPT reliability, and proposes an external BiLM-ensemble framework improving reliability up to 29.1%.
- **[ECCV 2026]** **M3Bench** — *Evaluating and Understanding Model Editing for Medical Vision Language Models* [[Paper](https://arxiv.org/abs/2607.05310)] [[Code](https://github.com/BioMed-AI-Lab-U-Michgan/M3Bench)]
  - *Authors:* Guli Zhu, Chenwei Wu, Liyue Shen · *Benchmarks:* M3Bench · *Tags:* `multimodal`, `temporal`
  - *Key Mechanism / Focus:* Clinical multimodal editing benchmark with compositional and temporal evaluation
  - *Details:* Introduces M3Bench, a 16,276-question clinical benchmark for single and sequential VLM editing evaluating modality shifts, clinical knowledge composition, and temporal progression. Across 4 editors and 6 VLMs, gradient editors suffer locality violations while memory-based editors lack compositional generality.
- **[AACL-IJCNLP 2026]** **IndicRipple: Measuring Cross-Lingual Ripple Effects of Knowledge Editing in Indic Languages** [[Paper](https://aclanthology.org/2026.aacl-long.171)]
  - *Authors:* Gunjan Rawat, Sneha Venkatesh, Shashidhar Reddy Javaji, et al. · *Benchmarks:* IndicRipple · *Models:* Llama-3, Mistral-7B, Qwen2.5 · *Tags:* `multilingual`, `counterfactual`
  - *Key Mechanism / Focus:* Cross-lingual ripple-effect benchmark across English and four Indic languages
  - *Details:* Introduces IndicRipple, a multilingual knowledge editing benchmark of 500 counterfactual updates across five domains and five languages (English, Hindi, Marathi, Telugu, Kannada) probing logical generalization, compositionality, aliasing, specificity, and forgetfulness. Across ROME, MEMIT, IKE, and RAG, IKE leads at just 21.07% strict semantic-plus-language accuracy.
- **[TMLR 2026]** **ThinkEval / KnowGIC** — *ThinkEval: Practical Evaluation of Knowledge Leakage in LLM Editing using Thought-based Knowledge Graphs* [[Paper](https://arxiv.org/abs/2506.01386)] [[Code](https://github.com/manitbaser/KnowGIC)]
  - *Authors:* Manit Baser, Dinil Mon Divakaran, Mohan Gurusamy · *Benchmarks:* KnowGIC · *Tags:* `knowledge-graph`, `erasure`
  - *Key Mechanism / Focus:* Thought-based causal knowledge graphs and multi-step path benchmark for edit leakage
  - *Details:* Presents ThinkEval, a thought-based knowledge graph framework, and KnowGIC, a multi-step reasoning benchmark, to quantify indirect knowledge leakage and ripple effects after editing. Evaluating AlphaEdit, RECT, ROME, MEMIT, and PRUNE shows existing editors fail to balance indirect suppression with knowledge preservation.
- **[EACL 2026]** **Tracking the Limits of Knowledge Propagation: How LLMs Fail at Multi-Step Reasoning with Conflicting Knowledge** [[Paper](https://arxiv.org/abs/2601.15495)] [[Code](https://github.com/Wind-2375-like/crack)]
  - *Authors:* Yiyang Feng, Zeming Chen, Haotian Wu, et al. · *Benchmarks:* TRACK · *Tags:* `conflict`
  - *Key Mechanism / Focus:* Multi-conflict multi-step reasoning benchmark across WIKI, CODE, and MATH
  - *Details:* Introduces TRACK, a multi-step reasoning benchmark evaluating propagation of multiple conflicting knowledge updates across WIKI, CODE, and MATH domains. Shows that providing updated facts can degrade reasoning below no-update baselines, worsening with more updates due to both integration failures and flawed reasoning.
- **[ISWC 2025]** **Benchmarking Knowledge Editing using Logical Rules** [[Paper](https://arxiv.org/abs/2606.10554)] [[Code](https://github.com/dice-group/Benchmarking-KE)]
  - *Authors:* Tatiana Moteu Ngoli, NDah Jean Kouagou, Hamada M. Zahera, et al. · *Tags:* `logical-rules`, `knowledge-graph`
  - *Key Mechanism / Focus:* KG logical-rule extraction generating multi-hop questions for entailed edit consequences
  - *Details:* Introduces a semantics-aware benchmark that extracts logical rules from knowledge graphs for a target edit and generates multi-hop questions testing logically entailed consequences. Evaluations of standard editors like ROME and fine-tuning reveal performance drops of up to 24% between directly edited facts and their entailed logical consequences.
- **[arXiv 2025]** **CaseEdit: Enhancing Localized Commonsense Reasoning via Null-Space Constrained Knowledge Editing in Small Parameter Language Models** [[Paper](https://arxiv.org/abs/2505.19383)]
  - *Authors:* Varun Reddy, Yen-Ling Kuo · *Benchmarks:* CaseEdit · *Models:* LLaMA 3.2 3B
  - *Key Mechanism / Focus:* ATOMIC20/20-derived localized commonsense editing benchmark with portability and ripple-effect evaluation
  - *Details:* Introduces CaseEdit, a dataset and generation pipeline from ATOMIC20/20 for evaluating personalized commonsense editing in small LLMs across reliability, generalization, locality, and portability. On LLaMA 3.2 3B, null-space constrained AlphaEdit outperforms baselines with minimal ripple effects.
- **[Findings of ACL 2025]** **COMPKE: Complex Question Answering under Knowledge Editing** [[Paper](https://arxiv.org/abs/2506.00829)] [[Code](https://github.com/kzjkzj666/CompKE)]
  - *Authors:* Keyuan Cheng, Zijian Kan, Zhixian He, et al. · *Benchmarks:* COMPKE · *Models:* GPT-4o-mini, Qwen2.5-3B · *Tags:* `real-world`
  - *Key Mechanism / Focus:* Benchmark of 11,924 real-world one-to-many and multi-step logical-intersection edited QA tasks
  - *Details:* Introduces COMPKE, a benchmark of 11,924 complex real-world questions involving one-to-many relationships and multi-step logical intersections for evaluating knowledge editing. Evaluating four KE methods reveals sharp model disparities, e.g., MeLLo drops from 39.47 accuracy on GPT-4o-mini to 3.83 on Qwen2.5-3B.
- **[Information Processing & Management 2025]** **DocTER: Evaluating Document-based Knowledge Editing** [[Paper](https://arxiv.org/abs/2308.09954)] [[Code](https://github.com/H-shw/DocTER-Data-and-Code)]
  - *Authors:* Suhang Wu, Ante Wang, Minlong Peng, et al. · *Benchmarks:* DocTER · *Tags:* `unstructured`, `multilingual`, `counterfactual`
  - *Key Mechanism / Focus:* Document-based counterfactual KE benchmark with Extract-then-Edit triple pipeline
  - *Details:* Introduces DocTER, a benchmark for counterfactual document-based knowledge editing evaluating Edit Success, Locality, Reasoning, and Cross-lingual Transfer, alongside an Extract-then-Edit pipeline. Even top in-context editors lag gold-triple editing by 10 points in edit success, with similar gaps on reasoning and cross-lingual splits.
- **[COLING 2025]** **MLaKE: Multilingual Knowledge Editing Benchmark for Large Language Models** [[Paper](https://arxiv.org/abs/2404.04990)] [[Code](https://github.com/Hi-archers/MLaKE)]
  - *Authors:* Zihao Wei, Jingcheng Deng, Liang Pang, et al. · *Benchmarks:* MLaKE · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Multilingual Wikipedia fact-chain benchmark covering single-hop and multi-hop editing
  - *Details:* Introduces MLaKE, a multilingual knowledge editing benchmark with 4,072 multi-hop and 5,360 single-hop questions across English, Chinese, Japanese, French, and German. Evaluations show existing editors perform best on English and generalize better within the same language family than across families.
- **[ICLR 2025 (Spotlight)]** **MQuAKE-Remastered: Multi-Hop Knowledge Editing Can Only Be Advanced with Reliable Evaluations** [[Paper](https://openreview.net/forum?id=m9wG6ai2Xk)] [[Code](https://github.com/henryzhongsc/MQuAKE-Remastered)]
  - *Authors:* Shao-Chen Zhong, Yifan Lu, Li-Ze Shao, et al. · *Benchmarks:* MQuAKE, MQuAKE-Remastered
  - *Key Mechanism / Focus:* Systematic MQuAKE benchmark error audit, cleanup, and GWalk baseline
  - *Details:* Audits the MQuAKE multi-hop knowledge editing benchmark, revealing that 33% to 76% of questions and labels contain corruptions or inconsistencies that prior editors overfit to. Releases the cleaned MQuAKE-Remastered benchmark, re-evaluates existing editors, and introduces a simple minimally invasive baseline GWalk.
- **[ICLR 2025]** **MRKE: The Multi-hop Reasoning Evaluation of LLMs by Knowledge Edition** [[Paper](https://arxiv.org/abs/2402.11924)]
  - *Authors:* Jian Wu, Lin-Yi Yang, M. Okumura, et al. · *Benchmarks:* MRKE, HotpotQA · *Models:* GPT-4 · *Tags:* `counterfactual`
  - *Key Mechanism / Focus:* Knowledge-edited HotpotQA benchmark with intermediate reasoning-chain validation
  - *Details:* Introduces MRKE (later CofCA), a counterfactual multi-hop QA benchmark built by editing HotpotQA passages and entities to eliminate pretraining data contamination while annotating intermediate sub-questions. Finds LLMs suffer sharp accuracy drops on edited facts and fail end-to-end reasoning chains (GPT-4 scores 36.3%).
- **[Findings of ACL 2025]** **RelEdit: Evaluating Conceptual Knowledge Editing in Language Models via Relational Reasoning** [[Paper](https://aclanthology.org/2025.findings-acl.533)] [[Code](https://github.com/ivanniu/RelEdit)]
  - *Authors:* Yi-Fan Niu, Miao Peng, Nuo Chen, et al. · *Benchmarks:* RelEdit · *Models:* LLaMA-2-7B, Mistral-7B, Qwen2, Baichuan2
  - *Key Mechanism / Focus:* Concept- and instance-level relational reasoning benchmark with MICE in-context baseline
  - *Details:* Introduces RelEdit, a benchmark evaluating whether conceptual knowledge edits propagate to concept-level and instance-level relational reasoning. Across LLaMA-2, Mistral, Qwen2, and Baichuan2, parametric editors (ROME, MEMIT, MEND, FT) struggle on relational propagation, whereas a simple memory-based in-context baseline (MICE) achieves substantially higher scores.
- **[NeurIPS 2025 (D&B)]** **UniEdit: A Unified Knowledge Editing Benchmark for Large Language Models** [[Paper](https://arxiv.org/abs/2505.12345)] [[Code](https://github.com/qizhou000/UniEdit)]
  - *Authors:* Qizhou Chen, Dakan Wang, Taolin Zhang, et al. · *Benchmarks:* UniEdit · *Tags:* `knowledge-graph`
  - *Key Mechanism / Focus:* Neighborhood Multi-hop Chain Sampling on KGs for ripple-effect benchmarking
  - *Details:* Introduces UniEdit, a unified open-domain knowledge editing benchmark spanning 25 domains across five categories constructed from knowledge graphs. Uses Neighborhood Multi-hop Chain Sampling (NMCS) and LLM verbalization to evaluate diverse ripple effects, generality, and locality across multiple LLMs and editors.
- **[CIKM 2025]** **Watch Your Step: A Fine-Grained Evaluation Framework for Multi-hop Knowledge Editing in Large Language Models** [[Paper](https://doi.org/10.1145/3746252.3760840)] [[Code](https://github.com/KUNLP/multihop-edit-eval)]
  - *Authors:* Geunyeong Jeong, Juoh Sun, Harksoo Kim
  - *Key Mechanism / Focus:* Step-level entity error taxonomy (persistence, mismatch, distortion) for multi-hop KE
  - *Details:* Proposes a step-level evaluation framework for multi-hop knowledge editing that inspects intermediate reasoning rather than only final answers. Defines three entity-level errors—Entity Persistence, Entity Mismatch, and Entity Distortion—showing they frequently occur even when final answers are correct and revealing side effects when answers fail.
- **[Applied Sciences 2024]** **CTR-KE** — *Evaluating Complex Entity Knowledge Propagation for Knowledge Editing in LLMs* [[Paper](https://doi.org/10.3390/app14041508)]
  - *Authors:* Wafa Shafqat, Seung-Hoon Na · *Benchmarks:* CTR-KE · *Models:* GPT2-XL, GPT-J, Llama-2-7b · *Tags:* `knowledge-graph`, `real-world`
  - *Key Mechanism / Focus:* Multi-tier triplet representation benchmark for complex entity knowledge propagation
  - *Details:* Proposes an extensive triplet representation strategy and curates CTR-KE from Wikipedia and Wikidata to evaluate complex entity knowledge propagation across multiple relational tiers. Benchmarking four editing methods on GPT2-XL, GPT-J, and Llama-2-7b shows MEMIT and IKE outperform baselines on multi-update propagation.
- **[TACL 2024]** **RippleEdits** — *Evaluating the Ripple Effects of Knowledge Editing in Language Models* [[Paper](https://arxiv.org/abs/2307.12976)] [[Code](https://github.com/edenbiran/RippleEdits)]
  - *Authors:* Roi Cohen, Eden Biran, Ori Yoran, et al. · *Benchmarks:* RippleEdits · *Tags:* `logical-rules`
  - *Key Mechanism / Focus:* Diagnostic 5K-edit benchmark evaluating logical and relational ripple effects
  - *Details:* Proposes evaluation criteria for the ripple effects of factual edits on logically implied facts and introduces RippleEdits, a 5K-edit diagnostic benchmark. Shows prominent weight editors fail to make consistent ripple updates, whereas a simple in-context editing baseline achieves the highest scores.
- **[EMNLP 2024]** **EVEDIT: Event-based Knowledge Editing with Deductive Editing Boundaries** [[Paper](https://arxiv.org/abs/2402.11324)] [[Code](https://github.com/Lumos-Jiateng/EvEdit)]
  - *Authors:* Jiateng Liu, Pengfei Yu, Yuji Zhang, et al. · *Benchmarks:* EvEdit, Evedit, CounterFact · *Tags:* `event`, `counterfactual`
  - *Key Mechanism / Focus:* Event-conditioned knowledge editing defining deductive boundaries via anchors
  - *Details:* Formalizes the indeterminate editing boundary problem via deduction anchors and introduces event-based knowledge editing with the EvEdit benchmark (derived from CounterFact), pairing facts with event descriptions. Also proposes Self-Edit, achieving a 55.6% consistency improvement over baselines while preserving generation naturalness.
- **[arXiv 2024]** **ELKEN** — *Event-level Knowledge Editing* [[Paper](https://arxiv.org/abs/2402.13093)] [[Code](https://github.com/THU-KEG/Event-Level-Knowledge-Editing)]
  - *Authors:* Hao Peng, Xiaozhi Wang, Chunyang Li, et al. · *Benchmarks:* ELKEN · *Tags:* `event`, `real-world`
  - *Key Mechanism / Focus:* Event-level editing benchmark evaluating entailed factual triplets and future-tendency updates
  - *Details:* Introduces event-level knowledge editing, where single event updates entail multiple factual triplets and future-trend shifts. Presents the ELKEN benchmark (1,515 event edits, 6,449 factual questions, 10,150 future-tendency questions) and finds that existing editing methods struggle substantially on event-level propagation.
- **[TMLR 2024]** **Fundamental Problems With Model Editing: How Should Rational Belief Revision Work in LLMs?** [[Paper](https://arxiv.org/abs/2406.19354)] [[Code](https://github.com/peterbhase/LLM-belief-revision)]
  - *Authors:* Peter Hase, Thomas Hofweber, Xiang Zhou, et al.
  - *Key Mechanism / Focus:* Formal belief-revision critique and Bayesian-agent Wikidata entailment testbed
  - *Details:* Formulates 12 open problems framing model editing as rational belief revision, covering far-reaching edit consequences, probabilistic entailments, and agent simulators. Introduces a semi-synthetic Wikidata testbed evaluating LLM edits against an idealized Bayesian agent's epistemic standard.
- **[ACL 2024]** **MULFE: A Multi-Level Benchmark for Free Text Model Editing** [[Paper](https://aclanthology.org/2024.acl-long.732)] [[Code](https://github.com/wchrepo/mulfe)]
  - *Authors:* Chenhao Wang, Pengfei Cao, Zhuo-Ran Jin, et al. · *Benchmarks:* MULFE · *Tags:* `unstructured`
  - *Key Mechanism / Focus:* Three-level free-text edit generalization benchmark and in-context distillation (SIDE)
  - *Details:* Introduces MULFE, a multi-level benchmark for free-text model editing categorizing probe queries into three generalization levels from literal memory to deeper understanding and reasoning. Evaluations show locate-and-edit and hypernetwork editors fail at higher levels, motivating SIDE, an in-context distillation method to improve generalization.
- **[Findings of ACL 2024]** **ReCoE** — *Propagation and Pitfalls: Reasoning-based Assessment of Knowledge Editing through Counterfactual Tasks* [[Paper](https://arxiv.org/abs/2401.17585)] [[Code](https://github.com/awslabs/ReCoE)]
  - *Authors:* Wenyue Hua, Jiang Guo, Mingwen Dong, et al. · *Benchmarks:* ReCoE · *Tags:* `counterfactual`, `logical-rules`
  - *Key Mechanism / Focus:* Counterfactual benchmark across six reasoning schemes with CoT failure analysis
  - *Details:* Introduces ReCoE, a counterfactual reasoning-based knowledge editing benchmark covering six real-world reasoning schemes, to diagnose why edits fail to propagate. Shows input augmentation, fine-tuning, and locate-and-edit methods all perform poorly, identifying bottlenecks in fact-wise editing, fact recall, and generation coherence.
- **[Findings of ACL 2024]** **TAXI: Evaluating Categorical Knowledge Editing for Language Models** [[Paper](https://arxiv.org/abs/2404.15004)] [[Code](https://github.com/derekpowell/taxi)]
  - *Authors:* Derek Powell, Walter Gerych, Thomas Hartvigsen · *Benchmarks:* TAXI
  - *Key Mechanism / Focus:* Benchmark for categorical edit consistency via property inheritance
  - *Details:* Introduces TAXI, an 11,120-query multiple-choice benchmark spanning 976 categorical edits across 41 categories, 164 subjects, and 183 properties to test whether category edits induce expected property changes. Existing editors achieve non-random yet marginal consistency, far below human baselines, with better consistency on atypical subjects.
- **[Findings of EMNLP 2023]** **DepEdit** — *Evaluating Dependencies in Fact Editing for Language Models: Specificity and Implication Awareness* [[Paper](https://arxiv.org/abs/2312.01858)] [[Code](https://github.com/McGill-NLP/LogicalKnowEdit)]
  - *Authors:* Zichao Li, Ines Arous, Siva Reddy, et al. · *Benchmarks:* DepEdit · *Tags:* `logical-rules`
  - *Key Mechanism / Focus:* Controlled QA benchmark testing specificity and If-Then logical implications
  - *Details:* Proposes an evaluation protocol and QA dataset, DepEdit, to assess fact-editing dependencies along specificity (lexical variations without unrelated disruption) and If-Then logical implications. Controlled experiments show existing knowledge editors are sensitive to surface forms and struggle to infer logical implications of edited facts.
- **[EMNLP 2023]** **MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions** [[Paper](https://arxiv.org/abs/2305.14795)] [[Code](https://github.com/princeton-nlp/MQuAKE)]
  - *Authors:* Zexuan Zhong, Zhengxuan Wu, Christopher D. Manning, et al. · *Benchmarks:* MQuAKE · *Models:* GPT-3.5-turbo · *Tags:* `real-world`
  - *Key Mechanism / Focus:* Multi-hop QA benchmark plus external-memory iterative prompting (MeLLo)
  - *Details:* Introduces MQuAKE, a multi-hop QA benchmark testing whether knowledge edits propagate to entailed consequences. Shows existing weight-editing methods accurately recall edited facts yet fail catastrophically on multi-hop questions, and proposes MeLLo, an external-memory iterative prompting baseline that scales well with GPT-3.5-turbo.

### 3.2 Related & Domain-Specific Benchmarks

*Multimodal, multilingual, document-level, medical, code, unlearning, and realistic open-ended ("in the wild") benchmarks that incorporate multi-hop, portability, or ripple evaluation splits (23 papers).*

- **[arXiv 2026]** **UNLINK-VL** — *Does Forgetting Transfer Across Modalities? A Real-World Benchmark for Cross-Modal Knowledge Unlearning Evaluation* [[Paper](https://arxiv.org/abs/2608.03791)]
  - *Authors:* Chun-Lin Liu, Jun-Nian Chen, Haitong Jiang, et al. · *Benchmarks:* UNLINK-VL · *Tags:* `multimodal`, `erasure`, `real-world`
  - *Key Mechanism / Focus:* Cross-modal VLM unlearning benchmark measuring relational multi-hop forgetting propagation
  - *Details:* Introduces UNLINK-VL, a post-hoc cross-modal unlearning benchmark pairing visually identifiable entities with Wikidata one-hop and multi-hop facts to measure direct forgetting, relational propagation, and locality. Finds strong asymmetry: multimodal unlearning transfers to text, whereas text-only unlearning transfers poorly to visual and cross-modal queries.
- **[IEEE SaTML 2026]** **Eval-DU** — *Evaluating Deep Unlearning in Large Language Models* [[Paper](https://arxiv.org/abs/2410.15153)] [[Code](https://github.com/wrh14/deep_unlearning)]
  - *Authors:* Ruihan Wu, Chhavi Yadav, Russ Salakhutdinov, et al. · *Benchmarks:* MQuAKE, Eval-DU · *Tags:* `erasure`, `logical-rules`
  - *Key Mechanism / Focus:* Multi-step deductive unlearning benchmark and evaluation metrics
  - *Details:* Defines deep unlearning—removing a target fact so it cannot be deduced from retained knowledge via logical reasoning—with metrics Success-DU, Recall, and Accuracy. Evaluates unlearning methods on MQuAKE and a new multi-step synthetic benchmark Eval-DU, showing current methods fail or over-forget.
- **[EMNLP 2026]** **Leak-Resistant Unlearning: A New Benchmark for Evaluating Multi-Hop Reasoning Consistency and Recovery Robustness** [[Paper](https://arxiv.org/abs/2608.04519)]
  - *Authors:* Haoting Qian, Qingjie Zhang, Zhi-Cong Huang, et al. · *Tags:* `erasure`
  - *Key Mechanism / Focus:* Unlearning benchmark testing multi-hop leakage paths and post-unlearning recovery attacks
  - *Details:* Presents an LLM unlearning benchmark evaluating knowledge removal across diverse multi-hop reasoning paths and lightweight post-unlearning recovery attacks. Experiments across 3 models, 6 unlearning methods, and 2 datasets show existing methods leak unlearned knowledge under multi-hop reasoning and recovery adaptation.
- **[arXiv 2026]** **MEME: Multi-entity & Evolving Memory Evaluation** [[Paper](https://arxiv.org/abs/2605.12477)] [[Code](https://seokwonjung-jay.github.io/meme-eval/)]
  - *Authors:* Seo-Won Jung, Alexander Rubinstein, Arnas Uselis, et al. · *Benchmarks:* MEME · *Models:* Claude Opus 4.7 · *Tags:* `agent`, `lifelong`, `erasure`
  - *Key Mechanism / Focus:* Multi-entity evolving memory benchmark with cascade, absence, and deletion tasks
  - *Details:* Introduces MEME, a 100-episode benchmark of six tasks for multi-entity and evolving agent memory, including Cascade, Absence, and Deletion. Six memory systems collapse on dependency reasoning (3% Cascade, 2% Absence accuracy) despite adequate static retrieval, with a file-based Claude Opus 4.7 agent partially closing the gap at ~23x cost.
- **[Findings of ACL 2026]** **Chronos** — *RAG or Learning? Understanding the Limits of LLM Adaptation under Continuous Knowledge Drift in the Real World* [[Paper](https://arxiv.org/abs/2604.05096)] [[Code](https://github.com/hbing-l/chronos)]
  - *Authors:* Hanbing Liu, Lang Cao, Yang Li · *Tags:* `temporal`, `event`, `real-world`, `knowledge-graph`
  - *Key Mechanism / Focus:* Time-stamped Event Evolution Graph construction for training-free temporal RAG
  - *Details:* Introduces a real-world dynamic event benchmark for continuous knowledge drift comparing continual fine-tuning, knowledge editing, and RAG, revealing forgetting and temporal inconsistency. Proposes Chronos, a training-free retrieval baseline organizing time-stamped evidence into an Event Evolution Graph for temporally consistent reasoning.
- **[arXiv 2026]** **ViAdminShift: A Vietnamese Benchmark for Event-Level Knowledge Updates Built from the 2025 Administrative Reform** [[Paper](https://arxiv.org/abs/2611.03171)] [[Code](https://github.com/LLaammTTeerr/ViAdminShift)]
  - *Authors:* Phan Binh Nguyen Lam, Nguyen Thai Anh · *Benchmarks:* ViAdminShift · *Tags:* `multilingual`, `temporal`, `event`, `real-world`, `conflict`
  - *Key Mechanism / Focus:* Real-world event-level benchmark probing propagation to entailed ward facts
  - *Details:* Introduces a 7,995-item Vietnamese benchmark based on the 2025 administrative reform to test whether LLMs carry headline event updates to entailed ward-level facts in probing and retrieval tracks; even models knowing the reform answer with the new province alone at most 11% of the time without date cues.
- **[arXiv 2025]** **SCR** — *Benchmarking and Rethinking Knowledge Editing for Large Language Models* [[Paper](https://arxiv.org/abs/2505.18690)] [[Code](https://github.com/ECNU-Text-Computing/Knowledge-Editing-Benchmark.git)]
  - *Authors:* Guoxiu He, Xin Song, Futing Wang, et al. · *Tags:* `event`, `lifelong`, `reasoning-models`
  - *Key Mechanism / Focus:* Realistic autoregressive multi-edit KE benchmark with Selective Contextual Reasoning baseline
  - *Details:* Benchmarks parametric and memory-based KE methods under realistic autoregressive inference, multi-edit settings, and reasoning-oriented LLMs across fact, event, and general datasets on four dimensions including portability. Finds parametric editors perform poorly under realistic decoding, whereas Selective Contextual Reasoning (SCR) consistently outperforms them.
- **[ICLR 2025]** **HalluEditBench** — *Can Knowledge Editing Really Correct Hallucinations?* [[Paper](https://arxiv.org/abs/2410.16251)] [[Code](https://github.com/baixianghuang/HalluEditBench)]
  - *Authors:* Baixiang Huang, Canyu Chen, Xiongxiao Xu, et al. · *Benchmarks:* HalluEditBench · *Tags:* `real-world`
  - *Key Mechanism / Focus:* Pre-edit hallucination-verified benchmark evaluating portability and four other KE dimensions
  - *Details:* Proposes HalluEditBench, a benchmark of 6,000+ real-world hallucinations across 9 domains and 26 topics where LLMs demonstrably err pre-edit. Evaluates knowledge editing methods across Efficacy, Generalization, Portability, Locality, and Robustness.
- **[NeurIPS 2025]** **Do LLMs Really Forget? Evaluating Unlearning with Knowledge Correlation and Confidence Awareness** [[Paper](https://arxiv.org/abs/2506.05735)] [[Code](https://github.com/Graph-COM/Knowledge_Unlearning.git)]
  - *Authors:* Rong-Zhe Wei, Pei-Zhi Niu, Hans Hao-Hsun Hsu, et al. · *Tags:* `erasure`, `knowledge-graph`
  - *Key Mechanism / Focus:* Confidence-aware knowledge-graph subgraph reasoning evaluation for LLM unlearning
  - *Details:* Shows that LLM unlearning of isolated facts leaves target knowledge recoverable via latent inferential dependencies. Introduces a confidence-aware knowledge-graph evaluation benchmark and calibrated LLM-judge reasoning protocol over correlated subgraphs, revealing that standard metrics overestimate unlearning effectiveness.
- **[Findings of ACL 2025]** **DocMEdit: Towards Document-Level Model Editing** [[Paper](https://arxiv.org/abs/2505.19572)] [[Code](https://github.com/BITHLP/DocMEdit)]
  - *Authors:* Li Zeng, Zeming Liu, Chong Feng, et al. · *Benchmarks:* DocMEdit · *Tags:* `unstructured`, `real-world`
  - *Key Mechanism / Focus:* Document-level extrapolative multi-fact editing benchmark with ROUGE and entity metrics
  - *Details:* Introduces document-level model editing and the DocMEdit benchmark (37,990 items, 105,652 facts), requiring long-context, extrapolative updates across multiple facts per edit. Experiments with parametric and RAG editors show existing methods struggle to coherently propagate multi-fact edits across full documents.
- **[arXiv 2025]** **MedMKEB: A Comprehensive Knowledge Editing Benchmark for Medical Multimodal Large Language Models** [[Paper](https://arxiv.org/abs/2508.05083)]
  - *Authors:* Dexuan Xu, Jieyi Wang, Zhongyan Chai, et al. · *Benchmarks:* MedMKEB · *Tags:* `multimodal`, `lifelong`, `counterfactual`
  - *Key Mechanism / Focus:* Medical multimodal VQA benchmark evaluating single and sequential KE portability
  - *Details:* Presents MedMKEB, a human-validated medical multimodal KE benchmark built on medical VQA to evaluate reliability, generality, locality, portability, and adversarial robustness under single and sequential editing. Experiments across general and medical MLLMs expose sharp limitations of existing editors in medical knowledge transfer.
- **[arXiv 2025]** **MultiMedEdit: A Scenario-Aware Benchmark for Evaluating Knowledge Editing in Medical VQA** [[Paper](https://arxiv.org/abs/2508.07022)]
  - *Authors:* Shengtao Wen, Haodong Chen, Yadong Wang, et al. · *Benchmarks:* MultiMedEdit · *Tags:* `multimodal`, `lifelong`, `real-world`
  - *Key Mechanism / Focus:* Clinical multimodal VQA benchmark with understanding/reasoning and lifelong KE splits
  - *Details:* Introduces MultiMedEdit, a clinical multimodal VQA knowledge editing benchmark spanning understanding and reasoning tasks under single and lifelong editing. Evaluates reliability, generality, locality, and efficiency across general and medical models, finding current editors struggle with generalization and long-tail clinical reasoning.
- **[NAACL 2025]** **S2RKE** — *Related Knowledge Perturbation Matters: Rethinking Multiple Pieces of Knowledge Editing in Same-Subject* [[Paper](https://arxiv.org/abs/2502.06868)] [[Code](https://github.com/Zhow01/S2RKE)]
  - *Authors:* Zenghao Duan, Wenbin Duan, Zhiyi Yin, et al.
  - *Key Mechanism / Focus:* Benchmarking sequential same-subject multi-attribute perturbation in locate-then-edit methods
  - *Details:* Introduces the S2RKE benchmark for editing multiple attributes of the same entity. Shows locate-then-edit methods like ROME and MEMIT suffer from related knowledge perturbation due to over-reliance on subject representations, without evaluating multi-hop or ripple propagation.
- **[arXiv 2025]** **RippleBench: Capturing Ripple Effects Using Existing Knowledge Repositories** [[Paper](https://arxiv.org/abs/2512.04144)] [[Code](https://github.com/RoyRin/ripple_bench)]
  - *Authors:* Roy Rinberg, Usha Bhalla, Igor Shilov, et al. · *Benchmarks:* RippleBench-WMDP-Bio · *Models:* Llama3-8B-Instruct, Mistral-7B, Zephyr-7B, Yi-34B · *Tags:* `erasure`
  - *Key Mechanism / Focus:* RAG-driven semantic-neighbor MCQ generation over Wikipedia
  - *Details:* Introduces RippleBench-Maker (using WikiRAG over Wikipedia) and RippleBench-WMDP-Bio (352,961 MCQs across 584 seed topics) to measure semantic-distance ripple effects of targeted model interventions. Evaluating eight unlearning methods on Llama3-8B-Instruct, Mistral-7B, Zephyr-7B, and Yi-34B shows accuracy drops peak near the target and decay with distance.
- **[arXiv 2025]** **SAKE: Towards Editing Auditory Attribute Knowledge of Large Audio-Language Models** [[Paper](https://arxiv.org/abs/2510.16917)] [[Code](https://github.com/ckyang1124/SAKE)]
  - *Authors:* Chih-Kai Yang, Yen-Ting Piao, Tzu-Wen Hsu, et al. · *Benchmarks:* SAKE · *Tags:* `multimodal`, `lifelong`
  - *Key Mechanism / Focus:* Auditory perceptual attribute editing benchmark for LALMs
  - *Details:* Introduces SAKE, the first benchmark for editing perceptual auditory attribute knowledge in large audio-language models (LALMs). Evaluates eight editors on three LALMs across reliability, generality, locality, and portability under single and sequential edits, finding struggles with auditory generalization and multimodal propagation while modality-connector fine-tuning is most balanced.
- **[Findings of ACL 2025]** **ScEdit: Script-based Assessment of Knowledge Editing** [[Paper](https://arxiv.org/abs/2505.23291)] [[Code](https://github.com/asdfo123/ScEdit)]
  - *Authors:* Xinye Li, Zunwen Zheng, Qian Zhang, et al. · *Benchmarks:* ScEdit · *Tags:* `counterfactual`, `temporal`, `agent`
  - *Key Mechanism / Focus:* Counterfactual and temporal script-generation benchmark testing procedural edit propagation
  - *Details:* Extends knowledge editing evaluation from static What-type fact recall to How-type multi-step procedural script generation via ScEdit, covering counterfactual (ScEdit-CF) and temporal (ScEdit-T) edits. Token- and text-level evaluations show existing KE methods suffer substantial drops in procedural consistency and coherence.
- **[ACL 2025]** **QAEdit / WILD** — *The Mirage of Model Editing: Revisiting Evaluation in the Wild* [[Paper](https://arxiv.org/abs/2502.11177)]
  - *Authors:* Wanli Yang, Fei Sun, Jiajun Tan, et al. · *Benchmarks:* QAEdit · *Tags:* `lifelong`, `real-world`
  - *Key Mechanism / Focus:* Autoregressive open-ended QAEdit benchmark and WILD evaluation framework
  - *Details:* Shows teacher-forcing evaluations severely inflate parametric editor scores (96.8% vs. 38.5% under realistic autoregressive QA) and reveals catastrophic collapse after ~1,000 sequential edits using the QAEdit benchmark and WILD evaluation protocol.
- **[arXiv 2024]** **CodeUpdateArena: Benchmarking Knowledge Editing on API Updates** [[Paper](https://arxiv.org/abs/2407.06249)] [[Code](https://github.com/leo-liuzy/CodeUpdateArena)]
  - *Authors:* Zeyu Leo Liu, Shrey Pandit, Xi Ye, et al. · *Benchmarks:* CodeUpdateArena · *Models:* DeepSeek, CodeLlama
  - *Key Mechanism / Focus:* Code-domain KE benchmark testing semantic API update propagation in synthesis
  - *Details:* Introduces CodeUpdateArena, comprising 670 program synthesis tasks over 54 updated functions from 7 Python packages, evaluating whether code LLMs apply updated API semantics without inference-time documentation. Prepending docs and existing KE methods both underperform on DeepSeek and CodeLlama.
- **[ACL 2024]** **Bi-ZsRE** — *Cross-Lingual Knowledge Editing in Large Language Models* [[Paper](https://arxiv.org/abs/2309.08952)] [[Code](https://github.com/krystalan/Bi_ZsRE)]
  - *Authors:* Jiaan Wang, Yunlong Liang, Zengkui Sun, et al. · *Benchmarks:* Bi-ZsRE · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Bilingual English-Chinese KE benchmark evaluating cross-lingual transfer and portability
  - *Details:* Constructs Bi-ZsRE by translating ZsRE into Chinese to evaluate cross-lingual knowledge editing across paradigms when editing in English and testing in Chinese or vice versa. Assesses reliability, generality, locality, and portability, revealing cross-lingual inconsistencies.
- **[Findings of EMNLP 2024]** **ConceptEdit** — *Editing Conceptual Knowledge for Large Language Models* [[Paper](https://arxiv.org/abs/2403.06259)] [[Code](https://github.com/zjunlp/EasyEdit)]
  - *Authors:* Xiaohan Wang, Shengyu Mao, Ningyu Zhang, et al. · *Benchmarks:* ConceptEdit
  - *Key Mechanism / Focus:* Benchmarking concept-level definition edits and instantial knowledge distortion
  - *Details:* Investigates editing conceptual rather than instance-level knowledge in LLMs by introducing the ConceptEdit benchmark and evaluation metrics. Experiments show existing editors can modify concept-level definitions to some extent, but tend to distort related instantial knowledge, leading to poor overall performance.
- **[NAACL 2024]** **LEME** — *Long-form evaluation of model editing* [[Paper](https://arxiv.org/abs/2402.09394)]
  - *Authors:* Domenic Rosati, Robie Gonzales, Jinkun Chen, et al. · *Benchmarks:* LEME
  - *Key Mechanism / Focus:* Long-form generative evaluation protocol extending portability and locality
  - *Details:* Introduces LEME, a long-form evaluation protocol extending efficacy, generalization, locality, and portability to natural-language generation using a machine-rated survey and human-correlated classifier. Benchmarks show LEME metrics diverge from short-form metrics and reveal ROME and MEMIT suffer heavily from factual drift.
- **[ACL 2024]** **MC-MKE: A Fine-Grained Multimodal Knowledge Editing Benchmark Emphasizing Modality Consistency** [[Paper](https://arxiv.org/abs/2406.13219)]
  - *Authors:* Junzhe Zhang, Huixuan Zhang, Xunjian Yin, et al. · *Benchmarks:* MC-MKE · *Tags:* `multimodal`
  - *Key Mechanism / Focus:* Visual-textual knowledge decomposition benchmark for modality consistency
  - *Details:* Presents MC-MKE, a fine-grained multimodal knowledge editing benchmark decomposing knowledge into visual and textual components to independently correct misreading and misrecognition errors. Evaluating four multimodal editors reveals substantial limitations in maintaining modality consistency across edited components.
- **[NeurIPS 2024]** **VLKEB: A Large Vision-Language Model Knowledge Editing Benchmark** [[Paper](https://arxiv.org/abs/2403.07350)] [[Code](https://github.com/VLKEB/VLKEB)]
  - *Authors:* Han Huang, Haitian Zhong, Tao Yu, et al. · *Benchmarks:* VLKEB · *Tags:* `multimodal`, `knowledge-graph`
  - *Key Mechanism / Focus:* Multimodal KG-grounded LVLM editing benchmark with extended multi-hop portability
  - *Details:* Introduces VLKEB, a large vision-language model knowledge editing benchmark built by binding images to a multi-modal knowledge graph and extending the Portability metric across multi-hop entity-related queries. Evaluates editing methods across five LVLMs, exposing sharp degradation as portability hop depth increases.

---

## 4. Hybrid Methods (Parametric Alignment / Adapters + External Memory / KG)

*Methods that combine parameter updates (SFT/RL alignment, routed LoRA adapters, hyperbolic/hypergraph neural priors, or symbolic-neural co-editing) with an external edit memory, dynamic KG, or rule store at inference time (13 papers).*

- **[ACL 2026]** **CRAFT / KEDAS** — *Aligning Language Models with Real-time Knowledge Editing* [[Paper](https://arxiv.org/abs/2508.01302)] [[Code](https://github.com/JamyDon/CRAFT-KEDAS)]
  - *Authors:* Chenming Tang, Yutong Yang, Kexue Wang, et al. · *Benchmarks:* CRAFT · *Tags:* `temporal`, `real-world`
  - *Key Mechanism / Focus:* Diverse edit augmentation alignment with self-adaptive post-alignment inference
  - *Details:* Introduces CRAFT, a dynamic real-world KE benchmark evaluating temporal locality, common-sense locality, composite portability, and alias portability. Also proposes KEDAS, a knowledge editing alignment paradigm combining diverse edit augmentation with self-adaptive post-alignment inference, substantially outperforming prior methods on CRAFT and standard benchmarks.
- **[arXiv 2026]** **CRANE: Knowledge Editing for Reasoning MLLMs** [[Paper](https://arxiv.org/abs/2606.09033)]
  - *Authors:* Han Huang, Hao Wang, Mengqi Zhang, et al. · *Benchmarks:* ReasonEdit-Bench, MMEVOKE · *Tags:* `multimodal`, `reasoning-models`, `conflict`
  - *Key Mechanism / Focus:* Modality-aware dual-library retrieval paired with SFT and GRPO Cognitive Routing Reward
  - *Details:* Exposes Structural Collapse, Cognitive Dissonance, and Shallow Internalization when editing CoT reasoning MLLMs, introducing ReasonEdit-Bench with multi-hop portability tests. Proposes CRANE, combining modality-aware dual-library retrieval (no per-edit weight updates) with SFT and GRPO Cognitive Routing Reward, achieving 96.9% Grounded Success and 96.9% intermediate-entity multi-hop usage.
- **[KDD 2026]** **HyperPatch: Sequential Knowledge Editing Under n-ary Structural Drift** [[Paper](https://arxiv.org/abs/2606.03179)] [[Code](https://github.com/Kevin20010912/HyperPatch)]
  - *Authors:* Yu-Kai Chan, Wen-Sheng Lien, Dong-Ting Yao, et al. · *Benchmarks:* MQuAKE-CF, MQuAKE-T · *Tags:* `knowledge-graph`, `lifelong`, `temporal`, `event`, `conflict`
  - *Key Mechanism / Focus:* Hypergraph neural structural priors, SimHash conflict alignment, and Topological LoRA Adaptation
  - *Details:* Addresses N-ary Structural Drift in sequential knowledge editing where binary triple reification breaks event atomicity. HyperPatch combines HGNN contrastive structural priors, SimHash-based topological alignment with Topological LoRA Adaptation, and fused manifold reasoning, achieving 96.24% and 21.06% relative Hop-wise Accuracy gains over top baselines on MQuAKE-CF and MQuAKE-T.
- **[ACL 2026]** **CoT2Edit** — *Learning to Edit Knowledge via Instruction-based Chain-of-Thought Prompting* [[Paper](https://arxiv.org/abs/2604.05540)] [[Code](https://github.com/FredJDean/CoT2Edit)]
  - *Authors:* Jinhu Fu, Yan Bai, Longzhu He, et al. · *Tags:* `unstructured`, `agent`, `real-world`
  - *Key Mechanism / Focus:* SFT and GRPO alignment for Chain-of-Thought reasoning over RAG-retrieved edits
  - *Details:* Proposes CoT2Edit, training LLMs via SFT and GRPO on agent-generated Chain-of-Thought instructions over structured and unstructured edits, paired with inference-time RAG retrieval. Enables reasoning over dynamically retrieved knowledge updates, achieving strong generalization across six diverse KE scenarios with one training round on three open-source LLMs.
- **[Findings of ACL 2026]** **Reason-KE++: Aligning the Process, Not Just the Outcome, for Faithful LLM Knowledge Editing** [[Paper](https://arxiv.org/abs/2511.12661)] [[Code](https://github.com/YukinoshitaKaren/Reason-KE)]
  - *Authors:* Yuchen Wu, Liang Ding, Li Shen, et al. · *Benchmarks:* MQuAKE-CF-3k
  - *Key Mechanism / Focus:* SFT+RL with Stage-aware Reward supervising intermediate multi-hop steps
  - *Details:* Identifies a faithfulness gap in SFT-based Reason-KE and shows outcome-only RL collapses intermediate reasoning (19.00% hop accuracy). Proposes Reason-KE++, an SFT+RL framework using a Stage-aware Reward over decomposition and sub-answer correctness, achieving 95.48% on MQuAKE-CF-3k (+5.28%).
- **[arXiv 2026]** **RRDA** — *When to Write and When to Suppress: Route-Specialized Dual Adapters for Memory-Assisted Knowledge Editing* [[Paper](https://arxiv.org/abs/2606.14668)]
  - *Authors:* Baijia Zhang, Yining Huang · *Benchmarks:* CounterFact, ZsRE, MQuAKE-CF · *Models:* Llama-3.1-8B-Instruct, Qwen3-8B · *Tags:* `counterfactual`
  - *Key Mechanism / Focus:* Relevance-routed dual edit and locality LoRA adapters over retrieved edit memory
  - *Details:* Studies memory-assisted knowledge editing's reliability-locality tradeoff by proposing RRDA, which uses a relevance router to dispatch prompts to an edit adapter (for new objects) or a locality adapter (to suppress edits). On Llama-3.1-8B-Instruct and Qwen3-8B, RRDA reaches 0.9922 probability-preference accuracy on MQuAKE-CF and improves CounterFact and ZsRE.
- **[NeurIPS 2025]** **MemEIC: A Step Toward Continual and Compositional Knowledge Editing** [[Paper](https://arxiv.org/abs/2510.25798)] [[Code](https://github.com/MemEIC/MemEIC)]
  - *Authors:* Jin Seong, Jiyun Park, Wencke Liermann, et al. · *Tags:* `multimodal`, `lifelong`
  - *Key Mechanism / Focus:* Dual external memory, dual LoRA adapters, and selective knowledge connector
  - *Details:* Addresses continual and compositional knowledge editing (CCKE) across vision and text in LVLMs. Proposes MemEIC, a hybrid editor combining dual cross-modal external retrieval memories, disentangled modality-specific LoRA adapters, and a selectively activated knowledge connector for compositional reasoning, improving complex multimodal QA while preserving prior edits.
- **[Findings of ACL 2025]** **HYPE** — *Model Editing with Graph-Based External Memory* [[Paper](https://arxiv.org/abs/2505.18343)] [[Code](https://github.com/yashkumaratri/HYPE)]
  - *Authors:* Yash Kumar Atri, Ahmed Alaa, Thomas Hartvigsen · *Benchmarks:* MQuAKE · *Models:* GPT-J, GPT2-XL · *Tags:* `knowledge-graph`, `lifelong`, `counterfactual`
  - *Key Mechanism / Focus:* Poincaré hyperbolic knowledge graph, Möbius updates, and gradient-masked parameter stabilization
  - *Details:* Proposes HYPE, a hyperbolic parameter editing framework using Poincaré knowledge-triple embeddings, Möbius-transformed edit propagation, and dual stabilization via gradient masking and periodic GNN resetting. Experiments on CounterFact, CounterFact+, and MQuAKE with GPT-J and GPT2-XL improve edit stability, factual accuracy, and multi-hop reasoning.
- **[Findings of EMNLP 2025]** **Reason-KE** — *Robust Knowledge Editing via Explicit Reasoning Chains for Distractor-Resilient Multi-Hop QA* [[Paper](https://arxiv.org/abs/2509.01468)] [[Code](https://github.com/YukinoshitaKaren/Reason-KE)]
  - *Authors:* Yuchen Wu, Liang Ding, Li Shen, et al. · *Benchmarks:* MQuAKE-CF · *Models:* Qwen2.5-7B · *Tags:* `counterfactual`
  - *Key Mechanism / Focus:* End-to-end training of four-stage distractor-filtering reasoning chains
  - *Details:* Reason-KE trains an LLM end-to-end to follow four explicit reasoning-chain stages—fact acknowledgment, relevance determination, selective application, and final reasoning—to filter distractors in a single pass. Trained on MQuAKE-CF with irrelevant facts, it raises Qwen2.5-7B multi-hop QA accuracy to 90.2% with only a 6.3% drop under heavy distraction.
- **[Findings of EMNLP 2025]** **StepKE: Stepwise Knowledge Editing for Multi-Hop Question Answering** [[Paper](https://aclanthology.org/2025.findings-emnlp.409/)]
  - *Authors:* Jaewook Lee, Dahyun Jung, Heu-Jeoung Lim · *Tags:* `knowledge-graph`
  - *Key Mechanism / Focus:* Stepwise subquestion decomposition, KG fact retrieval, and context-aware fine-tuning
  - *Details:* Addresses inconsistent multi-hop edit propagation caused by failing to integrate edited and pre-existing facts. StepKE decomposes multi-hop questions into sequential single-hop subquestions, retrieves edited and background facts from an external knowledge graph per step, and applies context-aware prompting with fine-tuning.
- **[ACL 2024]** **LTE** — *Learning to Edit: Aligning LLMs with Knowledge Editing* [[Paper](https://arxiv.org/abs/2402.11905)] [[Code](https://github.com/YJiangcm/LTE)]
  - *Authors:* Yuxin Jiang, Yufei Wang, Chuhan Wu, et al. · *Benchmarks:* MQuAKE, RippleEdits · *Tags:* `lifelong`
  - *Key Mechanism / Focus:* Parallel-data alignment fine-tuning paired with retrieval-based edit inference
  - *Details:* Proposes Learning to Edit (LTE), a two-phase framework addressing editors' inability to combine updated knowledge with inherent knowledge. LTE fine-tunes LLMs on curated parallel alignment data to apply edits while preserving out-of-scope knowledge, then uses retrieval at inference for fast batch and sequential editing.
- **[arXiv 2024]** **RULE-KE** — *Leveraging Logical Rules in Knowledge Editing: A Cherry on the Top* [[Paper](https://arxiv.org/abs/2405.15452)]
  - *Authors:* Keyuan Cheng, Muhammad Asif Ali, Shu Yang, et al. · *Benchmarks:* RKE-EVAL · *Tags:* `logical-rules`
  - *Key Mechanism / Focus:* Logical rule discovery to infer and propagate correlated knowledge updates
  - *Details:* Proposes RULE-KE, a plug-in framework for multi-hop QA under knowledge editing that mines logical rules to infer and update correlated facts entailed by an edit, overcoming plan-and-solve decomposition failures. Boosts parameter-based and memory-based editors by up to 92% and 112.9% on existing benchmarks and RKE-EVAL.
- **[LLM+KG@VLDB 2024]** **OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System** [[Paper](https://arxiv.org/abs/2409.07497)] [[Code](https://github.com/zjunlp/OneEdit)]
  - *Authors:* Ningyu Zhang, Zekun Xi, Yujie Luo, et al. · *Benchmarks:* American politicians dataset, Academic figures dataset · *Models:* GPT-J-6B, Qwen2-7B · *Tags:* `knowledge-graph`, `conflict`, `logical-rules`, `reversal`
  - *Key Mechanism / Focus:* KG-backed conflict rollback and triple augmentation for neural LLM editing
  - *Details:* Presents a neural-symbolic collaborative editing system combining a symbolic KG Controller (with conflict rollback and logical-rule/KG triple augmentation) and neural LLM editors (MEMIT, GRACE); achieves 0.950–0.991 portability (including one-hop multi-hop and reverse) on GPT-J-6B and Qwen2-7B.

---

## 5. Non-Parametric (Parameter-Preserving) Multi-Hop KE Baselines & Frameworks

*While the primary focus of this list is parametric editing, non-parametric (weight-frozen) approaches serve as crucial performance upper-bounds and baselines on MQuAKE, RippleEdits, and temporal/multimodal benchmarks.*


### 5.1 External Edit Memory & Retrieval

*Decompose-retrieve-verify pipelines (building on MeLLo from MQuAKE), programmable scope detectors, graph/associative edit memories, and entity-aware inference-time routing (11 papers).*

- **[AAAI 2026]** **ALEX:A Light Editing-knowledge Extractor** [[Paper](https://arxiv.org/abs/2511.14018)]
  - *Authors:* Minghu Wang, Shuliang Zhao, Yuanyuan Zhao, et al. · *Benchmarks:* MQuAKE
  - *Key Mechanism / Focus:* Clustered hierarchical memory with inferential query synthesis and two-stage adjudication
  - *Details:* Proposes ALEX, a lightweight non-parametric editor using a semantically clustered hierarchical memory that cuts retrieval complexity from O(N) to O(K+N/C). Combines Inferential Query Synthesis and two-stage Dynamic Evidence Adjudication, improving MultiHop-ACC and HopWise-ACC on MQuAKE while reducing search space by over 80%.
- **[Findings of ACL 2026]** **EAIR: Entity-aware Inference-Time Knowledge Routing for Multi-Hop Knowledge Editing** [[Paper](https://aclanthology.org/2026.findings-acl.873)] [[Code](https://github.com/won12055/EAIR)]
  - *Authors:* Jung-yull Lee, Kun-Hui Lee, Gyun Lee, et al. · *Benchmarks:* MQuAKE · *Tags:* `conflict`
  - *Key Mechanism / Focus:* Entity-aware retrieval, evidence-conditioned contrastive decoding, and reflection routing
  - *Details:* Targets paraphrase sensitivity in in-context multi-hop knowledge editing via entity-referential query decomposition, entity-aware retrieval, evidence-conditioned contrastive decoding, and refusal-style reflection-based knowledge routing. Achieves the highest strict-case accuracy in 11 of 12 MQuAKE evaluation settings across model scales.
- **[AAAI 2026]** **ToE** — *Mitigating Error Accumulation in Knowledge Editing for Multi-Hop Question Answering* [[Paper](https://doi.org/10.1609/aaai.v40i37.40344)]
  - *Authors:* Jia-Xin Guo, Hao Sun, Wen-Hao Zhang, et al. · *Benchmarks:* MQuAKE-CF, DUNE · *Tags:* `conflict`, `counterfactual`
  - *Key Mechanism / Focus:* Tree-structured BFS beam search with retrieval and objective observer
  - *Details:* Targets error accumulation and confirmation bias in chain-structured multi-hop knowledge editing. Proposes Tree of Editing (ToE), a retrieval-enhanced framework using breadth-first expansion, score-guided beam search, and an objective observer for conflict detection, outperforming baselines on MQuAKE-CF and DUNE.
- **[arXiv 2026]** **TANSAR: Editable and Attributable Correlation Matrix Memories under Correlated Keys, with Rule-Constrained Multi-Hop Knowledge Editing** [[Paper](https://arxiv.org/abs/2611.12374)]
  - *Authors:* Abdulhady Abas Abdulla, Jiyan Salim Mahmud, Fatemeh Daneshfar, et al. · *Tags:* `logical-rules`, `knowledge-graph`, `erasure`
  - *Key Mechanism / Focus:* Horn-pruned DAG associative retrieval in Correlation Matrix Memories injected into frozen LMs
  - *Details:* Analyzes Correlation Matrix Memories under correlated keys and proposes TANSAR, which traverses a DAG, prunes invalid paths via Horn constraints, and injects verified path representations into a frozen LM with a selective-risk gate. Reduces multi-hop edit contradictions from 25.1% to 0.5%.
- **[arXiv 2026]** **RD-Forget** — *What Should an Agent Forget? Separating What Is Stored from What Is Used* [[Paper](https://arxiv.org/abs/2609.10263)]
  - *Authors:* Yuhang Li, Yuchen Li · *Tags:* `agent`, `temporal`, `erasure`
  - *Key Mechanism / Focus:* Rate-distortion query-conditioned memory view with same-slot replacement links
  - *Details:* RD-Forget is a training-free agent memory framework separating a retained observation archive from a query-conditioned answer view. A frozen LM curator groups facts into semantic slots, preserves multi-hop relations, and uses replacement links plus rate-distortion optimization to suppress superseded facts while enabling historical queries.
- **[Findings of EMNLP 2025]** **IRAKE** — *Avoiding Knowledge Edit Skipping in Multi-hop Question Answering with Guided Decomposition* [[Paper](https://arxiv.org/abs/2509.07555)]
  - *Authors:* Yi Liu, Xiangrong Zhu, Xiangyu Liu, et al.
  - *Key Mechanism / Focus:* Iterative retrieval-augmented editing with fact- and case-guided decomposition
  - *Details:* IRAKE addresses 'edit skipping' in retrieval-augmented multi-hop knowledge editing, caused by expression diversity and granularity mismatches between LLM problem-solving and edited memory. It performs iterative retrieval-augmented editing with question decomposition guided by both single edited facts and full edited cases, outperforming SOTA multi-hop KE baselines.
- **[arXiv 2025]** **SCR** — *Knowledge Updating? No More Model Editing! Just Selective Contextual Reasoning* [[Paper](https://arxiv.org/abs/2503.05212)]
  - *Authors:* Guoxiu He, Xin Song, Aixin Sun · *Tags:* `counterfactual`, `lifelong`
  - *Key Mechanism / Focus:* Scope detection against external KB with selective contextual reasoning
  - *Details:* Evaluates ten model editing methods across reliability, generalization, locality, and portability, exposing severe failures in multi-hop reasoning and continuous updates. Proposes Selective Contextual Reasoning (SCR), which keeps weights frozen, checks if queries fall within an external knowledge base, and contextualizes relevant updates for reasoning.
- **[COLING 2025]** **MQA-KEAL: Multi-hop Question Answering under Knowledge Editing for Arabic Language** [[Paper](https://arxiv.org/abs/2409.12257)] [[Code](https://github.com/asif6827/MQA-Keal)]
  - *Authors:* Muhammad Asif Ali, Nawal Daftardar, Mutayyaba Waheed, et al. · *Benchmarks:* MQUAKE-AR, MQA-AEVAL · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Question decomposition with iterative queries to structured external edit memory
  - *Details:* Extends multi-hop QA under knowledge editing to Arabic by introducing the MQUAKE-AR and MQA-AEVAL benchmarks alongside MQA-KEAL. MQA-KEAL stores edits as structured units in external memory, decomposes multi-hop questions into sub-problems, and iteratively queries memory and the LLM, outperforming baselines by a wide margin.
- **[Findings of EMNLP 2024]** **CLEVER-CKE** — *Cross-Lingual Multi-Hop Knowledge Editing* [[Paper](https://arxiv.org/abs/2407.10275)]
  - *Authors:* Aditi Khandelwal, Harman Singh, Hengrui Gu, et al. · *Benchmarks:* CROLIN-MQUAKE, CroLin-MQuAKE, MQuAKE-CF, MQuAKE-T · *Tags:* `multilingual`, `counterfactual`, `temporal`
  - *Key Mechanism / Focus:* Contrastive language-aware retrieve-verify-generate external edit memory
  - *Details:* Formulates cross-lingual multi-hop knowledge editing with the parallel CROLIN-MQUAKE benchmark across eight languages, revealing sharp drops versus English editing. Proposes CLEVER-CKE, a retrieve-verify-generate framework with language-aware and hard-negative contrastive objectives for cross-lingual retrieval and verification, achieving up to 30% gains over prior methods.
- **[ACL 2024]** **PokeMQA: Programmable knowledge editing for Multi-hop Question Answering** [[Paper](https://arxiv.org/abs/2312.15194)] [[Code](https://github.com/Hengrui-Gu/PokeMQA)]
  - *Authors:* Hengrui Gu, Kaixiong Zhou, Xiaotian Han, et al.
  - *Key Mechanism / Focus:* Decoupled LLM question decomposition with detached trainable scope detector
  - *Details:* Proposes PokeMQA to decouple multi-hop question decomposition from edit-conflict checking in knowledge editing. Prompts the LLM to decompose multi-hop queries while querying a detached trainable scope detector for external conflict signals to modulate generation, outperforming prior editors across three LLM backbones and two benchmarks.
- **[CIKM 2024]** **RAE** — *Retrieval-enhanced Knowledge Editing in Language Models for Multi-Hop Question Answering* [[Paper](https://arxiv.org/abs/2403.19631)] [[Code](https://github.com/sycny/RAE)]
  - *Authors:* Yucheng Shi, Qiaoyu Tan, Xuansheng Wu, et al. · *Benchmarks:* MQuAKE
  - *Key Mechanism / Focus:* Mutual-information-based chain retrieval with fact pruning for in-context editing
  - *Details:* Proposes Retrieval-Augmented model Editing (RAE) for multi-hop QA, which retrieves edited fact chains via mutual-information maximization leveraging LLM reasoning rather than pure similarity search. Includes a redundancy-pruning strategy before in-context learning to boost accuracy and reduce hallucination.

### 5.2 Dynamic Knowledge Graphs & Symbolic Reasoning

*Storing edits inside dynamic (or temporal/multimodal) knowledge graphs with conflict resolution, SPARQL/symbolic traversal, and ripple-control graphs (9 papers).*

- **[AAAI 2026]** **EchoEdit: Consistent Multi-Hop Question Answering via Ripple Control in Knowledge Editing** [[Paper](https://doi.org/10.1609/aaai.v40i23.39013)] [[Code](https://github.com/jinweiAi/EchoEdit)]
  - *Authors:* Jin-Wei Shi, Wen-Xuan Huang, Yu Xing, et al. · *Benchmarks:* MQuAKE, RippleEdits · *Tags:* `knowledge-graph`, `logical-rules`, `conflict`
  - *Key Mechanism / Focus:* RippleGraph region modeling with dynamic diffusion rules and distilled CoT planner
  - *Details:* Mitigates old-new knowledge conflicts and reasoning-chain shifts in multi-hop knowledge editing. EchoEdit builds a RippleGraph of affected regions with a dynamic RippleRule generator to constrain propagation, paired with a distilled CoT planner for RippleGraph-guided reasoning, outperforming baselines on MQuAKE and RippleEdits.
- **[Findings of ACL 2026]** **G-HiRel: Enhancing the Adaption to Knowledge Updating for Large Language Model Reasoning** [[Paper](https://aclanthology.org/2026.findings-acl.1561)] [[Code](https://github.com/HJJ-designed/G-HiRel)]
  - *Authors:* Yu-Dai Pan, Jiajie Hong, Tianzhe Zhao, et al. · *Benchmarks:* MQuAKE · *Tags:* `knowledge-graph`
  - *Key Mechanism / Focus:* Hierarchical instruction generation and semantic relational path retrieval over edited KGs
  - *Details:* Proposes G-HiRel, a non-parametric framework using edited knowledge graphs as external memory for LLM reasoning under large-scale knowledge updates. It generates hierarchical instructions from questions, retrieves entity-independent relational path candidates via semantic selection, and instantiates top paths into the LLM, improving accuracy and interpretability on three benchmarks including MQuAKE.
- **[AAAI 2026]** **Hybrid-DMKG: A Hybrid Reasoning Framework over Dynamic Multimodal Knowledge Graphs for Multimodal Multihop QA with Knowledge Editing** [[Paper](https://arxiv.org/abs/2512.00881)] [[Code](https://github.com/YuanLi95/Hybrid-DMKG)]
  - *Authors:* Li Yuan, Qingfei Huang, Bingshan Zhu, et al. · *Benchmarks:* MMQAKE · *Tags:* `multimodal`, `knowledge-graph`
  - *Key Mechanism / Focus:* Dynamic multimodal KG with parallel relation-linking and LVLM-RAG reasoning
  - *Details:* Introduces MMQAKE, the first 2-5-hop multimodal KE benchmark testing intermediate steps and visually rephrased inputs, alongside Hybrid-DMKG. Hybrid-DMKG decomposes questions, retrieves facts from a dynamic multimodal KG, and fuses parallel relation-linking and LVLM-RAG reasoning paths, outperforming prior MKE methods on MMQAKE.
- **[arXiv 2026]** **StateGraph** — *A State Change Is Local, Its Consequences Are Not: Dependency-Aware State Revision for Long-Term Agent Memory* [[Paper](https://arxiv.org/abs/2611.02912)]
  - *Authors:* Yi-Qi Wang, Tong-Yuan Zhao, Jia-Qi Zhang, et al. · *Benchmarks:* StateChangeBench · *Tags:* `agent`, `knowledge-graph`, `lifelong`, `counterfactual`
  - *Key Mechanism / Focus:* Counterfactual-verified state dependency graph for cascading agent memory revision
  - *Details:* Addresses cascading consequences of fact changes in long-term agent memory. StateGraph recovers an evolving state dependency graph via counterfactual verification and invalidates dependent beliefs lacking independent support, beating CUPMem by +6.9 pp Impact-F1 at depth 1 and +26.0 pp at depth 3+ on StateChangeBench.
- **[CSAI 2025]** **Bidirectional-Edit** — *Bidirectional Multi-Hop Expansion Challenges in Knowledge Editing for Large Language Models* [[Paper](https://doi.org/10.1145/3788149.3788216)]
  - *Authors:* Zhengyang Wang, Haoxue Wang, Chao Wang, et al. · *Benchmarks:* BidirectionalCounterfact · *Tags:* `knowledge-graph`, `counterfactual`, `agent`
  - *Key Mechanism / Focus:* Auxiliary knowledge graph network with RL graph reasoning agent
  - *Details:* Formalizes bidirectional multi-hop expansion in LLM knowledge editing and introduces the BidirectionalCounterfact benchmark. Proposes Bidirectional-Edit, combining an auxiliary knowledge graph network with an RL-based graph reasoning agent to enforce structural constraints and improve multi-hop relational consistency and propagation over existing baselines.
- **[arXiv 2025]** **CAPE-KG** — *Consistency-Aware Parameter-Preserving Knowledge Editing Framework for Multi-Hop Question Answering* [[Paper](https://arxiv.org/abs/2509.18655)]
  - *Authors:* Lingwen Deng, Yifei Han, Shijie Li, et al. · *Benchmarks:* MQuAKE · *Tags:* `knowledge-graph`
  - *Key Mechanism / Focus:* Consistency-aware KG construction, case-isolated updates, and intent-aligned retrieval
  - *Details:* CAPE-KG addresses knowledge contamination, unstable updates, and misaligned retrieval in KG-based parameter-preserving knowledge editing (PPKE) for multi-hop QA. It enforces consistency across KG construction, update, and retrieval to maintain coherent reasoning over edited and unedited facts, improving multi-hop QA accuracy on MQuAKE.
- **[AAAI 2025]** **KEDKG** — *Knowledge Editing with Dynamic Knowledge Graphs for Multi-Hop Question Answering* [[Paper](https://arxiv.org/abs/2412.13782)] [[Code](https://github.com/ABi-dot/Kedkg)]
  - *Authors:* Yifan Lu, Yigeng Zhou, Jing Li, et al. · *Tags:* `knowledge-graph`, `conflict`
  - *Key Mechanism / Focus:* Dynamic conflict-resolving knowledge graph with detector-guided graph retrieval
  - *Details:* Proposes KEDKG, a parameter-preserving multi-hop QA editor that autonomously constructs a dynamic knowledge graph to store edited facts and resolve knowledge conflicts. Uses an entity/relation detector and fine-grained graph retrieval to augment LLM generation, outperforming prior editors on dynamic multi-hop benchmarks.
- **[Findings of EMNLP 2024]** **GMeLLo** — *LLM-Based Multi-Hop Question Answering with Knowledge Graph Integration in Evolving Environments* [[Paper](https://arxiv.org/abs/2408.15903)]
  - *Authors:* Ruirui Chen, Weifeng Jiang, Chengwei Qin, et al. · *Benchmarks:* MQuAKE · *Tags:* `knowledge-graph`, `lifelong`
  - *Key Mechanism / Focus:* LLM-to-KG triple extraction and structured query reasoning over dynamic KG
  - *Details:* Introduces GMeLLo, a non-parametric knowledge editing framework pairing an external knowledge graph with LLM language understanding. LLMs convert updated facts into triples to update the KG and translate multi-hop questions into structured KG queries for sequential reasoning, substantially outperforming baselines on MQuAKE under extensive edits.
- **[COLM 2024]** **TEMPLE-MQA** — *Multi-hop Question Answering under Temporal Knowledge Editing* [[Paper](https://arxiv.org/abs/2404.00492)]
  - *Authors:* Keyuan Cheng, Gang Lin, Haoyang Fei, et al. · *Benchmarks:* TKEMQA · *Tags:* `temporal`, `knowledge-graph`
  - *Key Mechanism / Focus:* Time-aware graph edit store with structural retrieval and joint reasoning
  - *Details:* Addresses multi-hop QA under temporal knowledge editing by proposing TEMPLE-MQA, which stores edits in a structured time-aware graph (TAG) and performs inference-path planning, structural retrieval, and joint reasoning. Also introduces TKEMQA, a benchmark for multi-hop QA with explicit temporal scopes.

### 5.3 In-Context Editing, Chain-of-Thought & Multi-Agent Reasoning

*CoT editing, semantic-analysis compilers, decoupled masked reasoning, demonstration selection, RL-guided in-context editing, and critic-guided multi-agent backtracking (16 papers).*

- **[Knowledge-Based Systems 2026]** **DeCO: A training-free framework for in-context knowledge editing via incremental reasoning** [[Paper](https://doi.org/10.1016/j.knosys.2026.116292)]
  - *Authors:* Haoyu Xu, Yu-Liang Liang, Yi-Zhou Dang, et al.
  - *Key Mechanism / Focus:* Training-free in-context knowledge editing via incremental reasoning
  - *Details:* Proposes DeCO, a training-free in-context knowledge editing framework that uses incremental reasoning to integrate newly injected facts into multi-step deduction while mitigating conflicts with parametric memory.
- **[ICIC 2026]** **Interference-Aware DecKER: Robust Multi-hop Knowledge Editing under Batch Settings** [[Paper](https://doi.org/10.1007/978-981-92-3426-4_30)]
  - *Authors:* Ying-Bo Yao, Zhen Zhao · *Tags:* `conflict`, `lifelong`
  - *Key Mechanism / Focus:* Edit-interaction modeling for interference-aware batch in-context editing
  - *Details:* Extends the DecKER in-context multi-hop knowledge editing framework to batch editing settings by modeling edit-to-edit interactions and mitigating cross-edit interference, preserving reasoning path integrity when multiple overlapping or conflicting facts are injected simultaneously.
- **[ICASSP 2026]** **KEDS** — *Knowledge Editing with Demonstration Selection for Multi-Hop Question Answering* [[Paper](https://doi.org/10.1109/icassp55912.2026.11462495)]
  - *Authors:* Haiyang Zhao, Jiyong Li, Chaohong Tan, et al.
  - *Key Mechanism / Focus:* Dynamic demonstration selection via semantic similarity and latent concept modeling
  - *Details:* Addresses multi-hop QA failures in in-context knowledge editing caused by static demonstration templates during sub-question decomposition. Proposes KEDS, which dynamically selects in-context demonstrations using semantic similarity and latent concept modeling to better align reasoning steps with edited facts.
- **[arXiv 2026]** **MIRAGE: A Framework for Multi-hop Reasoning under Dynamic Knowledge Injection** [[Paper](https://arxiv.org/abs/2611.24058)]
  - *Authors:* Heyang Xu, HanWen Hao, Haifeng Wang, et al. · *Benchmarks:* NEXUS · *Tags:* `conflict`
  - *Key Mechanism / Focus:* P(True)-based confidence routing and template-guided correction for multi-hop knowledge injection
  - *Details:* Introduces NEXUS, a multi-hop QA benchmark combining conflicting updates and novel knowledge injection, alongside MIRAGE, a training-free framework. Using P(True)-based confidence routing in a Correlation-aware Dual-path Reasoner and a template corrector, MIRAGE improves hop-level and final-answer accuracy across four LLM families.
- **[Findings of ACL 2026]** **CARE** — *Multi-Hop Knowledge Editing via Critic-Guided Multi-Agent Reasoning* [[Paper](https://aclanthology.org/2026.findings-acl.853/)]
  - *Authors:* Xu-Dong Li, Yu-Hang Tian, Dan-Dan Song, et al. · *Benchmarks:* MQuAKE-2002, MQuAKE-hard · *Tags:* `agent`
  - *Key Mechanism / Focus:* Critic-guided backtracking and Selector filtering in multi-agent reasoning
  - *Details:* Proposes CARE, a closed-loop post-edit multi-agent reasoning framework for multi-hop knowledge editing. A Selector agent retrieves low-noise candidate pools from the edit store, while a Critic agent verifies step-wise correctness and global coherence with bounded backtracking to prevent cascading errors on MQuAKE-2002 and MQuAKE-hard.
- **[arXiv 2026]** **Many Steps into One: Reasoning Contraction and the Limits of Safe Memory Reuse for LLM Agents** [[Paper](https://arxiv.org/abs/2610.17544)]
  - *Authors:* Jianghong Zhou, Hao Rong, Chen Lin, et al. · *Tags:* `agent`
  - *Key Mechanism / Focus:* Likelihood-ratio change detection and live-reasoning certification for agent memory reuse
  - *Details:* Studies reasoning contraction in LLM agent memories, proving count-based trust heuristics fail to detect partial fact changes. Proposes likelihood-ratio change detection and live-reasoning certification; on five LLMs answering multi-hop questions over edited facts, baseline counters serve 7.0-13.5x more stale answers than certified memories.
- **[arXiv 2026]** **Shaping the Document, Not the Model: Optimized Suffixes for Context Following** [[Paper](https://arxiv.org/abs/2610.26236)]
  - *Authors:* Gia-Bao Dinh Ho, Sekh Mainul Islam, Masahiro Kaneko, et al. · *Tags:* `counterfactual`, `conflict`
  - *Key Mechanism / Focus:* Discrete token suffix optimization on documents for counterfactual context following
  - *Details:* Optimizes discrete document suffixes without model access at inference time so LLMs follow counterfactual documents over parametric knowledge, extending objectives to multi-hop questions and multi-turn conversations. Across three instruction-tuned model families, learned suffixes transfer to unseen passages and match activation steering.
- **[SIGIR 2026]** **Tokens to Types: Context Editing with Selective Entity Abstraction for Grounded Generation** [[Paper](https://doi.org/10.1145/3805712.3809711)]
  - *Authors:* Rounak Sharma, Debabrata Mahapatra, S. Saini · *Tags:* `conflict`, `counterfactual`, `reasoning-models`
  - *Key Mechanism / Focus:* Inference-time typed entity abstraction over context-question overlaps
  - *Details:* Proposes a training-free context-editing framework that replaces entities appearing in both context and question with typed, indexed identifiers to suppress parametric prior bias. On counterfactual and multi-hop knowledge-conflict benchmarks (0.5B-18B models), it improves accuracy up to 25% over instruct and 13% over reasoning models.
- **[Findings of EMNLP 2026]** **MO-IKE** — *Towards Reliable, Generalizable, and Specific In-Context Knowledge Editing via Multi-Objective Reinforcement Learning* [[Paper](https://arxiv.org/abs/2608.25100)] [[Code](https://github.com/wmd3i/MO-IKE)]
  - *Authors:* Xuzhong Wang, Maiqi Jiang, Tejal Nair, et al. · *Models:* Llama-3.2
  - *Key Mechanism / Focus:* Constrained MDP multi-objective RL for in-context edit prompt construction
  - *Details:* Frames in-context knowledge editing prompt construction as a Constrained Markov Decision Process and trains a dynamic retriever via multi-objective RL to balance reliability, generality, and specificity; evaluates only single-hop benchmarks without multi-hop or portability testing.
- **[Findings of ACL 2025]** **DecKER** — *Decoupling Reasoning and Knowledge Injection for In-Context Knowledge Editing* [[Paper](https://arxiv.org/abs/2506.00536)] [[Code](https://github.com/bebr2/DecKER)]
  - *Authors:* Changyue Wang, Weihang Su, Qingyao Ai, et al. · *Tags:* `conflict`
  - *Key Mechanism / Focus:* Masked reasoning path generation decoupled from hybrid-retrieval edit resolution and validation
  - *Details:* Finds that in-context editing entangles external updates with internal parametric reasoning, degrading multi-hop performance. Proposes DecKER, which generates a masked reasoning path first and resolves knowledge edits via hybrid retrieval and model-based validation, significantly outperforming ICE baselines on multi-hop QA benchmarks.
- **[IJCAI 2025]** **CHECK** — *Knowledge Editing for Multi-Hop Question Answering Using Semantic Analysis* [[Paper](https://arxiv.org/abs/2508.00914)] [[Code](https://github.com/dominic-simon/CHECK)]
  - *Authors:* Dominic Simon, Rickard Ewetz
  - *Key Mechanism / Focus:* Compiler-inspired semantic analysis and logic optimization of reasoning chains
  - *Details:* CHECK addresses illogical decompositional reasoning chains in multi-hop QA knowledge editing by drawing a compiler analogy: it semantically analyzes reasoning chains before execution, revising inconsistent chains via logic optimization and higher-temperature re-prompting. Across four datasets, it improves multi-hop QA accuracy by an average of 22.8% over five baselines.
- **[EIECS 2025]** **Knowledge Editing in LLMs via KG-Guided Multi-Hop Decomposition and Masked CoT** [[Paper](https://doi.org/10.1109/EIECS67708.2025.11283615)]
  - *Authors:* Yi Yao, Zhen Zhao · *Benchmarks:* MQuAKE-CF, DUNE · *Models:* Llama-3-8B-Instruct, DeepSeek-8B · *Tags:* `knowledge-graph`, `conflict`
  - *Key Mechanism / Focus:* KG-guided Masked CoT decomposition with adaptive multi-level conflict detection
  - *Details:* This non-parametric framework decouples multi-hop reasoning from knowledge injection via KG-guided decomposition into a type-hinted Masked CoT skeleton, paired with hybrid retrieval and Adaptive Multi-level Conflict Detection (AMCD) to replace only conflicted slots. On MQuAKE-CF and DUNE with Llama-3-8B-Instruct and DeepSeek-8B, it outperforms ICE and CoT baselines while preserving locality.
- **[EMNLP 2025]** **EditCoT** — *Knowledge Editing through Chain-of-Thought* [[Paper](https://arxiv.org/abs/2412.17727)] [[Code](https://github.com/bebr2/EditCoT)]
  - *Authors:* Changyue Wang, Weihang Su, Qingyao Ai, et al. · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Iterative chain-of-thought refinement via a knowledge-guided CoT editor
  - *Details:* Proposes EditCoT, a non-parametric knowledge editing framework addressing brittle few-shot decomposition in in-context multi-hop editors. Generates an initial chain-of-thought and iteratively refines reasoning steps using a CoT editor grounded in updated knowledge, improving cross-task and multilingual generalization.
- **[Findings of EMNLP 2024]** **RIPPLECOT: Amplifying Ripple Effect of Knowledge Editing in Language Models via Chain-of-Thought In-Context Learning** [[Paper](https://arxiv.org/abs/2410.03122)] [[Code](https://github.com/zzhao71/RippleCOT)]
  - *Authors:* Zihao Zhao, Yuchen Yang, Yijiang Li, et al. · *Benchmarks:* MQuAKE-cf · *Models:* Vicuna-7B · *Tags:* `counterfactual`
  - *Key Mechanism / Focus:* Chain-of-Thought in-context demonstrations decomposing multi-hop logic over edited facts
  - *Details:* Proposes RIPPLECOT, an in-context learning editor that augments demonstrations with explicit Chain-of-Thought reasoning to decompose multi-hop logic across chains of edited facts. Overcomes the weakness of naive ICL editing and achieves 7.8% to 87.1% accuracy gains on ripple-effect benchmarks.
- **[arXiv 2024]** **StruEdit: Structured Outputs Enable the Fast and Accurate Knowledge Editing for Large Language Models** [[Paper](https://arxiv.org/abs/2409.10132)] [[Code](https://github.com/byronBBL/StruEdit)]
  - *Authors:* Baolong Bi, Shenghua Liu, Yiwei Wang, et al.
  - *Key Mechanism / Focus:* Structured triplet output generation with single-step outdated-fact removal and refilling
  - *Details:* Addresses token-localization and coherence failures when editing unstructured reasoning chains by proposing StruEdit. Prompts LLMs to generate structured reasoning triplets, removes potentially outdated triplets, and refills up-to-date knowledge in a single step, achieving higher accuracy and lower latency than baseline editors.
- **[arXiv 2024]** **MUNCH** — *Breaking Chains: Unraveling the Links in Multi-Hop Knowledge Unlearning* [[Paper](https://arxiv.org/abs/2410.13274)]
  - *Authors:* Minseok Choi, chaeHun Park, Dohyun Lee, et al. · *Tags:* `erasure`
  - *Key Mechanism / Focus:* Multi-hop query decomposition with subquestion uncertainty aggregation
  - *Details:* Shows that existing LLM unlearning methods fail to erase multi-hop knowledge when intermediate hops are unlearned. Proposes MUNCH, a plug-in approach that decomposes multi-hop queries into subquestions and leverages model uncertainty across sub-answers for final decision-making.

### 5.4 Constrained, Contrastive & Activation-Steering Decoding

*Inference-time decoding constraints, logit contrasting against stubborn parametric priors, validator-guided decoding, and activation steering (5 papers).*

- **[EMNLP 2026]** **VGD** — *Validator-Guided Decoding for Multi-Hop Knowledge Editing* [[Paper](https://aclanthology.org/2026.emnlp-main.454)] [[Code](https://github.com/JoveReCode/VGD)]
  - *Authors:* Shanbao Qiao, Xue-Bing Liu, Seung-Hoon Na
  - *Key Mechanism / Focus:* Test-time validator-guided decoding over edit-fact verification memory
  - *Details:* Identifies the generate-verification gap in multi-hop knowledge editing and proposes Validator-Guided Decoding (VGD), an editor-agnostic test-time decoding strategy. Using edit facts as verification memory, a trained validator scores candidate answers to selectively revise inconsistent predictions, improving hop-level consistency and accuracy over ICL and CoT baselines.
- **[ACL 2025]** **DeCK** — *Decoding by Contrasting Knowledge: Enhancing LLMs' Confidence on Edited Facts* [[Paper](https://arxiv.org/abs/2405.11613)] [[Code](https://github.com/byronBBL/DeCK)]
  - *Authors:* Baolong Bi, Shenghua Liu, Lingrui Mei, et al. · *Benchmarks:* MQuAKE · *Models:* LLaMA3-8B-instruct · *Tags:* `conflict`
  - *Key Mechanism / Focus:* Contrastive decoding between in-context edited logits and unedited parametric logits
  - *Details:* Analyzes why in-context editing (ICE) struggles with high-confidence pretrained 'stubborn knowledge' and proposes Decoding by Contrasting Knowledge (DeCK), which contrasts ICE-guided next-token logits against unedited parametric logits. Improves LLaMA3-8B-instruct performance on MQuAKE by up to 219%.
- **[ACL 2025]** **SAKE: Steering Activations for Knowledge Editing** [[Paper](https://arxiv.org/abs/2503.01751)] [[Code](https://github.com/axa-rev-research/knowledge-editing)]
  - *Authors:* Marco Scialanga, Thibault Laugel, Vincent Grari, et al. · *Tags:* `logical-rules`
  - *Key Mechanism / Focus:* Optimal-transport activation steering over paraphrase and implication distributions
  - *Details:* SAKE addresses poor contextual robustness and weak logical generalization in knowledge editing by modeling each edited fact as a distribution over paraphrases and logical implications. Using Optimal Transport, it steers inference-time activations across the fact distribution without modifying weights, outperforming baselines on robustness and implications.
- **[arXiv 2024]** **DeepEdit: Knowledge Editing as Decoding with Constraints** [[Paper](https://arxiv.org/abs/2401.10471)] [[Code](https://github.com/wangywUST/DeepEdit)]
  - *Authors:* Yiwei Wang, Muhao Chen, Nanyun Peng, et al. · *Benchmarks:* MQUAKE-2002, MQUAKE-HARD · *Tags:* `counterfactual`
  - *Key Mechanism / Focus:* Depth-first search constrained decoding over multi-hop reasoning steps
  - *Details:* Addresses multi-step reasoning hallucinations in knowledge editing by framing KE as depth-first search-based constrained decoding (DeepEdit) to enforce logical coherence with updated facts, without updating model weights. Also introduces MQUAKE-2002 and MQUAKE-HARD benchmarks, yielding substantial accuracy gains.
- **[Findings of ACL 2024]** **DISCO** — *Outdated Issue Aware Decoding for Reasoning Questions on Edited Knowledge* [[Paper](https://arxiv.org/abs/2406.02882)] [[Code](https://github.com/Acerkoo/DISCO)]
  - *Authors:* Zengkui Sun, Yijin Liu, Jiaan Wang, et al. · *Benchmarks:* zsRE
  - *Key Mechanism / Focus:* Contrastive decoding amplifying logit difference between edited and original models
  - *Details:* Identifies the outdated issue where edited models revert to pre-edit answers on reasoning questions. Proposes DISCO, a decoding strategy amplifying the token probability difference between edited and original models, outperforming prior SOTA by 12.99 F1 and cutting outdated responses to 5.78% on zsRE.

---

## 6. Related Knowledge Editing & Structural Unlearning Methods

*Adjacent parametric/hybrid knowledge editing and structural unlearning methods—spanning cross-lingual synchronization, multimodal neuron decoupling, over-attention/interference mitigation, and ripple-aware unlearning—that share mechanisms or portability evaluations with multi-hop KE (27 papers).*

- **[Information Processing & Management 2027]** **MIKE: a mechanistic interpretability knowledge editing method for large language models** [[Paper](https://doi.org/10.1016/j.ipm.2026.105292)] [[Code](https://github.com/jasonrichdarmawan/MIKE)] `Parametric`
  - *Authors:* Jason Rich Darmawan, Huan-Jie Tao, Anuk Indipa Kanakanam Gamage, et al. · *Benchmarks:* MQuAKE · *Models:* Llama, Qwen · *Tags:* `mechanistic`, `multilingual`
  - *Key Mechanism / Focus:* Mechanistic-interpretability-guided localized parameter knowledge editing
  - *Details:* Introduces MIKE, a mechanistic interpretability knowledge editing method for LLMs that targets localized internal components for factual updates. Companion experimental artifacts (clke-results/MIKE) include continual/multilingual evaluations alongside MQuAKE multi-hop benchmarks on Llama and Qwen models.
- **[IJCAI 2026]** **CPA** — *Causal Path Alignment: Anchoring the Optimization Trajectory for Controllable In-Parameter Knowledge Editing* [[Paper](https://arxiv.org/abs/2506.04042)] `Parametric`
  - *Authors:* Xiyu Liu, Zhengxiao Liu, Naibin Gu, et al.
  - *Key Mechanism / Focus:* Relation-aware causal path alignment constraining parameter update trajectories
  - *Details:* Diagnoses Subject-Dominant Memory Interference in single-hop parametric editing as a shortcut overfitting subject representations while bypassing relational context. Proposes Causal Path Alignment (CPA) to route parameter updates through relation-aware intermediate states, improving relation specificity and reducing side-effects without addressing multi-hop propagation.
- **[EACL 2026 Workshop (MME)]** **CLM-Bench: Benchmarking and Analyzing Cross-lingual Misalignment of LLMs in Knowledge Editing** [[Paper](https://arxiv.org/abs/2601.17397)] [[Code](https://github.com/kekeaii/CLM_bench)] `Analysis/Benchmark`
  - *Authors:* Yucheng Hu, Wei Zhou, Juesi Xiao · *Benchmarks:* CLM-Bench · *Models:* Llama-3, Qwen2 · *Tags:* `multilingual`, `counterfactual`, `mechanistic`
  - *Key Mechanism / Focus:* Culturally native bilingual CounterFact benchmark and edit-vector orthogonality analysis
  - *Details:* Introduces CLM-Bench, 1,010 culturally native Chinese CounterFact pairs aligned with English, to evaluate cross-lingual knowledge editing. Shows edits in one language fail to propagate to the other on Llama-3 and Qwen2 because Chinese and English edit vectors occupy nearly orthogonal layer-wise subspaces.
- **[ACL 2026]** **DECODE** — *Correct When Paired, Wrong When Split: Decoupling and Editing Modality-Specific Neurons in MLLMs* [[Paper](https://arxiv.org/abs/2606.17057)] [[Code](https://github.com/TingchaoFu/DECODE)] `Parametric`
  - *Authors:* Tingchao Fu, Wenkai Wang, Fanxiao Li, et al. · *Tags:* `multimodal`, `mechanistic`, `circuit`
  - *Key Mechanism / Focus:* Disentangling and localizing modality-specific neuron groups in MLLMs
  - *Details:* Studies editing decoupling failure in MLLMs, where multimodal edits fail to propagate to unimodal queries due to disentangled modality-specific pathways. Proposes DECODE to disentangle and localize modality-specific neuron groups for targeted updates, achieving consistent edits across multimodal and unimodal triggers.
- **[WWW 2026]** **EMSEdit: Efficient Multi-Step Meta-Learning-based Model Editing** [[Paper](https://arxiv.org/abs/2508.04012)] [[Code](https://github.com/xpq-tech/emsedit)] `Parametric`
  - *Authors:* Xiaopeng Li, Shasha Li, Xi Wang, et al. · *Tags:* `lifelong`
  - *Key Mechanism / Focus:* Multi-step backpropagation meta-learning with norm-based regularization
  - *Details:* EMSEdit improves meta-learning-based model editing in low-data regimes by using multi-step backpropagation (MSBP) per sample and norm-based regularization instead of costly KL divergence. It outperforms baselines in sequential and batch editing across two datasets and three LLMs, and demonstrates robustness on a secondary multi-hop reasoning editing task.
- **[arXiv 2026]** **CulturalBind** — *Evaluating Cultural Knowledge Editing in Vision-Language Models* [[Paper](https://arxiv.org/abs/2610.39602)] `Analysis/Benchmark`
  - *Authors:* Malvina Nikandrou, Georgios Pantazopoulos, Ioannis Konstas, et al. · *Benchmarks:* CulturalBind · *Tags:* `multimodal`, `lifelong`
  - *Key Mechanism / Focus:* Cross-modal cultural knowledge editing and sequential portability benchmark for VLMs
  - *Details:* Introduces CulturalBind (3.2K images, 1K concepts) to evaluate culture-aware concept editing in VLMs, finding that visual and textual knowledge are decoupled and existing editors show low cross-modal portability and rapid degradation under sequential editing.
- **[EMNLP 2026]** **GONE: Structural Knowledge Unlearning via Neighborhood-Expanded Distribution Shaping** [[Paper](https://arxiv.org/abs/2603.12275)] [[Dataset/Model](https://huggingface.co/datasets/GONE-Anonymous/GONE)] `Parametric`
  - *Authors:* Chahana Dahal, Ashutosh Balasubramaniam, Zuobin Xiong · *Benchmarks:* GONE · *Models:* LLaMA-3-8B, Mistral-7B · *Tags:* `erasure`, `knowledge-graph`
  - *Key Mechanism / Focus:* KG-neighborhood anchor-correlated distribution shaping for structural unlearning
  - *Details:* Introduces GONE, a KG-based unlearning benchmark disentangling direct removal, multi-hop reasoning leakage, and forgetting, alongside NEDS, which shapes distributions over anchor-correlated graph neighbors. On LLaMA-3-8B and Mistral-7B, NEDS achieves 1.000 unlearning efficacy and 0.839 locality.
- **[EMNLP 2026 Industry Track]** **GRAPHSU** — *Graph-Guided Selective Unlearning for Language Models: Controlling Support Routes Beyond Forget Seeds* [[Paper](https://arxiv.org/abs/2608.26743)] `Parametric`
  - *Authors:* Waqas Khan, Tabinda Sarwar, Jing-Yue Cong, et al. · *Benchmarks:* PISTOL · *Models:* GPT-2 Medium, Llama-3.2-3B-Instruct · *Tags:* `erasure`, `knowledge-graph`
  - *Key Mechanism / Focus:* Support-route graph propagation with graded neighbor forgetting strengths
  - *Details:* GRAPHSU expands LLM unlearning beyond forget seeds by building a weighted support-route graph and propagating graded forgetting pressure to high-risk neighboring examples, aliases, and paraphrases. Evaluated on TOFU and PISTOL with GPT-2 Medium and Llama-3.2-3B-Instruct, it reduces soft leakage by up to 49.5 percentage points over seed-only baselines.
- **[EMNLP 2026]** **InComeS: Integrating Compression and Selection Mechanisms into LLMs for Efficient Model Editing** [[Paper](https://arxiv.org/abs/2505.22156)] [[Code](https://github.com/Syon-Li/InComeS)] `Hybrid`
  - *Authors:* Shuaiyi Li, Zhisong Zhang, Yang Deng, et al. · *Benchmarks:* MQuAKE, WikiDataCounterfact, Extended ZsRE · *Tags:* `lifelong`, `unstructured`
  - *Key Mechanism / Focus:* Gist-token KV compression with trainable cross-attention selection over edit pools
  - *Details:* Addresses context-window bottlenecks in in-context editing by compressing each edit into a gist token's KV cache and adding cross-attention modules to dynamically select relevant gists. Evaluated across DUnE, Extended ZsRE (portability), WikiDataCounterfact (ripple effects), and MQuAKE multi-edit benchmarks.
- **[arXiv 2026]** **MAAT: Multi-phase Adapter-Aware Targeted Unlearning** [[Paper](https://arxiv.org/abs/2605.30514)] [[Code](https://github.com/SuryanshYagnik/Machine-Unlearning)] `Parametric`
  - *Authors:* Suryash Yagnik, Shubham Gaur, Saksham Thakur, et al. · *Benchmarks:* 5WBENCH · *Tags:* `erasure`
  - *Key Mechanism / Focus:* Multi-phase LoRA unlearning with gradient projection, SVD pruning, and KL repair
  - *Details:* Shows unlearning benchmarks under-represent Why-type causal questions (44% multi-hop chains) and introduces the 5,000-sample 5WBENCH. Proposes MAAT, a three-phase LoRA unlearning framework combining gradient-projected ascent, SVD rank pruning, task vector negation, and hybrid KL-hidden-state repair to advance the forget-retain Pareto frontier on causal knowledge.
- **[arXiv 2026]** **Making LLMs Truly Forget: Deep Unlearning by Searching, Selecting, and Severing Knowledge Paths** [[Paper](https://arxiv.org/abs/2609.34442)] `Parametric`
  - *Authors:* Jia-Lu Wang, Pei-Zhi Niu, Hao-Teng Yin, et al. · *Tags:* `erasure`, `knowledge-graph`
  - *Key Mechanism / Focus:* Latent and explicit path search with graph minimum-cut unlearning
  - *Details:* Addresses multi-hop recovery of unlearned facts by discovering explicit and latent reasoning paths, building a confidence-aware supporting subgraph, and applying a graph minimum cut to sever recovery paths before unlearning. Also introduces a confidence-calibrated KG extraction pipeline, achieving deeper forgetting while preserving utility.
- **[arXiv 2026]** **ScopeEdit** — *Multimodal Knowledge Edit-Scoped Generalization for Online Recursive MLLM Editing* [[Paper](https://arxiv.org/abs/2607.01978)] [[Code](https://github.com/lab-klc/ScopeEdit)] `Parametric`
  - *Authors:* Siyuan Li, Youyuan Zhang, Ruitong Liu, et al. · *Benchmarks:* VLKEB · *Tags:* `multimodal`, `lifelong`, `real-world`
  - *Key Mechanism / Focus:* Dual-branch orthogonal low-rank updates with Sherman-Morrison preconditioners
  - *Details:* Frames online multimodal knowledge editing as edit-scoped generalization to control propagation boundaries. Proposes ScopeEdit, decomposing weight updates into modality-local absorption and evidence-gated cross-modal generalization branches via orthogonal low-rank writes and Sherman-Morrison recursions, improving the transfer-locality trade-off on VLKEB.
- **[arXiv 2026]** **TASK Memory: Beyond Text-Only Memory with Activation Steering and Knowledge Editing against Memory Hallucination** [[Paper](https://arxiv.org/abs/2611.34762)] `Hybrid`
  - *Authors:* Jinkun Zhao, Yanjun Pu, Junle Wang, et al. · *Benchmarks:* MQuAKE · *Tags:* `agent`, `conflict`
  - *Key Mechanism / Focus:* Co-addressed text memory, activation steering gates, and removable knowledge edits
  - *Details:* Addresses agent memory hallucinations from parametric-context conflicts by pairing text notes with activation steering and removable knowledge edits sharing one in-model address. Across 8B-27B models, TASK cuts memory-ignoring below 1.5%, beats BM25 RAG by 16.4 pp, and adds 7.5 pp on MQuAKE.
- **[arXiv 2026]** **The Unlearning Mirage: A Dynamic Framework for Evaluating LLM Unlearning** [[Paper](https://arxiv.org/abs/2603.11266)] [[Code](https://sites.google.com/view/unlearningmirage/home)] `Analysis/Benchmark`
  - *Authors:* Raj Sanjay Shah, Jing Huang, K. Murugesan, et al. · *Tags:* `erasure`, `mechanistic`
  - *Key Mechanism / Focus:* Pre-unlearning knowledge elicitation for dynamic multi-hop unlearning stress-testing
  - *Details:* Proposes a dynamic unlearning evaluation framework that elicits pre-unlearning knowledge to build targeted single- and multi-hop probes. Shows multi-hop queries recover supposedly unlearned facts by routing through intact alternative computation pathways, whereas unlearning mainly disrupts dominant single-hop pathways.
- **[Findings of ACL 2025]** **X-KDE** — *Edit Once, Update Everywhere: A Simple Framework for Cross-Lingual Knowledge Synchronization in LLMs* [[Paper](https://arxiv.org/abs/2502.14645)] [[Code](https://github.com/YukinoshitaKaren/X_KDE)] `Parametric`
  - *Authors:* Yuchen Wu, Liang Ding, Li Shen, et al. · *Benchmarks:* Bi-ZsRE, MzsRE · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Cross-lingual instruction tuning and target-language preference optimization
  - *Details:* Targets cross-lingual knowledge synchronization in LLMs when editing facts in a dominant language. Proposes X-KDE, combining Cross-lingual Edition Instruction Tuning (XE-IT) and Target-language Preference Optimization (TL-PO) with a parallel dataset, improving cross-lingual accuracy by +8.19% on Bi-ZsRE and MzsRE.
- **[arXiv 2025]** **MEGa** — *Memorization and Knowledge Injection in Gated LLMs* [[Paper](https://arxiv.org/abs/2504.21239)] [[Code](https://github.com/xup5/MEGA)] `Parametric`
  - *Authors:* Xu Pan, Ely Hahami, Ze-Chen Zhang, et al. · *Tags:* `lifelong`, `event`
  - *Key Mechanism / Focus:* Gated low-rank memory adapters activated by query-memory embedding matching
  - *Details:* Introduces Memory Embedded in Gated LLMs (MEGa) for continual knowledge injection, storing each event memory in dedicated gated low-rank weights activated via query-to-memory embedding matching. On fictional characters and Wikipedia events, MEGa mitigates catastrophic forgetting while enabling full memory recall and related-question answering.
- **[ICLR 2025]** **SADR** — *Revealing and Mitigating Over-Attention in Knowledge Editing* [[Paper](https://arxiv.org/abs/2502.14838)] [[Code](https://github.com/PinzhengWang322/Reveal_Attention_Drift)] `Parametric`
  - *Authors:* Pinzheng Wang, Zecheng Tang, Keyan Zhou, et al. · *Benchmarks:* MQuAKE · *Tags:* `counterfactual`
  - *Key Mechanism / Focus:* Selective attention-drift regularization during weight editing to curb over-attention
  - *Details:* Shows specificity failure in parametric knowledge editing stems from Attention Drift, where attention heads over-focus on edited entities. Proposes SADR, regularizing attention weight changes during editing to preserve unrelated knowledge across five LLMs while also evaluating portability via Reasoning Score (RES) and MQuAKE.
- **[ICAIDE 2025]** **Selective Knowledge Injection via Adapter Modules in Large-Scale Language Models** [[Paper](https://doi.org/10.1109/ICAIDE65466.2025.11189565)] `Hybrid`
  - *Authors:* Hongye Zheng, Lipeng Zhu, Wanyu Cui, et al. · *Benchmarks:* WikiHop · *Tags:* `unstructured`
  - *Key Mechanism / Focus:* External KB semantic retrieval paired with cross-layer gated adapter injection
  - *Details:* Proposes a dynamic knowledge-injection framework that matches input queries to an external knowledge base and integrates retrieved knowledge via cross-layer adapter modules and gating units under a joint LM-alignment loss. Evaluated on WikiHop multi-hop QA across update ratios, knowledge densities, and cross-domain transfer.
- **[IJCAI 2025]** **SetKE: Knowledge Editing for Knowledge Elements Overlap** [[Paper](https://arxiv.org/abs/2504.20972)] `Parametric`
  - *Authors:* Yifan Wei, Xiaoyan Yu, Ran Song, et al. · *Tags:* `conflict`
  - *Key Mechanism / Focus:* Simultaneous triplet-set weight editing via bipartite matching for overlapping elements
  - *Details:* Addresses Knowledge Element Overlap (KEO), where shared entities or relations across triplets cause editing conflicts. Formulates Knowledge Set Editing (KSE), introduces SetKE with bipartite matching to edit triplet sets simultaneously, and releases the EditSet benchmark, without evaluating multi-hop or ripple propagation.
- **[EMNLP 2025]** **UIPE: Enhancing LLM Unlearning by Removing Knowledge Related to Forgetting Targets** [[Paper](https://arxiv.org/abs/2503.04693)] `Parametric`
  - *Authors:* Wen-Yu Wang, Mengqi Zhang, Xiaotian Ye, et al. · *Benchmarks:* TOFU · *Tags:* `erasure`
  - *Key Mechanism / Focus:* Parameter extrapolation removing logically correlated knowledge around unlearning targets
  - *Details:* Shows that LLM unlearning often fails because models reconstruct forgotten targets via reasoning over logically related knowledge. Proposes Unlearning Improvement via Parameter Extrapolation (UIPE) to remove knowledge highly correlated with forgetting targets, substantially boosting mainstream unlearning baselines on TOFU.
- **[Findings of EACL 2024]** **XME** — *Cross-lingual Editing in Multilingual Language Models* [[Paper](https://arxiv.org/abs/2401.10521)] [[Code](https://github.com/lingo-iitgn/XME)] `Analysis/Benchmark`
  - *Authors:* Himanshu Beniwal, Kowsik Nandagopan D, Mayank Singh · *Benchmarks:* XME · *Models:* BLOOM, mBERT, XLM-RoBERTa · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Cross-lingual edit propagation evaluation across Latin and Indic scripts
  - *Details:* Introduces the cross-lingual model editing (XME) paradigm and benchmark to measure whether factual edits made in one language propagate to other languages across Latin and Indic scripts. Evaluations on BLOOM, mBERT, and XLM-RoBERTa show existing editors struggle across distinct script families.
- **[arXiv 2024]** **Establishing Knowledge Preference in Language Models** [[Paper](https://arxiv.org/abs/2407.13048)] `Parametric`
  - *Authors:* Sizhe Zhou, Sha Li, Yu Meng, et al. · *Benchmarks:* MQuAKE · *Tags:* `conflict`
  - *Key Mechanism / Focus:* Fine-tuning on synthetic QA data to instill three-level knowledge preference
  - *Details:* Defines a three-level knowledge preference hierarchy across user instructions, contextual knowledge, and parametric knowledge, evaluated using IfQA, MQuAKE, and MRQA. Proposes synthetic QA training with user assumptions and contexts to fine-tune a 7B LM, improving adherence to the preference hierarchy by over 18%.
- **[arXiv 2024]** **KNE** — *Knowledge Editing for Large Language Model with Knowledge Neuronal Ensemble* [[Paper](https://arxiv.org/abs/2412.20637)] `Parametric`
  - *Authors:* Yongchang Li, Yujin Zhu, Tao Yan, et al.
  - *Key Mechanism / Focus:* Gradient-attributed cross-layer neuronal ensemble localization and selective updates
  - *Details:* Addresses parameter localization coupling and lack of cross-layer interaction in LLM editing via Knowledge Neuronal Ensemble (KNE). Computes per-layer gradient attribution scores to localize knowledge-encoding neuron groups and restricts backpropagation to those ensembles, matching or exceeding baselines on portability and locality.
- **[Findings of ACL 2024]** **MEMAT** — *Mass-Editing Memory with Attention in Transformers: A cross-lingual exploration of knowledge* [[Paper](https://arxiv.org/abs/2502.02173)] [[Code](https://github.com/dtamayo-nlp/MEMAT)] `Parametric`
  - *Authors:* Daniel Tamayo, Aitor Gonzalez-Agirre, Javier Hernando, et al. · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Cross-lingual locate-then-edit targeting transformer attention mechanisms
  - *Details:* Examines cross-lingual knowledge editing and transformer attention blocks, proposing MEMAT (Mass-Editing Memory with Attention in Transformers). With minimal parameter edits, MEMAT improves magnitude metrics by 10%, generalizes to unseen languages, and demonstrates high portability.
- **[Findings of ACL 2024]** **SSS: Editing Factual Knowledge in Language Models towards Semantic Sparse Space** [[Paper](https://aclanthology.org/2024.findings-acl.331)] [[Code](https://github.com/MaybeLizzy/EditSSS)] `Parametric`
  - *Authors:* Hua-Zheng Wang, Hai-Feng Sun, Jing-Yu Wang, et al. · *Benchmarks:* ZsRE-Portability · *Models:* GPT-2 XL, GPT-Neo-2.7B, T5-3B, LLaMA-7B · *Tags:* `reversal`
  - *Key Mechanism / Focus:* Semantic sparsity loss steering edited hidden states to preserve locality
  - *Details:* Proposes SSS, an annotation-free metric measuring semantic sparsity around sentence embeddings, integrated into training-based editors (FT-L, MEND, SERAC) to steer edited hidden states toward sparse semantic regions. Improves locality on ZsRE and CounterFact and evaluates secondary portability (subject replacement, reversed relation, one-hop reasoning) across 1.5B-7B models.
- **[EMNLP 2023]** **MEMIT_CSK** — *Editing Common Sense in Transformers* [[Paper](https://arxiv.org/abs/2305.14956)] [[Code](https://github.com/anshitag/memit_csk)] `Parametric`
  - *Authors:* Anshita Gupta, Debanjan Mondal, Akshay Krishna Sheshadri, et al. · *Benchmarks:* PROBE SET · *Models:* GPT-2 Large, GPT-2 XL
  - *Key Mechanism / Focus:* MEMIT with adapted edit-token and layer selection for commonsense
  - *Details:* Investigates localized editing of multi-answer commonsense knowledge in transformers, adapting MEMIT by varying edit tokens and layer selection (MEMIT_CSK). On GPT-2 Large/XL, it outperforms fine-tuning by 10.97%/10.73% F1 on PEP3k and 20Q, and introduces PROBE SET to evaluate affected neighborhoods and reasoning.
- **[Findings of ACL 2023]** **LiME** — *Language Anisotropic Cross-Lingual Model Editing* [[Paper](https://arxiv.org/abs/2205.12677)] [[Code](https://github.com/franklear/LiME)] `Parametric`
  - *Authors:* Yang Xu, Yutai Hou, Wanxiang Che, et al. · *Tags:* `multilingual`
  - *Key Mechanism / Focus:* Parallel-corpus adaptation and language-specific parameter amplification
  - *Details:* Defines cross-lingual model editing where an edit in one language must propagate across languages. Adapts monolingual editors via parallel corpora and proposes language anisotropic editing (LiME) to amplify language-specific parameter subsets, outperforming monolingual baselines that fail to propagate cross-lingually.

---

## 7. Surveys, Perspectives & Open-Source Toolkits

### Surveys & Perspectives (9 papers)

- **[Nature Machine Intelligence 2026]** **Towards principled knowledge editing methods for large language model reasoning** [[Paper](https://doi.org/10.1038/s42256-026-01276-y)] [[Code](https://github.com/zjunlp/KnowledgeEditingPapers)]
  - *Authors:* Ning-Yu Zhang, Yunzhi Yao, Jiaxin Qin, et al. · *Tags:* `circuit`, `logical-rules`
  - *Details:* Perspective arguing that treating LLMs as independent modular stores fails for multistep deduction and causal reasoning. Outlines three research directions for reasoning-consistent editing: deductive closure circuit editing, integrating model beliefs and confidence, and contextualized updates for interdependent knowledge.
- **[L2M2 Workshop 2025]** **Bring Your Own Knowledge: A Survey of Methods for LLM Knowledge Expansion** [[Paper](https://arxiv.org/abs/2502.12598)]
  - *Authors:* Mingyang Wang, Alisa Stoll, Lukas Lange, et al.
  - *Details:* Surveys LLM knowledge expansion methods across continual learning, model editing, and retrieval-based explicit adaptation, covering factual knowledge, domain expertise, language proficiency, and user preferences while examining consistency and scalability challenges.
- **[EMNLP 2025]** **Editing Across Languages: A Survey of Multilingual Knowledge Editing** [[Paper](https://arxiv.org/abs/2505.14393)]
  - *Authors:* Nadir Durrani, Basel Mousi, Fahim Dalvi · *Tags:* `multilingual`
  - *Details:* Systematizes multilingual knowledge editing (MKE) across parameter-based, memory-based, fine-tuning, and hypernetwork approaches. Surveys available benchmarks, cross-lingual transfer patterns, and open challenges in cross-lingual propagation, language anisotropy, evaluation coverage, and edit scalability.
- **[arXiv 2025]** **Open Problems and a Hypothetical Path Forward in LLM Knowledge Paradigms** [[Paper](https://arxiv.org/abs/2504.06823)]
  - *Authors:* Xiaotian Ye, Mengqi Zhang, Shu Wu · *Tags:* `reversal`, `conflict`
  - *Details:* Position paper reviewing three open challenges in LLM knowledge paradigms: knowledge updating (including multi-hop propagation failures), the reversal curse, and internal knowledge conflicts. Outlines Contextual Knowledge Scaling as a hypothetical paradigm and discusses feasible pathways for next-generation architectures.
- **[ICDMW 2025]** **Toward Generalizable, General-Purpose, and Multimodal Knowledge Editing for Foundation Models** [[Paper](https://doi.org/10.1109/ICDMW69685.2025.00304)]
  - *Authors:* Haoyu Wang, Tianci Liu, Fenglong Ma, et al. · *Tags:* `multimodal`, `real-world`
  - *Details:* A vision paper arguing that current knowledge editing relies on narrow factual assumptions. Proposes a roadmap across three dimensions: real-world multimodal editing benchmarks, methods generalizing edits to multi-step reasoning chains and unseen contexts, and procedural/skill-oriented knowledge such as APIs and scientific workflows.
- **[arXiv 2024]** **KnowEdit** — *A Comprehensive Study of Knowledge Editing for Large Language Models* [[Paper](https://arxiv.org/abs/2401.01286)] [[Code](https://github.com/zjunlp/EasyEdit)]
  - *Authors:* Ningyu Zhang, Yunzhi Yao, Bozhong Tian, et al. · *Benchmarks:* KnowEdit
  - *Details:* Provides a comprehensive survey of LLM knowledge editing categorized into external knowledge, knowledge merging, and intrinsic knowledge editing, alongside an analysis of knowledge location. Also introduces the KnowEdit benchmark for empirical evaluation of representative editing methods.
- **[ACM Computing Surveys 2024]** **Knowledge Editing for Large Language Models: A Survey** [[Paper](https://arxiv.org/abs/2310.16218)]
  - *Authors:* Song Wang, Yaochen Zhu, Haochen Liu, et al.
  - *Details:* Comprehensive survey of Knowledge-based Model Editing (KME) for LLMs, introducing a unified problem formulation, a taxonomy of editing strategies by how new knowledge is integrated, representative evaluation metrics and benchmarks, practical applications, and open challenges.
- **[EMNLP 2024]** **Knowledge Mechanisms in Large Language Models: A Survey and Perspective** [[Paper](https://arxiv.org/abs/2407.15017)]
  - *Authors:* Meng-Ru Wang, Yunzhi Yao, Ziwen Xu, et al. · *Tags:* `mechanistic`
  - *Details:* Surveys knowledge mechanisms in LLMs under a taxonomy of knowledge utilization (memorization, comprehension/application, creation) and knowledge evolution across individual and group LLMs. Discusses causes of parametric knowledge fragility and dark knowledge challenges.
- **[EMNLP 2023]** **EasyEdit** — *Editing Large Language Models: Problems, Methods, and Opportunities* [[Paper](https://arxiv.org/abs/2305.13172)] [[Code](https://github.com/zjunlp/EasyEdit)]
  - *Authors:* Yunzhi Yao, Peng Wang, Bozhong Tian, et al. · *Benchmarks:* ZsRE-Portability · *Tags:* `counterfactual`
  - *Details:* Comprehensive survey and empirical study of LLM knowledge editing methods across parameter-modifying and memory-based paradigms, accompanied by the EasyEdit toolkit and a new Portability benchmark testing alias replacement, inverse relations, and one-hop reasoning, revealing that existing editors struggle to propagate edits logically.

### Open-Source Toolkits & Benchmark Repositories
- **[EasyEdit](https://github.com/zjunlp/EasyEdit)** — Unified library implementing ROME, MEMIT, MEND, AlphaEdit, WISE, IKE, GRACE, and multi-hop/portability evaluation suites (KnowEdit, MQuAKE, AKEW, LEME).
- **[MQuAKE](https://github.com/princeton-nlp/MQuAKE)** — Official MQuAKE-CF-3k-v2 & MQuAKE-T datasets and MeLLo implementation.
- **[MQuAKE-Remastered](https://github.com/henryzhongsc/MQuAKE-Remastered)** — Audited/cleaned MQuAKE benchmark splits and GWalk baseline (ICLR 2025 Spotlight).
- **[RippleEdits](https://github.com/edenbiran/RippleEdits)** — Official RippleEdits taxonomy benchmark and evaluation harness (TACL 2024).
- **[Watch Your Step (`multihop-edit-eval`)](https://github.com/KUNLP/multihop-edit-eval)** — Fine-grained hop-wise evaluation framework for multi-hop KE (CIKM 2025).
- **[EVOKE](https://github.com/Acruxos/EVOKE)** — Editing-overfit benchmark and Learn-the-Inference constraint (ICLR 2025 Spotlight).
- **[CaKE / CaKE+](https://github.com/zjunlp/CaKE)** — Circuit-aware knowledge editing codebase (EMNLP 2025 / arXiv 2026).
- **[ACE](https://github.com/yjywdzh/ACE)** — Attribution-Controlled Knowledge Editing for multi-hop factual recall (ICLR 2026).
- **[LEAP](https://github.com/mynlp/LEAP)** — MAML meta-learning of edit-adaptable parameters for multi-hop propagation (EMNLP 2026).
- **[KnowledgeSmith](https://github.com/AIFrontierLab/KnowledgeSmith)** — Unified graph-intervention evaluation suite for model editing and unlearning (ICLR 2026).
- **[AlphaEdit](https://github.com/jianghoucheng/AlphaEdit)** — Null-space constrained sequential locate-then-edit backbone (ICLR 2025 Oral).
- **[UniEdit](https://github.com/qizhou000/UniEdit)** — 311K-sample unified open-domain benchmark with multi-hop chain sampling (NeurIPS 2025 D&B).


---

## 8. Cross-Cutting Index by Special Setting

Quick lookup of papers targeting specialized multi-hop / ripple-effect settings across all sections above:

- **Mechanistic Interpretability, Circuits & Neurons** (73): [MIKE](https://doi.org/10.1016/j.ipm.2026.105292) (Information Processing & Management 2027) · [ACE](https://arxiv.org/abs/2510.07896) (ICLR 2026) · [MCircKE](https://arxiv.org/abs/2604.05876) (Findings of EMNLP 2026) · [Atoms, Not Knowledge](https://arxiv.org/abs/2610.25317) (arXiv 2026) · [Format-Aligned KE](https://aclanthology.org/2026.findings-emnlp.1188/) (Findings of EMNLP 2026) · [Bilinear representation mitigates reversal…](https://arxiv.org/abs/2509.21993) (ICLR 2026) · [CLaRE](https://arxiv.org/abs/2603.19297) (Findings of ACL 2026) · [DMLE](https://arxiv.org/abs/2604.08284) (EMNLP 2026) · [LPA Analysis](https://arxiv.org/abs/2601.21601) (arXiv 2026) · [Exposing the Illusion of Erasure in…](https://arxiv.org/abs/2606.23276) (NeurIPS 2026) · [CODE](https://arxiv.org/abs/2605.28303) (arXiv 2026) · [Generalizable Model Editing Could Be More…](https://arxiv.org/abs/2610.15707) (arXiv 2026) · [CaKE+](https://arxiv.org/abs/2612.09775) (arXiv 2026) · [Knowledge Interaction in Hypernetwork-based…](https://arxiv.org/abs/2610.15677) (arXiv 2026) · [KnowledgeSmith](https://arxiv.org/abs/2510.02392) (ICLR 2026) · [IERE](https://openreview.net/search?term=Multi-Hop+Knowledge+Editing+via+Intermediate-Entity+Representation+Alignment) (OpenReview 2026 (Under Review)) · [Redundant Editing](https://arxiv.org/abs/2601.04600) (arXiv 2026) · [One Mask to Rule Them All](https://arxiv.org/abs/2605.28839) (Findings of ACL 2026) · [EIC](https://arxiv.org/abs/2612.03544) (arXiv 2026) · [Repeated Shared Access Enables Grokking…](https://arxiv.org/abs/2606.20737) (arXiv 2026) · [ResidualKV](https://openreview.net/forum?id=PI4LM6cFbh) (OpenReview 2026 (Under Review)) · [Revisiting Parameter-Based Knowledge…](https://arxiv.org/abs/2606.00570) (ICML 2026) · [Right Fact, Wrong Person](https://arxiv.org/abs/2612.01038) (arXiv 2026) · [LRSD](https://arxiv.org/abs/2607.08393) (arXiv 2026) · [Towards principled knowledge editing…](https://doi.org/10.1038/s42256-026-01276-y) (Nature Machine Intelligence 2026) · [Legible](https://arxiv.org/abs/2611.01519) (arXiv 2026) · [A Spectral Theory of Compositional Learning](https://arxiv.org/abs/2609.33708) (arXiv 2026) · [Are Stated Reasoning Steps Causally…](https://arxiv.org/abs/2609.27038) (NeurIPS 2026 (Interpretability as a Science)) · [CLM-Bench](https://arxiv.org/abs/2601.17397) (EACL 2026 Workshop (MME)) · [DECODE](https://arxiv.org/abs/2606.17057) (ACL 2026) *(+43 more in sections above)*
- **Logical Rules & Deductive Entailment** (22): [DMLE](https://arxiv.org/abs/2604.08284) (EMNLP 2026) · [LPA Analysis](https://arxiv.org/abs/2601.21601) (arXiv 2026) · [EchoEdit](https://doi.org/10.1609/aaai.v40i23.39013) (AAAI 2026) · [EIC](https://arxiv.org/abs/2612.03544) (arXiv 2026) · [TANSAR](https://arxiv.org/abs/2611.12374) (arXiv 2026) · [Towards principled knowledge editing…](https://doi.org/10.1038/s42256-026-01276-y) (Nature Machine Intelligence 2026) · [Eval-DU](https://arxiv.org/abs/2410.15153) (IEEE SaTML 2026) · [NMR-Type](https://arxiv.org/abs/2607.19360) (arXiv 2026) · [Overcoming the Impedance Mismatch](https://arxiv.org/abs/2606.15656) (KnowFM @ ACL 2026) · [TaxoSAE](https://arxiv.org/abs/2610.31894) (arXiv 2026) · [Benchmarking Knowledge Editing using…](https://arxiv.org/abs/2606.10554) (ISWC 2025) · [ChainEdit](https://arxiv.org/abs/2507.08427) (ACL 2025) · [RuleEdit / RTE](https://aclanthology.org/2025.findings-acl.164/) (Findings of ACL 2025) · [SAKE](https://arxiv.org/abs/2503.01751) (ACL 2025) · [DCT](https://arxiv.org/abs/2401.08574) (Findings of ACL 2024) · [RippleEdits](https://arxiv.org/abs/2307.12976) (TACL 2024) · [RULE-KE](https://arxiv.org/abs/2405.15452) (arXiv 2024) · [OneEdit](https://arxiv.org/abs/2409.07497) (LLM+KG@VLDB 2024) · [ReCoE](https://arxiv.org/abs/2401.17585) (Findings of ACL 2024) · [Information Association for Language Model…](https://arxiv.org/abs/2305.18582) (CoNLL 2024) · [DepEdit](https://arxiv.org/abs/2312.01858) (Findings of EMNLP 2023) · [SLAG](https://aclanthology.org/2023.eacl-main.199/) (EACL 2023)
- **Knowledge-Graph-Enhanced (Edit-Time & Inference-Time)** (42): [Bilinear representation mitigates reversal…](https://arxiv.org/abs/2509.21993) (ICLR 2026) · [EchoEdit](https://doi.org/10.1609/aaai.v40i23.39013) (AAAI 2026) · [G-HiRel](https://aclanthology.org/2026.findings-acl.1561) (Findings of ACL 2026) · [Hybrid-DMKG](https://arxiv.org/abs/2512.00881) (AAAI 2026) · [HyperPatch](https://arxiv.org/abs/2606.03179) (KDD 2026) · [KnowledgeSmith](https://arxiv.org/abs/2510.02392) (ICLR 2026) · [RAKEL](https://doi.org/10.1007/s44230-026-00136-7) (Human-Centric Intelligent Systems 2026) · [LinkEdit](https://arxiv.org/abs/2612.09853) (arXiv 2026) · [FACTPROP / PopAnchor](https://arxiv.org/abs/2609.08067) (arXiv 2026) · [Repeated Shared Access Enables Grokking…](https://arxiv.org/abs/2606.20737) (arXiv 2026) · [TANSAR](https://arxiv.org/abs/2611.12374) (arXiv 2026) · [ThinkEval / KnowGIC](https://arxiv.org/abs/2506.01386) (TMLR 2026) · [StateGraph](https://arxiv.org/abs/2611.02912) (arXiv 2026) · [KG-SAGE](https://doi.org/10.1109/CSCWD68734.2026.11582415) (CSCWD 2026) · [GONE](https://arxiv.org/abs/2603.12275) (EMNLP 2026) · [GRAPHSU](https://arxiv.org/abs/2608.26743) (EMNLP 2026 Industry Track) · [Knowledge Homophily in Large Language Models](https://arxiv.org/abs/2509.23773) (WSDM 2026) · [Making LLMs Truly Forget](https://arxiv.org/abs/2609.34442) (arXiv 2026) · [Overcoming the Impedance Mismatch](https://arxiv.org/abs/2606.15656) (KnowFM @ ACL 2026) · [PARALLELEVENTS / SYNAPSE](https://arxiv.org/abs/2609.00184) (NeurIPS 2026) · [Chronos](https://arxiv.org/abs/2604.05096) (Findings of ACL 2026) · [Benchmarking Knowledge Editing using…](https://arxiv.org/abs/2606.10554) (ISWC 2025) · [Bidirectional-Edit](https://doi.org/10.1145/3788149.3788216) (CSAI 2025) · [ChainEdit](https://arxiv.org/abs/2507.08427) (ACL 2025) · [CAPE-KG](https://arxiv.org/abs/2509.18655) (arXiv 2025) · [K-Edit](https://arxiv.org/abs/2502.10626) (arXiv 2025) · [Knowledge Editing in LLMs via KG-Guided…](https://doi.org/10.1109/EIECS67708.2025.11283615) (EIECS 2025) · [KEDKG](https://arxiv.org/abs/2412.13782) (AAAI 2025) · [KGMET](https://aclanthology.org/2025.findings-emnlp.261/) (Findings of EMNLP 2025) · [HYPE](https://arxiv.org/abs/2505.18343) (Findings of ACL 2025) *(+12 more in sections above)*
- **Temporal & Real-Time Evolving Knowledge** (13): [CRAFT / KEDAS](https://arxiv.org/abs/2508.01302) (ACL 2026) · [WikiDYK](https://arxiv.org/abs/2505.12306) (ACL 2026) · [M3Bench](https://arxiv.org/abs/2607.05310) (ECCV 2026) · [Fine-Tuning vs. RAG for Multi-Hop Question…](https://arxiv.org/abs/2601.07054) (arXiv 2026) · [HyperPatch](https://arxiv.org/abs/2606.03179) (KDD 2026) · [PARALLELEVENTS / SYNAPSE](https://arxiv.org/abs/2609.00184) (NeurIPS 2026) · [Chronos](https://arxiv.org/abs/2604.05096) (Findings of ACL 2026) · [ViAdminShift](https://arxiv.org/abs/2611.03171) (arXiv 2026) · [RD-Forget](https://arxiv.org/abs/2609.10263) (arXiv 2026) · [ScEdit](https://arxiv.org/abs/2505.23291) (Findings of ACL 2025) · [CLEVER-CKE](https://arxiv.org/abs/2407.10275) (Findings of EMNLP 2024) · [TEMPLE-MQA](https://arxiv.org/abs/2404.00492) (COLM 2024) · [Time-Sensitive PEFT](https://arxiv.org/abs/2406.04496) (ACL 2024)
- **Multimodal (Vision-Language & Audio-Language)** (18): [CRANE](https://arxiv.org/abs/2606.09033) (arXiv 2026) · [M3Bench](https://arxiv.org/abs/2607.05310) (ECCV 2026) · [Hybrid-DMKG](https://arxiv.org/abs/2512.00881) (AAAI 2026) · [LinkEdit](https://arxiv.org/abs/2612.09853) (arXiv 2026) · [LDKE](https://arxiv.org/abs/2605.29826) (arXiv 2026) · [DECODE](https://arxiv.org/abs/2606.17057) (ACL 2026) · [UNLINK-VL](https://arxiv.org/abs/2608.03791) (arXiv 2026) · [CulturalBind](https://arxiv.org/abs/2610.39602) (arXiv 2026) · [ScopeEdit](https://arxiv.org/abs/2607.01978) (arXiv 2026) · [EC-Bench](https://arxiv.org/abs/2605.06096) (arXiv 2026) · [MemEIC](https://arxiv.org/abs/2510.25798) (NeurIPS 2025) · [MedMKEB](https://arxiv.org/abs/2508.05083) (arXiv 2025) · [MultiMedEdit](https://arxiv.org/abs/2508.07022) (arXiv 2025) · [SAKE](https://arxiv.org/abs/2510.16917) (arXiv 2025) · [Toward Generalizable, General-Purpose, and…](https://doi.org/10.1109/ICDMW69685.2025.00304) (ICDMW 2025) · [MC-MKE](https://arxiv.org/abs/2406.13219) (ACL 2024) · [VQA-Constraints](https://arxiv.org/abs/2406.04236) (NeurIPS 2024) · [VLKEB](https://arxiv.org/abs/2403.07350) (NeurIPS 2024)
- **Multilingual & Cross-Lingual** (21): [MIKE](https://doi.org/10.1016/j.ipm.2026.105292) (Information Processing & Management 2027) · [IndicRipple](https://aclanthology.org/2026.aacl-long.171) (AACL-IJCNLP 2026) · [CLM-Bench](https://arxiv.org/abs/2601.17397) (EACL 2026 Workshop (MME)) · [On the Geometric Bottlenecks of…](https://arxiv.org/abs/2611.10646) (NeurIPS 2026) · [ViAdminShift](https://arxiv.org/abs/2611.03171) (arXiv 2026) · [DocTER](https://arxiv.org/abs/2308.09954) (Information Processing & Management 2025) · [EditCoT](https://arxiv.org/abs/2412.17727) (EMNLP 2025) · [MLaKE](https://arxiv.org/abs/2404.04990) (COLING 2025) · [MQA-KEAL](https://arxiv.org/abs/2409.12257) (COLING 2025) · [ELFI/ELFO](https://arxiv.org/abs/2406.11139) (NAACL 2025 (Industry)) · [X-KDE](https://arxiv.org/abs/2502.14645) (Findings of ACL 2025) · [Editing Across Languages](https://arxiv.org/abs/2505.14393) (EMNLP 2025) · [CLEVER-CKE](https://arxiv.org/abs/2407.10275) (Findings of EMNLP 2024) · [GradSim](https://arxiv.org/abs/2407.12828) (EMNLP 2024) · [Beneath the Surface of Consistency](https://arxiv.org/abs/2408.10646) (arXiv 2024) · [XME](https://arxiv.org/abs/2401.10521) (Findings of EACL 2024) · [Bi-ZsRE](https://arxiv.org/abs/2309.08952) (ACL 2024) · [MEMAT](https://arxiv.org/abs/2502.02173) (Findings of ACL 2024) · [MEMLA](https://arxiv.org/abs/2406.11566) (arXiv 2024) · [RankC](https://arxiv.org/abs/2310.10378) (EMNLP 2023) · [LiME](https://arxiv.org/abs/2205.12677) (Findings of ACL 2023)
- **Event-Level & Unstructured / Document-Level** (20): [Background-Story KE](https://arxiv.org/abs/2602.02028) (EMNLP 2026) · [HPSE](https://arxiv.org/abs/2608.11660) (arXiv 2026) · [HyperPatch](https://arxiv.org/abs/2606.03179) (KDD 2026) · [CoT2Edit](https://arxiv.org/abs/2604.05540) (ACL 2026) · [InComeS](https://arxiv.org/abs/2505.22156) (EMNLP 2026) · [IAR](https://arxiv.org/abs/2608.20281) (arXiv 2026) · [Misinformation Without Triggers](https://arxiv.org/abs/2610.02886) (arXiv 2026) · [PARALLELEVENTS / SYNAPSE](https://arxiv.org/abs/2609.00184) (NeurIPS 2026) · [Chronos](https://arxiv.org/abs/2604.05096) (Findings of ACL 2026) · [ViAdminShift](https://arxiv.org/abs/2611.03171) (arXiv 2026) · [DocTER](https://arxiv.org/abs/2308.09954) (Information Processing & Management 2025) · [SCR](https://arxiv.org/abs/2505.18690) (arXiv 2025) · [DocMEdit](https://arxiv.org/abs/2505.19572) (Findings of ACL 2025) · [MEGa](https://arxiv.org/abs/2504.21239) (arXiv 2025) · [Selective Knowledge Injection via Adapter…](https://doi.org/10.1109/ICAIDE65466.2025.11189565) (ICAIDE 2025) · [EntiGraph](https://arxiv.org/abs/2409.07431) (ICLR 2025) · [EVEDIT](https://arxiv.org/abs/2402.11324) (EMNLP 2024) · [ELKEN](https://arxiv.org/abs/2402.13093) (arXiv 2024) · [MULFE](https://aclanthology.org/2024.acl-long.732) (ACL 2024) · [Information Association for Language Model…](https://arxiv.org/abs/2305.18582) (CoNLL 2024)
- **Lifelong, Batch & Sequential Multi-Hop Editing** (33): [Decoupled MoE KI](https://arxiv.org/abs/2606.14243) (arXiv 2026) · [EngramEdit](https://arxiv.org/abs/2610.10533) (arXiv 2026) · [EtCon](https://arxiv.org/abs/2512.04753) (Findings of EMNLP 2026) · [HyperPatch](https://arxiv.org/abs/2606.03179) (KDD 2026) · [Interference-Aware DecKER](https://doi.org/10.1007/978-981-92-3426-4_30) (ICIC 2026) · [CaKE+](https://arxiv.org/abs/2612.09775) (arXiv 2026) · [Knowledge Interaction in Hypernetwork-based…](https://arxiv.org/abs/2610.15677) (arXiv 2026) · [FACTPROP / PopAnchor](https://arxiv.org/abs/2609.08067) (arXiv 2026) · [StateGraph](https://arxiv.org/abs/2611.02912) (arXiv 2026) · [Bookkeeping, Composition, or Unreachable…](https://arxiv.org/abs/2610.09193) (arXiv 2026) · [Can a Language Model Learn Facts…](https://arxiv.org/abs/2607.11020) (arXiv 2026) · [EMSEdit](https://arxiv.org/abs/2508.04012) (WWW 2026) · [CulturalBind](https://arxiv.org/abs/2610.39602) (arXiv 2026) · [Forgetting Is Not a Fix](https://arxiv.org/abs/2607.24805) (arXiv 2026) · [InComeS](https://arxiv.org/abs/2505.22156) (EMNLP 2026) · [MEME](https://arxiv.org/abs/2605.12477) (arXiv 2026) · [ScopeEdit](https://arxiv.org/abs/2607.01978) (arXiv 2026) · [The Future of Facts](https://arxiv.org/abs/2605.27564) (arXiv 2026) · [SCR](https://arxiv.org/abs/2503.05212) (arXiv 2025) · [MemEIC](https://arxiv.org/abs/2510.25798) (NeurIPS 2025) · [OVERTONE](https://arxiv.org/abs/2502.00602) (ICML 2025) · [HYPE](https://arxiv.org/abs/2505.18343) (Findings of ACL 2025) · [AlphaEdit](https://arxiv.org/abs/2410.02355) (ICLR 2025 (Oral)) · [SCR](https://arxiv.org/abs/2505.18690) (arXiv 2025) · [MedMKEB](https://arxiv.org/abs/2508.05083) (arXiv 2025) · [MEGa](https://arxiv.org/abs/2504.21239) (arXiv 2025) · [MultiMedEdit](https://arxiv.org/abs/2508.07022) (arXiv 2025) · [SAKE](https://arxiv.org/abs/2510.16917) (arXiv 2025) · [QAEdit / WILD](https://arxiv.org/abs/2502.11177) (ACL 2025) · [LTE](https://arxiv.org/abs/2402.11905) (ACL 2024) *(+3 more in sections above)*
- **Knowledge Conflict, Belief Revision & Erasure** (53): [CRANE](https://arxiv.org/abs/2606.09033) (arXiv 2026) · [Decoupled MoE KI](https://arxiv.org/abs/2606.14243) (arXiv 2026) · [EAIR](https://aclanthology.org/2026.findings-acl.873) (Findings of ACL 2026) · [EchoEdit](https://doi.org/10.1609/aaai.v40i23.39013) (AAAI 2026) · [Exposing the Illusion of Erasure in…](https://arxiv.org/abs/2606.23276) (NeurIPS 2026) · [CODE](https://arxiv.org/abs/2605.28303) (arXiv 2026) · [HyperPatch](https://arxiv.org/abs/2606.03179) (KDD 2026) · [Interference-Aware DecKER](https://doi.org/10.1007/978-981-92-3426-4_30) (ICIC 2026) · [Knowledge Interaction in Hypernetwork-based…](https://arxiv.org/abs/2610.15677) (arXiv 2026) · [KnowledgeSmith](https://arxiv.org/abs/2510.02392) (ICLR 2026) · [LinkEdit](https://arxiv.org/abs/2612.09853) (arXiv 2026) · [MIRAGE](https://arxiv.org/abs/2611.24058) (arXiv 2026) · [ToE](https://doi.org/10.1609/aaai.v40i37.40344) (AAAI 2026) · [TANSAR](https://arxiv.org/abs/2611.12374) (arXiv 2026) · [ThinkEval / KnowGIC](https://arxiv.org/abs/2506.01386) (TMLR 2026) · [TRACK](https://arxiv.org/abs/2601.15495) (EACL 2026) · [Bookkeeping, Composition, or Unreachable…](https://arxiv.org/abs/2610.09193) (arXiv 2026) · [UNLINK-VL](https://arxiv.org/abs/2608.03791) (arXiv 2026) · [Eval-DU](https://arxiv.org/abs/2410.15153) (IEEE SaTML 2026) · [Forgetting Is Not a Fix](https://arxiv.org/abs/2607.24805) (arXiv 2026) · [GONE](https://arxiv.org/abs/2603.12275) (EMNLP 2026) · [GRAPHSU](https://arxiv.org/abs/2608.26743) (EMNLP 2026 Industry Track) · [Leak-Resistant Unlearning](https://arxiv.org/abs/2608.04519) (EMNLP 2026) · [NMR-Type](https://arxiv.org/abs/2607.19360) (arXiv 2026) · [MAAT](https://arxiv.org/abs/2605.30514) (arXiv 2026) · [Making LLMs Truly Forget](https://arxiv.org/abs/2609.34442) (arXiv 2026) · [MEME](https://arxiv.org/abs/2605.12477) (arXiv 2026) · [PrivUn](https://arxiv.org/abs/2604.22076) (Findings of EMNLP 2026) · [Shaping the Document, Not the Model](https://arxiv.org/abs/2610.26236) (arXiv 2026) · [TASK Memory](https://arxiv.org/abs/2611.34762) (arXiv 2026) *(+23 more in sections above)*
- **Reversal Curse & Bidirectional Editing** (9): [Bilinear representation mitigates reversal…](https://arxiv.org/abs/2509.21993) (ICLR 2026) · [LPA Analysis](https://arxiv.org/abs/2601.21601) (arXiv 2026) · [BAKE / BIRD](https://arxiv.org/abs/2310.10322) (TMLR 2026 (arXiv 2023)) · [Multi-View Edit](https://arxiv.org/abs/2610.27580) (arXiv 2026) · [Open Problems and a Hypothetical Path…](https://arxiv.org/abs/2504.06823) (arXiv 2025) · [DCT](https://arxiv.org/abs/2401.08574) (Findings of ACL 2024) · [Knowledge Circuits](https://arxiv.org/abs/2405.17969) (NeurIPS 2024) · [OneEdit](https://arxiv.org/abs/2409.07497) (LLM+KG@VLDB 2024) · [SSS](https://aclanthology.org/2024.findings-acl.331) (Findings of ACL 2024)
- **Reasoning Models & Chain-of-Thought Faithfulness** (18): [CRANE](https://arxiv.org/abs/2606.09033) (arXiv 2026) · [EchoEdit](https://doi.org/10.1609/aaai.v40i23.39013) (AAAI 2026) · [EngramEdit](https://arxiv.org/abs/2610.10533) (arXiv 2026) · [EtCon](https://arxiv.org/abs/2512.04753) (Findings of EMNLP 2026) · [CoT2Edit](https://arxiv.org/abs/2604.05540) (ACL 2026) · [ThinkEval / KnowGIC](https://arxiv.org/abs/2506.01386) (TMLR 2026) · [VGD](https://aclanthology.org/2026.emnlp-main.454) (EMNLP 2026) · [Legible](https://arxiv.org/abs/2611.01519) (arXiv 2026) · [Are Stated Reasoning Steps Causally…](https://arxiv.org/abs/2609.27038) (NeurIPS 2026 (Interpretability as a Science)) · [Tokens to Types](https://doi.org/10.1145/3805712.3809711) (SIGIR 2026) · [Knowledge Editing in LLMs via KG-Guided…](https://doi.org/10.1109/EIECS67708.2025.11283615) (EIECS 2025) · [EditCoT](https://arxiv.org/abs/2412.17727) (EMNLP 2025) · [SCR](https://arxiv.org/abs/2505.18690) (arXiv 2025) · [SOCRATES](https://arxiv.org/abs/2411.16679) (ACL 2025) · [MultiHopShortcuts](https://arxiv.org/abs/2402.11900) (ACL 2024) · [RIPPLECOT](https://arxiv.org/abs/2410.03122) (Findings of EMNLP 2024) · [TwoHopFact](https://arxiv.org/abs/2402.16837) (ACL 2024) · [Two-Hop Curse](https://arxiv.org/abs/2411.16353) (arXiv 2024)

---

## 9. Methodology & Compilation Notes

- **Coverage Cutoff:** December 2026 (including 2026 proceedings of ACL, EMNLP, EACL, ICLR, ICML, NeurIPS, AAAI, KDD, SIGIR, CIKM, ECCV, WSDM, TMLR, *Nature Machine Intelligence*, and arXiv preprints through December 2026).
- **Discovery Pipeline:**
  1. Exhaustive arXiv API harvesting (~2,639 unique NLP/AI/ML editing & propagation candidates).
  2. Two-round Semantic Scholar forward-citation snowballing from 24 seminal multi-hop KE seeds (MQuAKE, RippleEdits, PokeMQA, DeepEdit, RAE, GLAME, IFMET, EVOKE, CaKE, KELE, KEDKG, TEMPLE-MQA, MQuAKE-Remastered, PropMEND, EditCoT, ACE, etc.) plus bulk keyword search (981+ unique citing papers).
  3. Three dedicated literature scouts covering ACL Anthology, OpenReview, AAAI Digital Library, PMLR, IEEE/ACM/Springer/Elsevier/Nature venues, and GitHub repositories — specifically targeting non-arXiv and parametric multi-hop KE papers.
  4. Two-stage structured relevance screening, deduplication across renamed preprint/published versions (e.g., *StableKE* → *StableME*, *KELE*, *EVEDIT*, *DeCK*, *GIE & SIR*, *ThinkEval*, *PrivUn*, *BAKE/BIRD*), and automated HTTP link verification across all ACL Anthology, OpenReview, and GitHub URLs.
- **Total Verified Entries:** **269** papers (**143** Core Multi-Hop KE + **126** Related/Foundational; **80** Parametric, **16** Hybrid, **41** Non-Parametric, **132** Analyses/Benchmarks/Surveys).
