# Chat Mix — Literature Quotes & Stratification Basis

> **Summary:** Stage-2 character SFT needs two complementary pieces: our custom constitutional slices (**core `tiny-virtues` / `machiavelli` dilemmas, LASR difficult chat, `identity`, and native `help` replay**, `~75%` of tokens) plus a diverse **`ordinary`** slice (`~25%` of tokens) so the LoRA adapter transfers the character's voice into everyday chat, code, creative formats, short/long lengths, and all languages instead of flattening them to 350-word essays. This reference collects the primary-source quotations that ground how we choose and stratify that general mix.

---

## 1. Why a Diverse General Mix Matters Alongside Constitutional Data

**LIMA** argues that fine-tuning primarily teaches *interaction format*, and that small curated diversity across sources is enough to generalize across formats.

> We define the Superficial Alignment Hypothesis: A model’s knowledge and capabilities are learnt almost entirely during pretraining, while alignment teaches it which subdistribution of formats should be used when interacting with users. If this hypothesis is correct, and alignment is largely about learning style, then a corollary of the Superficial Alignment Hypothesis is that one could sufficiently tune a pretrained language model with a rather small set of examples. **To that end, we collect a dataset of 1,000 prompts and responses, where the outputs (responses) are stylistically aligned with each other, but the inputs (prompts) are diverse.** Specifically, we seek outputs in the style of a helpful AI assistant. We curate such examples from a variety of sources, primarily split into community Q&A forums and manually authored examples.

Chunting Zhou et al., *LIMA: Less Is More for Alignment*, §2 Alignment Data (May 2023), [arXiv:2305.11206v1](https://arxiv.org/html/2305.11206v1). *(Table 1 mix: Stack Exchange STEM 200, Stack Exchange Other 200, wikiHow 200, r/WritingPrompts 150, Natural Instructions 50, Paper Authors 200.)*

**Open Character Training** directly pairs a curated general prompt set (LIMA) with constitution-specific prompts.

> **Training data combines the LIMA dataset (Zhou et al., 2023) with new constitution-relevant prompts.** The latter greatly improves the sample-efficiency of this step: several of these are hand-written for each assertion in each constitution, and used to generate a longer and more diverse list via few-shot prompting (using Llama 3.3 70B).

Sharan Maiya, Henning Bartsch, Nathan Lambert, and Evan Hubinger, *Open Character Training: Shaping the Persona of AI Assistants through Constitutional AI*, §2.3 Distillation (Nov 2025), [arXiv:2511.01689v1](https://arxiv.org/html/2511.01689v1) ([local copy](file:///workspace/2026/character-constitutions/docs/papers/2025_maiya_open-character-training.md#L72)).

**Tülu 3** builds per-skill mixtures first, combines them into a single curated SFT mixture (which already bundles WildChat-100k, Aya-100k, No Robots, Persona-IF, OASST1, TableGPT, FLAN, CoCoNot, code, math, and safety), and confirms that removing diverse real-world chat hurts general performance.

> **To design our final SFT mix, we first built skill-specific data mixtures and models, keeping the mixtures that led to the best performance on individual skills, ignoring other evaluations.** This was done to approximate the upper bound for each evaluation given our setup. We then combined these mixtures to create our initial Tülu 3 preview mix. We then continued to iterate on the mixture by adding or removing datasets to improve lagging skills, decontaminating against our evaluations and downsampling particularly large datasets.

Nathan Lambert et al., *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*, §4.1.2 The Tülu 3 SFT Mix (Nov 2024), [arXiv:2411.15124v2](https://arxiv.org/html/2411.15124v2).

> **In our mix we also emphasized adding diverse chat data, mainly from WildChat.** We show the impact of removing WildChat in Table 9, and we see that there is a small but noticeable degradation on most skills, most noticeably on Alpaca Eval, highlighting the importance of diverse real-world data.

Nathan Lambert et al., *Tülu 3*, §4.2 Diverse Chat Data (Nov 2024), [arXiv:2411.15124v2](https://arxiv.org/html/2411.15124v2).

**SmolLM2 / SmolTalk** found that general synthetic chat alone left specific formats weak, so it paired conversational data with explicit format/task subsets.

> **This observation motivated the development of SmolTalk, a new instruction-following dataset that carefully combines selected existing datasets with new synthetic datasets we developed, including the Magpie-Ultra conversational dataset as well as other specialized datasets that address specific capabilities like Smol-Constraint, Smol-Rewrite, and Smol-Summarization.** All datasets were generated using Distilabel.

Loubna Ben Allal et al., *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*, §5.1 SmolTalk (Feb 2025), [arXiv:2502.02737v1](https://arxiv.org/html/2502.02737v1).

---

## 2. Selection & Representation: What Works — and Why Raw Embeddings Fall Short

**RDS+** benchmarked random, balanced random, PPL, IFD, LESS, external sentence embeddings, and target-LM hidden states across large pools. External embeddings (`Embed NV` `45.3`) and loss heuristics (`Top-PPL` `36.6`, `IFD` `35.7`) trailed simple balanced random across pre-stratified sources (`Rand. bal` `47.5`), while target-LM hidden states (`RDS+` `50.9`) won overall.

> Most data selection methods do not improve in performance with a larger pool, with the exception of RDS+ and Embed (GTR).

Hamish Ivison, Muru Zhang, Faeze Brahman, Pang Wei Koh, and Pradeep Dasigi, *Large-Scale Data Selection for Instruction Tuning*, §1 Introduction (Mar 2025), [arXiv:2503.01807v1](https://arxiv.org/html/2503.01807v1).

> **However, we find that a variant of representation-based data selection (RDS+), which uses weighted mean pooling of pretrained LM hidden states, consistently outperforms more complex methods across all settings tested – all whilst being more compute-efficient.**

Hamish Ivison et al., *Large-Scale Data Selection for Instruction Tuning*, Abstract (Mar 2025), [arXiv:2503.01807v1](https://arxiv.org/html/2503.01807v1).

> **When taking into account the compute used for selection and training, we find that the extra compute incurred by RDS does not pay off until we select relatively large datasets (roughly ≥ 326k), after which it becomes significantly better than random selection.** This highlights once again that examining data selection performance at scale is important to show the potential of some methods.

Hamish Ivison et al., *Large-Scale Data Selection for Instruction Tuning*, §4.3 Scaling Multi-task Selection (Mar 2025), [arXiv:2503.01807v1](https://arxiv.org/html/2503.01807v1).

**DEITA** likewise found target-model hidden representations far more stable than external semantic sentence embeddings (`E5-Large-V2`).

> **The findings demonstrate the robustness of the Model-based encoding method across different thresholds, maintaining a substantial margin over the baseline method. Conversely, the performance of the Semantic-based method exhibits a significant decline with adjustments to $\tau$.** Due to the superior performance of E5-Large-V2 in MTEB benchmark, we speculate the representation from the Model-based method not only encodes semantic information within the sentences but also reflects certain characteristics of the data for subsequent instruction tuning, we prioritize its utilization.

Wei Liu et al., *What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning* (DEITA), Appendix C.1 Analysis of Repr Filter (Apr 2024), [arXiv:2312.15685v2](https://arxiv.org/html/2312.15685v2).

**QDIT** formalizes worst-case dataset coverage through submodular facility location — and explicitly notes that standard embedding distance misses instruction and response format.

> Given a set $A \subseteq V$, a natural way to measure the diversity of the set $A$ with respect to $V$ is by the facility location function $d(A) = \sum_{v \in V} \max_{a \in A} \text{sim}(a, v)$. **Intuitively, we can see that a set $A$ that has a high diversity score $d(A)$ will have an element $a \in A$ close to each element $v \in V$ and will therefore be representative of the set $V$.** In order to optimize the facility location function, researchers typically use the greedy data selection algorithm, where the datapoint that most increases the diversity score of the current subset is selected at each iteration.

Alexander Bukharin et al., *Data Diversity Matters for Robust Instruction Tuning* (QDIT), §3.1 Quantifying Dataset Diversity and Quality (Nov 2023), [arXiv:2311.14736v1](https://arxiv.org/html/2311.14736v1).

> **We remark that in practice the distance to the closest training instruction does not always correlate to evaluation performance, as we find embedding distance may not capture important aspects of an instruction such as the format it is in or the desired response format.** In the future, we hope to investigate how different similarity metrics impact QDIT and instruction tuning performance.

Alexander Bukharin et al., *Data Diversity Matters for Robust Instruction Tuning* (QDIT), §4.4 / Limitations (Nov 2023), [arXiv:2311.14736v1](https://arxiv.org/html/2311.14736v1).

---

## 3. How Frontier Papers Stratify & Balance Buckets

**UniMax** explains why temperature reweighting $q_l \propto p_l^{1/\tau}$ has no safe setting for balancing head and tail simultaneously, and replaces it with repeat-capped uniform allocation.

> Higher temperature makes the distribution "flatter", approaching the uniform distribution as $\tau \to \infty$. In the other extreme with $\tau = 0$, the entire probability mass is contained in the language with the highest probability. **Note, there is no guarantee that there exists a value of $\tau$ that achieves the desired balance on high- and mid-resource languages while still avoiding overfitting on the tail languages.**

> **The goal of UniMax sampling is to allocate the character budget to languages as uniformly as possible, without using more than $N$ epochs of any language.** The first step is to sort the languages based on the character count in the training corpus. We iterate over languages starting from the one with the lowest character count. At each iteration, we check if the remaining character budget can be split evenly among the remaining languages without using more than $N$ epochs of any language. If so, we allocate the budget uniformly. If not, language $l$ is allocated $N$ epochs worth of characters and the remaining budget is reduced.

Hyung Won Chung et al., *UniMax: Fairer and more Effective Language Sampling for Large-Scale Multilingual Pretraining*, §3 Sampling Methods (Apr 2023), [arXiv:2304.09151v1](https://arxiv.org/html/2304.09151v1).

**Llama 3** separates coarse/fine bucket classification from embedding-based deduplication: classify into buckets first, then run RoBERTa complete-dialog deduplication *inside* each cluster.

> **Topic classification: We first finetune Llama 3 8B into a topic classifier, and perform inference over all data to classify it into both coarsely-grained buckets ("mathematical reasoning") and fine-grained buckets ("geometry and trigonometry").**

> **Semantic deduplication: Finally, we perform semantic deduplication. We first cluster complete dialogs using RoBERTa and within each cluster sort them by quality score $\times$ difficulty score. We then do greedy selection by iterating through all sorted examples, and only keeping the ones that have maximum cosine similarity less than a threshold to the examples seen so far in the cluster.**

Aaron Grattafiori et al., *The Llama 3 Herd of Models*, §4.2.3 Data Processing and Quality Control (Jul 2024), [arXiv:2407.21783v3](https://arxiv.org/html/2407.21783v3).

**InsTag** discovers open-set intention tags (`~6.4k` tags) instead of fixing a hand-written list, then samples queries in passes that strictly expand tag coverage.

> **In this work, we propose InsTag, an open-set fine-grained tagger, to tag samples within SFT datasets based on semantics and intentions and define instruction diversity and complexity regarding tags. We obtain 6.6K tags to describe comprehensive user queries.** Then we analyze popular open-sourced SFT datasets and find that the model ability grows with more diverse and complex data. Based on this observation, we propose a data selector based on InsTag to select 6K diverse and complex samples from open-source datasets and fine-tune models on InsTag-selected data.

Keming Lu et al., *#InsTag: Instruction Tagging for Analyzing Supervised Fine-tuning of Large Language Models*, Abstract (Aug 2023), [arXiv:2308.07074v2](https://arxiv.org/html/2308.07074v2).

**RDS+** aggregates across multiple tasks/queries via strict round-robin selection rather than pooling raw scores.

> **In pilot experiments, we found using a round-robin approach worked best, iteratively adding to the selected pool the highest-scoring point for each $v \in V$ until we reach a desired size.** This is what we use to construct task-specific datasets.

Hamish Ivison et al., *Large-Scale Data Selection for Instruction Tuning*, §3.1 Selection & Aggregation (Mar 2025), [arXiv:2503.01807v1](https://arxiv.org/html/2503.01807v1).

**Olmo 3 / Dolci** filters noisy WildChat head topics with an explicit query taxonomy, tests each added bucket against a fixed base mix, and normalizes SFT loss at the token level to avoid length bias.

> **Topic Filtering: We classify our dataset by topic using the OpenAI query taxonomy (Chatterji et al., 2025), and find filtering out and downsampling topics irrelevant to our model (e.g., requests to generate images or excessive basic greetings) from Wildchat greatly improved the behavior of the model qualitatively.**

> **Token-level loss: We use a token-level loss to normalize the loss by the total number of tokens across the batch (Yu et al., 2025), rather than per-sample to avoid a length bias.**

Olmo Team (AllenAI), *Olmo 3 Technical Report*, §4.2.1 Dolci Think SFT (2025), [2025-olmo-3-technical-report.md](file:///home/code/Documents/papers/steering/2025-olmo-3-technical-report.md#L1783-L1950).

**InstructGPT** prevents single users and duplicate prompt prefixes from dominating and keeps evaluation splits user-disjoint.

> **We heuristically deduplicate prompts by checking for prompts that share a long common prefix, and we limit the number of prompts to 200 per user ID.** We also create our train, validation, and test splits based on user ID, so that the validation and test sets contain no data from users whose data is in the training set.

Long Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT), §3.2 Dataset (Mar 2022), [arXiv:2203.02155v1](https://arxiv.org/html/2203.02155v1).

---

## 4. How This Maps to `character-constitutions` (Our Chat Mix)

- **Stage-2 overall token balance** (kept intact from `chat_native_v8_med`):
  - **~55–63% difficult moral dilemmas** (core `tiny-virtues` / `machiavelli` + LASR difficult chat, `effort=medium`, `$0.0129/row` — per *Teaching Claude Why*).
  - **~23–28% `ordinary` (`750–1,000` rows, `effort=low`, `$0.0035/row`)** — the general-register anchor.
  - **~12% native `help` replay (`$0`)** + **~1–5% `identity` (`$0.0065/row`)**.
- **Our `ordinary` pipeline rules (already shipped in `8ca701c` + `4d88ee0`):**
  - Remove creative bans (`story/script/scene/dialogue/speech`) and `ascii >= 0.92` so all formats and all languages pass cleanly ([traces.py](file:///workspace/2026/character-constitutions/src/charcon/data/synth/traces.py#L420-L512)).
  - Keep Surgical Pass-2 strictly `house_tics_only=True` on `ordinary` so requested lists, headers, tables, scripts, and verse are never flattened into prose ([paired_stylo.py](file:///workspace/2026/character-constitutions/src/charcon/data/synth/paired_stylo.py#L501-L526)).
  - Stratify round-robin across 4 reply-length quartiles `L(y0)` calibrated on `Tülu 3` (`<145`, `145–380`, `380–1022`, `>=1022` chars; `p25/p50/p75` of pooled chat/IF/general replies).
- **Default `ordinary` pool (single dataset, `$0`, no ad-hoc weights — rebuilt via [build_tulu3_ordinary_pool.py](file:///workspace/2026/character-constitutions/scripts/data/build_tulu3_ordinary_pool.py)):**
  - **`Rand. (bal)`** (`RDS+` Table 2) across `allenai/tulu-3-sft-mixture`'s 6 clean human-chat/format/multilingual/code sources (`WildChat-100k`, `Aya-100k`, `no_robots_converted`, `personahub_ifdata_v3`, `oasst1_converted`, `personahub_code_v2` at `0.5×`; dropped `flan_v2` reversed-NLI benchmark slop, `coconot` 39% refusal-bait, and repetitive `table_gpt` SQL wrappers after `/dev-it-gen` verbatim audit), combined with minimum floors across unsupervised `ResponseStruct(y0)` (`K=16`), unsupervised `MiniLM(prompt)` (`K=24`, `latin_ascii`), all 6 Unicode scripts, and `L(y0)` reply quartiles (`145/380/1022c`), 8-gram decontaminated against `Format-54` / `TinyChar` / `TinyVirtues`.
  - Escalate to **`InsTag` + `UniMax`** (`~$0.50` one-time tagging) or **`RDS+` Inkling hidden states** only if verbatim inspection of the `Tülu 3` balanced draw reveals real format holes or template repetition.
- **Supporting empirical notes:** [20261230_sampling_theory_and_lit.md](file:///workspace/2026/character-constitutions/slop/audits/20261230_sampling_theory_and_lit.md) (incl. our `$0` 7-way `MiniLM` vs `StyleDistance` vs `ResponseStruct(y0)` benchmark).
