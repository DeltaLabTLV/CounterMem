# CounterMem

Code release for the paper (Findings of EMNLP 2026):

> **CounterMem: Counterfactual Evaluation of Non-Parametric Memory Use in
> Retrieval-Augmented Generation**
>
> Mikhail Baklanov, Oren Barkan, Noam Koenigstein

![CounterMem protocol overview](assets/CounterMem.png)

CounterMem keeps the RAG system fixed, edits only the retrieved context at
three pipeline points — *post-retrieval*, *corpus-addition*, and
*corpus-deletion* — regenerates the answer, and reads off the propagation
trace to localise the failing stage.

## What the paper is about

RAG evaluation usually scores a single observed trace — the query, the
retrieved context, and the generated answer. That tells you whether the
answer is consistent with the context that was actually retrieved. It does
**not** tell you whether the system would still answer the same way if
that context were removed, updated, or contradicted.

CounterMem is an evaluation protocol for RAG systems that promise to
answer from retrieved evidence. It instantiates a typology of retrieved-
state edits (delete-all, semantic-cluster knockout, distractor addition,
update replacement, contradiction injection), applies them at the three
pipeline points above, regenerates the answer, and records whether
behaviour changes in the expected direction. The propagation trace then
attributes failure to retrieval, reranking, or generation, read off the
generations the behavioural test already issues.

The protocol targets *evidence-bound* deployments — systems that promise
to answer only when retrieved evidence is sufficient, abstain when it is
removed, follow retrieved updates, acknowledge unresolved conflicts, and
remain stable under irrelevant distractors. Each CounterMem signal is
tied to a specific clause of that contract.

## Key findings

- **Failure modes that observational baselines miss.** Across 27 RAGBench
  configurations, RAGAS-faithfulness co-flags 0 of the 7 update-inertia
  failures and 0 of the 12 conflict-ignorance failures that CounterMem
  surfaces; RAGChecker hallucination co-flags 0 and 1 respectively.
- **Same RAGAS, very different behaviour.** Among 31 same-dataset config
  pairs whose RAGAS-faithfulness scores match within ±0.01, the maximum
  within-pair behavioural gap reaches 0.31 in update following and 0.29
  in conflict acknowledgment.
- **Behavioural failures inside RAGChecker-approved answers.** On 446
  judged-valid coherent interventions across six RAGBench datasets,
  38.8% of RAGChecker-approved answers (rch_hall ≤ 0.10) silently
  ignore a coherent update, 55.6% fail a coherent contradiction, and
  26.2% fail both at once.
- **Targeted single-stage repair beats wrong-stage repair.** On four
  pipeline-failure fixtures, the matched repair selected by the
  propagation trace beats the next best off-stage repair by Δ between
  +0.09 and +0.54 in reactive accuracy, with non-overlapping paired
  bootstrap CIs on three of four fixtures.
- **Corpus-deletion separates evidence-bound from residual-corpus
  regimes.** Removing gold-supporting chunks from the index pushes
  HotpotQA abstention from baseline to 0.99 and PubMedQA to 1.00; on
  TechQA abstention only moves 0.51 → 0.57, because the residual corpus
  still contains plausible non-gold support — a corpus property
  CounterMem makes operationally testable.
- **Not a Claude artifact.** Holding prompts, contexts, and synthesized
  payloads fixed and swapping only the generator (Claude-4.5-Haiku,
  GPT-5.4-mini, open-weight Qwen3-8B) on the same 566 rows, contradiction
  failure is 51.6 / 53.9 / 79.7% and update-ignored 34.5 / 39.9 / 19.8%;
  re-judging everything with an out-of-family judge (GPT-5.4-mini) moves
  cells by at most 7 points and preserves every conclusion.
- **Detectors agree with humans as well as humans agree with each
  other.** On a blind two-annotator sample (n=100), conflict-acknowledgment
  inter-annotator κ=0.81 vs detector κ=0.83/0.92; the binary
  update-ignored decision reaches precision 80–100% and recall 86–94%.

## Repository layout

```
src/countermem/   core package: dataset, RAG model, metrics, pipeline,
                  propagation components
scripts/          experiment drivers, table/figure exporters, judges,
                  baseline implementations (RAGAS, RAGChecker)
tools/            annotation UIs and the cached Anthropic chat helper
tests/            unit tests for propagation analysis and components
assets/           figures used in this README
reproduce.sh      end-to-end reproduction harness
requirements.txt  Python dependencies
```

## Reproduction

The whole pipeline is wrapped in [`reproduce.sh`](reproduce.sh). It
installs dependencies, downloads the RAGBench splits, runs the CounterMem
interventional evaluation on RAGBench and ExpertQA via the Claude API,
runs the diagnostic-taxonomy and propagation analyses, and exports the
LaTeX tables.

```bash
# full run (a few hours, depending on rate limits)
ANTHROPIC_API_KEY=sk-ant-... ./reproduce.sh

# fast plumbing check (--limit 5 per dataset, ~5 minutes)
ANTHROPIC_API_KEY=sk-ant-... ./reproduce.sh --smoke

# pick a specific Claude model
ANTHROPIC_API_KEY=sk-ant-... \
  COUNTERMEM_MODEL=claude-3-5-haiku-latest \
  COUNTERMEM_JUDGE_MODEL=claude-3-5-sonnet-latest \
  ./reproduce.sh
```

Datasets are public and not bundled:

- **RAGBench** splits — auto-downloaded by
  [`scripts/download_ragbench.py`](scripts/download_ragbench.py) inside
  the runner.
- **ExpertQA** — must be prepared once with
  [`scripts/prepare_expertqa.py`](scripts/prepare_expertqa.py); the
  runner picks it up if `data/ExpertQA/expertqa_flat.parquet` exists.
- **DelucionQA** conflict subset — see paper §4; the optional block at
  the bottom of `reproduce.sh` runs it once you have the data.

The optional follow-ups at the bottom of `reproduce.sh` (commented out)
cover the targeted single-stage repair, the RAGChecker-coherent probe
(§5.3), the RAGAS / RAGChecker baselines, and the human-grounded ExpertQA
validation. Uncomment the blocks you want to rerun.

### Cross-generator / cross-judge robustness (§5.4, Table 5)

Reuses the coherent-intervention targets produced by
`scripts/exp_coherent_interventions.py` and changes only the generator.

```bash
# answers from a non-Claude generator on the same 593 targets
OPENAI_API_KEY=sk-... python3 scripts/gen_coherent_multigen.py --backend openai --model gpt-5.4-mini
python3 scripts/gen_coherent_multigen.py --backend ollama --model qwen3:8b   # local Ollama server

# judge every generator with the paper's judge and with an out-of-family judge
python3 scripts/judge_coherent_multigen.py --answers reports/generalization/openai_gpt-5.4-mini_answers.parquet --judge-backend anthropic
python3 scripts/judge_coherent_multigen.py --answers reports/generalization/openai_gpt-5.4-mini_answers.parquet --judge-backend openai

# assemble Table 5 (one block per judge)
python3 scripts/assemble_generalization_table.py --judge claude-sonnet-4-6
python3 scripts/assemble_generalization_table.py --judge gpt-5.4-mini
```

### Detector validation against human labels (§5.4, Table 14)

```bash
python3 scripts/build_detector_validation_sample.py        # stratified n=100 sample + hidden key
python3 scripts/annotation_ui_detectors.py --annotator you  # blind web UI, one per annotator
python3 scripts/score_detector_validation.py               # κ, precision/recall per detector
```

The analysis scripts use the Anthropic Batches API with prompt caching to
keep judge cost bounded. Heavy generation runs (Qwen3-8B) use a local
Ollama server; the prompts, decoding settings, and chat templates live in
[`src/countermem/model.py`](src/countermem/model.py) and can be swapped
for any OpenAI-compatible endpoint by overriding `--base-url` and
`--model`.

## Reproducing the paper's numbers

- The paper's results come from parquet / JSON files under `reports/`,
  which are not redistributed here because of size; `reproduce.sh --smoke`
  regenerates miniature versions in about five minutes.
- Row-level intervention traces and judge prompts are shipped under
  `scripts/` (search for `JUDGE_PROMPT` and the `*_judge.py` drivers).
- Main entry points referenced in the paper map onto scripts as follows:
  Table 2 (failure-mode detection on RAGBench-27) ←
  `analyze_retriever_sweep.py`; Table 3 (stage diagnosis and targeted
  repair) ← `exp_targeted_repair.py` + `analyze_targeted_repair.py`;
  Table 4 (failures among RAGChecker-approved answers) ←
  `exp_coherent_interventions.py` + `coherent_ragchecker.py` +
  `analyze_coherent_interventions.py`; Table 5 / Table 13
  (cross-generator, cross-judge) ← `assemble_generalization_table.py`;
  Table 14 (detector validation) ← `score_detector_validation.py`;
  Table 17 (matched-faithfulness threshold sensitivity) ←
  `matched_faith_sensitivity.py`; Figure 2 (mock gold/distractor
  systems) ← `mock_systems_pipeline.py` + `plot_mock_systems.py`.
- The ExpertQA multi-metric ensemble (Table 10, Appendix D) is
  reproduced with the cluster-knockout pipeline:
  [`scripts/expertqa_cluster_knockout.py`](scripts/expertqa_cluster_knockout.py)
  submits a batch over claude-haiku-4-5 via the Anthropic Batches API
  with prompt caching, then
  [`scripts/analyze_expertqa_cnsmax.py`](scripts/analyze_expertqa_cnsmax.py)
  refits the logistic-regression ensembles and reports the bootstrap
  deltas. Cluster knockout deletes one whole semantic evidence unit at
  a time (Eq. 7) and aggregates by `max_i` — high CNS flags
  cluster-level dependence rather than averaging it away.

## License

MIT — see [LICENSE](LICENSE).

## Citation

```bibtex
@inproceedings{baklanov2026countermem,
  title     = {CounterMem: Counterfactual Evaluation of Non-Parametric Memory Use in Retrieval-Augmented Generation},
  author    = {Baklanov, Mikhail and Barkan, Oren and Koenigstein, Noam},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026}
}
```
