# CounterMem

Anonymous code release for the NeurIPS 2026 submission:

> **CounterMem: Counterfactual Evaluation of Non-Parametric Memory Use in
> Retrieval-Augmented Generation**

The paper PDF is in [paper/CounterMem.pdf](paper/CounterMem.pdf).

## What the paper is about

RAG evaluation usually scores a single observed trace — the query, the
retrieved context, and the generated answer. That tells you whether the
answer is consistent with the context that was actually retrieved. It does
**not** tell you whether the system would still answer the same way if that
context were removed, updated, or contradicted.

CounterMem is an evaluation protocol for RAG systems that promise to answer
from retrieved evidence. It keeps the system fixed, edits only the retrieved
context (delete-all, semantic-cluster knockout, distractor addition, update
replacement, contradiction injection), regenerates the answer, and records
whether behaviour changes in the expected direction. Interventions are
applied at three pipeline points — post-retrieval, corpus-addition,
corpus-deletion — and the propagation trace localises whether a failure sits
in retrieval, reranking, or generation.

Across RAGBench (HotpotQA / TechQA / PubMedQA), ExpertQA, and the DelucionQA
conflict subset, CounterMem exposes failure modes that observed-trace
faithfulness hides: no-evidence persistence, update inertia, conflict
ignorance, semantic redundancy, and noise sensitivity. Configurations that
look matched under RAGAS faithfulness behave very differently once their
evidence is intervened on; among RAGChecker-approved answers, more than half
still silently miss coherent contradictions and over a third ignore
coherent updates. The matched single-stage repair (using the propagation
trace to pick which stage to fix) beats wrong-stage repairs at no extra
LLM-call cost beyond the behavioural test itself.

## Repository layout

```
src/roca/         core package: dataset, RAG model, metrics, pipeline,
                  propagation components
scripts/          experiment drivers, table/figure exporters, judges,
                  baseline implementations (RAGAS, RAGChecker)
tools/            annotation UIs and the cached Anthropic chat helper
tests/            unit tests for propagation analysis and components
paper/            CounterMem.pdf plus the LaTeX sources (sections,
                  tables, figures, references.bib)
requirements.txt  Python dependencies
```

## Reproduction

```bash
pip install -r requirements.txt
```

Datasets are not bundled — they are public:

- **RAGBench** splits via [`scripts/download_ragbench.py`](scripts/download_ragbench.py)
- **ExpertQA** prepared by [`scripts/prepare_expertqa.py`](scripts/prepare_expertqa.py)
- **DelucionQA** conflict subset (see paper §4 for the filter)

Most experiment scripts read inputs from `data/` and write to `reports/`.
After downloading the datasets, the full pipeline is:

```bash
# 1. Build retrievers and run end-to-end sweeps
python scripts/run_e2e_retriever_sweep.py
python scripts/k_sweep_end2end_langchain.py

# 2. Run the CounterMem interventions on RAGBench / ExpertQA / DelucionQA
python scripts/interventional_ragbench_eval.py
python scripts/run_expertqa_roca_ollama.py
python scripts/exp5_naturalistic_conflict.py

# 3. Diagnostics, baselines, and audits
python scripts/exp_diagnostic_taxonomy.py
python scripts/ragas_propagation_baselines.py
python scripts/ragchecker_propagation_baselines.py
python scripts/exp3_audit_with_judge.py

# 4. Analyses and table/figure exports
python scripts/analyze_propagation_3x3.py
python scripts/analyze_redundancy_ablation.py
python scripts/analyze_targeted_repair.py
python scripts/export_propagation_tables.py
python scripts/plot_propagation_trace_distribution.py
```

LLM-judge calls in the analysis scripts use the Anthropic Batches API with
prompt caching; set `ANTHROPIC_API_KEY` before running them. Heavy
generation runs (Qwen3-8B) use a local Ollama server — see the prompts and
decoding settings inside `src/roca/model.py`.

## Notes for reviewers

- Results in the paper come from the parquet/JSON files in `reports/` of
  the original repo; those are not redistributed here because of size.
- Row-level intervention traces and judge prompts are shipped under
  `scripts/` (search for `JUDGE_PROMPT` and the `*_judge.py` drivers).
- The main entry points referenced in the paper map onto scripts with the
  matching name (e.g. Table 5 ← `analyze_redundancy_ablation.py`,
  Table 7 ← `analyze_targeted_repair.py`, Figure 2 ←
  `plot_propagation_trace_distribution.py`).

## License

MIT — see [LICENSE](LICENSE).
