# CounterMem

Anonymous code release for the NeurIPS 2026 submission:

> **CounterMem: Counterfactual Evaluation of Non-Parametric Memory Use in
> Retrieval-Augmented Generation**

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
src/countermem/         core package: dataset, RAG model, metrics, pipeline,
                  propagation components
scripts/          experiment drivers, table/figure exporters, judges,
                  baseline implementations (RAGAS, RAGChecker)
tools/            annotation UIs and the cached Anthropic chat helper
tests/            unit tests for propagation analysis and components
requirements.txt  Python dependencies
```

## Reproduction

The whole pipeline is wrapped in [`reproduce.sh`](reproduce.sh). It installs
dependencies, downloads the RAGBench splits, runs the CounterMem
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

- **RAGBench** splits — auto-downloaded by `scripts/download_ragbench.py`
  inside the runner
- **ExpertQA** — must be prepared once with
  [`scripts/prepare_expertqa.py`](scripts/prepare_expertqa.py); the runner
  picks it up if `data/ExpertQA/expertqa_flat.parquet` exists
- **DelucionQA** conflict subset — see paper §4; the optional block at the
  bottom of `reproduce.sh` runs it once you have the data

The optional follow-ups at the bottom of `reproduce.sh` (commented out)
cover the targeted single-stage repair, the RAGChecker-coherent probe
(§5.5), the RAGAS / RAGChecker baselines, and the human-grounded ExpertQA
validation. Uncomment the blocks you want to rerun.

The analysis scripts use the Anthropic Batches API with prompt caching to
keep judge cost bounded. Heavy generation runs (Qwen3-8B) use a local
Ollama server; the prompts, decoding settings, and chat templates live in
[`src/countermem/model.py`](src/countermem/model.py) and can be swapped for
any OpenAI-compatible endpoint by overriding `--base-url` and `--model`.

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
