<h1 align="center">
  <img src="assets/build-on-recall.svg" width="48" height="48" alt="Build on Recall icon" align="absmiddle" />
  Build on Recall
</h1>

<p align="center">
  <strong>Co-optimizing Memory and Inference for Personal Agents</strong>
</p>

<p align="center">
  Code for <a href="https://arxiv.org/abs/2612.21580">Build on Recall: Query-reusable Just-in-Time Construction for On-Device Agent Memory</a>.
</p>

<p align="center">
  <img src="assets/intro_overview.png" width="560" alt="Comparison of Build on Recall and agent-memory baselines in accuracy, construction cost, and user-visible latency." />
</p>
<p align="center">
  <em>Accuracy, construction cost, and response latency on LoCoMo.</em>
</p>

## Setup

```bash
conda env create -f environment.yml
cp .env.example .env
```

Prepare local Qwen3-4B and BGE-M3 model files. Separately install vLLM in a compatible serving environment and start an OpenAI-compatible Qwen3-4B service, with prefix caching enabled. The default endpoint is `http://127.0.0.1:8000/v1`; vLLM is not included in `environment.yml`.

Configure `.env` with your model paths and service endpoints:

```bash
QWEN_MODEL_PATH=/path/to/Qwen3-4B
BGE_M3_PATH=/path/to/bge-m3
CONDA_ENV=jitmemory
VLLM_BASE_URL=http://127.0.0.1:8000/v1
VLLM_MODEL=qwen3-4b
JUDGE_BASE_URL=https://your-judge-endpoint/v1
JUDGE_API_KEY=your-judge-api-key
JUDGE_MODEL=your-judge-model
```

`VLLM_MODEL` must match the model name exposed by your server. Set `VLLM_API_KEY` if the server requires authentication. The judge endpoint is used for answer evaluation, not memory construction or answering. Keep `.env` private; it is excluded from Git.

If you have not started the server, the included helper can launch it from your vLLM environment using the settings in `.env`:

```bash
bash scripts/start_vllm.sh
```

Once the server is running, check the experiment environment and connection:

```bash
bash scripts/check_environment.sh --require-models
bash scripts/check_environment.sh --require-models --check-vllm
```

## Execution modes

- `sync`: newly activated regions are compiled before answer generation, and their constructed memories are available to the current query.
- `async`: the current query is answered first using newly activated raw regions and previously constructed memories. Construction then runs after the answer, and the new memories become available to subsequent queries.

## Experiment configurations

Each dataset provides Sync and Async configuration profiles at:

```text
experiment/<dataset>/configs/sync.json
experiment/<dataset>/configs/async.json
```

Supported datasets are `locomo10`, `lifebench`, `longmemeval_s`, `factconsolidation_sh`, and `detectiveqa`.

## Benchmark data

`benchmark/` contains the data used by these five experiments, together with the available upstream README and license files. Benchmark data remain subject to their respective licenses.

- LoCoMo: [official repository](https://github.com/snap-research/locomo).
- LifeBench: [official repository](https://github.com/1754955896/LifeBench).
- MemoryAgentBench: [official repository](https://github.com/HUST-AI-HYZ/MemoryAgentBench) and [Hugging Face dataset](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench).

The MemoryAgentBench parquet files are row-filtered from the official dataset without modifying fields inside retained rows:

- `Accurate_Retrieval.parquet`: `metadata.source == "longmemeval_s*"`.
- `Conflict_Resolution.parquet`: `metadata.source == "factconsolidation_sh_64k"`.
- `Long_Range_Understanding.parquet`: `metadata.source == "detective_qa"`.

## Running the main experiments

| Dataset | Command |
|---|---|
| LoCoMo | `bash experiment/locomo10/run_locomo10.sh sync` |
| LifeBench | `bash experiment/lifebench/run_lifebench.sh both` |
| LongMemEval-S | `bash experiment/longmemeval_s/run_longmemeval_s.sh both` |
| FactConsolidation-SH-64K | `bash experiment/factconsolidation_sh/run_factconsolidation_sh.sh both` |
| DetectiveQA | `bash experiment/detectiveqa/run_detectiveqa.sh both` |

For LoCoMo, replace `sync` with `async` to run the other mode. The other four entry points accept `sync`, `async`, or `both`.

The four non-LoCoMo entry points prepare their derived inputs automatically. The method-independent LoCoMo retrieval traces and region manifests are included under `prepared_inputs/locomo10/` and are shared by both execution modes.

## Prefix-cache measurement

Prefix caching must be enabled on the vLLM server. Token accounting should be measured while the server is otherwise idle so that cache metrics can be attributed to the evaluated run.

## Citation

```bibtex
@misc{yu2026buildrecallqueryreusablejustintime,
    title={Build on Recall: Query-reusable Just-in-Time Construction for On-Device Agent Memory},
    author={Kuai Yu and Shengwen Liang},
    year={2026},
    eprint={2612.21580},
    archivePrefix={arXiv},
    primaryClass={cs.AI},
    url={https://arxiv.org/abs/2612.21580},
}
```
