# DetectiveQA

MemoryAgentBench DetectiveQA: ten books and 71 multiple-choice questions.

Configure the environment as described in the [project README](../../README.md), then run from the repository root:

```bash
bash experiment/detectiveqa/run_detectiveqa.sh both
```

Replace `both` with `sync` or `async` to run one mode. Inputs are prepared automatically under `prepared_inputs/detectiveqa/`; results are saved under `runs/detectiveqa/`.
