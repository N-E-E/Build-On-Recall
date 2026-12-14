# LongMemEval-S

MemoryAgentBench LongMemEval-S: five contexts and 300 questions.

Configure the environment as described in the [project README](../../README.md), then run from the repository root:

```bash
bash experiment/longmemeval_s/run_longmemeval_s.sh both
```

Replace `both` with `sync` or `async` to run one mode. Inputs are prepared automatically under `prepared_inputs/longmemeval_s/`; results are saved under `runs/longmemeval_s/`.
