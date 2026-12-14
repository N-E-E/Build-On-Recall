# FactConsolidation-SH-64K

MemoryAgentBench single-hop fact consolidation at 64K tokens.

Configure the environment as described in the [project README](../../README.md), then run from the repository root:

```bash
bash experiment/factconsolidation_sh/run_factconsolidation_sh.sh both
```

Replace `both` with `sync` or `async` to run one mode. Inputs are prepared automatically under `prepared_inputs/factconsolidation_sh/`; results are saved under `runs/factconsolidation_sh/`.
