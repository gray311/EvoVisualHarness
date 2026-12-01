# scripts/pipeline

| File | Role |
|---|---|
| `job.sh` | run one command on a Slurm node: sources `config/env.sh`, snapshots `src/` (`EVH_SRC`) so edits cannot reach a running job, logs to `$RUN_ROOT/logs/<name>.log`, refuses a name that already has a log |

```bash
sbatch -A "$EVH_SLURM_ACCOUNT" -p "$EVH_SLURM_PARTITION" -N 1 --ntasks-per-node 24 -t 23:59:00 \
    scripts/pipeline/job.sh bv_a src/pipeline.py config/pipelines/babyvision.yaml --name bv_a
sbatch ... scripts/pipeline/job.sh bv_a_heldout -m inner.cli.run_harness --harness runs/evh/bv_a/<final> \
    --task babyvision --split paper_heldout --passes 3 --tag bv_a_heldout
```

The loop itself is `src/pipeline.py`; see `docs/pipeline_guide.md`.
