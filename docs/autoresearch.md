# Autoresearch: compress GRPO single-step wall time (8xH100, vLLM+FLUX)

## Objective
Lower the steady-state per-step wall time of the 8-card GRPO debug loop
(`code/agent/trainer/run_debug.py --mode train`, vLLM rollout, G=16, flux_steps=8) from the
measured baseline **50.1 s** toward **<=38 s** (ideally near 30 s), WITHOUT
changing the training math or degrading quality. One variable per experiment.

Learned from inspection:
- Baseline step = vLLM sample (~20 s) + FLUX render (~21 s) + backward (~9 s),
  serial for a single case (sample -> render -> backward cannot overlap across
  only 1 case). vLLM 0.11.1 already runs with `enable_prefix_caching=True` and
  `--enforce-eager` (no CUDA graphs). GPU0 hosts policy+CTR+vLLM (shared).
- prompt=1925 tok, 16 completions ~245-353 tok each, ~225 tok/s aggregate.
- WORKER = 1198342. Only worker available; must release by 20:00 for 32-card run.

## Metrics
Primary: METRIC_STEP_SECONDS (median of steady steps, drop first JIT step). lower.
Secondary: GEN, FLUX_WALL, CTR, DRAIN, POLICY_LOGPROB, MEAN_REWARD, PARSE_FAIL_MAX.
Noise floor: measured from 3 identical baseline runs (see results.tsv / worklog).

## Budget
maxRuns=20, maxSeconds=10800 (3 h), targetMetric=38.0. Per-run timeout ~900 s.
Setup cost ~5-6 min/run (vLLM ~54 s + flux pool ~47 s load + 4 steps).

## How to Run
On worker 1198342 (after stopping keepalive):
```
cd $M && setsid nohup bash code/agent/script/eval_planner_policy_step.sh <tag> > tmp/output/autoresearch/<tag>.launch.log 2>&1 &
```
Read `tmp/output/autoresearch/<tag>/{metrics.txt,DONE}` on shared disk.
Guard (quality): `bash code/agent/script/diag_agent_guards_12case.sh <tag>` -> GUARD_PASS.

## Files in Scope (only these may be edited)
- code/agent/inference/vllm_backend.py
- code/agent/trainer/scheduler.py
- code/agent/script/launch_vllm_guarded.sh
- code/agent/script/eval_planner_policy_step.sh  (new)
- code/agent/script/parse_metrics.py (new)
- code/agent/script/diag_agent_guards_12case.sh, parse_guard.py (new)
- tmp/output/autoresearch/*

## Off Limits (read-only)
code/{ctr,relevance,badcase}/*, code/agent/*, eval case set, FLUX_STEPS (fixed 8),
code/agent/script/train_planner_policy_debug.sh, code/image_gen/script/mlx_config_grpo_32gpu_p1.yaml,
train_planner_policy_step.py multi-node branch, webs/*. Training math (GRPO loss/advantage/PPO)
must not change. Concurrent agent (Task A) owns entry/multinode/yaml; do not
touch. No broad git commits (shared workspace) - audit via per-run change.patch.

## Constraints
- 8 GPUs; vLLM always via launch_vllm_guarded.sh (never bare).
- Fixed eval contract: --limit-cases 1 --group-size 16 --flux-steps 8, fixed seed.
- Guard: 12-case CTR >= baseline-0.10, parse_rate==1.0, dup_rate<0.05.
- Keep/discard only when delta > noiseFloor. One variable per run.

## What's Been Tried
(see experiments/worklog.md and results.tsv)