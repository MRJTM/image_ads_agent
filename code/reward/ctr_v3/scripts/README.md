# CTR RM v3.1 run scripts

## v3.2 E1 (CPU-only discriminating experiment, no GPU)

```bash
# on the worker pod only (the devbox only edits code); one command, no re-render / CLIP / OCR
CTR_V32_I_AM_NOT_ON_DEVBOX=1 bash code/reward/ctr_v3/scripts/v32_e1.sh
# optional: EXP=<dir> JOBS=1 THREADS=16 M_LIST="0.2" CTRL_EXP=<rehearsal dir> PY=<python with torch>
```
`v32_e1.sh` freezes the pre-registration sha256, writes `sigma0.json` (frozen I0 denominator), trains the
V4-Bounded margin grid m = 0.1/0.2/0.3 (5 folds x 3 seeds, all CPU) and runs `eval_v32.py` against the fixed
rehearsal controls V0/V2/V4. Expected 25–50 min. Output: `<exp>/{sigma0.json,runs/M0*,tables_v32.md,
tables_v32.csv,eval_v32.json}`; log `tmp/logs/ctr_rm_v32_e1/e1.log` ending in `ALL_DONE`. Thresholds and the
protocol live in `code/reward/ctr_v3/PREREGISTRATION.md` (frozen before the run).

## v3.1 run scripts

These scripts make the v3.1 run portable: it can be relaunched on any fresh GPU worker. Worker 1207873 disappeared on 2026-12-01 at 19:02 UTC, taking its local disk and its uv Python with it.

```bash
# from the devbox (it only issues mlx calls; all compute runs on the worker)
bash code/reward/ctr_v3/scripts/launch_on_worker.sh <worker_id>            # bootstrap + 8-card heartbeat + full v3.1 run + GPU parity test
bash code/reward/ctr_v3/scripts/launch_on_worker.sh <worker_id> bootstrap  # or each step on its own: bootstrap|hb|full|parity
NEW=tmp/benchmark/carousel_reward/<window>_feed bash .../launch_on_worker.sh <id> full   # point the run at another new window
```

| Script | Runs on | What it does |
|---|---|---|
| `bootstrap_worker.sh` | worker | **Local disk:** uses `/mnt/local/localcache00`, falling back to `/tmp/ctr_v31_local`. **Python:** uses the repo `.venv` if it imports torch on that worker; otherwise builds a node-local venv on the worker's own python3.11, with a `.pth` that points at `.venv/lib/python3.11/site-packages` (nothing is copied off FUSE). **Other setup:** `python3` wrappers on PATH (`keep_gpu_busy.sh` calls bare `python3`); rapidocr pylibs staged locally; the nvlib535 driver-library fix. **Probe:** torch/cuda, transformers, rapidocr, the CLIP-L/14 snapshot. **Output:** `<LOC>/ctr_v31_env.sh` plus a copy in `tmp/ctr_rm_v3/worker_env_<host>.sh`. |
| `v31_full.sh` | worker | 1. Waits for the new window: `data_summary.json`, `labels_v2_units.csv` and `carousel_info/carousel_image_urls.json`. 2. Image download and OCR on CPU (`extract_window_feats.py --exclude-npz <old vision npz>`). 3. CLIP on GPU 0 once no RL or eval job holds the GPUs (CPU fallback after 6 h); the GPU-0 heartbeat is stopped and restored. 4. `build_v31_data.py`: old_noneu + new window, joint folds. 5. V0–V4 trained on CPU (nice 19). 6. `eval_v31.py`. Log: `tmp/logs/ctr_rm_v3/v31_full/full.log`, ending in `ALL_DONE`. |
| `parity_watch.sh` | worker | Waits until the GPUs are free, then runs `tests/test_gpu_parity.py` on GPU 0, then restarts the heartbeat if the GPUs are still idle. Writes `tmp/logs/ctr_rm_v3/gpu_parity.json`. |

Everything the run reads is on the shared disk:
- the code;
- `tmp/benchmark/carousel_reward/20261001_20261030_feed{,_noneu}`;
- `ctr_v3/gen_{textabl,render_v1,overlay_v1}` features and OCR;
- the HF cache.

Renders and overlay images were only on the old worker's local disk. They are needed only to regenerate those sets, not for training or evaluation, because their features are already saved.
Pre-registration and amendments: `shared_context/code_dev/20261201_ctr_rm_v3.md`.
