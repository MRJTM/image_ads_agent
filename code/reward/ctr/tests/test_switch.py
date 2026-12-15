#!/usr/bin/env python3
"""CPU smoke for the CTR backend switch (run on the worker, CUDA_VISIBLE_DEVICES=).

Checks, in an RL-like import order (code/agent first on sys.path, code/agent/data/dataset.py imported before anything else):
  1. v3 FIRST: score_ctr with SCORE_CTR_BACKEND=v3 works and sys.modules["dataset"] is still code/agent/data/dataset.py
  2. ctr_readiness_probe passes for unset (big2) and v3, and raises CtrNotReady for a typo and for a missing bundle
  3. score_ctr with a typo returns score=None + error (no silent big2 fallback)
  4. default (unset) score equals the big2 score_ctr result computed with the backend explicitly "big2"
  5. plan-ctr caller (plan_rm.PlanRM-style import of score_plan) still imports after v3 was loaded
Prints SWITCH_OK at the end; any failed assert stops it.
"""
import json
import os
import sys

M = "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent"
sys.path.insert(0, M)
from code.agent.data import dataset as rl_dataset  # noqa: E402
assert rl_dataset.__file__.startswith(M + "/code/agent"), rl_dataset.__file__
from code.reward import score_carousel as sc  # noqa: E402

E = M + "/tmp/output/20261201_085530_imgctr_step640_vs_base_gpu_eval/"
cases = {str(v["carousel_id"]): v for v in json.load(open(M + "/tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json")).values()}
r0 = [json.loads(l) for l in open(E + "base/samples.jsonl")][0]
case, imgs = cases[r0["case_id"]], [E + p for p in r0["images"]]
res = {}

os.environ["SCORE_CTR_BACKEND"] = "v3"
nob = sc.score_ctr(case, imgs, device="cpu")   # no bundle given -> error, never a default model
assert nob.get("score") is None and "SCORE_CTR_V3_BUNDLE" in nob.get("error", ""), nob
res["v3_without_bundle"] = nob["error"]
C3 = M + "/tmp/output/20261201_220915_ctr_rm_v3_train_c/deploy/C3/bundle.json"
os.environ["SCORE_CTR_V3_BUNDLE"] = C3
v = sc.score_ctr(case, imgs, device="cpu")
assert v.get("score") is not None, v
assert sys.modules["code.agent.data.dataset"].__file__.startswith(M + "/code/agent"), sys.modules["code.agent.data.dataset"].__file__
res["v3_first"] = {k: v.get(k) for k in ("score", "raw", "model", "struct_from")}
res["probe_v3"] = sc.ctr_readiness_probe(device="cpu")

os.environ["SCORE_CTR_BACKEND"] = "v3_c1"
bad = sc.score_ctr(case, imgs, device="cpu")
assert bad.get("score") is None and "unknown SCORE_CTR_BACKEND" in bad.get("error", ""), bad
try:
    sc.ctr_readiness_probe(device="cpu")
    raise AssertionError("typo probe did not raise")
except sc.CtrNotReady as e:
    res["probe_typo_raises"] = str(e)

os.environ["SCORE_CTR_BACKEND"] = "v3"
os.environ["SCORE_CTR_V3_BUNDLE"] = "/nonexistent/bundle.json"
try:
    sc.ctr_readiness_probe(device="cpu")
    raise AssertionError("missing-bundle probe did not raise")
except sc.CtrNotReady as e:
    res["probe_missing_bundle_raises"] = str(e)
os.environ["SCORE_CTR_V3_BUNDLE"] = C3

os.environ.pop("SCORE_CTR_BACKEND")
d = sc.score_ctr(case, imgs, device="cpu")
os.environ["SCORE_CTR_BACKEND"] = "big2"
d2 = sc.score_ctr(case, imgs, device="cpu")
assert d.get("score") is not None and d["score"] == d2["score"], (d, d2)
res["default_big2"] = {"unset": d["score"], "explicit_big2": d2["score"], "rl_logged_ctr": r0["ctr"]}
os.environ.pop("SCORE_CTR_BACKEND")
res["probe_default"] = sc.ctr_readiness_probe(device="cpu")

from code.agent.train import train_planner_policy_step  # noqa: E402  (plan_rm fail-fast helper)
os.environ["SCORE_CTR_BACKEND"] = "v3"
try:
    train_planner_policy_step.check_ctr_backend_for_reward_mode("plan_rm")
    raise AssertionError("plan_rm + SCORE_CTR_BACKEND did not fail")
except SystemExit as e:
    res["plan_rm_fail_fast"] = str(e)
train_planner_policy_step.check_ctr_backend_for_reward_mode("carousel")
os.environ.pop("SCORE_CTR_BACKEND")
train_planner_policy_step.check_ctr_backend_for_reward_mode("plan_rm")
from code.agent.model import plan_rm  # noqa: E402,F401  (plan-ctr caller import path after v3 + ctr modules were loaded)
res["plan_rm_import"] = "ok"
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
print("SWITCH_OK")
