#!/usr/bin/env python3
"""Unittest suite for tmp/logs/watch_rl.py (stdlib only, no torch).

Every assertion hits a real production function (collect_metrics /
classify_state / run_round / chinese_ratio / group_unique_rate /
write_alert).  Fixtures are tiny jsonl files in a temp dir.

Run:
    .venv/bin/python -m unittest code.rl.tests.test_watch_rl -v
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
REPO = RL_DIR.parents[1]
for p in (str(REPO), str(RL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

_WATCH = REPO / "tmp" / "logs" / "watch_rl.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("watch_rl_under_test", _WATCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


watch = _load_module()

GOOD_ZH = "使用三张图片展示会场外景，突出演出氛围并引导用户点击购票。"


class _RunDir:
    """Tiny run-directory factory: writes step_metrics.jsonl / samples.jsonl."""

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="watch_rl_")

    def metrics(self, rows):
        with open(os.path.join(self.dir, "step_metrics.jsonl"), "w",
                  encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return self

    def raw_metrics(self, text):
        with open(os.path.join(self.dir, "step_metrics.jsonl"), "w",
                  encoding="utf-8") as f:
            f.write(text)
        return self

    def samples(self, rows):
        with open(os.path.join(self.dir, "samples.jsonl"), "w",
                  encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return self

    def touch_age(self, seconds, now=None):
        now = time.time() if now is None else now
        ts = now - seconds
        os.utime(os.path.join(self.dir, "step_metrics.jsonl"), (ts, ts))
        return self

    def path(self, name=""):
        return os.path.join(self.dir, name)

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def _row(step, pf=0.0, tokens=300.0, rewards=None, mean_reward=1.0,
         lora_delta=1e-5, rank=0):
    r = {"step": step, "rank": rank, "parse_fail_rate": pf,
         "plan_tokens_mean": tokens, "mean_reward": mean_reward,
         "adv_spread": 1.0, "step_seconds": 30.0}
    if rewards is None:
        rewards = [1.0, 2.0, -0.5, 3.0]
    r["rewards"] = list(rewards)
    if lora_delta is not None:
        r["lora_norm_delta"] = lora_delta
        r["lora_norm_before"] = 1.0
        r["lora_norm_after"] = 1.0 + lora_delta
    return r


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _name(rd):
    return os.path.basename(os.path.normpath(rd.dir))


def _samples(step, case_id, texts):
    return [{"step": step, "case_id": case_id, "plan_text": t}
            for t in texts]


class BaseCase(unittest.TestCase):
    def setUp(self):
        self.runs = []

    def tearDown(self):
        for r in self.runs:
            r.cleanup()

    def run_dir(self):
        r = _RunDir()
        self.runs.append(r)
        return r


# ---------------------------------------------------------------- 1. ratios
class TestChineseRatio(BaseCase):
    def test_han_ratio_and_empties(self):
        self.assertAlmostEqual(watch.chinese_ratio("中文ab"), 2 / 4)
        self.assertEqual(watch.chinese_ratio("pure english text"), 0.0)
        self.assertEqual(watch.chinese_ratio(""), 0.0)
        self.assertEqual(watch.chinese_ratio(None), 0.0)
        self.assertAlmostEqual(watch.chinese_ratio("  中文  中文 "), 1.0)


# ------------------------------------------------------- 2. state boundaries
class TestClassifyState(BaseCase):
    def _m(self, **kw):
        m = {"age_seconds": 5.0, "has_data": True, "pf_mean": 0.0,
             "floor_ratio": 0.0, "tokens_median": 300.0, "zh_ratio": 0.9}
        m.update(kw)
        return m

    def test_healthy_nominal(self):
        self.assertEqual(watch.classify_state(self._m()), "HEALTHY")

    def test_reward_collapse_boundary_is_strictly_above_0_8(self):
        self.assertEqual(watch.classify_state(self._m(floor_ratio=0.81)),
                         "REWARD_COLLAPSE")
        self.assertEqual(watch.classify_state(self._m(floor_ratio=0.8)),
                         "HEALTHY")

    def test_content_degraded_by_chinese_ratio(self):
        self.assertEqual(
            watch.classify_state(self._m(zh_ratio=0.29)), "CONTENT_DEGRADED")
        self.assertEqual(watch.classify_state(self._m(zh_ratio=0.30)),
                         "HEALTHY")

    def test_content_degraded_by_token_median(self):
        self.assertEqual(
            watch.classify_state(self._m(tokens_median=59)), "CONTENT_DEGRADED")
        self.assertEqual(watch.classify_state(self._m(tokens_median=60)),
                         "HEALTHY")

    def test_content_degraded_requires_low_parse_fail(self):
        self.assertEqual(
            watch.classify_state(self._m(pf_mean=0.06, zh_ratio=0.0,
                                         tokens_median=10)),
            "HEALTHY")

    def test_stalled_wins_over_other_flags(self):
        m = self._m(floor_ratio=1.0, zh_ratio=0.0, age_seconds=3600.0)
        self.assertEqual(watch.classify_state(m, stall_minutes=20), "STALLED")
        self.assertEqual(watch.classify_state(self._m(age_seconds=1200.0),
                                              stall_minutes=20), "HEALTHY")
        self.assertEqual(watch.classify_state(self._m(age_seconds=None)),
                         "STALLED")
        self.assertEqual(watch.classify_state(self._m(has_data=False)),
                         "STALLED")


# ------------------------------------------------------- 3. metrics on disk
class TestCollectMetrics(BaseCase):
    def test_aggregates_last_k_steps_and_lora(self):
        rd = self.run_dir()
        rows = [_row(i, pf=0.10 + i * 0.01, tokens=100 + i,
                     lora_delta=1e-6) for i in range(10)]
        rows.append(_row(9, pf=0.19, tokens=109.0, lora_delta=0.0, rank=1))   # extra rank, same step
        rd.metrics(rows)
        m = watch.collect_metrics(rd.dir, k=3)
        self.assertTrue(m["has_data"])
        self.assertEqual(m["window_steps"], [7, 8, 9])
        self.assertEqual(m["step"], 9)
        self.assertEqual(m["n_rows"], 4)
        # pf of steps 7,8,9(rank0),9(rank1)
        self.assertAlmostEqual(m["pf_mean"], (0.17 + 0.18 + 0.19 + 0.19) / 4)
        self.assertAlmostEqual(m["tokens_median"], 108.5)
        self.assertEqual(m["lora_flat_steps"], 1)

    def test_floor_ratio_counts_rewards_and_mean_fallback(self):
        rd = self.run_dir()
        rd.metrics([
            _row(0, rewards=[-10.0, -10.0, 1.0, 2.0]),
            _row(1, rewards=[], mean_reward=-10.0),   # fallback: 1/1 hit
        ])
        m = watch.collect_metrics(rd.dir, k=5, floor=-10.0)
        self.assertAlmostEqual(m["floor_ratio"], 3 / 5)

    def test_unique_rate_from_samples(self):
        rd = self.run_dir()
        rd.metrics([_row(0)])
        rd.samples(_samples(0, "c1", ["a", "a", "b", "c"])
                   + _samples(0, "c2", ["x", "y"]))
        m = watch.collect_metrics(rd.dir, k=5)
        self.assertTrue(m["samples_ok"])
        self.assertAlmostEqual(m["unique_ratio"], (0.75 + 1.0) / 2)
        self.assertAlmostEqual(m["zh_ratio"], 0.0)

    def test_missing_samples_does_not_break(self):
        rd = self.run_dir()
        rd.metrics([_row(0)])
        m = watch.collect_metrics(rd.dir, k=3)
        self.assertFalse(m["samples_ok"])
        self.assertIsNone(m["unique_ratio"])
        self.assertIsNone(m["zh_ratio"])

    def test_empty_and_half_written_jsonl(self):
        rd = self.run_dir()
        rd.raw_metrics("\n"
                       "   \n"
                       "{not json at all\n"
                       '{"step": 0, "parse_fail_rate": 0.0, "rew\n'
                       + json.dumps(_row(1)) + "\n")
        m = watch.collect_metrics(rd.dir, k=5)
        self.assertTrue(m["has_data"])
        self.assertEqual(m["window_steps"], [1])

    def test_all_garbage_jsonl_is_stalled_not_crash(self):
        rd = self.run_dir()
        rd.raw_metrics("garbage\n{\n")
        m = watch.collect_metrics(rd.dir, k=5)
        self.assertFalse(m["has_data"])
        self.assertEqual(watch.classify_state(m), "STALLED")

    def test_missing_run_dir_is_stalled_not_crash(self):
        ghost = os.path.join(tempfile.gettempdir(), "watch_rl_no_such_dir_xyz")
        m = watch.collect_metrics(ghost, k=5)
        self.assertFalse(m["has_data"])
        self.assertEqual(m["run"], "watch_rl_no_such_dir_xyz")
        self.assertEqual(watch.classify_state(m), "STALLED")

    def test_empty_string_plan_text_does_not_crash(self):
        rd = self.run_dir()
        rd.metrics([_row(0)])
        rd.samples([{"step": 0, "case_id": "c", "plan_text": ""},
                    {"step": 0, "case_id": "c"}])
        m = watch.collect_metrics(rd.dir, k=5)
        self.assertEqual(m["zh_ratio"], 0.0)
        self.assertAlmostEqual(m["unique_ratio"], 1.0)


# ------------------------------------------------------- 4. stall by mtime
class TestStall(BaseCase):
    def test_old_metrics_file_is_stalled_fresh_is_not(self):
        rd = self.run_dir()
        rd.metrics([_row(0)])
        now = time.time()
        rd.touch_age(3600, now=now)
        m = watch.collect_metrics(rd.dir, k=3, now=now)
        self.assertEqual(watch.classify_state(m, stall_minutes=20), "STALLED")
        rd.touch_age(30, now=now)
        m = watch.collect_metrics(rd.dir, k=3, now=now)
        self.assertEqual(watch.classify_state(m, stall_minutes=20), "HEALTHY")


# ------------------------------------------------- 5. breaker + status file
class TestRoundAndAlert(BaseCase):
    def _collapse_dir(self):
        rd = self.run_dir()
        rd.metrics([_row(i, pf=1.0, mean_reward=-10.0,
                         rewards=[-10.0] * 4) for i in range(3)])
        return rd

    def test_alert_stop_written_only_after_three_rounds(self):
        rd = self._collapse_dir()
        cfg = watch.make_config(status_file=self.run_dir().path("status.json"))
        state = watch.WatchState()
        lines = []
        log = lines.append
        snaps = watch.run_round([rd.dir], cfg, state, now=time.time(), log=log)
        self.assertEqual(snaps[_name(rd)]["state"], "REWARD_COLLAPSE")
        watch.run_round([rd.dir], cfg, state, now=time.time(), log=log)
        self.assertFalse(os.path.exists(rd.path("ALERT_STOP")))
        watch.run_round([rd.dir], cfg, state, now=time.time(), log=log)
        self.assertTrue(os.path.exists(rd.path("ALERT_STOP")))
        body = _load_json(rd.path("ALERT_STOP"))
        self.assertEqual(body["state"], "REWARD_COLLAPSE")
        self.assertEqual(body["bad_rounds"], 3)
        self.assertIn("floor_ratio", body["metrics"])
        # 4th round must not re-alert
        watch.run_round([rd.dir], cfg, state, now=time.time(), log=log)
        self.assertEqual(
            sum(1 for ln in lines if "ALERT" in ln), 1)

    def test_content_degraded_also_stops(self):
        rd = self.run_dir()
        rd.metrics([_row(i, pf=0.0) for i in range(3)])
        rd.samples(_samples(1, "c", ["english plan only", "another english"])
                   + _samples(2, "c", ["english plan only", "english again"]))
        cfg = watch.make_config(status_file=self.run_dir().path("s.json"),
                                alert_after=1)
        snaps = watch.run_round([rd.dir], cfg, watch.WatchState(),
                                now=time.time(), log=lambda m: None)
        self.assertEqual(snaps[_name(rd)]["state"], "CONTENT_DEGRADED")
        self.assertTrue(os.path.exists(rd.path("ALERT_STOP")))

    def test_counter_resets_when_run_recovers(self):
        rd = self._collapse_dir()
        cfg = watch.make_config(status_file=self.run_dir().path("s.json"),
                                window=3)
        state = watch.WatchState()
        watch.run_round([rd.dir], cfg, state, now=time.time(),
                        log=lambda m: None)
        watch.run_round([rd.dir], cfg, state, now=time.time(),
                        log=lambda m: None)
        self.assertEqual(state.bad_rounds[_name(rd)], 2)
        # rewrite healthy metrics -> counter must reset, no alert ever
        rd.metrics([_row(i) for i in range(3)])
        watch.run_round([rd.dir], cfg, state, now=time.time(),
                        log=lambda m: None)
        self.assertEqual(state.bad_rounds[_name(rd)], 0)
        self.assertFalse(os.path.exists(rd.path("ALERT_STOP")))

    def test_status_file_written_on_state_change_only(self):
        rd = self.run_dir()
        rd.metrics([_row(0)])
        status = self.run_dir().path("watch_status.json")
        cfg = watch.make_config(status_file=status)
        state = watch.WatchState()
        watch.run_round([rd.dir], cfg, state, now=1000.0, log=lambda m: None)
        doc = _load_json(status)
        snap = doc["runs"][_name(rd)]
        self.assertEqual(snap["state"], "HEALTHY")
        self.assertEqual(snap["step"], 0)
        self.assertIn("metrics" if "metrics" in snap else "pf_mean", snap)
        self.assertIn("pf_mean", snap)
        self.assertIn("floor_ratio", snap)
        self.assertIn("tokens_median", snap)
        self.assertIn("zh_ratio", snap)
        self.assertIn("unique_ratio", snap)
        self.assertIn("lora_delta_sum", snap)
        self.assertTrue(os.path.exists(status))
        mtime = os.stat(status).st_mtime_ns
        time.sleep(0.01)
        watch.run_round([rd.dir], cfg, state, now=1001.0, log=lambda m: None)
        self.assertEqual(os.stat(status).st_mtime_ns, mtime)
        rd.metrics([_row(i, rewards=[-10.0] * 4, mean_reward=-10.0,
                         pf=1.0) for i in range(3)])
        watch.run_round([rd.dir], cfg, state, now=1002.0, log=lambda m: None)
        doc = _load_json(status)
        self.assertEqual(doc["runs"][_name(rd)]["state"], "REWARD_COLLAPSE")
        self.assertEqual(doc["runs"][_name(rd)]["prev_state"], "HEALTHY")
        self.assertIn("updated_at", doc)

    def test_multiple_runs_in_one_round(self):
        a, b = self.run_dir(), self.run_dir()
        a.metrics([_row(0)])
        b.metrics([_row(0, pf=1.0, mean_reward=-10.0, rewards=[-10.0] * 4)])
        status = self.run_dir().path("s.json")
        cfg = watch.make_config(status_file=status)
        snaps = watch.run_round([a.dir, b.dir], cfg, watch.WatchState(),
                                now=time.time(), log=lambda m: None)
        self.assertEqual(len(snaps), 2)
        doc = _load_json(status)
        self.assertEqual(doc["runs"][_name(a)]["state"], "HEALTHY")
        self.assertEqual(doc["runs"][_name(b)]["state"], "REWARD_COLLAPSE")

    def test_missing_run_dir_in_round_still_writes_status(self):
        ghost = os.path.join(tempfile.gettempdir(), "watch_rl_ghost_dir_abc")
        status = self.run_dir().path("s.json")
        cfg = watch.make_config(status_file=status)
        snaps = watch.run_round([ghost], cfg, watch.WatchState(),
                                now=time.time(), log=lambda m: None)
        self.assertEqual(list(snaps)[0], "watch_rl_ghost_dir_abc")
        self.assertEqual(snaps["watch_rl_ghost_dir_abc"]["state"], "STALLED")
        self.assertTrue(os.path.exists(status))


if __name__ == "__main__":
    unittest.main(verbosity=2)