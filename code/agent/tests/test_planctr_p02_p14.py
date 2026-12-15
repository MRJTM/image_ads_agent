#!/usr/bin/env python3
"""CPU-only regression tests for the plan-ctr RL review fixes of 2026-11-30.

One test class per defect, each driving the real production code and replacing
only the heavy model / GPU side with fakes:

  P1-4a  same ``RL_LORA_INIT_SEED`` -> byte-identical LoRA init on every rank;
         ``log_adapter_fingerprint`` aborts when two ranks differ.
  P1-4b  FedAvg merge resets the AdamW state (``RL_FEDAVG_RESET_OPT``).
  P1-3a  ``RL_RECOMPUTE_OLD_LP=1`` -> first update ratio is exactly 1 and the
         residual vLLM/HF gap is reported as ``mismatch_kl``.
  P1-3b  the detached TIS weight ``exp(hf - vllm)`` is clipped at
         ``RL_TIS_CAP`` (P0-1: samples come from vLLM=q, target is HF=p) and
         multiplies the per-token loss; ``RL_TIS=0`` drops only the weight.

No GPU, no vLLM, no network.  Run:

    .venv/bin/python -m unittest discover -s code/agent/tests -t . -v
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RL_DIR = os.path.join(REPO, "code", "agent")

from code.agent.trainer import planner_policy_trainer  # noqa: E402
from code.agent.train import train_planner_policy_multinode as mn  # noqa: E402
from code.agent.model import planner_policy as policy_mod  # noqa: E402


# ---------------------------------------------------------------------------
# P1-4a  LoRA init seeding
# ---------------------------------------------------------------------------
class _TinyLlm(torch.nn.Module):
    """Just enough of a Qwen3-VL to satisfy ``lora_target_modules``."""

    def __init__(self):
        super().__init__()
        # dotted name must contain ".language_model." for lora_target_modules
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.q_proj = torch.nn.Linear(4, 4, bias=False)


def _fake_get_peft_model(model, cfg):
    """Attach LoRA-shaped params from the *current* torch RNG state."""
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.endswith("q_proj"):
            mod.lora_A = torch.nn.Parameter(torch.randn(2, 4))
            mod.lora_B = torch.nn.Parameter(torch.randn(4, 2))
    return model


def _fake_modules():
    tf = types.ModuleType("transformers")
    tf.AutoProcessor = type(
        "AutoProcessor", (), {"from_pretrained": staticmethod(lambda *a, **k: None)})
    tf.Qwen3VLForConditionalGeneration = type(
        "Qwen3VLForConditionalGeneration", (),
        {"from_pretrained": staticmethod(lambda *a, **k: _TinyLlm())})
    peft = types.ModuleType("peft")
    peft.LoraConfig = type("LoraConfig", (), {
        "__init__": lambda self, **kw: self.__dict__.update(kw)})
    peft.get_peft_model = _fake_get_peft_model
    peft.set_peft_model_state_dict = lambda model, state, **kw: None
    return {"transformers": tf, "peft": peft}


_MISSING = object()


def _install_modules(mapping):
    """Swap a few ``sys.modules`` entries; return the restore callable.

    ``mock.patch.dict(sys.modules, ...)`` snapshots the whole dict and undoes
    itself with ``clear() + update(snapshot)``, so every module imported
    *inside* the block is dropped afterwards.  ``optimizer.step()`` lazily
    imports ``torch._dynamo`` -> ``torch._inductor.test_operators``; if that
    import happens inside the block, the next import re-executes the module
    and torch aborts with "Only a single TORCH_LIBRARY can be used to
    register the namespace _inductor_test".  Swapping only our own keys keeps
    everything else in place.
    """
    saved = {k: sys.modules.get(k, _MISSING) for k in mapping}
    sys.modules.update(mapping)

    def restore():
        for k, old in saved.items():
            if old is _MISSING:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old

    return restore


class TestLoraInitSeed(unittest.TestCase):
    def setUp(self):
        self._rng = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, self._rng)
        self.addCleanup(_install_modules(_fake_modules()))

    def _load(self, seed: str) -> str:
        with mock.patch.dict(os.environ, {"RL_LORA_INIT_SEED": seed}):
            pol = policy_mod.PlannerPolicy(device="cpu", load=False,
                                    grad_checkpointing=False)
            pol.load(lora_r=2, lora_alpha=4, lora_dropout=0.0)
        return pol.adapter_fingerprint()

    def test_same_seed_same_fingerprint(self):
        a = self._load("20261130")
        b = self._load("20261130")
        self.assertEqual(a, b, "same RL_LORA_INIT_SEED must reproduce the "
                               "adapter bit-for-bit")
        self.assertEqual(len(a), 64)

    def test_switch_off_restores_per_rank_random_init(self):
        # RL_LORA_INIT_SEED=0 must leave the RNG alone (old behaviour), so two
        # consecutive loads differ.
        a = self._load("0")
        b = self._load("0")
        self.assertNotEqual(a, b)

    def test_rank_mismatch_aborts_the_run(self):
        with tempfile.TemporaryDirectory() as td:
            pol = policy_mod.PlannerPolicy(device="cpu", load=False,
                                    grad_checkpointing=False)
            pol.load(lora_r=2, lora_alpha=4, lora_dropout=0.0)
            peer = os.path.join(td, "sync", "init", "rank1.json")
            os.makedirs(os.path.dirname(peer), exist_ok=True)
            with open(peer, "w") as f:
                f.write('{"rank": 1, "fingerprint": "deadbeef"}')
            with mock.patch.dict(os.environ, {"RL_LORA_INIT_CHECK": "1"}):
                with self.assertRaises(RuntimeError):
                    mn.log_adapter_fingerprint(pol, td, rank=0, num_nodes=2,
                                               timeout=1.0)

    def test_seed_zero_mismatch_only_warns(self):
        """P1-3: RL_LORA_INIT_SEED=0 opts out of shared init, so the hash
        check must warn instead of killing every multi-rank start."""
        with tempfile.TemporaryDirectory() as td:
            pol = policy_mod.PlannerPolicy(device="cpu", load=False,
                                    grad_checkpointing=False)
            pol.load(lora_r=2, lora_alpha=4, lora_dropout=0.0)
            peer = os.path.join(td, "sync", "init", "rank1.json")
            os.makedirs(os.path.dirname(peer), exist_ok=True)
            with open(peer, "w") as f:
                f.write('{"rank": 1, "fingerprint": "deadbeef"}')
            with mock.patch.dict(os.environ, {"RL_LORA_INIT_CHECK": "1",
                                              "RL_LORA_INIT_SEED": "0"}):
                detail = mn.log_adapter_fingerprint(
                    pol, td, rank=0, num_nodes=2, timeout=1.0)
            self.assertTrue(detail["seed_disabled"])
            self.assertEqual(len(detail["mismatch"]), 2)


# ---------------------------------------------------------------------------
# P1-4b  FedAvg must drop the stale AdamW moments
# ---------------------------------------------------------------------------
class _SavingPolicy:
    """Minimal policy contract for FedAvgSync; writes real safetensors."""

    def __init__(self):
        self.model = types.SimpleNamespace(kind="fake-peft")
        self.n = 0

    def save_adapter(self, out_dir: str) -> None:
        import json

        from safetensors.torch import save_file

        self.n += 1
        os.makedirs(out_dir, exist_ok=True)
        save_file({"base_model.model.q_proj.lora_A.weight":
                   torch.full((2, 2), float(self.n))},
                  os.path.join(out_dir, "adapter_model.safetensors"))
        with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
            json.dump({"r": 2, "lora_alpha": 4}, f)

    def lora_norm(self) -> float:
        return 1.0


class TestFedAvgOptimizerReset(unittest.TestCase):
    def setUp(self):
        mn._OPTIMIZERS.clear()
        self.addCleanup(mn._OPTIMIZERS.clear)
        self.tmp = tempfile.mkdtemp(prefix="fedavg_opt_")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))
        # importing the real peft costs minutes on this box and needs a real
        # LoRA; the protocol only calls set_peft_model_state_dict here.
        peft = types.ModuleType("peft")
        peft.set_peft_model_state_dict = lambda model, state, **kw: None
        self.addCleanup(_install_modules({"peft": peft}))

    def _dirty_optimizer(self):
        theta = torch.nn.Parameter(torch.zeros(3))
        opt = torch.optim.AdamW([theta], lr=1e-2)
        theta.grad = torch.ones(3)
        opt.step()                       # populates exp_avg / exp_avg_sq
        self.assertTrue(opt.state, "fixture must start with AdamW state")
        return opt

    def _run(self, env=None):
        opt = self._dirty_optimizer()
        mn.register_optimizer(opt)
        syncer = mn.FedAvgSync(_SavingPolicy(), self.tmp, rank=0, num_nodes=1,
                              every=1, timeout=5.0)
        with mock.patch.dict(os.environ, env or {}, clear=False):
            syncer(2)
        return opt, syncer.last_detail

    def test_merge_clears_adamw_state(self):
        with mock.patch.dict(os.environ, {"RL_FEDAVG_RESET_OPT": "1"}):
            opt, detail = self._run({"RL_FEDAVG_RESET_OPT": "1"})
        self.assertFalse(detail["skipped"], detail)
        self.assertEqual(detail.get("optimizer_reset"), 1)
        self.assertEqual(dict(opt.state), {})

    def test_switch_off_keeps_the_moments(self):
        opt, detail = self._run({"RL_FEDAVG_RESET_OPT": "0"})
        self.assertNotIn("optimizer_reset", detail)
        self.assertTrue(opt.state, "RL_FEDAVG_RESET_OPT=0 keeps old behaviour")

    def test_skipped_round_does_not_touch_the_optimizer(self):
        opt = self._dirty_optimizer()
        mn.register_optimizer(opt)
        syncer = mn.FedAvgSync(_SavingPolicy(), self.tmp, rank=0, num_nodes=2,
                              every=1, timeout=0.2)
        with mock.patch.dict(os.environ, {"RL_FEDAVG_RESET_OPT": "1"}):
            syncer(2)
        self.assertTrue(syncer.last_detail["skipped"])
        self.assertTrue(opt.state)


# ---------------------------------------------------------------------------
# P1-3  old_lp recompute + TIS
# ---------------------------------------------------------------------------
class _FakePolicy:
    def __init__(self, logprob_batch: bool = True):
        self.torch = torch
        self.device = "cpu"
        self.logprob_batch = logprob_batch
        self.theta = torch.nn.Parameter(torch.zeros(6, dtype=torch.float32))
        self.train_calls = 0

    def trainable_parameters(self):
        return [self.theta]

    def train(self):
        self.train_calls += 1

    def eval(self):
        pass

    def completion_logprobs(self, inputs, token_ids):
        return self.theta[:len(token_ids)]

    def completion_logprobs_batch(self, inputs, token_ids_list):
        return [self.theta[:len(t)] for t in token_ids_list]


def _bundle(old_lp: float = 0.0, lengths=(3, 3)) -> dict:
    samples = [{"token_ids": list(range(1, n + 1)),
                "old_logprobs": [old_lp] * n} for n in lengths]
    return {"inputs": {"input_ids": torch.zeros((1, 2), dtype=torch.long)},
            "samples": samples}


class TestOldLpRecompute(unittest.TestCase):
    def setUp(self):
        mn._OPTIMIZERS.clear()
        self.addCleanup(mn._OPTIMIZERS.clear)

    def _trainer(self, td, logprob_batch=True):
        return planner_policy_trainer.GRPOTrainer(_FakePolicy(logprob_batch), None, td,
                                lr=1e-3, kl_coef=0.0)

    def test_recompute_makes_first_ratio_exactly_one(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"RL_RECOMPUTE_OLD_LP": "1", "RL_TIS_CAP": "2.0"}):
            tr = self._trainer(td)
            res = tr._case_loss(_bundle(0.3), [1.0, 0.0], [True, True], 1.0)
            self.assertEqual(res["ratio_mean"], 1.0)
            self.assertEqual(res["skipped"], 0)
            # mismatch_kl is the k1 estimate mean(log p_vLLM - log p_HF) = 0.3
            self.assertAlmostEqual(res["mismatch_kl"], 0.3, places=5)
            self.assertEqual(res["tis_clip_frac"], 0.0)
            self.assertEqual(res["tis_tokens"], 6)

    def test_switch_off_keeps_the_vllm_logprobs(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"RL_RECOMPUTE_OLD_LP": "0"}):
            tr = self._trainer(td)
            res = tr._case_loss(_bundle(0.3), [1.0, 0.0], [True, True], 1.0)
            self.assertAlmostEqual(res["ratio_mean"], math.exp(-0.3), places=5)
            self.assertEqual(res["tis_tokens"], 0)
            self.assertEqual(res["mismatch_kl"], 0.0)

    def test_olds_and_tis_clips_at_cap(self):
        """vLLM (q) says log p = log 5, HF (p) says 0 -> weight p/q = 1/5."""
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"RL_TIS_CAP": "2.0"}):
            tr = self._trainer(td)
            old_lp, tis, log_ratio = tr._olds_and_tis(
                {"old_logprobs": [math.log(5.0)] * 3}, torch.zeros(3))
            self.assertTrue(torch.equal(old_lp, torch.zeros(3)))
            self.assertAlmostEqual(float(tis.max()), 0.2, places=6)
            self.assertAlmostEqual(float(log_ratio[0]), -math.log(5.0), places=5)
            self.assertFalse(tis.requires_grad)

    def test_hf_higher_than_vllm_gives_weight_above_one(self):
        """P0-1 direction: HF (p) log p = log 5 vs vLLM 0 -> weight 5, capped."""
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"RL_TIS_CAP": "2.0"}):
            tr = self._trainer(td)
            hf = torch.full((3,), math.log(5.0), dtype=torch.float32)
            old_lp, tis, log_w = tr._olds_and_tis(
                {"old_logprobs": [0.0] * 3}, hf)
            self.assertAlmostEqual(float(tis.max()), 2.0, places=6)
            self.assertAlmostEqual(float(log_w[0]), math.log(5.0), places=5)
            self.assertAlmostEqual(float(old_lp[0]), math.log(5.0), places=5)

    def test_tis_switch_off_keeps_the_recompute(self):
        """RL_TIS=0: ratio still 1 (old_lp recomputed), loss unweighted."""
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"RL_RECOMPUTE_OLD_LP": "1", "RL_TIS": "0"}):
            tr = self._trainer(td)
            self.assertFalse(tr.use_tis)
            _old, tis, log_w = tr._olds_and_tis(
                {"old_logprobs": [math.log(5.0)] * 3}, torch.zeros(3))
            self.assertIsNone(tis)
            self.assertAlmostEqual(float(log_w[0]), -math.log(5.0), places=5)
            res = tr._case_loss(_bundle(0.3), [1.0, 0.0], [True, True], 1.0)
            self.assertEqual(res["ratio_mean"], 1.0)
            self.assertAlmostEqual(res["mismatch_kl"], 0.3, places=5)
            self.assertEqual(res["tis_clip_frac"], 0.0)

    def test_tis_multiplies_the_per_token_loss(self):
        with tempfile.TemporaryDirectory() as td:
            tr = self._trainer(td)
            zeros = torch.zeros(3)
            base = tr._plan_loss(zeros, zeros, 1.0, 6, 1.0)
            for weight in (2.0, 5.0):
                with_tis = tr._plan_loss(zeros, zeros, 1.0, 6, 1.0,
                                         tis=torch.full((3,), weight))
                self.assertAlmostEqual(with_tis[0].item(),
                                       base[0].item() * weight, places=6)
                self.assertEqual(with_tis[1], 1.0)

    def test_clip_fraction_is_reported_on_the_case(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"RL_RECOMPUTE_OLD_LP": "1", "RL_TIS_CAP": "2.0"}):
            tr = self._trainer(td)
            # The HF logprob is 0 here, so a vLLM logprob of -log 5 gives
            # exp(hf - vllm) = 5 > cap on every token.
            res = tr._case_loss(_bundle(-math.log(5.0), lengths=(3, 1)),
                                [1.0, 0.0], [True, True], 1.0)
            self.assertEqual(res["tis_clip_frac"], 1.0)
            self.assertAlmostEqual(res["mismatch_kl"], -math.log(5.0),
                                   places=5)
            self.assertEqual(res["tis_tokens"], 4)

    def test_no_clip_when_the_weight_stays_below_the_cap(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"RL_RECOMPUTE_OLD_LP": "1", "RL_TIS_CAP": "2.0"}):
            tr = self._trainer(td)
            res = tr._case_loss(_bundle(math.log(5.0), lengths=(3, 1)),
                                [1.0, 0.0], [True, True], 1.0)
            self.assertEqual(res["tis_clip_frac"], 0.0)
            self.assertAlmostEqual(res["mismatch_kl"], math.log(5.0),
                                   places=5)


# ---------------------------------------------------------------------------
# P1-1  mismatch_kl / tis_clip_frac survive both scheduler branches
# ---------------------------------------------------------------------------
def _plan_text(tag: str) -> str:
    return json.dumps({"plan": f"图一展示产品主图，第二张展示{tag}场景，竖版构图。",
                       "imgs": {"img1": {"prompt": "p1", "ref": ["R0"]}}},
                      ensure_ascii=False)


class _SchedPolicy:
    def __init__(self, texts):
        self.texts = texts

    def sample(self, case, group_size, temperature, top_p, seed,
               batch_size=None):
        texts = self.texts[str(case.get("carousel_id"))]
        assert len(texts) == group_size, (len(texts), group_size)
        return {"candidates": [{"id": "R0", "role": "hero",
                                "caption": "c", "ocr_text": ""}],
                "samples": [{"text": t, "token_ids": [11, 12, 13],
                             "old_logprobs": [-0.1] * 3, "gen_seconds": 1e-3}
                            for t in texts]}


class _SchedPlanRM:
    def score_case_plans(self, case, plans):
        return [1.0, 0.5][:len(plans)]


class _SchedRollout:
    n_replicas = 1

    def __init__(self):
        self.plan_rm = _SchedPlanRM()

    def render_plan(self, *a, **kw):
        raise AssertionError("plan_rm mode must not render")


class _SchedTrainer:
    max_grad_norm = 1.0
    params = []                     # falsy -> run_step skips optimizer.step()

    def __init__(self, policy, rollout, out_dir, results):
        self.policy = policy
        self.rollout = rollout
        self.out_dir = out_dir
        self.results = list(results)

    def _case_loss(self, bundle, rewards, parse_ok, loss_scale):
        return dict(self.results.pop(0))


class TestSchedulerTisAggregation(unittest.TestCase):
    """P1-1 regression: the numbers must be token-weighted in ``stats`` and
    identical whether the loss ran inline or on the split pool."""

    def _run(self, overlap):
        from code.agent.trainer import scheduler

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"PLAN_GATE": "0", "PLAN_CONTENT_GUARD": "0"}):
            cases = [{"carousel_id": "c1"}, {"carousel_id": "c2"}]
            results = [
                {"loss": 0.0, "advantages": [1.0, -1.0], "ratio_mean": 1.0,
                 "tokens": 6, "skipped": 0, "logprob_seconds": 0.0,
                 "mismatch_kl": 0.2, "tis_clip_frac": 0.5, "tis_tokens": 6,
                 "nonfinite": 0},
                {"loss": 0.0, "advantages": [1.0, -1.0], "ratio_mean": 1.0,
                 "tokens": 4, "skipped": 0, "logprob_seconds": 0.0,
                 "mismatch_kl": 0.4, "tis_clip_frac": 0.0, "tis_tokens": 4,
                 "nonfinite": 0},
            ]
            trainer = _SchedTrainer(
                _SchedPolicy({"c1": [_plan_text("a"), _plan_text("b")],
                              "c2": [_plan_text("c"), _plan_text("d")]}),
                _SchedRollout(), td, results)
            stats = scheduler.run_step(trainer, cases, 0, 2, 1,
                                       overlap=overlap, case_batch=1)
            self.assertNotIn("_mk_sum", stats)
            self.assertNotIn("_tis_tokens", stats)
            return stats

    def test_inline_branch_reports_token_weighted_metrics(self):
        stats = self._run(overlap=False)
        # (0.2*6 + 0.4*4) / 10 and (0.5*6 + 0.0*4) / 10
        self.assertAlmostEqual(stats["mismatch_kl"], 0.28, places=5)
        self.assertAlmostEqual(stats["tis_clip_frac"], 0.3, places=5)

    def test_overlap_branch_reports_the_same_metrics(self):
        stats = self._run(overlap=True)
        self.assertAlmostEqual(stats["mismatch_kl"], 0.28, places=5)
        self.assertAlmostEqual(stats["tis_clip_frac"], 0.3, places=5)


# ---------------------------------------------------------------------------
# Part A  RM input parity: struct vector / n_img / meta join / title vocab
# ---------------------------------------------------------------------------
class TestPlanRmPartA(unittest.TestCase):
    """The RL scorer must build the same struct block RM training saw."""

    @classmethod
    def setUpClass(cls):
        from code.agent.model import plan_rm
        from code.reward.ctr.inference import score_plan
        cls.pr = plan_rm
        cls.sp = score_plan
        # Synthetic vocab with the real field order + a real struct_dim.
        cls.vocab = {name: {"x": 1, "y": 2} for name, _d in cls.sp.CAT_FIELDS}
        cls.vocab.setdefault("__MISSING__", {})
        cls.dim = int(sum(d for _n, d in cls.sp.CAT_FIELDS)) + 2

    def _chunk_rec(self, n_imgs=1, n_chunks=4, title=""):
        return {"carousel_id": "c1", "title": title, "query": "q",
                "plan": "p", "imgs": {f"img{i}": {"prompt": "p"}
                                      for i in range(n_imgs)},
                "fields": {}, "_n_chunks": n_chunks}

    def test_struct_vec_shadows_the_training_helper(self):
        """code/agent/model/plan_rm.py must define its own struct_vec (the review found
        the plain ``score_plan.struct_vec`` re-used and n_img wrong)."""
        self.assertIsNot(self.pr.struct_vec, self.sp.struct_vec)

    def test_n_img_counts_chunks_not_images(self):
        rec = self._chunk_rec(n_imgs=1, n_chunks=4)
        with mock.patch.dict(os.environ, {"PLAN_RM_NIMG_FROM_CHUNKS": "1"}):
            v = self.pr.struct_vec(rec, self.vocab, self.dim)
        self.assertAlmostEqual(float(v[-2]), 4 / 8.0, places=6)
        with mock.patch.dict(os.environ, {"PLAN_RM_NIMG_FROM_CHUNKS": "0"}):
            v_old = self.pr.struct_vec(rec, self.vocab, self.dim)
        self.assertAlmostEqual(float(v_old[-2]), 1 / 8.0, places=6)

    def test_meta_join_fills_country_and_age(self):
        case = {"carousel_id": "c1", "l1": "x", "l2": "y"}
        meta = {"c1": {"country": "US", "adgroup_text_language": "en",
                       "age_norm": 0.25}}
        with mock.patch.dict(os.environ, {"PLAN_RM_JOIN_META": "1"}):
            rec = self.pr.plan_record(case, {"imgs": {"img1": {}}}, meta=meta)
            v = self.pr.struct_vec(rec, self.vocab, self.dim)
        self.assertAlmostEqual(float(v[-1]), 0.25, places=6)
        self.assertEqual(rec["fields"]["country"], "US")
        with mock.patch.dict(os.environ, {"PLAN_RM_JOIN_META": "0"}):
            rec_off = self.pr.plan_record(case, {"imgs": {"img1": {}}},
                                          meta=meta)
        self.assertNotIn("country", rec_off["fields"])

    def test_struct_vector_matches_the_training_path(self):
        """Same carousel seen by ``dataset.py`` (full fields, imgs == chunks)
        and by the RL path (l1..l4 only + meta join) -> identical vector."""
        meta = {"c1": {"country": "US", "adgroup_text_language": "en",
                       "adgroup_optimize_goal": "x", "inventory_type": "y",
                       "ad_type": "z", "is_smb_advertiser": "0",
                       # score_plan's struct_vec pins 创龄 to 0 (a new plan has
                       # no age); the age fill is asserted separately above.
                       "age_norm": 0.0}}
        case = {"carousel_id": "c1", "l1": "x", "l2": "y", "l3": "x",
                "l4": "y"}
        with mock.patch.dict(os.environ, {"PLAN_RM_JOIN_META": "1",
                                          "PLAN_RM_NIMG_FROM_CHUNKS": "1"}):
            rec = self.pr.plan_record(case, {"imgs": {"img1": {}}}, meta=meta)
            rec["_n_chunks"] = 3
            v_rl = self.pr.struct_vec(rec, self.vocab, self.dim)
        train_rec = {
            "fields": {"l1_vertical_tag": "x", "l2_vertical_tag": "y",
                       "l3_vertical_tag": "x", "l4_vertical_tag": "y",
                       "country": "US", "adgroup_text_language": "en",
                       "adgroup_optimize_goal": "x",
                       "inventory_type": "y", "ad_type": "z",
                       "is_smb_advertiser": "0"},
            "imgs": {"0": {}, "1": {}, "2": {}},
        }
        v_tr = self.sp.struct_vec(train_rec, self.vocab, self.dim)
        self.assertTrue((v_rl == v_tr).all(), f"\nrl={v_rl}\ntr={v_tr}")

    def test_unknown_title_maps_to_feed_token(self):
        rec = self._chunk_rec(title="a title that is not cached")
        with mock.patch.dict(os.environ, {"PLAN_RM_TITLE_VOCAB": "1"}):
            with mock.patch.object(self.pr, "title_vocab_keys",
                                   return_value={"cached"}):
                self.assertEqual(self.pr.title_tower_text(rec), "[FEED]")
                self.assertEqual(
                    self.pr.title_tower_text(self._chunk_rec(title="cached")),
                    "cached")

    def test_empty_title_never_falls_back_to_the_query(self):
        rec = self._chunk_rec(title="")
        with mock.patch.dict(os.environ, {"PLAN_RM_TITLE_VOCAB": "1"}):
            self.assertEqual(self.pr.title_tower_text(rec), "[FEED]")
        # old behaviour, for contrast: the switch restores the query fallback
        with mock.patch.dict(os.environ, {"PLAN_RM_TITLE_VOCAB": "0"}):
            self.assertEqual(self.pr.title_tower_text(rec), "q")


if __name__ == "__main__":
    unittest.main()