#!/usr/bin/env python3
"""Plan -> images (FLUX-3, GPU1) -> CTR reward.

FLUX-3 runs in a separate interpreter because it needs transformers 5.x while
the policy needs 4.57.6; ``FluxClient`` speaks JSON lines with flux_worker.py.
All rollout images go to /tmp/grpo_rollout (never the shared disk).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AGENT_DIR = os.path.join(REPO_ROOT, "code", "agent")
REWARD_DIR = os.path.join(REPO_ROOT, "code", "reward")
for _p in (REPO_ROOT, AGENT_DIR, REWARD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import planner  # noqa: E402
import score_carousel  # noqa: E402

DEFAULT_FLUX_PYLIBS = os.path.join(REPO_ROOT, "tmp", "pylibs", "imagegen_py311")


def stable_seed(case_id: Any, plan_idx: int, img_key: str) -> int:
    """Deterministic across processes (Python's hash() is salted)."""
    h = hashlib.sha1(f"{case_id}:p{plan_idx}:{img_key}".encode("utf-8")).hexdigest()
    return 20261121 + int(h[:8], 16) % (2 ** 31 - 1)


def _img_no(key: str) -> int:
    digits = "".join(ch for ch in str(key) if ch.isdigit())
    return int(digits) if digits else 9999


def _remove_quiet(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:  # noqa: BLE001 - a leftover we cannot delete is
        # handled downstream: ``ok`` also requires this render to report ok.
        print(f"[rl.rollout] could not remove stale {path}: {e!r}", flush=True)


def require_all_images() -> bool:
    """IMG_REQUIRE_ALL (default 1): only complete renders earn a CTR reward."""
    return (str(os.environ.get("IMG_REQUIRE_ALL", "1")).strip().lower()
            not in ("0", "false", "no", "off"))


def rendered_images(rec: Dict[str, Any]) -> List[str]:
    """Images THIS render produced successfully, in plan order.

    A rec built by ``render_plan`` carries ``image_records`` with an ``ok``
    flag per image; only those count (a file merely existing at the path is
    not proof it came from this render).  Hand-built/legacy recs without
    ``image_records`` fall back to the old ``os.path.isfile`` filter.
    """
    imgs = rec.get("images") or []
    recs = rec.get("image_records")
    if recs is None or "render_expected" not in rec:
        return [p for p in imgs if os.path.isfile(p)]
    ok = {r.get("path") for r in recs if r.get("ok")}
    return [p for p in imgs if p in ok and os.path.isfile(p)]


def render_status(rec: Dict[str, Any]) -> str:
    """``complete`` | ``partial`` | ``none`` for one render rec."""
    n_ok = len(rendered_images(rec))
    if n_ok == 0:
        return "none"
    expected = rec.get("render_expected")
    if expected is None:  # legacy rec: no contract recorded
        return "complete"
    return "complete" if n_ok >= int(expected) > 0 else "partial"


class FluxClient:
    """Long-lived FLUX-3 worker pinned to one GPU (default cuda:1)."""

    def __init__(self, model: str = "flux-3-klein", device: str = "cuda:1",
                 pylibs: Optional[str] = None, steps: Optional[int] = None,
                 ready_timeout: float = 3600.0):
        self.model = model
        self.device = device
        self.pylibs = pylibs or os.environ.get("KLEIN_PYLIBS") or DEFAULT_FLUX_PYLIBS
        self.steps = steps
        self.ready_timeout = float(ready_timeout)
        self._id = 0
        self._dead = False
        # Lifetime count of in-place restarts (capped by RL_FLUX_MAX_RESPAWN).
        self.respawns = 0
        self.proc: Optional[subprocess.Popen] = None
        self._spawn()

    def _spawn(self) -> None:
        """Start a fresh worker subprocess and block until it reports ready."""
        self._dead = False
        env = os.environ.copy()
        # The child sees exactly one GPU and addresses it as cuda:0.
        env["CUDA_VISIBLE_DEVICES"] = str(self.device).split(":")[-1] or "0"
        env["GRPO_REPO_ROOT"] = REPO_ROOT
        env["KLEIN_PYLIBS"] = self.pylibs
        env["PYTHONPATH"] = REPO_ROOT + (
            ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._wait_stage(env)
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flux_worker.py")
        cmd = [sys.executable, worker, "--model", self.model, "--pylibs", self.pylibs]
        if self.steps:
            cmd += ["--steps", str(int(self.steps))]
        print(f"[rl.rollout] starting flux worker on {self.device} "
              f"(model={self.model} pylibs={self.pylibs})", flush=True)
        t0 = time.time()
        # stderr is inherited so generate.py logs land in the run log.
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, env=env, cwd=REPO_ROOT, text=True, bufsize=1)
        msg = self._read_line(timeout=self.ready_timeout)
        if not msg or not msg.get("ready"):
            self._dead = True
            self.close()
            raise RuntimeError(f"flux worker failed to start: {msg}")
        print(f"[rl.rollout] flux worker ready in {time.time() - t0:.1f}s", flush=True)

    def respawn(self) -> bool:
        """Restart a crashed worker in place; returns True when it is ready again.

        Called by ``RolloutEngine`` after ``RL_FLUX_CONSECUTIVE_FAILS`` failed
        requests on this replica.  ``self.respawns`` counts lifetime restarts so
        the engine can stop trying (and mark the replica dead) past
        ``RL_FLUX_MAX_RESPAWN``.
        """
        self.respawns += 1
        try:
            self.close()
        except Exception:  # noqa: BLE001 - a dead child must not block respawn
            pass
        try:
            self._spawn()
            print(f"[rl.rollout] flux replica on {self.device} respawned "
                  f"(#{self.respawns})", flush=True)
            return True
        except Exception as e:  # noqa: BLE001 - leave it dead, engine skips it
            self._dead = True
            print(f"[rl.rollout] flux replica on {self.device} respawn failed "
                  f"(#{self.respawns}): {type(e).__name__}: {e}", flush=True)
            return False

    def _wait_stage(self, env: Dict[str, str]) -> None:
        """Wait for the background klein copy into node-local disk (if any)."""
        stage = os.environ.get("KLEIN_STAGE_DIR")
        if not stage:
            return
        marker = os.path.join(stage, ".staged_ok")
        failed = os.path.join(stage, ".staged_fail")
        if os.path.isfile(marker):
            print(f"[rl.rollout] klein staged at {stage}", flush=True)
            return
        timeout = float(os.environ.get("KLEIN_STAGE_TIMEOUT", "2400"))
        t0 = time.time()
        last = 0.0
        print(f"[rl.rollout] waiting for klein staging at {stage}", flush=True)
        while not os.path.isfile(marker):
            waited = time.time() - t0
            if os.path.isfile(failed) or waited >= timeout:
                # Never point the worker at a half-copied tree.
                env["KLEIN_DIR"] = os.path.join(
                    REPO_ROOT, "tmp", "models", "Flux", "flux-3-image-klein")
                env.pop("KLEIN_STAGE_DIR", None)
                why = "failed" if os.path.isfile(failed) else f"timeout after {waited:.0f}s"
                print(f"[rl.rollout] klein staging {why}; "
                      f"using shared weights {env['KLEIN_DIR']}", flush=True)
                return
            if waited - last >= 30:
                size = 0
                try:
                    for root, _, files in os.walk(stage):
                        for f in files:
                            size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
                print(f"[rl.rollout] klein staging {waited:.0f}s "
                      f"copied={size / 2**30:.1f}GiB", flush=True)
                last = waited
            time.sleep(5)
        print(f"[rl.rollout] klein staged in {time.time() - t0:.0f}s", flush=True)

    def _read_line(self, timeout: float) -> Optional[Dict[str, Any]]:
        import select

        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return None
            ready, _, _ = select.select([self.proc.stdout], [], [], 1.0)
            if not ready:
                continue
            line = self.proc.stdout.readline()
            if not line:
                return None
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                print(f"[rl.rollout] flux non-JSON line: {line[:300]}", flush=True)
                continue
        return None

    def generate(self, prompt: str, refs: Sequence[str], out_path: str,
                 seed: int) -> Dict[str, Any]:
        if self._dead or self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("flux worker is not running")
        self._id += 1
        req = {"id": self._id, "prompt": prompt, "refs": list(refs),
               "out": out_path, "seed": int(seed)}
        try:
            self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError as e:
            self._dead = True
            raise RuntimeError(f"flux worker pipe broke: {e!r}") from e
        msg = self._read_line(timeout=1800.0)
        if msg is None:
            self._dead = True
            code = self.proc.poll()
            raise RuntimeError(f"flux worker exited while generating (rc={code})")
        if msg.get("id") != self._id:
            raise RuntimeError(f"flux protocol id mismatch: {msg}")
        return msg

    def close(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.stdin.write('{"cmd":"quit"}\n')
                proc.stdin.flush()
                proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
        # Reap the child and drop its pipes.  respawn() starts a fresh worker
        # on the SAME GPU right after this, and a zombie/hung worker still
        # holding its weight shards makes the new one OOM -> "respawn failed"
        # -> replica marked dead for the rest of the run.
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001 - already reaped / still dying
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:  # noqa: BLE001
                pass
        self.proc = None


class RolloutEngine:
    """Plan renderer with an optional pool of FLUX replicas.

    A replica is a long-lived ``FluxClient`` process pinned to one GPU.  Plans
    are leased to a replica for their whole lifetime (2 images serially), so
    ``render_plan`` never interleaves two requests on one worker's stdin.
    With a single client the behaviour is identical to the old serial engine.
    """

    def __init__(self, flux: Optional[FluxClient], ctr_device: str = "cuda:0",
                 rollout_root: str = "/tmp/grpo_rollout",
                 reward_mode: str = "carousel",
                 flux_clients: Optional[Sequence[FluxClient]] = None,
                 persist_root: Optional[str] = None):
        self.flux = flux
        if flux_clients is None:
            flux_clients = [flux] if flux is not None else []
        self.flux_clients: List[FluxClient] = list(flux_clients)
        self.ctr_device = ctr_device
        self.rollout_root = rollout_root
        self.reward_mode = reward_mode
        # /tmp is wiped between pods; mirror each rendered image here so the
        # run directory keeps every sample for visualization.
        self.persist_root = os.path.abspath(persist_root) if persist_root else None
        os.environ.setdefault("SCORE_CLIP_DEVICE", ctr_device)
        self._ctr_loaded = False
        self._cv = threading.Condition()
        self._busy: set = set()
        self._stats: List[Dict[str, Any]] = [
            {"replica": i, "device": c.device, "plans": 0, "images": 0,
             "image_failures": 0, "busy_seconds": 0.0, "image_seconds": 0.0,
             "consecutive_failures": 0, "respawns": 0}
            for i, c in enumerate(self.flux_clients)]

    @property
    def n_replicas(self) -> int:
        return len(self.flux_clients)

    # -- replica leasing ---------------------------------------------------
    @contextlib.contextmanager
    def _lease(self, replica: Optional[int] = None,
               device: Optional[str] = None) -> Iterator[Optional[Tuple[int, FluxClient]]]:
        if not self.flux_clients:
            yield None
            return
        with self._cv:
            while True:
                live = [i for i in range(len(self.flux_clients))
                        if not getattr(self.flux_clients[i], "_dead", False)]
                if not live:
                    idx = None
                    break
                cands = [i for i in live if i not in self._busy]
                if replica is not None:
                    cands = [i for i in cands if i == int(replica)]
                elif device is not None:
                    cands = [i for i in cands
                             if self.flux_clients[i].device == device]
                if cands:
                    # Round2 P0-2: spread leases over the pool instead of
                    # always handing work to replica 0 (val now issues plans
                    # from several threads at once); least-busy first, index
                    # breaks ties so an idle pool still walks 0,1,2...
                    idx = min(cands, key=lambda i: (float(
                        self._stats[i].get("busy_seconds") or 0.0), i))
                    self._busy.add(idx)
                    break
                self._cv.wait()
        if idx is None:
            yield None
            return
        try:
            yield idx, self.flux_clients[idx]
        finally:
            with self._cv:
                self._busy.discard(idx)
                self._cv.notify_all()

    # ------------------------------------------------------------------
    def _candidate_paths(self, case: Dict[str, Any]) -> Dict[str, str]:
        return {c["id"]: c["local_path"] for c in planner.build_candidates(case)}

    def _plan_items(self, plan: Dict[str, Any], imgs_per_plan: int):
        imgs = plan.get("imgs") or {}
        if not isinstance(imgs, dict):
            return []
        keys = sorted(imgs.keys(), key=_img_no)
        if imgs_per_plan and imgs_per_plan > 0:
            keys = keys[:int(imgs_per_plan)]
        return [(k, imgs[k]) for k in keys if isinstance(imgs[k], dict)]

    def render_plan(self, case: Dict[str, Any], plan: Dict[str, Any], step: int,
                    plan_idx: int, imgs_per_plan: int = 2,
                    replica: Optional[int] = None,
                    device: Optional[str] = None) -> Dict[str, Any]:
        """Stage 1 (flux GPU): render the plan. Never raises.

        ``replica``/``device`` pin the plan to one pool worker; when both are
        None the first idle replica is used.  A plan holds its replica until
        all of its images are done, so two requests never share one stdin.
        """
        cid = str(case.get("carousel_id"))
        # 20261201 reward-口径 fix: every render gets its OWN directory.  The
        # old ``step_XXX/<cid>/pYY`` path was reused by a re-run of the same
        # step/case/plan (resume, async prefetch discarded and re-sampled,
        # val pass), so a failed generation could leave a stale PNG from an
        # earlier render at the exact path the CTR scorer then read.  The
        # ``step_XXX`` prefix is kept so run_debug's step-2 pruning and the
        # val ``step_9xxxxx`` cleanup still remove these trees.
        out_dir = os.path.join(self.rollout_root, f"step_{step:03d}", cid,
                               f"p{plan_idx:02d}_{uuid.uuid4().hex[:10]}")
        os.makedirs(out_dir, exist_ok=True)
        cand_paths = self._candidate_paths(case)
        rec: Dict[str, Any] = {
            "case_id": cid, "step": step, "plan_idx": plan_idx,
            "plan_text": (plan.get("plan") or "")[:1000],
            "images": [], "image_records": [], "rewards": [], "errors": [],
            "reward": 0.0, "score": None, "flux_seconds": 0.0,
            "ctr_seconds": 0.0, "render_dir": out_dir,
        }
        items = self._plan_items(plan, imgs_per_plan)
        # Completeness contract: the plan's first ``imgs_per_plan`` image
        # keys (a plan may legally ask for fewer, see planner "1 to MAX_IMGS")
        # must ALL be generated successfully by THIS render; finish_plan
        # refuses to CTR-score anything less (see _render_complete).
        rec["render_expected"] = self._expected_images(plan, imgs_per_plan)
        rec["render_ok_n"] = 0
        if not items:
            rec["errors"].append("plan has no images")
            return rec
        if not self.flux_clients:
            rec["errors"].append("flux disabled")
            return rec

        with self._lease(replica=replica, device=device) as leased:
            if leased is None:
                rec["errors"].append("no idle flux replica")
                return rec
            ridx, client = leased
            rec["flux_replica"] = ridx
            rec["flux_device"] = client.device
            t_flux = time.time()
            for img_no, (key, spec) in enumerate(items, 1):
                prompt = str(spec.get("prompt") or "").strip()
                refs = [cand_paths[r] for r in (spec.get("ref") or []) if r in cand_paths]
                out_path = os.path.join(out_dir, f"{key}.png")
                # Never let a leftover file at the target path pass as this
                # render's output (belt-and-braces on top of the unique dir).
                _remove_quiet(out_path)
                rec["images"].append(out_path)
                if not prompt:
                    rec["errors"].append(f"{key}: empty prompt")
                    continue
                t_img = time.time()
                img_rec: Dict[str, Any] = {"key": key, "path": out_path,
                                           "seed": stable_seed(cid, plan_idx, key),
                                           "ok": False, "seconds": 0.0, "error": ""}
                try:
                    res = client.generate(
                        prompt, refs, out_path, stable_seed(cid, plan_idx, key))
                    # ok means "the worker said ok AND the file it wrote is
                    # really there": a worker that reports success without
                    # writing must not count as a rendered image.
                    img_rec["ok"] = bool(res.get("ok")) and os.path.isfile(out_path)
                    if res.get("ok") and not img_rec["ok"]:
                        img_rec["error"] = "worker reported ok but wrote no file"
                        rec["errors"].append(f"{key}: {img_rec['error']}")
                    elif not res.get("ok"):
                        img_rec["error"] = str(res.get("error"))[:300]
                        rec["errors"].append(f"{key}: {str(res.get('error'))[:300]}")
                except Exception as e:  # noqa: BLE001
                    img_rec["error"] = f"{type(e).__name__}: {e}"[:400]
                    rec["errors"].append(f"{key}: {type(e).__name__}: {e}"[:400])
                img_rec["seconds"] = round(time.time() - t_img, 2)
                img_rec["persist_path"] = self._persist_image(
                    cid, step, plan_idx, img_no, out_path, img_rec["ok"])
                rec["image_records"].append(img_rec)
                self._record_image(ridx, img_rec)
                self._note_replica(ridx, img_rec["ok"])
            rec["render_ok_n"] = sum(1 for r in rec["image_records"]
                                     if r.get("ok"))
            rec["flux_seconds"] = round(time.time() - t_flux, 2)
            self._record_plan(ridx, rec["flux_seconds"])
        return rec

    def _persist_image(self, case_id: str, step: int, plan_idx: int,
                       img_no: int, src: str, ok: bool) -> Optional[str]:
        """Copy a rendered image to ``<persist_root>/cases/<cid>/`` (never fatal)."""
        if not self.persist_root or not ok or not os.path.isfile(src):
            return None
        dest_dir = os.path.join(self.persist_root, "cases", str(case_id))
        dest = os.path.join(
            dest_dir, f"step{int(step)}_plan{int(plan_idx)}_img{int(img_no)}.png")
        try:
            os.makedirs(dest_dir, exist_ok=True)
            shutil.copy2(src, dest)
            return dest
        except OSError as e:
            print(f"[rl.rollout] persist failed {src} -> {dest}: {e!r}",
                  flush=True)
            return None

    # -- per-replica throughput -------------------------------------------
    def _record_image(self, ridx: int, img_rec: Dict[str, Any]) -> None:
        with self._cv:
            st = self._stats[ridx]
            st["images"] += 1
            st["image_seconds"] += float(img_rec.get("seconds") or 0.0)
            if not img_rec.get("ok"):
                st["image_failures"] += 1

    def _record_plan(self, ridx: int, seconds: float) -> None:
        with self._cv:
            st = self._stats[ridx]
            st["plans"] += 1
            st["busy_seconds"] += float(seconds or 0.0)

    def _note_replica(self, ridx: int, ok: bool) -> None:
        """Track consecutive failures; respawn a replica that keeps failing.

        A single failed image is tolerated (prompt/seed glitch).  Once a replica
        fails ``RL_FLUX_CONSECUTIVE_FAILS`` requests in a row (default 2) it is
        restarted in place via ``FluxClient.respawn()``.  After
        ``RL_FLUX_MAX_RESPAWN`` lifetime restarts (default 3) a still-failing
        replica is marked dead so ``_lease`` stops handing it plans.
        """
        client = self.flux_clients[ridx]
        with self._cv:
            st = self._stats[ridx]
            if ok:
                st["consecutive_failures"] = 0
                return
            st["consecutive_failures"] = st.get("consecutive_failures", 0) + 1
            thresh = int(os.environ.get("RL_FLUX_CONSECUTIVE_FAILS", "2") or 2)
            max_r = int(os.environ.get("RL_FLUX_MAX_RESPAWN", "3") or 0)
            if st["consecutive_failures"] < thresh:
                return
            if getattr(client, "respawns", 0) >= max_r:
                client._dead = True
                self._cv.notify_all()
                print(f"[rl.rollout] flux replica #{ridx} {client.device} "
                      f"exhausted {client.respawns} respawns; marking dead",
                      flush=True)
                return
        ok2 = client.respawn()
        with self._cv:
            st = self._stats[ridx]
            st["consecutive_failures"] = 0
            st["respawns"] = int(getattr(client, "respawns", 0))
            if ok2:
                self._cv.notify_all()

    def replica_report(self, reset: bool = False) -> List[Dict[str, Any]]:
        with self._cv:
            rows = [dict(st) for st in self._stats]
            if reset:
                for st in self._stats:
                    st.update({"plans": 0, "images": 0, "image_failures": 0,
                               "busy_seconds": 0.0, "image_seconds": 0.0})
            return rows

    @staticmethod
    def _expected_images(plan: Dict[str, Any], imgs_per_plan: int) -> int:
        imgs = plan.get("imgs") if isinstance(plan, dict) else None
        if not isinstance(imgs, dict):
            return 0
        n = len(imgs)
        if imgs_per_plan and imgs_per_plan > 0:
            n = min(n, int(imgs_per_plan))
        return n

    def score_plan(self, case: Dict[str, Any], rec: Dict[str, Any]) -> Dict[str, Any]:
        """Stage 2 (GPU0/CTR): score rendered images into a reward."""
        valid = rendered_images(rec)
        # The relevance gate must judge exactly the images CTR scored.
        rec["scored_images"] = list(valid)
        if not valid:
            rec["errors"].append("no valid image generated")
            return rec

        t_ctr = time.time()
        try:
            if self.reward_mode == "per-image-mean":
                scores = []
                for p in valid:
                    r = score_carousel.score_ctr(case, [p], device=self.ctr_device)
                    if r.get("score") is None:
                        rec["errors"].append(f"ctr {p}: {r.get('error')}")
                    else:
                        scores.append(float(r["score"]))
                score = sum(scores) / len(scores) if scores else None
                rec["per_image_scores"] = scores
            else:
                r = score_carousel.score_ctr(case, valid, device=self.ctr_device)
                score = r.get("score")
                if score is None:
                    rec["errors"].append(f"ctr: {r.get('error')}")
                rec["per_image_scores"] = [score] if score is not None else []
            # P1-9: a NaN/Inf CTR score must not survive into ``reward`` (one
            # NaN turns group_advantages -> NaN and grpo.py still calls
            # optimizer.step()).  Treat it exactly like "no score": score=None
            # makes the image path fall to its IMG_FAIL_REWARD (-20) floor.
            ok_score = score is not None and math.isfinite(float(score))
            rec["score"] = round(float(score), 4) if ok_score else None
            rec["reward"] = float(score) if ok_score else 0.0
        except Exception as e:  # noqa: BLE001
            rec["errors"].append(f"ctr exception: {type(e).__name__}: {e}"[:400])
            rec["reward"] = 0.0
        rec["ctr_seconds"] = round(time.time() - t_ctr, 2)
        return rec

    def finish_plan(self, case: Dict[str, Any], rec: Dict[str, Any]) -> Dict[str, Any]:
        """Score a rendered plan; shared by serial and pipelined paths.

        Only a COMPLETE render (every expected image generated ok by this
        render, see ``render_status``) is CTR-scored.  A partial render keeps
        ``score=None`` and is tagged ``render_partial=True`` so the shared
        reward assembly (scheduler.assign_img_group_rewards) floors it and
        ``img_fail_rate`` counts it.  ``IMG_REQUIRE_ALL=0`` restores the old
        "score whatever rendered" behaviour (still never a stale file).
        """
        status = render_status(rec)
        rec["render_status"] = status
        if status == "complete" or (status == "partial"
                                    and not require_all_images()):
            rec = self.score_plan(case, rec)
        elif status == "partial":
            rec["render_partial"] = True
            rec["score"] = None
            rec["errors"].append(
                f"partial render: {rec.get('render_ok_n', 0)}/"
                f"{rec.get('render_expected', '?')} images ok")
        elif not rec["errors"]:
            rec["errors"].append("no valid image generated")
        return rec

    def run_plan(self, case: Dict[str, Any], plan: Dict[str, Any], step: int,
                 plan_idx: int, imgs_per_plan: int = 2,
                 replica: Optional[int] = None,
                 device: Optional[str] = None) -> Dict[str, Any]:
        """Render + score one plan (unchanged signature: serial two stages)."""
        rec = self.render_plan(case, plan, step=step, plan_idx=plan_idx,
                               imgs_per_plan=imgs_per_plan,
                               replica=replica, device=device)
        return self.finish_plan(case, rec)

    def render_plans(self, case: Dict[str, Any], plans: Sequence[Dict[str, Any]],
                     step: int, imgs_per_plan: int = 2
                     ) -> List[Dict[str, Any]]:
        """Stage 1 for a whole group, so callers can score afterwards."""
        return [self.render_plan(case, plan, step=step, plan_idx=g,
                                 imgs_per_plan=imgs_per_plan)
                for g, plan in enumerate(plans)]