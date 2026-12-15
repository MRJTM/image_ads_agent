#!/usr/bin/env python3
"""把 plan_infer/*.json 的 plan（以及 prompt 里残留的中文）翻译成英文，写到 plan_infer_en/。

- 不覆盖原始数据：输出目录独立（默认 tmp/benchmark/.../plan_infer_en）。
- query 保持不变；page / label / carousel_meta / gen / status 等字段原样拷贝。
- 只翻译 plan 里的中文，以及 imgs.*.prompt 中确实含中文的条目（纯英文 prompt 不动）。
- 断点续跑：输出已存在且 plan 无中文、结构完整则跳过。
- 走 ModelHub 本地桥（litellm 127.0.0.1:4000，gemini-3.8-flash；key 从环境变量
  PLAN_TRANS_BRIDGE_KEY 读，缺失即报错退出），批量 6 条/请求，
  失败按 -2001 限流指数退避；单条失败再单独重试，最终仍失败则记 failures.jsonl。

用法：
  PLAN_TRANS_BRIDGE_KEY=<桥的 master_key> python3 code/reward/ctr/misc/translate_plan_en.py --workers 24
  python3 code/reward/ctr/misc/translate_plan_en.py --limit 12 --workers 2
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
SRC_DIR = os.path.join(FEED, "feature/20261124_plan_infer_gemini-3.8-flash")
DST_DIR = os.path.join(FEED, "feature/20261201_plan_infer_en_gemini-3.8-flash")
LOG_DIR = os.path.join(REPO, "tmp/output/_runtime_logs")

from code.reward.ctr.misc import revgen  # noqa: E402  复用 revgen 的 ModelHub 通道（URL/AK/SSL 上下文都从 revgen 取，不在此处出现）

MODEL = revgen.MODELHUB_MODEL
# 通道：revgen 的 ModelHub 直连需要环境变量 MODELHUB_AK；未设置时走本机 ModelHub litellm 桥
# （127.0.0.1:4000，同一个 ModelHub 网关）。
BRIDGE_API = os.environ.get("PLAN_TRANS_API", "http://127.0.0.1:4000/v1/chat/completions")
# 桥的 master_key 只从环境变量读（值见 ~/.config/modelhub-litellm/config.yaml 的 master_key），
# 不写进代码、不写进日志/文档
BRIDGE_KEY = os.environ.get("PLAN_TRANS_BRIDGE_KEY", "")
BRIDGE_KEY_HINT = ("走 litellm 桥需要环境变量 PLAN_TRANS_BRIDGE_KEY（值见 "
                   "~/.config/modelhub-litellm/config.yaml 的 master_key）；"
                   "或者设置 MODELHUB_AK 改走 ModelHub 直连")
CHANNEL = "modelhub_direct" if revgen.MODELHUB_AK else "modelhub_litellm_bridge"

# 中日韩：汉字 + 假名 + 谚文 + CJK 标点 + 全角符号
CJK = re.compile(r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff01-\uff60]")

SYS_PLAN = """You are a professional CN->EN translator for advertising data.

You will receive a JSON array of items. Each item has:
  "i": integer id
  "plan": a Chinese description of an image-carousel ad generation plan (2-3 sentences)
  "prompts": object mapping image keys to English ad-image prompts that contain some Chinese fragments

Translate as follows:
- "plan": translate the Chinese into English, sentence by sentence.
  Keep the SAME number of sentences in the SAME order. Do NOT add, omit, summarize, explain, or merge clauses.
  Keep Latin-script product/brand names, numbers (e.g. 1, 2-3) and units unchanged.
  Chinese/Japanese/Korean text inside quotes must ALSO be translated into English (keep the quotes).
  The output must contain NO Chinese, Japanese or Korean characters and no full-width punctuation.
  Use natural commercial-advertising English.
- "prompts": translate ONLY the Chinese fragments into English, in place.
  Keep every existing English word, the sentence order and punctuation layout EXACTLY as-is
  (Chinese/Japanese/Korean inside quoted overlay text must also be translated; output no CJK characters).
  Do not rewrite or polish the English parts.

Output STRICT JSON only, no markdown fence, in this exact shape:
{"items":[{"i":0,"plan":"...","prompts":{"img1":"..."}}]}
Every input "i" must appear exactly once. Output no other keys."""

RETRY_SYS = """Translate Chinese to English. Output only the translation, no notes.
Keep the same sentence count and order; do not add, omit, or summarize.
Keep Latin-script brand names and numbers unchanged; translate CJK text inside quotes too.
The output must contain no Chinese/Japanese/Korean characters."""


class Throttle:
    """全局节流 + 限流时自适应降速。"""

    def __init__(self, min_interval: float):
        self.lock = threading.Lock()
        self.last = 0.0
        self.min_interval = min_interval
        self.slow_until = 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            gap = now - self.last
            iv = self.min_interval
            if now < self.slow_until:
                iv = max(iv, 0.5)
            if gap < iv:
                time.sleep(iv - gap)
            self.last = time.time()

    def penalize(self):
        with self.lock:
            self.slow_until = time.time() + 20
            self.min_interval = min(1.0, self.min_interval * 1.4)


TH = Throttle(0.03)
STATS_LOCK = threading.Lock()
STATS = {"ok": 0, "fail": 0, "skip": 0, "retry": 0, "calls": 0}


def bump(k, n=1):
    with STATS_LOCK:
        STATS[k] += n


class GatewayDown(RuntimeError):
    pass


LAST_OK = [time.time()]
DOWN_LIMIT_S = float(os.environ.get("PLAN_TRANS_DOWN_LIMIT_S", 1800))  # 网关连续不可用 30 分钟就停
STOP = threading.Event()


def post(payload: dict, timeout: int = 120) -> str:
    if STOP.is_set():
        raise GatewayDown("stopped")
    TH.wait()
    bump("calls")
    try:
        if CHANNEL == "modelhub_direct":
            txt = revgen.call_model(dict(payload, max_tokens=8000), timeout=timeout)["text"]
        else:
            if not BRIDGE_KEY:
                raise RuntimeError("缺少 litellm 桥的 key：" + BRIDGE_KEY_HINT)
            req = urllib.request.Request(
                BRIDGE_API, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + BRIDGE_KEY})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                txt = json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]
    except Exception:
        if time.time() - LAST_OK[0] > DOWN_LIMIT_S:
            STOP.set()
        raise
    LAST_OK[0] = time.time()
    return txt


def backoff(attempt: int, base: float = 2.0, cap: float = 120.0):
    """指数退避 + 抖动：2,4,8,16,...≤cap 秒。"""
    t = min(cap, base * (2 ** attempt)) * (0.5 + random.random())
    STOP.wait(t)


def parse_json_loose(txt: str):
    txt = txt.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        return json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


def call_batch(items, retries=6):
    """items: [{'i','plan','prompts'}]; 返回 {i: {'plan','prompts'}}（可能不全）。"""
    user = json.dumps({"items": items}, ensure_ascii=False)
    for attempt in range(retries):
        try:
            txt = post({"model": MODEL, "temperature": 0.05,
                        "messages": [{"role": "system", "content": SYS_PLAN},
                                     {"role": "user", "content": user}]})
            obj = parse_json_loose(txt)
            if isinstance(obj, dict) and isinstance(obj.get("items"), list):
                out = {}
                for it in obj["items"]:
                    if isinstance(it, dict) and "i" in it and isinstance(it.get("plan"), str):
                        out[int(it["i"])] = it
                if out:
                    return out
            raise ValueError("bad shape")
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "ignore")
            except Exception:
                pass
            if "-2001" in body or e.code in (403, 429, 503):
                TH.penalize()
            bump("retry")
            ERR_LOG(f"http {e.code} {body[:160]!r}")
            backoff(attempt)
        except GatewayDown:
            return {}
        except Exception as e:
            bump("retry")
            ERR_LOG(f"{type(e).__name__}: {str(e)[:160]}")
            backoff(attempt)
        if STOP.is_set():
            return {}
    return {}


_ERR_N = [0]


def ERR_LOG(msg: str):
    with STATS_LOCK:
        _ERR_N[0] += 1
        n = _ERR_N[0]
    if n <= 20 or n % 50 == 0:
        print(f"[err#{n}] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def call_one_plan(text: str, retries=4):
    for attempt in range(retries):
        if STOP.is_set():
            return None
        try:
            out = post({"model": MODEL, "temperature": 0.05,
                        "messages": [{"role": "system", "content": RETRY_SYS},
                                     {"role": "user", "content": text}]})
            out = out.strip()
            if out and not CJK.search(out):
                return out
        except Exception:
            bump("retry")
            backoff(attempt)
    return None


def cjk_ratio(s: str) -> float:
    s = s or ""
    return len(CJK.findall(s)) / max(len(s), 1)


def translate_record(rec: dict):
    """返回 (plan_en, prompts_en_dict, n_left)。"""
    plan = rec.get("plan") or ""
    plan_en = None
    prompts = {}
    for k, v in (rec.get("imgs") or {}).items():
        p = (v or {}).get("prompt") or ""
        if CJK.search(p):
            prompts[k] = p
    item = {"i": 0, "plan": plan, "prompts": prompts}
    got = call_batch([item], retries=3).get(0)
    if got:
        plan_en = got.get("plan")
        gp = got.get("prompts") or {}
        prompts = {k: (gp.get(k) or "") for k in prompts}
    # 单条兜底：plan 仍有中文 / 缺失
    if (not plan_en) or CJK.search(plan_en):
        fixed = call_one_plan(plan)
        if fixed:
            plan_en = fixed
    for k, p in list(prompts.items()):
        if (not p) or CJK.search(p):
            fixed = call_one_plan(prompts[k])
            if fixed:
                prompts[k] = fixed
    n_left = len(CJK.findall(plan_en or "")) + sum(len(CJK.findall(p or "")) for p in prompts.values())
    return plan_en, prompts, n_left


def done_ok(path: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        d = json.load(open(path))
    except Exception:
        return False
    if not isinstance(d.get("plan"), str) or not d["plan"].strip():
        return False
    if CJK.search(d["plan"]):
        return False
    for v in (d.get("imgs") or {}).values():
        if CJK.search(((v or {}).get("prompt") or "")):
            return False
    return True


def build_out(rec: dict, plan_en: str, prompts_en: dict) -> dict:
    out = dict(rec)
    out["plan"] = plan_en
    if prompts_en:
        imgs = {}
        for k, v in (rec.get("imgs") or {}).items():
            nv = dict(v or {})
            if k in prompts_en and prompts_en[k]:
                nv["prompt"] = prompts_en[k]
            imgs[k] = nv
        out["imgs"] = imgs
    out["trans_en"] = {"model": MODEL, "channel": CHANNEL, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_DIR)
    ap.add_argument("--dst", default=DST_DIR)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--batch", type=int, default=6, help="每个请求打包几条记录")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-interval", type=float, default=0.03)
    args = ap.parse_args()

    # 早失败：桥通道没有 key 就直接退出，不做任何扫描/请求
    if CHANNEL != "modelhub_direct" and not BRIDGE_KEY:
        print("ERROR: " + BRIDGE_KEY_HINT, file=sys.stderr)
        sys.exit(2)

    TH.min_interval = args.min_interval
    os.makedirs(args.dst, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    fail_path = os.path.join(LOG_DIR, "translate_plan_en_failures.jsonl")

    files = sorted(glob.glob(os.path.join(args.src, "*.json")))
    if args.limit:
        files = files[: args.limit]
    todo = []
    for f in files:
        cid = os.path.basename(f)[:-5]
        if done_ok(os.path.join(args.dst, cid + ".json")):
            bump("skip")
            continue
        todo.append(f)
    print(f"[start] files={len(files)} todo={len(todo)} skip={STATS['skip']} "
          f"workers={args.workers} batch={args.batch} model={MODEL} channel={CHANNEL}", flush=True)

    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    random.Random(0).shuffle(batches)
    t0 = time.time()

    def work(batch):
        if STOP.is_set():
            return
        loaded, items = [], []
        for f in batch:
            cid = os.path.basename(f)[:-5]
            try:
                rec = json.load(open(f))
            except Exception:
                bump("fail")
                continue
            plan = rec.get("plan") or ""
            prompts = {k: ((v or {}).get("prompt") or "") for k, v in (rec.get("imgs") or {}).items()
                       if CJK.search(((v or {}).get("prompt") or ""))}
            loaded.append((cid, rec))
            items.append({"i": len(items), "plan": plan, "prompts": prompts})
        if not items:
            return
        got = call_batch(items, retries=4)
        for i, (cid, rec) in enumerate(loaded):
            g = got.get(i)
            plan_en = (g or {}).get("plan")
            prompts_in = items[i]["prompts"]
            prompts_out = {}
            if g and isinstance(g.get("prompts"), dict):
                for k in prompts_in:
                    prompts_out[k] = g["prompts"].get(k) or prompts_in[k]
            else:
                prompts_out = dict(prompts_in)
            # 单条兜底
            if (not plan_en) or CJK.search(plan_en) or any(CJK.search(v or "") for v in prompts_out.values()):
                pe, po, n_left = translate_record(dict(rec, plan=rec.get("plan") or ""))
                plan_en = pe or plan_en
                for k, v in (po or {}).items():
                    if v and not CJK.search(v):
                        prompts_out[k] = v
            n_left = len(CJK.findall(plan_en or "")) + sum(len(CJK.findall(v or "")) for v in prompts_out.values())
            if STOP.is_set() and not plan_en:
                continue   # 网关已判定不可用：不记失败，下次断点续跑
            if (not plan_en) or n_left > 0:
                bump("fail")
                with open(fail_path, "a") as fo:
                    fo.write(json.dumps({"cid": cid, "n_cjk_left": n_left, "plan_en": plan_en}) + "\n")
                continue
            out = build_out(rec, plan_en, {k: v for k, v in prompts_out.items() if v and not CJK.search(v)})
            p = os.path.join(args.dst, cid + ".json")
            with open(p + ".tmp", "w") as fo:
                json.dump(out, fo, ensure_ascii=False)
            os.replace(p + ".tmp", p)
            bump("ok")
        n = STATS["ok"] + STATS["fail"] + STATS["skip"]
        if n % 200 < args.batch:
            el = time.time() - t0
            rate = STATS["ok"] / max(el, 1e-6)
            print(f"[prog] ok={STATS['ok']} fail={STATS['fail']} skip={STATS['skip']} "
                  f"calls={STATS['calls']} retry={STATS['retry']} {rate:.2f} rec/s "
                  f"eta={(len(todo) - STATS['ok'] - STATS['fail']) / max(rate, 1e-6) / 60:.1f}min",
                  flush=True)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, batches))

    if STOP.is_set():
        print(f"[GATEWAY_DOWN] no successful call for >{DOWN_LIMIT_S/60:.0f} min, stopped", flush=True)
    print(f"[done] ok={STATS['ok']} fail={STATS['fail']} skip={STATS['skip']} calls={STATS['calls']} "
          f"retry={STATS['retry']} elapsed={(time.time() - t0) / 60:.1f}min", flush=True)
    if STOP.is_set():
        return 5
    return 0 if STATS["fail"] == 0 else 3


if __name__ == "__main__":
    sys.exit(main())