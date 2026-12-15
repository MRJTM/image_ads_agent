#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 单测用的合成小数据（不读真实数据、不联网、不用 GPU）：按 spec §4 的冻结接口造 split，另造小维度特征、假 tokenizer、
假 bf16 safetensors。被 test_v5_data.py / test_v5_model.py import。

make_synth(root, seed=0, n_camp=None) → dict：
  data_dir    <root>/data      base_data/labels_v2_units.csv（unit = 行号，含 14 个 id 字段；一成 __NULL__、一成半空 title）
                                feature/{vision_emb_l14,plan_emb_E0_en,ocr_emb_l14,text_emb_l14}.npz（维度 16 / 8 / 12 / 10）
  split_dir   <root>/data/train_val_test/synth_v5   train/val/test_pairs.csv（15 列冻结接口）+ split.json（train_urls）
  qwen_dir    <root>/qwen     tokenizer.json（只有 added_tokens）、model.safetensors.index.json、
                                model-0000{1,2}-of-00004.safetensors（model.language_model.embed_tokens.weight = BF16 [1100, 32]）
  tokens      token 缓存 npz（DS.build_token_cache + 假 tokenizer 生成，词表与 qwen_dir 的表一致）
  plan_dir / ocr_lines   plan JSON 目录、OCR jsonl

合成世界的信号：每个 unit 一个潜在质量 q = 0.6·title 质量 + 0.8·噪声；vision / plan / OCR 向量 = q·方向 + 噪声
（OCR 无字图是零行）；title 向量 = 该 title 的质量 + 噪声；plan / OCR 文本里 q 高的多「好词」、q 低的多「坏词」
（好词 / 坏词在 embedding 表里各占一簇，中性词随机）。ctr = f(q) + 噪声；ctr20 pair = 两侧 show>=50 且相对差 >= 0.2。
val / test 的 campaign、creative、aweme 全是新取值（→ id 词表里查不到，走默认行），每个窗口的 campaign 0 只用
train 没见过的 url（→ 一定有 iso-inter / iso-cross pair），其余 campaign 一半概率用见过的 url。
"""
import csv
import json
import os
import shutil
import struct
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CTR_PLAN = os.path.dirname(HERE)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.data import dataset_v5 as DS  # noqa: E402

WINDOWS = (("train", 20261101, 20261107), ("val", 20261108, 20261115), ("test", 20261116, 20261122))
N_CAMP = {"train": 20, "val": 6, "test": 8}
GOOD = ["buy", "sale", "top", "pro", "plus", "new", "hot", "best"]
BAD = ["old", "used", "damaged", "cheap", "worst", "broken", "expired", "ugly"]
NEUTRAL = ["shop", "store", "item", "brand", "online", "page", "link", "view"]
VOCAB = GOOD + BAD + NEUTRAL                     # 词 id 从 0 起：id 0（"buy"）是真 token，pad 也写 0（靠 len 掩码区分）
SPECIAL, SPECIAL_ID, UNK_ID = "<|endoftext|>", 1000, 999
V_ROWS, V_DIM = 1100, 32
DIMS = {"vision": 16, "plan": 8, "ocr": 12, "title": 10}
TITLES = [f"title {i}" for i in range(12)]
L1 = ["app", "shop", "svc"]


class FakeTokenizer:
    """词级假 tokenizer：encode(text) → .ids；special token → 1000；表外词 → 999。标点先剥掉。"""

    def __init__(self):
        self.v = {w: i for i, w in enumerate(VOCAB)}

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[self.special_or(w) for w in text.split()])

    def encode_batch(self, texts, add_special_tokens=False):
        return [self.encode(t) for t in texts]

    def special_or(self, w):
        w = w.strip(".,!?")
        return SPECIAL_ID if w == SPECIAL else self.v.get(w, UNK_ID)

    def get_vocab(self):
        return {**self.v, SPECIAL: SPECIAL_ID}


def to_bf16_bits(x):
    """float → bf16 的 uint16 位模式（截断低位；读回来按同一规则还原比对）。"""
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def bf16_to_f32(bits):
    return (np.asarray(bits, np.uint32) << 16).view(np.float32)


def write_safetensors(path, tensors):
    """tensors: {name: (ndarray（已是对应 dtype 的位模式）, dtype_str)}。头 8 字节长度 + JSON（补空格到 8 字节对齐）+ 数据。"""
    header, off, blobs = {}, 0, []
    for name, (arr, dt) in tensors.items():
        b = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    hs = json.dumps(header).encode("utf-8")
    hs += b" " * ((8 - (8 + len(hs)) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hs)))
        f.write(hs)
        for b in blobs:
            f.write(b)


def _words(rng, q, n):
    p_good = 1.0 / (1.0 + np.exp(-1.5 * q))
    out = []
    for _ in range(int(n)):
        r = rng.random()
        if r < 0.6 * p_good:
            out.append(GOOD[int(rng.integers(len(GOOD)))])
        elif r < 0.6:
            out.append(BAD[int(rng.integers(len(BAD)))])
        else:
            out.append(NEUTRAL[int(rng.integers(len(NEUTRAL)))])
    return out


def _unit_vec(rng, dim):
    v = rng.normal(size=dim)
    return v / np.linalg.norm(v) * np.sqrt(dim)


def make_synth(root, seed=0, n_camp=None):
    """n_camp：train 的 campaign 数（缺省 20 → 约 100 个 train unit；学习 sanity 用更大的）。"""
    rng = np.random.default_rng(seed)
    nc = dict(N_CAMP) if n_camp is None else {"train": int(n_camp), "val": max(6, int(n_camp) // 3),
                                              "test": max(8, int(n_camp) // 2)}
    data_dir = os.path.join(root, "data")
    feat = os.path.join(data_dir, "feature")
    split_dir = os.path.join(data_dir, "train_val_test", "synth_v5")
    qwen_dir = os.path.join(root, "qwen")
    plan_dir = os.path.join(feat, "plan_synth")
    ocr_lines = os.path.join(feat, "ocr_lines.jsonl")
    tokens = os.path.join(feat, "tokens_synth", "qwen3vl_tokens.npz")
    for d in (os.path.join(data_dir, "base_data"), split_dir, qwen_dir, plan_dir, os.path.dirname(tokens)):
        os.makedirs(d, exist_ok=True)

    # ---- campaign / url / unit 骨架（val / test 的 campaign 0 只用新 url → 一定有 iso pair）
    seen_urls = [f"u_seen{i}" for i in range(max(10, nc["train"] // 2))]
    title_q = {t: float(rng.normal()) for t in TITLES}
    U, groups, by_win = [], [], {w: [] for w, _, _ in WINDOWS}
    fresh, cid = 0, 1000
    for win, d0, d1 in WINDOWS:
        for c in range(nc[win]):
            camp, cid = f"camp_{win}_{c}", cid + 1
            urls = []
            for _ in range(2):
                if win == "train" or (c > 0 and rng.random() < 0.5):
                    urls.append(seen_urls[int(rng.integers(len(seen_urls)))])
                else:
                    urls.append(f"u_new_{fresh}")
                    fresh += 1
            for url in urls:
                g = []
                for _ in range(2 + int(rng.integers(2))):
                    shared = len(g) > 0 and rng.random() < 0.15          # 少数 unit 与同组前一个共用 aweme
                    aw = U[g[-1]]["aweme"] if shared else f"aw{len(U)}"
                    l1 = "__NULL__" if rng.random() < 0.1 else L1[int(rng.integers(len(L1)))]
                    title = TITLES[int(rng.integers(len(TITLES)))] if rng.random() < 0.85 else ""
                    U.append({
                        "unit": len(U), "aweme": aw, "title": title,
                        "q": float(0.6 * title_q.get(title, 0.0) + 0.8 * rng.normal()),
                        "date": int(rng.integers(d0, d1 + 1)), "show": int(rng.integers(30, 2000)), "url": url,
                        "campaign": camp, "cid": cid, "n_img": 1 + int(rng.integers(3)),
                        "advertiser_id": f"adv{c % 7}", "campaign_id": str(cid), "creative_id": f"cre{len(U)}",
                        "country": "US" if c % 2 else "GB", "ad_type": "photo",
                        "adgroup_optimize_goal": ["conv", "click", "value"][int(rng.integers(3))],
                        "adgroup_text_language": "en", "inventory_type": ["feed", "search"][int(rng.integers(2))],
                        "is_smb_advertiser": str(int(rng.random() < 0.5)), "l1_vertical_tag": l1,
                        "l2_vertical_tag": f"{l1}_l2{int(rng.integers(4))}" if l1 != "__NULL__" else "__NULL__",
                        "l3_vertical_tag": f"{l1}_l3{int(rng.integers(6))}" if l1 != "__NULL__" else "__NULL__",
                        "l4_vertical_tag": f"{l1}_l4{int(rng.integers(10))}" if l1 != "__NULL__" else "__NULL__"})
                    g.append(len(U) - 1)
                groups.append((win, cid, url, g))
                by_win[win] += g
    for u in U:
        u["ctr"] = float(0.02 + 0.3 / (1.0 + np.exp(-0.8 * u["q"] - 0.3 * rng.normal())))
        u["click"] = int(round(u["ctr"] * u["show"]))

    # ---- 文本：plan（每 aweme 1–3 句）与 OCR（每张图一行；三成图无字）
    by_aw = {}
    for u in U:
        by_aw.setdefault(u["aweme"], []).append(u)
    awemes = sorted(by_aw)
    plan_text, long_aw = {}, awemes[len(awemes) // 2]
    for a in awemes:
        q = float(np.mean([u["q"] for u in by_aw[a]]))
        sents = [" ".join(_words(rng, q, 4 + int(rng.integers(5)))) for _ in range(1 + int(rng.integers(3)))]
        if a == long_aw:
            sents.append(" ".join(_words(rng, q, 300)))                 # 超长 → 测截断
        if int(a[2:]) % 5 == 0:
            sents.append(SPECIAL)                                       # special 字面量 → 入模前丢掉
        plan_text[a] = ". ".join(sents) + "."
    ocr_text = {}                                                       # (aweme, idx) → text
    for a in awemes:
        for i in range(by_aw[a][0]["n_img"]):
            if rng.random() < 0.7:
                q = float(np.mean([u["q"] for u in by_aw[a]]))
                ocr_text[(a, i)] = " ".join(_words(rng, q, 3 + int(rng.integers(8))))
            else:
                ocr_text[(a, i)] = ""
    for a in awemes:
        with open(os.path.join(plan_dir, a + ".json"), "w", encoding="utf-8") as f:
            json.dump({"plan": plan_text[a], "query": "ignored query", "prompt": "ignored", "label": "x"}, f)
    with open(ocr_lines, "w", encoding="utf-8") as f:
        for (a, i) in sorted(ocr_text):                                 # 行序故意打乱一点也无所谓（按 idx 排）
            f.write(json.dumps({"aweme": a, "idx": i, "text": ocr_text[(a, i)]}) + "\n")

    # ---- 向量特征：都带 aweme 质量 q + 噪声（OCR 无字图 = 零行）
    dV, dP, dO = _unit_vec(rng, DIMS["vision"]), _unit_vec(rng, DIMS["plan"]), _unit_vec(rng, DIMS["ocr"])
    vis, pla, ocr = {}, {}, {}
    for a in awemes:
        q = float(np.mean([u["q"] for u in by_aw[a]])) + 0.2 * float(rng.normal())
        n = by_aw[a][0]["n_img"]
        vis[a] = (q * dV + rng.normal(0, 0.8, (n, DIMS["vision"]))).astype(np.float16)
        pla[a] = (q * dP + rng.normal(0, 0.8, (1 + int(rng.integers(3)), DIMS["plan"]))).astype(np.float16)
        rows = [q * dO + rng.normal(0, 0.8, DIMS["ocr"]) if ocr_text.get((a, i)) else np.zeros(DIMS["ocr"]) for i in range(n)]
        ocr[a] = np.asarray(rows, np.float16)
    dT = _unit_vec(rng, DIMS["title"])
    txt = {t: (title_q[t] * dT + rng.normal(0, 0.3, DIMS["title"])).astype(np.float16) for t in TITLES}
    txt[DS.FEED_TITLE] = rng.normal(0, 0.1, DIMS["title"]).astype(np.float16)
    np.savez(os.path.join(feat, "vision_emb_l14.npz"), **vis)
    np.savez(os.path.join(feat, "plan_emb_E0_en.npz"), **pla)
    np.savez(os.path.join(feat, "ocr_emb_l14.npz"), **ocr)
    np.savez(os.path.join(feat, "text_emb_l14.npz"), **txt)

    # ---- 假 Qwen：tokenizer.json + index + 两个分片（embed 表在分片 2，BF16）
    table = rng.normal(0, 0.3, (V_ROWS, V_DIM)).astype(np.float32)
    g = _unit_vec(rng, V_DIM)
    for w in GOOD:
        table[VOCAB.index(w)] = 2.0 * g + rng.normal(0, 0.1, V_DIM)
    for w in BAD:
        table[VOCAB.index(w)] = -2.0 * g + rng.normal(0, 0.1, V_DIM)
    with open(os.path.join(qwen_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump({"added_tokens": [{"id": SPECIAL_ID, "special": True, "content": SPECIAL},
                                    {"id": UNK_ID, "special": False, "content": "<unk>"}]}, f)
    write_safetensors(os.path.join(qwen_dir, "model-00001-of-00004.safetensors"),
                      {"dummy.weight": (np.arange(6, dtype=np.float32), "F32")})
    write_safetensors(os.path.join(qwen_dir, "model-00002-of-00004.safetensors"),
                      {DS.QWEN_EMBED_TENSOR: (to_bf16_bits(table), "BF16")})
    with open(os.path.join(qwen_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": {"dummy.weight": "model-00001-of-00004.safetensors",
                                  DS.QWEN_EMBED_TENSOR: "model-00002-of-00004.safetensors"}}, f)

    # ---- token 缓存（走真实的 build_token_cache）
    DS.build_token_cache(tokens, awemes, plan_dir, ocr_lines, model_dir=qwen_dir, max_len=DS.MAX_TOKENS, workers=2,
                         tok=FakeTokenizer())

    # ---- pair：inter = 同 campaign 同 url；cross = 同窗口、不同 campaign / url / aweme（每 unit 最多 4 条）
    train_urls, n_pair = set(seen_urls), 0
    files = {}
    for win, _, _ in WINDOWS:
        rows = []
        for w, cid_, url, g in groups:
            if w == win:
                rows += [("inter", g[i], g[j], cid_, cid_, url, url) for i in range(len(g)) for j in range(i + 1, len(g))]
        deg = {i: 0 for i in by_win[win]}
        cand = [(i, j) for i in by_win[win] for j in by_win[win]
                if i < j and U[i]["campaign"] != U[j]["campaign"] and U[i]["url"] != U[j]["url"] and U[i]["aweme"] != U[j]["aweme"]]
        rng.shuffle(cand)
        for i, j in cand:
            if deg[i] >= 4 or deg[j] >= 4 or rng.random() < 0.25:
                continue
            deg[i] += 1
            deg[j] += 1
            if rng.random() < 0.5:
                i, j = j, i
            rows.append(("cross", i, j, U[i]["cid"], U[j]["cid"], U[i]["url"], U[j]["url"]))
        rng.shuffle(rows)
        out_rows = []
        for pt, i, j, ca, cb, ua, ub in rows:
            a, b = U[i], U[j]
            is20 = a["show"] >= 50 and b["show"] >= 50 and abs(a["ctr"] - b["ctr"]) >= 0.2 * min(a["ctr"], b["ctr"])
            out_rows.append([pt, i, j, ua, ub, ca, cb, a["date"], b["date"], f"{a['show']}.0", f"{b['show']}.0",
                             f"{a['click']}.0", f"{b['click']}.0", int(is20), int(a["ctr"] > b["ctr"]) if is20 else -1])
            n_pair += 1
        with open(os.path.join(split_dir, f"{win}_pairs.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(list(DS.PAIR_COLS))
            wr.writerows(out_rows)
        files[win] = f"{win}_pairs.csv"
    with open(os.path.join(split_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"split_date": 20261116, "val_start": 20261108, "val_end": 20261115, "train_urls": sorted(train_urls),
                   "files": files, "n_units_total": len(U), "n_pairs_total": n_pair, "synth": True, "seed": seed}, f)
    with open(os.path.join(data_dir, "base_data", "labels_v2_units.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["unit", "aweme", "title", "date", "show", "click", "external_url"] + list(DS.ID_FIELDS))
        for u in U:
            wr.writerow([u["unit"], u["aweme"], u["title"], u["date"], u["show"], u["click"], u["url"]]
                        + [u[k] for k in DS.ID_FIELDS])
    return {"data_dir": data_dir, "split_dir": split_dir, "qwen_dir": qwen_dir, "tokens": tokens, "plan_dir": plan_dir,
            "ocr_lines": ocr_lines, "units": U, "awemes": awemes, "plan_text": plan_text, "ocr_text": ocr_text,
            "table": table, "seen_urls": seen_urls, "q": np.array([u["q"] for u in U])}


def synth_paths(S):
    """合成数据的全部特征路径（平铺在 data_dir/feature 下；V5Data 的 paths= 就用这份）。"""
    F = os.path.join(S["data_dir"], "feature")
    return {"vision": os.path.join(F, "vision_emb_l14.npz"), "plan": os.path.join(F, "plan_emb_E0_en.npz"),
            "ocr": os.path.join(F, "ocr_emb_l14.npz"), "title": os.path.join(F, "text_emb_l14.npz"),
            "tokens": S["tokens"], "plan_dir": S["plan_dir"], "ocr_lines": S["ocr_lines"]}


def make_data(S, inputs="both", text="A+B", **kw):
    """在合成数据上建 V5Data（特征路径都指向合成目录）。kw 直通 V5Data；paths= / qwen_dir= 可再覆盖。"""
    kw.setdefault("workers", 1)
    kw.setdefault("qwen_dir", S["qwen_dir"])
    # 合成特征是 16 维 CLIP 形状的小数据：显式固定「随路径 / 旧读出结构」，
    # 让既有单测继续覆盖改动前的行为（新默认 siglip384+dual 由专门的单测覆盖）
    kw.setdefault("vision_encoder", "auto")
    kw.setdefault("vision_mode", "pool")
    # 合成文本特征是 8 / 12 / 10 维：文本底座也「随路径」（不做 clip 的 512/768/768 宽度校验）
    kw.setdefault("text_encoder", "auto")
    paths = synth_paths(S)
    paths.update(kw.pop("paths", None) or {})
    return DS.V5Data(data_dir=S["data_dir"], split_dir=S["split_dir"], inputs=inputs, text=text,
                     paths=paths, **kw)


class SynthBase:
    """unittest mixin：类里合成 split 只建一次，跑完删。子类设 n_camp。"""
    n_camp = None
    S = None
    tmp = None

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="v5_synth_")
        cls.S = make_synth(cls.tmp, seed=0, n_camp=cls.n_camp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
