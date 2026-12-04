#!/usr/bin/env python3
"""Build a static rollout-group visualization page from a GRPO run.

Reads <run_dir>/samples.jsonl (+ step_metrics.jsonl) and writes
<out>/viz_manifest.json plus a self-contained <out>/index.html.

Usage:
  python3 code/rl/viz/build_viz.py --run-dir outputs/rl/run_x/repmax_overlap1_steps2
  python3 code/rl/viz/build_viz.py --discover        # every outputs/rl/*/*/samples.jsonl
"""

import argparse
import glob
import html
import json
import os
import re
import shutil
import statistics
import sys
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CASES_JSON = os.path.join(
    REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed/image_gen_baseline/cases.json"
)
BASE_IMG_DIR = os.path.join(
    REPO, "tmp/benchmark/carousel_reward/20261001_20261030_feed/image_gen_baseline/images"
)
DATASET_NAME = "20261001_20261030_feed"


def load_cases():
    by_cid = {}
    if not os.path.isfile(CASES_JSON):
        return by_cid
    with open(CASES_JSON, encoding="utf-8") as f:
        cases = json.load(f)
    for url, case in cases.items():
        cid = str(case.get("carousel_id") or "")
        if cid:
            case = dict(case)
            case["_url"] = url
            by_cid[cid] = case
    return by_cid


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def host_of(url):
    m = re.match(r"^[a-zA-Z][\w+.-]*://([^/]+)", url or "")
    return m.group(1) if m else (url or "")


def rel_to(path, start):
    return os.path.relpath(path, start)


def short(text, n=110):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def copy_into(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        shutil.copy2(src, dst)


def collect_refs(cid, viz_dir):
    """Copy reference/carousel images next to the page; return (abs, rel)."""
    src_dir = os.path.join(BASE_IMG_DIR, cid)
    names = []
    if os.path.isdir(src_dir):
        names = sorted(
            n for n in os.listdir(src_dir)
            if re.match(r"^(carousel_0|ref_\d+)\.(jpe?g|png|webp)$", n, re.I)
        )
    abs_paths, rel_paths = [], []
    for name in names:
        src = os.path.join(src_dir, name)
        dst = os.path.join(viz_dir, "refs", cid, name)
        copy_into(src, dst)
        abs_paths.append(src)
        rel_paths.append(rel_to(dst, viz_dir))
    return abs_paths, rel_paths


def collect_generated(abs_paths, step, cid, plan_idx, viz_dir):
    """Copy generated rollout images when still on disk; return abs, rel, status."""
    abs_out, rel_out, status = [], [], []
    for i, src in enumerate(abs_paths, 1):
        ext = os.path.splitext(src)[1] or ".png"
        dst = os.path.join(viz_dir, "images", f"step_{step:03d}", cid, f"p{plan_idx:02d}", f"img{i}{ext}")
        if os.path.isfile(src):
            copy_into(src, dst)
            status.append("ok")
            rel_out.append(rel_to(dst, viz_dir))
        else:
            status.append("missing")
            rel_out.append("")
        abs_out.append(src)
    return abs_out, rel_out, status


def build_group(step, cid, rows, cases, viz_dir):
    case = cases.get(cid, {})
    url = case.get("_url") or case.get("url") or ""
    rewards = [float(r.get("reward", 0.0)) for r in rows]
    mean = statistics.fmean(rewards) if rewards else 0.0
    std = statistics.stdev(rewards) if len(rewards) > 1 else 0.0

    ref_abs, ref_rel = collect_refs(cid, viz_dir)

    samples = []
    for row in sorted(rows, key=lambda r: int(r.get("plan_idx", 0))):
        completion = {}
        try:
            completion = json.loads(row.get("completion") or "{}")
        except (ValueError, TypeError):
            pass
        imgs_meta = completion.get("imgs") or {}
        ordered_keys = sorted(imgs_meta.keys())
        prompts = [str(imgs_meta[k].get("prompt") or "") for k in ordered_keys]
        img_abs, img_rel, img_status = collect_generated(
            [str(p) for p in (row.get("images") or [])],
            step, cid, int(row.get("plan_idx", 0)), viz_dir,
        )
        reward = float(row.get("reward", 0.0))
        samples.append({
            "plan_idx": int(row.get("plan_idx", 0)),
            # samples.jsonl carries one plan_text and no title/subtitle pair
            "plan_titles": [],
            "plan_subtitles": [],
            "plan_text": str(row.get("plan_text") or completion.get("plan") or ""),
            "prompts": prompts,
            "images": img_abs,
            "image_rels": img_rel,
            "image_status": img_status,
            "ctr": reward,
            "score": float(row.get("score", reward)),
            "adv": round(reward - mean, 4),
            "tokens": int(row.get("tokens") or 0),
            "parse_ok": bool(row.get("plan_ok", True)),
            "parse_errors": row.get("plan_errors") or [],
            "gen_seconds": row.get("gen_seconds"),
            "flux_seconds": row.get("flux_seconds"),
            "ctr_seconds": row.get("ctr_seconds"),
        })

    return {
        "case_id": cid,
        "site": host_of(url),
        "url": url,
        "title": case.get("title") or "",
        "query": case.get("query") or "",
        "ref_images": ref_abs,
        "ref_image_rels": ref_rel,
        "step": step,
        "reward_mean": round(mean, 4),
        "reward_std": round(std, 4),
        "samples": samples,
    }


def build_manifest(run_dir):
    run_dir = os.path.abspath(run_dir)
    run = os.path.basename(os.path.dirname(run_dir))
    viz_dir = os.path.join(os.path.dirname(run_dir), "viz")
    os.makedirs(viz_dir, exist_ok=True)

    rows = load_jsonl(os.path.join(run_dir, "samples.jsonl"))
    cases = load_cases()

    grouped = {}
    for row in rows:
        grouped.setdefault((int(row["step"]), str(row["case_id"])), []).append(row)

    groups = [
        build_group(step, cid, grows, cases, viz_dir)
        for (step, cid), grows in sorted(grouped.items())
    ]

    steps = []
    metrics_path = os.path.join(run_dir, "step_metrics.jsonl")
    if os.path.isfile(metrics_path):
        for m in load_jsonl(metrics_path):
            steps.append({
                "step": int(m.get("step", 0)),
                "cases": int(m.get("cases", 0)),
                "group_size": int(m.get("group_size", 0)),
                "mean_reward": round(float(m.get("mean_reward", 0.0)), 4),
                "std_reward": round(float(m.get("std_reward", 0.0)), 4),
                "parse_fail_rate": m.get("parse_fail_rate"),
            })

    group_sizes = {len(g["samples"]) for g in groups}
    imgs_per_plan = {len(s["images"]) for g in groups for s in g["samples"]}
    all_steps = sorted({int(r["step"]) for r in rows})
    all_cids = {str(r["case_id"]) for r in rows}

    return {
        "run": run,
        "run_dir": rel_to(run_dir, REPO),
        "step_count": len(all_steps),
        "cases_count": len(all_cids),
        "group_size": max(group_sizes) if group_sizes else 0,
        "imgs_per_plan": max(imgs_per_plan) if imgs_per_plan else 0,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "dataset": {"cases": len(cases), "name": DATASET_NAME},
        "steps": steps,
        "field_map": {
            "ctr": "samples.jsonl 的 reward（CTR reward model 打分）",
            "adv": "该组 reward − 组内均值",
            "plan_titles": "源数据无标题字段，留空，页面用 plan_text 摘要代替",
            "plan_subtitles": "源数据无副标题字段，留空",
            "images": "源数据 images[] 绝对路径；image_rels 为相对本页路径",
            "ref_images": "tmp/benchmark/.../image_gen_baseline/images/<cid>/ 下的原始 carousel/参考图",
        },
        "groups": groups,
    }


def render_html(manifest):
    data = json.dumps(manifest, ensure_ascii=False, separators=(",", ":"))
    data = data.replace("</", "<\\/")
    title = f"Rollout Group · {manifest['run']}"
    return HTML_TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", data)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg:#f5f6f7; --panel:#fff; --line:#e3e5e8; --txt:#1f2329; --muted:#646a73;
    --blue:#3370ff; --green:#0d9a55; --orange:#d25f00; --red:#d93026;
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--txt);
         font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }
  header { background:var(--panel); border-bottom:1px solid var(--line); padding:18px 26px 14px; position:sticky; top:0; z-index:20; }
  h1 { margin:0 0 4px; font-size:20px; font-weight:650; }
  .runmeta { color:var(--muted); font-size:12.5px; }
  .stats { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
  .stat { background:#f2f3f5; border-radius:6px; padding:5px 11px; font-size:12.5px; color:#41464d; }
  .stat b { color:var(--txt); font-size:14px; margin-left:4px; }
  .controls { display:flex; flex-wrap:wrap; align-items:center; gap:10px; padding:12px 26px;
              background:var(--panel); border-bottom:1px solid var(--line); position:sticky; top:118px; z-index:19; }
  .controls label { color:var(--muted); font-size:12.5px; }
  select, input[type=search] { font:inherit; font-size:12.5px; padding:5px 8px; border:1px solid var(--line);
              border-radius:6px; background:#fff; color:var(--txt); }
  input[type=search] { width:220px; }
  .pills { display:flex; gap:5px; }
  .pill { padding:4px 12px; border-radius:12px; background:#f2f3f5; color:var(--muted);
          cursor:pointer; user-select:none; font-size:12.5px; }
  .pill.on { background:var(--blue); color:#fff; }
  .chk { display:flex; align-items:center; gap:5px; color:var(--muted); font-size:12.5px; cursor:pointer; }
  .count { margin-left:auto; color:var(--muted); font-size:12.5px; }
  main { padding:18px 26px 60px; display:flex; flex-direction:column; gap:18px; }
  .group { background:var(--panel); border:1px solid var(--line); border-radius:10px; overflow:hidden; }
  .ghead { padding:13px 16px; border-bottom:1px solid var(--line); display:flex; flex-wrap:wrap;
           align-items:center; gap:10px; background:#fbfcfd; }
  .ghead .q { font-size:16px; font-weight:650; }
  .ghead .site { color:var(--blue); text-decoration:none; font-size:12.5px; }
  .ghead .cid { color:var(--muted); font-size:12px; font-family:ui-monospace,Menlo,Consolas,monospace; }
  .badge { border-radius:5px; padding:2px 8px; font-size:12px; background:#eef2ff; color:#2b5cd9; }
  .badge.step { background:#f2f3f5; color:#41464d; }
  .gstat { margin-left:auto; display:flex; gap:14px; font-size:12.5px; color:var(--muted); }
  .gstat b { color:var(--txt); font-size:13.5px; }
  .refs { display:flex; gap:8px; padding:10px 16px; border-bottom:1px dashed var(--line);
          align-items:center; flex-wrap:wrap; }
  .refs .lbl { color:var(--muted); font-size:12px; margin-right:2px; }
  .refs figure { margin:0; text-align:center; }
  .refs img { width:86px; height:86px; object-fit:cover; border-radius:6px; border:1px solid var(--line); display:block; }
  .refs figcaption { color:var(--muted); font-size:10.5px; margin-top:3px; }
  .plans { display:flex; flex-direction:column; }
  .plan { padding:13px 16px; border-top:1px solid var(--line); }
  .plan:first-child { border-top:none; }
  .phead { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .rank { font-weight:700; font-size:12.5px; color:#fff; background:#8f959e; border-radius:5px; padding:2px 9px; }
  .rank.r1 { background:var(--green); } .rank.r2 { background:#3370ff; }
  .rank.r3 { background:var(--orange); } .rank.r4 { background:#8f959e; }
  .rw { font-weight:700; font-size:15px; font-variant-numeric:tabular-nums; }
  .rw.pos { color:var(--green); } .rw.neg { color:var(--red); }
  .kv { color:var(--muted); font-size:12px; }
  .warn { color:var(--orange); font-size:12px; }
  details { margin-top:6px; }
  summary { cursor:pointer; color:#41464d; font-size:13px; }
  summary::marker { color:#a0a5ad; }
  .ptext { margin:6px 0 0 16px; color:#4e5969; font-size:13px; line-height:1.65; white-space:pre-wrap; }
  .prompts { margin:8px 0 0 16px; display:flex; flex-direction:column; gap:5px; }
  .prompt { font-size:12px; color:#4e5969; }
  .prompt .k { color:#2b5cd9; font-weight:600; margin-right:5px; }
  .imgrow { display:flex; flex-wrap:wrap; gap:12px; margin-top:10px; }
  .imgcell { width:210px; }
  .imgbox { width:210px; height:300px; background:#f2f3f5; border:1px solid var(--line);
            border-radius:8px; display:flex; align-items:center; justify-content:center; overflow:hidden; }
  .imgbox img { max-width:100%; max-height:100%; width:auto; height:auto; object-fit:contain; display:block; cursor:zoom-in; }
  .imgbox .gone { color:var(--muted); font-size:12.5px; text-align:center; padding:0 12px; }
  .imgbox .gone b { display:block; color:var(--orange); font-size:13px; margin-bottom:4px; }
  .imgcap { color:var(--muted); font-size:11px; margin-top:4px; word-break:break-all; }
  footer { color:var(--muted); font-size:12px; padding:0 26px 40px; }
  #zoom { display:none; position:fixed; inset:0; background:rgba(0,0,0,.82); z-index:90;
          align-items:center; justify-content:center; cursor:zoom-out; }
  #zoom img { max-width:94vw; max-height:94vh; object-fit:contain; }
  .empty { color:var(--muted); padding:30px; text-align:center; }
</style>
</head>
<body>
<header>
  <h1>Rollout Group 可视化</h1>
  <div class="runmeta" id="runmeta"></div>
  <div class="stats" id="stats"></div>
</header>
<div class="controls">
  <label>step</label><div class="pills" id="steppills"></div>
  <label for="caseSel">case</label><select id="caseSel"></select>
  <label for="sortSel">排序</label>
  <select id="sortSel">
    <option value="group_desc">组均值 ↓</option>
    <option value="group_asc">组均值 ↑</option>
    <option value="plan_desc">plan reward ↓</option>
    <option value="plan_asc">plan reward ↑</option>
  </select>
  <input type="search" id="q" placeholder="过滤 query / 站点 / case_id">
  <label class="chk"><input type="checkbox" id="onlyImgs"> 只看有生成图的 plan</label>
  <span class="count" id="count"></span>
</div>
<main id="groups"></main>
<footer id="foot"></footer>
<div id="zoom"><img id="zoomImg" alt=""></div>
<script id="viz-data" type="application/json">__DATA__</script>
<script>
let VIZ = JSON.parse(document.getElementById('viz-data').textContent);
const state = { step: 'all', cid: 'all', sort: 'group_desc', q: '', onlyImgs: false };

const fmt = v => (v == null || isNaN(v)) ? '—' : (v >= 0 ? '+' : '') + Number(v).toFixed(2);
const esc = s => (s == null ? '' : String(s)).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const short = (s, n) => { s = (s || '').replace(/\s+/g, ' ').trim(); return s.length <= n ? s : s.slice(0, n - 1) + '…'; };

function renderHeader() {
  document.getElementById('runmeta').textContent =
    `${VIZ.run} · ${VIZ.run_dir} · 数据集 ${VIZ.dataset.name}（${VIZ.dataset.cases} 个 case）`;
  const items = [
    ['step 数', VIZ.step_count], ['case 数', VIZ.cases_count], ['G', VIZ.group_size],
    ['每 plan 图数', VIZ.imgs_per_plan], ['group 数', VIZ.groups.length],
    ['生成时间', VIZ.generated_at],
  ];
  document.getElementById('stats').innerHTML = items.map(([k, v]) => `<span class="stat">${esc(k)}<b>${esc(v)}</b></span>`).join('');
}

function caseLabel(g) {
  return `${g.query || '(无 query)'} · ${g.case_id.slice(-6)}`;
}

function renderControls() {
  const steps = [...new Set(VIZ.groups.map(g => g.step))].sort((a, b) => a - b);
  document.getElementById('steppills').innerHTML =
    `<span class="pill ${state.step === 'all' ? 'on' : ''}" data-step="all">全部</span>` +
    steps.map(s => `<span class="pill ${state.step === s ? 'on' : ''}" data-step="${s}">step ${s}</span>`).join('');
  const seen = new Map();
  VIZ.groups.forEach(g => { if (!seen.has(g.case_id)) seen.set(g.case_id, g); });
  document.getElementById('caseSel').innerHTML =
    `<option value="all">全部 case（${seen.size}）</option>` +
    [...seen.values()].map(g => `<option value="${g.case_id}">${esc(caseLabel(g))}</option>`).join('');
  document.getElementById('caseSel').value = state.cid;
  document.getElementById('sortSel').value = state.sort;
  document.getElementById('onlyImgs').checked = state.onlyImgs;
}

function visibleGroups() {
  const q = state.q.toLowerCase();
  let gs = VIZ.groups.filter(g =>
    (state.step === 'all' || g.step === state.step) &&
    (state.cid === 'all' || g.case_id === state.cid) &&
    (!q || (g.query + ' ' + g.site + ' ' + g.case_id + ' ' + (g.title || '')).toLowerCase().includes(q)));
  if (state.sort === 'group_desc') gs = gs.slice().sort((a, b) => b.reward_mean - a.reward_mean);
  if (state.sort === 'group_asc') gs = gs.slice().sort((a, b) => a.reward_mean - b.reward_mean);
  return gs;
}

function planOrder(samples) {
  const s = samples.slice();
  if (state.sort === 'plan_desc') s.sort((a, b) => b.ctr - a.ctr);
  else if (state.sort === 'plan_asc') s.sort((a, b) => a.ctr - b.ctr);
  else s.sort((a, b) => a.plan_idx - b.plan_idx);
  return s;
}

function rankMap(group) {
  const sorted = group.samples.slice().sort((a, b) => b.ctr - a.ctr);
  const m = new Map();
  sorted.forEach((s, i) => m.set(s.plan_idx, i + 1));
  return m;
}

function refsHtml(g) {
  if (!g.ref_image_rels || !g.ref_image_rels.length) return '';
  return `<div class="refs"><span class="lbl">参考图</span>` + g.ref_image_rels.map((p, i) =>
    `<figure><img loading="lazy" src="${esc(p)}" alt="参考图 ${i}" data-full="${esc(p)}">
       <figcaption>${esc(p.split('/').pop())}</figcaption></figure>`).join('') + `</div>`;
}

function imagesHtml(s) {
  if (!s.image_rels || !s.image_rels.length) return `<div class="imgrow"><div class="imgcell"><div class="imgbox"><span class="gone">该 plan 无生成图</span></div></div></div>`;
  return `<div class="imgrow">` + s.image_rels.map((rel, i) => {
    const ok = s.image_status[i] === 'ok';
    const name = (s.images[i] || '').split('/').pop() || `img${i + 1}`;
    const box = ok
      ? `<img loading="lazy" src="${esc(rel)}" alt="${esc(name)}" data-full="${esc(rel)}">`
      : `<span class="gone"><b>图已清理</b>原路径：<br>${esc(short(s.images[i] || name, 70))}</span>`;
    return `<div class="imgcell"><div class="imgbox">${box}</div>
      <div class="imgcap">${esc(name)}${ok ? '' : ' · 已清理'}</div></div>`;
  }).join('') + `</div>`;
}

function planHtml(g, s, rank) {
  const cls = rank === 1 ? 'r1' : rank === 2 ? 'r2' : rank === 3 ? 'r3' : 'r4';
  const rwCls = s.ctr >= 0 ? 'pos' : 'neg';
  const text = s.plan_text || '';
  const prompts = (s.prompts || []).map((p, i) =>
    `<details class="prompt"><summary><span class="k">图${i + 1} prompt</span>${esc(short(p, 92))}</summary>
       <div class="ptext">${esc(p)}</div></details>`).join('');
  return `<div class="plan">
    <div class="phead">
      <span class="rank ${cls}">组内 #${rank}/${g.samples.length}</span>
      <span class="rw ${rwCls}">${fmt(s.ctr)}</span>
      <span class="kv">adv ${fmt(s.adv)}</span>
      <span class="kv">tokens ${s.tokens}</span>
      <span class="kv">plan #${s.plan_idx}</span>
      ${s.parse_ok ? '' : '<span class="warn">解析失败</span>'}
    </div>
    <details ${text.length < 120 ? 'open' : ''}>
      <summary>${esc(short(text, 118) || '(无 plan 文本)')}</summary>
      <div class="ptext">${esc(text)}</div>
    </details>
    ${prompts ? `<div class="prompts">${prompts}</div>` : ''}
    ${imagesHtml(s)}
  </div>`;
}

function groupHtml(g) {
  const ranks = rankMap(g);
  const samples = planOrder(g.samples).filter(s =>
    !state.onlyImgs || (s.image_status || []).some(x => x === 'ok'));
  return `<section class="group">
    <div class="ghead">
      <span class="badge step">step ${g.step}</span>
      <span class="q">${esc(g.query || '(无 query)')}</span>
      ${g.url ? `<a class="site" href="${esc(g.url)}" target="_blank" rel="noreferrer">${esc(g.site)}</a>` : `<span class="kv">${esc(g.site)}</span>`}
      <span class="cid">case ${esc(g.case_id)}</span>
      <span class="gstat">
        <span>组均值 <b>${fmt(g.reward_mean)}</b></span>
        <span>标准差 <b>${Number(g.reward_std).toFixed(2)}</b></span>
        <span>G=<b>${g.samples.length}</b></span>
      </span>
    </div>
    ${refsHtml(g)}
    <div class="plans">
      ${samples.length ? samples.map(s => planHtml(g, s, ranks.get(s.plan_idx))).join('') : '<div class="empty">该组没有符合筛选条件的 plan</div>'}
    </div>
  </section>`;
}

function render() {
  const gs = visibleGroups();
  document.getElementById('groups').innerHTML = gs.length
    ? gs.map(groupHtml).join('')
    : '<div class="empty">没有符合筛选条件的 group</div>';
  const planCount = gs.reduce((n, g) => n + g.samples.length, 0);
  const imgTotal = gs.reduce((n, g) => n + g.samples.reduce((m, s) => m + (s.images || []).length, 0), 0);
  const imgOk = gs.reduce((n, g) => n + g.samples.reduce((m, s) => m + (s.image_status || []).filter(x => x === 'ok').length, 0), 0);
  document.getElementById('count').textContent =
    `显示 ${gs.length} 个 group · ${planCount} 个 plan · ${imgOk}/${imgTotal} 张生成图仍在盘上`;
  document.getElementById('foot').innerHTML =
    `图片按相对路径引用本页旁边的 refs/ 与 images/；生成图缺失时标注“图已清理”。` +
    `字段说明：ctr = reward model 打分；adv = reward − 组内均值；plan 标题/副标题源数据未提供。`;
}

function bind() {
  document.getElementById('steppills').addEventListener('click', e => {
    const p = e.target.closest('.pill'); if (!p) return;
    state.step = p.dataset.step === 'all' ? 'all' : Number(p.dataset.step);
    renderControls(); render();
  });
  document.getElementById('caseSel').addEventListener('change', e => { state.cid = e.target.value; render(); });
  document.getElementById('sortSel').addEventListener('change', e => { state.sort = e.target.value; render(); });
  document.getElementById('onlyImgs').addEventListener('change', e => { state.onlyImgs = e.target.checked; render(); });
  let t = null;
  document.getElementById('q').addEventListener('input', e => {
    clearTimeout(t); t = setTimeout(() => { state.q = e.target.value.trim(); render(); }, 180);
  });
  document.getElementById('groups').addEventListener('click', e => {
    const img = e.target.closest('img[data-full]'); if (!img) return;
    document.getElementById('zoomImg').src = img.dataset.full;
    document.getElementById('zoom').style.display = 'flex';
  });
  document.getElementById('zoom').addEventListener('click', () => { document.getElementById('zoom').style.display = 'none'; });
}

async function boot() {
  // file:// 下浏览器禁止 fetch 本地 json，用构建时内联的副本；http 下以 viz_manifest.json 为准。
  if (location.protocol.startsWith('http')) {
    try {
      const r = await fetch('./viz_manifest.json', { cache: 'no-store' });
      if (r.ok) VIZ = await r.json();
    } catch (err) { /* 回退到内联副本 */ }
  }
  renderHeader(); renderControls(); bind(); render();
}
boot();
</script>
</body>
</html>
"""


def build_for_run(run_dir):
    manifest = build_manifest(run_dir)
    viz_dir = os.path.join(os.path.dirname(os.path.abspath(run_dir)), "viz")
    with open(os.path.join(viz_dir, "viz_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    with open(os.path.join(viz_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(render_html(manifest))
    n_plans = sum(len(g["samples"]) for g in manifest["groups"])
    n_imgs = sum(len(s["images"]) for g in manifest["groups"] for s in g["samples"])
    n_ok = sum(1 for g in manifest["groups"] for s in g["samples"]
               for st in s["image_status"] if st == "ok")
    print(f"{manifest['run']}: {len(manifest['groups'])} groups · {n_plans} plans · "
          f"{n_ok}/{n_imgs} generated images on disk -> {viz_dir}")
    return viz_dir


def discover():
    runs = []
    for path in sorted(glob.glob(os.path.join(REPO, "outputs/rl/*/*/samples.jsonl"))):
        runs.append(os.path.dirname(path))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", help="目录，包含 samples.jsonl（如 outputs/rl/run_x/sub）")
    ap.add_argument("--discover", action="store_true", help="构建 outputs/rl/*/*/samples.jsonl 全部 run")
    args = ap.parse_args()
    if args.discover:
        dirs = discover()
        if not dirs:
            sys.exit("no samples.jsonl found under outputs/rl/*/*/")
    elif args.run_dir:
        dirs = [args.run_dir]
    else:
        ap.error("--run-dir or --discover required")
    for d in dirs:
        build_for_run(d)


if __name__ == "__main__":
    main()