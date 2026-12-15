"""生成 tmp/output/overview.md：扫描 tmp/output 下的训练/评估目录，汇总成一张索引表。

  python3 code/reward/ctr/script/make_outputs_overview.py
"""

import json
import os
import re

TASK_NOTE = {
    "imagegen_infer": "生图模型推理：单批 carousel → 生成图，用于人工/自动打分",
    "imagegen_diag": "生图链路诊断",
    "lib_diag": "库/依赖诊断",
    "plan_rm_auto": "plan-level CTR reward model 自动研究汇总（report.md）",
    "autoresearch": "自动研究实验族（r1/r2/r3 探索）",
    "relevance_clip_baseline": "relevance 模型基线",
    "relevance_clip_scale": "relevance 规模化训练",
    "relevance_clip_v12": "relevance v12",
    "relevance_clip_fusion": "relevance 特征融合",
    "relevance_clip_hard": "relevance 难例挖掘",
}


def _repo_root():
    p = os.path.dirname(os.path.abspath(__file__))
    while p != "/" and not os.path.exists(os.path.join(p, "PRD.md")):
        p = os.path.dirname(p)
    return p


REPO_ROOT = _repo_root()
OUT = os.path.join(REPO_ROOT, "tmp/output")

PURPOSE = {
    "full_v1": "基线模型：CLIP-B/32 + attention pooling",
    "ablate_vision": "消融：视觉分支置零",
    "ablate_struct": "消融：结构化特征置零",
    "ablate_text": "消融：title/query 分支置零",
    "diag_time": "切分诊断：按时间切分",
    "diag_random": "切分诊断：随机切分（上界参考）",
    "diag_campaign": "切分诊断：按 campaign 分组切分",
    "e1_clip_l14": "E1：换 CLIP ViT-L/14",
    "e1_l14_clean": "E1：CLIP-L/14（清理后重跑）",
    "e1_siglip_clean": "E1：SigLIP-base",
    "e1_siglip_large": "E1：SigLIP-large",
    "e2_text_layout": "E2-lite：图内文字区域布局统计（10 维）",
    "e3_image_stats": "E3：低层图像统计特征（14 维）",
    "e4_pool_pos": "E4：位置嵌入 + 首图单独头",
    "e5_transformer": "E5：图集内 2 层 self-attention",
    "e6_adapter": "E6-lite：融合向量上的 bottleneck adapter",
    "e7_crossattn": "E7：文本 query 对图像 token 的 cross-attention",
    "e8_listwise": "E8：同 campaign 组内 listwise softmax",
    "combo_l14_stats": "组合：CLIP-L/14 + 图像统计 + 文字布局",
    "combo_l14_transformer": "组合：CLIP-L/14 + 图集 Transformer（当时最优）",
    "combo_l14_pos": "组合：CLIP-L/14 + 位置/首图头",
    "combo_siglip_transformer": "组合：SigLIP-base + Transformer",
    "combo_siglip_large_transformer": "组合：SigLIP-large + Transformer",
    "big_v1_pool": "数据扩充 v1：all_v2 全量 + pooling",
    "big_v1_transformer": "数据扩充 v1：all_v2 全量 + Transformer",
    "big2_v1_pool": "数据扩充 v2：重切分 + pooling",
    "big2_v1_transformer": "数据扩充 v2：重切分 + Transformer",
    "big3_v1_pool": "数据扩充 v3：最终切分 + pooling",
    "big3_v1_transformer": "数据扩充 v3：最终切分 + Transformer",
    "big3_old_transformer": "数据扩充 v3：旧数据同切分对照 + Transformer",
    "big4_v1_pool": "数据扩充 v4：离线特征 + pooling",
    "big4_v1_transformer": "数据扩充 v4：离线特征 + Transformer",
    "big4_old_transformer": "数据扩充 v4：旧数据同切分对照",
    "big5_v1_pool": "数据扩充 v5：11.1 万训练对 + pooling",
    "big5_v1_transformer": "数据扩充 v5：11.1 万训练对 + Transformer",
    "big5_old_transformer": "数据扩充 v5：旧数据 1.9 万对照",
    "big6_ocr_pool": "E9：OCR 特征（按图片顺序）+ pooling",
    "big6_ocr_nopos": "E9 消融：OCR 特征但不给位置信息",
}


def stamp_to_dt(d):
    m = re.match(r"(\d{4})(\d{2})(\d{2})_?(\d{2})(\d{2})(\d{2})", d)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)}:{m.group(6)}" if m else d


def main():
    rows = []
    for d in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, d)
        sp = os.path.join(p, "settings.json")
        if not os.path.isdir(p) or not os.path.exists(sp):
            continue
        s = json.load(open(sp))
        done = {}
        dp = os.path.join(p, "done.json")
        if os.path.exists(dp):
            done = json.load(open(dp))
        name = s.get("run_name", d.split("_", 2)[-1])
        enc = os.path.basename(str(s.get("vision_emb_file") or "vision_emb.npz"))
        enc = enc.replace("vision_emb", "").replace(".npz", "").lstrip("_") or "B/32"
        extra = []
        if s.get("fusion", "concat") != "concat":
            extra.append("crossattn")
        if s.get("adapter"):
            extra.append("adapter")
        if s.get("loss_type", "pairwise") != "pairwise":
            extra.append("listwise")
        if s.get("ablate", "none") != "none":
            extra.append("ablate=" + s["ablate"])
        if s.get("use_ocr"):
            extra.append("ocr")
        setting = (f"{s.get('train_pairs')}/{s.get('val_pairs')}；{enc}；"
                   f"{s.get('vision_arch', 'pool')}" + ("；" + "/".join(extra) if extra else ""))
        # 选模口径（item 49 P0-6）：有内部验证集 → best_val_auc（早停选出的最优）；
        # 没有内部验证集（early_stopping=false）→ best_val_auc 为 null，报最后一步的 final_val_auc 并标"最后一步"
        if done.get("early_stopping") is False:
            auc = done.get("final_val_auc")
            auc_s = f"{auc:.4f}（最后一步）" if auc else "—"
        else:
            auc = done.get("best_val_auc")
            auc_s = f"{auc:.4f}" if auc else "—"
        rows.append((d, stamp_to_dt(d), name, PURPOSE.get(name, "—"), setting, auc_s))

    lines = [
        "# tmp/output 索引\n",
        "每次训练/评估生成一个 `日期_时间戳_任务名` 子目录。",
        "- 训练目录：`settings.json`（配置）、`metrics.jsonl`（逐步指标）、`best.pt`/`ckpt.pt`（模型）、`done.json`（结束状态）",
        "- 评估目录（`*_eval_*`）：`results.txt` + `eval_settings.json`，不参与实验页展示",
        "- 历史迁移：2026-11-05 按 PRD 重组目录，原 `reward/ctr/runs/*` 按 `settings.json` 的 `started_at` 重命名为当前目录名\n- 历史迁移：2026-11-25 把 143 个散落在 tmp/output 根目录的日志/临时目录清到 `tmp/`（manifest 已清理；2026-12-05 逐项清单见 `tmp/code_dev/20261204_仓库整理/TMP_REORG_APPENDIX.csv`），pairs 数据移到 `tmp/benchmark/20261001_20261030_feed/plan_pairs/`\n",
        "> 注意：表中 `best val AUC` 是各次训练**各自验证集**上的最优值，验证集不同时不能横向比较；"
        "标「最后一步」= 该次训练没有内部验证集、早停禁用（`done.json → early_stopping=false`），报的是最后一步的验证集 AUC。",
        "> 可比口径（同一严格 holdout + campaign 聚类 bootstrap）见下方「评估记录」。\n",
        "| 目录 | 启动时间 | 实验 | 目的 | 关键 setting（训练/验证对；编码器；结构） | best val AUC |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| `%s` | %s | %s | %s | %s | %s |" % r)

    lines += ["\n## 评估记录\n", "| 目录 | 时间 | 内容 |", "|---|---|---|"]
    for d in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, d)
        if not os.path.isdir(p) or "eval" not in d:
            continue
        rf = os.path.join(p, "results.txt")
        items = []
        if os.path.exists(rf):
            items = [ln.strip() for ln in open(rf) if "AUC=" in ln or "ΔAUC" in ln]
        content = "<br>".join(x.replace("|", "/") for x in items) if items else "—"
        lines.append("| `%s` | %s | %s |" % (d, stamp_to_dt(d), content))

    # 没有 settings.json 的 run 目录（推理/生成/诊断/评测之外的产物）
    others = []
    for d in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, d)
        if not os.path.isdir(p) or not re.match(r"^\d{8}_\d{6}_", d):
            continue
        if os.path.exists(os.path.join(p, "settings.json")) or "eval" in d:
            continue
        files = os.listdir(p)
        task = re.sub(r"^\d{8}_\d{6}_", "", d)
        others.append((d, stamp_to_dt(d), len(files), TASK_NOTE.get(task, "")))
    if others:
        lines += ["\n## 其他目录（推理/生成/诊断产物，无 settings.json）\n",
                  "| 目录 | 时间 | 文件数 | 说明 |", "|---|---|---|---|"]
        for d, dt, n, note in others:
            lines.append("| `%s` | %s | %d | %s |" % (d, dt, n, note or "—"))

    lines += ["\n## 目录规范（评审时按这个查）\n",
              "1. `tmp/output/` 根目录只允许 `YYYYMMDD_HHMMSS_任务名/` 子目录、`README.md`、`overview.md`、`rl/`、`_archive_submits/`、`_runtime_logs/`；不放任何散文件。",
              "2. 每个训练/评估/生成 run 一个目录，目录内放 `settings.json`（或 `eval_settings.json`）、`metrics.jsonl`、模型、`done.json`/`results.txt`、`run.log`。",
              "3. run 自包含：`submit/`（提交配置）、`logs/`（辅助日志；`run.log`/`probe.log` 等状态文件留在根）、结果文件、`README.md`；ckpt 保持原位并在 README 注明。",
              "4. 运行期临时日志放 `tmp/output/_runtime_logs/`；训练数据派生物（pairs csv/json、特征 npz）放 `tmp/benchmark/<数据集>/`。",
              "5. RL 保留 `tmp/output/rl/<run>/` 二级结构（代码约定）；测试目录归档在 `tmp/output/rl/_archive_probe_runs/`，未匹配提交包在 `tmp/output/_archive_submits/`。",
              "6. 新增 run 后要重跑本脚本刷新本文件；检查违规用 `python3 code/tools/check_outputs_layout.py`。",
              ""]

    with open(os.path.join(OUT, "overview.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {os.path.join(OUT, 'overview.md')}: {len(rows)} runs")


if __name__ == "__main__":
    main()
