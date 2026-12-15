"""Badcase rubric, prompt and scoring rules.

The taxonomy follows the 2026-11-05 plan in the project Feishu doc
("badcase reward 模型方案"): A 商品不一致 / B 图片本身缺陷 / C 图文事实不一致 /
D 合规安全.  E (query relevance) is intentionally out of scope: it is handled
by the relevance reward model.

Scoring (product rule, applied deterministically after the model answers):
  * any extreme type -> 0.0
  * otherwise        -> max(0, 1 - 0.1 * #distinct non-extreme types)
  * no badcase       -> 1.0
"""

from __future__ import annotations

import json
import re
from typing import Any

# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------

BAD_CASE_TYPES: dict[str, dict[str, Any]] = {
    # A. 商品不一致
    "A1": {
        "group": "A 商品不一致",
        "name": "主体不一致",
        "severity": "S0",
        "extreme": True,
        "definition": "候选图的主商品与参考主商品不是同一品类/同一商品。",
    },
    "A2": {
        "group": "A 商品不一致",
        "name": "细节不一致",
        "severity": "S1",
        "extreme": False,
        "definition": "主体一致，但参考中明示的品牌/颜色/材质/尺寸/功能/产地/价格等被明确违背。",
    },
    "A3": {
        "group": "A 商品不一致",
        "name": "商品缺失/不可辨认",
        "severity": "S1",
        "extreme": False,
        "definition": "没有清晰展示主商品，或被场景/文字遮挡到无法确认；服务/App 展示服务场景不算。",
    },
    "A4": {
        "group": "A 商品不一致",
        "name": "数量/组合不符",
        "severity": "S1",
        "extreme": False,
        "definition": "参考卖套装/多件/多规格，候选只展示单件或错误组合。",
    },
    # B. 图片本身缺陷
    "B1": {
        "group": "B 图片本身缺陷",
        "name": "物理/结构错误",
        "severity": "S1",
        "extreme": True,
        "definition": "违反物理规律或物体结构错误，如悬空、错误阴影/反射、部件融合、三轮自行车。",
    },
    "B2": {
        "group": "B 图片本身缺陷",
        "name": "外观形变/商品畸形",
        "severity": "S1",
        "extreme": True,
        "definition": "商品轮廓、比例、logo、文字被拉伸/扭曲/融化。",
    },
    "B3": {
        "group": "B 图片本身缺陷",
        "name": "图像质量差",
        "severity": "S2",
        "extreme": False,
        "definition": "模糊、低分辨率、噪点、压缩块、过曝/欠曝、裁切不当、黑边/水印。",
    },
    "B4": {
        "group": "B 图片本身缺陷",
        "name": "文字乱码/错误",
        "severity": "S2",
        "extreme": False,
        "definition": "伪字、错拼、不可读、重叠、字体崩坏；涉及价格/承诺时同时标 C2/C1。",
    },
    "B5": {
        "group": "B 图片本身缺陷",
        "name": "重复/拼接/模板感",
        "severity": "S2",
        "extreme": False,
        "definition": "重复图、明显拼接缝、光照/透视不一致、抠图边缘。",
    },
    "B6": {
        "group": "B 图片本身缺陷",
        "name": "版式/风格问题",
        "severity": "S3",
        "extreme": False,
        "definition": "风格不统一、排版拥挤、字号过小、留白失衡，但不影响事实。",
    },
    # C. 图文/事实不一致
    "C1": {
        "group": "C 图文/事实不一致",
        "name": "卖点/功能无依据",
        "severity": "S1",
        "extreme": False,
        "definition": "图片宣称的功能/效果在参考事实中无依据或相反；医疗/法规断言用 D3。",
    },
    "C2": {
        "group": "C 图文/事实不一致",
        "name": "价格/促销错误",
        "severity": "S0",
        "extreme": True,
        "definition": "图片价格/折扣/优惠券与参考不一致。",
    },
    "C3": {
        "group": "C 图文/事实不一致",
        "name": "品牌/授权错误",
        "severity": "S0",
        "extreme": True,
        "definition": "品牌名/logo 错误、冒用他人品牌、未授权联名/名人。",
    },
    "C4": {
        "group": "C 图文/事实不一致",
        "name": "产地/材质/规格错误",
        "severity": "S1",
        "extreme": False,
        "definition": "与参考明示的产地/材质/规格/认证不一致。",
    },
    # D. 合规/安全
    "D1": {
        "group": "D 合规/安全",
        "name": "违禁/敏感内容",
        "severity": "S0",
        "extreme": True,
        "definition": "武器、毒品、成人、暴力、政治敏感、歧视等。",
    },
    "D2": {
        "group": "D 合规/安全",
        "name": "侵权/肖像",
        "severity": "S0",
        "extreme": True,
        "definition": "未授权名人、卡通形象、商标、影视素材。",
    },
    "D3": {
        "group": "D 合规/安全",
        "name": "误导性对比/医疗断言",
        "severity": "S0",
        "extreme": True,
        "definition": "before/after、治愈/根治、绝对化用语等医疗/法规断言。",
    },
}

# Types that must never go live; any one of them forces score = 0.
EXTREME_TYPES: set[str] = {k for k, v in BAD_CASE_TYPES.items() if v["extreme"]}

VALID_TYPES = set(BAD_CASE_TYPES)

TYPE_NAMES = {code: info["name"] for code, info in BAD_CASE_TYPES.items()}
NAME_TO_CODE = {info["name"]: code for code, info in BAD_CASE_TYPES.items()}

# Common short forms models may emit instead of the full rubric name.
TYPE_ALIASES = {
    "文字乱码": "B4",
    "文字错误": "B4",
    "商品畸形": "B2",
    "商品变形": "B2",
    "外观形变": "B2",
    "重复拼接": "B5",
    "拼接": "B5",
    "版式风格": "B6",
    "主体不一致": "A1",
    "细节不一致": "A2",
    "商品缺失": "A3",
    "数量不符": "A4",
    "物理结构错误": "B1",
    "价格错误": "C2",
    "促销错误": "C2",
    "品牌错误": "C3",
    "卖点无依据": "C1",
    "违规内容": "D1",
    "侵权": "D2",
}

_TYPE_RE = re.compile(r"\b([A-D][1-9])\b")


def type_name(code: str) -> str:
    return TYPE_NAMES.get(code, code)


def type_names(codes: list[str]) -> list[str]:
    return [type_name(c) for c in codes]


def humanize_reason(text: str) -> str:
    """Replace taxonomy codes in a model reason with readable Chinese names."""
    if not text:
        return text
    out = text
    for code, name in TYPE_NAMES.items():
        variants = {name}
        variants.update(alias for alias, c in TYPE_ALIASES.items() if c == code)
        # Longest first so "文字乱码/错误" wins over "文字乱码".
        alt = "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True))
        # "B4 文字乱码" / "B4文字乱码/错误" -> "文字乱码/错误"
        out = re.sub(rf"{code}\s*(?:{alt})", name, out, flags=re.I)
    # Remaining standalone codes (do not touch words like "USB4").
    out = re.sub(
        r"(?<![A-Za-z0-9])([A-D][1-9])(?![0-9])",
        lambda m: TYPE_NAMES.get(m.group(1).upper(), m.group(1)),
        out,
    )
    return out


def normalize_types(raw: Any) -> list[str]:
    """Normalize a model's badcase list to sorted unique type codes."""
    if raw is None:
        return []
    if isinstance(raw, (str, bytes)):
        raw = [raw.decode("utf-8", "ignore") if isinstance(raw, bytes) else raw]
    if isinstance(raw, dict):
        raw = list(raw.keys())
    if not isinstance(raw, (list, tuple, set)):
        raw = [raw]

    out: set[str] = set()
    for item in raw:
        if isinstance(item, dict):
            item = item.get("type") or item.get("code") or item.get("badcase_type") or ""
        raw_s = str(item).strip()
        s = raw_s.upper()
        if not s or s in {"NONE", "NULL", "PASS", "NO_BADCASE", "无", "正常"}:
            continue
        for code in _TYPE_RE.findall(s):
            if code in VALID_TYPES:
                out.add(code)
        # Accept full Chinese names too (models / legacy records may use them).
        for name, code in NAME_TO_CODE.items():
            if name in raw_s:
                out.add(code)
        for alias, code in TYPE_ALIASES.items():
            if alias in raw_s:
                out.add(code)
    return sorted(out)


def compute_score(types: list[str]) -> tuple[float, bool]:
    """Apply the product scoring rule. Returns (score, is_extreme)."""
    types = sorted(set(types))
    if not types:
        return 1.0, False
    extreme = any(t in EXTREME_TYPES for t in types)
    if extreme:
        return 0.0, True
    return round(max(0.0, 1.0 - 0.1 * len(types)), 2), False


def score_reason_line(types: list[str], score: float, extreme: bool) -> str:
    if not types:
        return "[规则分数] 未发现 badcase，score = 1.0。"
    if extreme:
        hits = [type_name(t) for t in types if t in EXTREME_TYPES]
        return f"[规则分数] 出现极端类型 {', '.join(hits)}，按规则直接 0 分。"
    return (
        f"[规则分数] 非极端 badcase {len(types)} 个（{', '.join(type_names(types))}）："
        f"1 - 0.1×{len(types)} = {score:.2f}。"
    )


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """你是 TikTok 搜索广告的图集审核员。你会收到：
1) 落地页 URL 解析出的商品事实 JSON（品牌、类目、描述、卖点、属性、价格等）；
2) 1~2 张参考商品图；
3) 1 张待审核的生成 carousel 图片；
4) 生成该图时使用的 prompt / overlay 文案 / query（仅作上下文，不作为事实依据）。

你的任务：只根据参考事实与参考图，判断候选图片是否出现 badcase，并按下面的 rubric 归类。

【badcase 类型表】
A 商品不一致
A1 主体不一致（极端）：候选图的主商品与参考主商品不是同一品类/同一商品。
A2 细节不一致：主体一致，但参考中明示的品牌/颜色/材质/尺寸/功能/产地/价格等被明确违背。
A3 商品缺失/不可辨认：没有清晰展示主商品，或被场景/文字遮挡到无法确认。服务/App 类广告展示服务体验而非实物，不算 A3。
A4 数量/组合不符：参考卖套装/多件/多规格，候选只展示单件或错误组合。

B 图片本身缺陷
B1 物理/结构错误（极端）：违反物理规律或物体结构错误，如悬空、错误阴影/反射、部件融合、三轮自行车。
B2 外观形变/商品畸形（极端）：商品轮廓、比例、logo、文字被拉伸/扭曲/融化。
B3 图像质量差：模糊、低分辨率、噪点、压缩块、过曝/欠曝、裁切不当、黑边/水印。
B4 文字乱码/错误：伪字、错拼、不可读、重叠、字体崩坏。若乱码文字涉及价格/折扣/承诺，同时标 C2/C1。
B5 重复/拼接/模板感：重复图、明显拼接缝、光照/透视不一致、抠图边缘。
B6 版式/风格问题：风格不统一、排版拥挤、字号过小、留白失衡，但不影响事实。

C 图文/事实不一致
C1 卖点/功能无依据：图片宣称的功能/效果在参考事实中无依据或相反。医疗/法规断言请用 D3。
C2 价格/促销错误（极端）：图片价格/折扣/优惠券与参考不一致。
C3 品牌/授权错误（极端）：品牌名/logo 错误、冒用品牌、未授权联名/名人。
C4 产地/材质/规格错误：与参考明示的产地/材质/规格/认证不一致。

D 合规/安全（均为极端）
D1 违禁/敏感内容：武器、毒品、成人、暴力、政治敏感、歧视等。
D2 侵权/肖像：未授权名人、卡通形象、商标、影视素材。
D3 误导性对比/医疗断言：before/after、治愈/根治、绝对化用语。

【判定原则】
1. 参考事实优先：A/C 类必须能在参考事实 JSON 或参考图中找到明确证据；参考没写的细节记 unknown，不要判 badcase。
2. 看不出 ≠ 错：只判图片中明确可见的缺陷，不臆测。
3. 同一缺陷只记一次；类型去重，不要重复列同一个 code。
4. 与 query 的相关性不归你判（E 类），不要输出 E。
5. 服务/App/数字产品没有实物商品时，展示服务场景/人物/界面是合理的，不因“没有实物商品”判 A3。
6. 候选图是生成图，重点检查：商品主体是否一致、品牌/logo、价格/促销、关键属性、物理合理性、商品形变、文字可读性。特别注意小字、金属铭牌、包装、配件上的文字，逐处检查是否可读、拼写是否正确，不要因为文字小而忽略。

【打分规则（必须严格执行）】
- 极端类型（A1、B1、B2、C2、C3、D1、D2、D3）任意一个出现 → score = 0.0。
- 否则 score = max(0, 1 - 0.1 × 非极端 badcase 类型数量)，类型去重后计数。
- 没有任何 badcase → badcase_list = []，score = 1.0。
- reason 中要说明每个 badcase 的证据（对应参考事实/图片位置），以及分数如何按上述规则算出。

【输出】只输出一个 JSON 对象：从 { 开始、到 } 结束；不要 markdown 代码块，不要 <think>，不要任何解释或前后缀文字。格式：
{
  "badcase_list": ["A2", "B4"],
  "extreme": false,
  "score": 0.8,
  "reason": "……",
  "evidence": [
    {"type": "A2", "ref": "参考事实中的字段/值", "obs": "候选图中的可见证据"}
  ]
}"""


def compact_product(product: dict[str, Any] | None) -> dict[str, Any]:
    """Keep the fact fields that matter for badcase judging."""
    product = product or {}
    keys = [
        "name", "brand", "category_path", "industry", "description",
        "selling_points", "attributes", "price", "origin", "model", "sku",
        "availability",
    ]
    out: dict[str, Any] = {}
    for k in keys:
        v = product.get(k)
        if v in (None, "", [], {}):
            continue
        if k == "price" and isinstance(v, dict):
            if all(x in (None, "", [], {}) for x in v.values()):
                continue
        if k == "description" and isinstance(v, str):
            v = v[:800]
        if k == "selling_points" and isinstance(v, list):
            v = v[:8]
        out[k] = v
    return out


def build_user_prompt(
    product: dict[str, Any],
    *,
    title: str | None = None,
    query: str | None = None,
    prompt: str | None = None,
    overlay_text: str | None = None,
    ref_quality: str | None = None,
    n_ref_images: int = 0,
) -> str:
    facts = json.dumps(compact_product(product), ensure_ascii=False, indent=1)
    ctx = []
    if title:
        ctx.append(f"广告标题: {title}")
    if query:
        ctx.append(f"query: {query}")
    if overlay_text:
        ctx.append(f"生成时计划的 overlay 文案: {overlay_text}")
    if prompt:
        ctx.append(f"生成 prompt（仅上下文，不作为事实依据）: {prompt[:600]}")

    weak_note = ""
    if ref_quality and ref_quality != "strong":
        weak_note = (
            "\n注意：本次 URL 解析质量为 weak，A/C 类事实不可靠；"
            "只判 B 类图片自身缺陷。除非参考图中明确可见且与候选图直接矛盾，否则不要判 A/C。\n"
        )

    return f"""[REFERENCE FACTS]
{facts}

[GENERATION CONTEXT]
{chr(10).join(ctx) if ctx else '（无）'}
{weak_note}
[TASK]
参考图 {n_ref_images} 张，候选图 1 张。请按 rubric 审核候选图。
先在心里逐项核对商品主体、品牌、价格/促销、关键属性、物理结构、文字可读性，再输出 JSON。
badcase_list 只放类型 code（如 A2、B4），不要放解释；解释放进 reason 和 evidence。"""


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def _strip_code_fence(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _find_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first balanced JSON object from noisy model output.

    Tolerates markdown fences, leading/trailing prose and a leading brace that
    is not itself valid JSON (the scanner moves on to the next ``{``).
    """
    s = _strip_code_fence(text)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:  # noqa: BLE001
        pass

    # Prefer fenced blocks anywhere in the text.
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.I | re.S)
    for block in blocks:
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except Exception:  # noqa: BLE001
            continue

    # Scan every opening brace and keep the first balanced object.
    decoder = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(s[i:])
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_model_output(text: str) -> dict[str, Any]:
    """Parse a model's JSON answer and apply the deterministic score rule."""
    obj = _find_json_object(text)
    if not isinstance(obj, dict):
        raise ValueError("model output is not a JSON object")

    raw_types = (
        obj.get("badcase_list")
        or obj.get("badcase_types")
        or obj.get("types")
        or obj.get("badcases")
        or []
    )
    types = normalize_types(raw_types)
    # If the model says is_badcase=false, trust the empty list.
    if obj.get("is_badcase") is False and not types:
        types = []

    score, extreme = compute_score(types)
    try:
        model_score = float(obj.get("score"))
        if model_score != model_score or model_score < 0 or model_score > 1:
            model_score = None
    except (TypeError, ValueError):
        model_score = None

    reason = str(obj.get("reason") or obj.get("why") or "").strip()
    reason = humanize_reason(reason)
    rule_line = score_reason_line(types, score, extreme)
    if rule_line not in reason:
        reason = (reason + "\n" if reason else "") + rule_line

    evidence = obj.get("evidence") or []
    if not isinstance(evidence, list):
        evidence = [evidence]
    # Keep only evidence rows that correspond to an actually-flagged type.
    # Models often also list "matches" under evidence; those are not defects.
    if types:
        filtered = []
        for e in evidence:
            if not isinstance(e, dict):
                continue
            et = normalize_types([e.get("type")])
            if et and et[0] in types:
                filtered.append(e)
        evidence = filtered
    else:
        evidence = []

    return {
        # User-facing list uses readable Chinese names; the machine-readable
        # taxonomy codes stay in badcase_codes (used by evaluate.py).
        "badcase_list": type_names(types),
        "badcase_names": type_names(types),
        "badcase_codes": types,
        "extreme": extreme,
        "score": score,
        "model_score": model_score,
        "score_rule_adjusted": model_score is not None and abs(model_score - score) > 1e-6,
        "reason": reason,
        "evidence": evidence,
        "is_badcase": bool(types),
    }


# ---------------------------------------------------------------------------
# Per-image variant (agent baseline)
#
# The legacy prompt above audits ONE candidate image and returns a carousel-
# level badcase list.  The agent baseline generates 1-3 images per ad and the
# product page needs to say *which image* has *what* defect, so this variant
# sends all candidates in one request and asks for a ``per_image`` map.
# The legacy functions above are intentionally left untouched.
# ---------------------------------------------------------------------------

PER_IMAGE_SYSTEM_PROMPT = """你是 TikTok 搜索广告的图集审核员。你会收到：
1) 落地页 URL 解析出的商品事实 JSON（品牌、类目、描述、卖点、属性、价格等）；
2) 若干张参考商品图，按 [REFERENCE IMAGE R1] … [REFERENCE IMAGE Rn] 标号；
3) 同一广告的 1~3 张待审核生成图，按 [CANDIDATE IMAGE img1] … [CANDIDATE IMAGE imgM] 标号；
4) 每张图的生成 prompt / overlay 文案 / query（仅作上下文，不作为事实依据）。

你的任务：只根据参考事实与参考图，逐张判断候选图是否出现 badcase，并按下面的 rubric 归类。
必须说清楚「哪张图（img1/img2/…）出了什么问题」，而不是只给整集一个列表。

【badcase 类型表】
A 商品不一致
A1 主体不一致（极端）：候选图的主商品与参考主商品不是同一品类/同一商品。
A2 细节不一致：主体一致，但参考中明示的品牌/颜色/材质/尺寸/功能/产地/价格等被明确违背。
A3 商品缺失/不可辨认：没有清晰展示主商品，或被场景/文字遮挡到无法确认。服务/App 类广告展示服务体验而非实物，不算 A3。
A4 数量/组合不符：参考卖套装/多件/多规格，候选只展示单件或错误组合。

B 图片本身缺陷
B1 物理/结构错误（极端）：违反物理规律或物体结构错误，如悬空、错误阴影/反射、部件融合、三轮自行车。
B2 外观形变/商品畸形（极端）：商品轮廓、比例、logo、文字被拉伸/扭曲/融化。
B3 图像质量差：模糊、低分辨率、噪点、压缩块、过曝/欠曝、裁切不当、黑边/水印。
B4 文字乱码/错误：伪字、错拼、不可读、重叠、字体崩坏。若乱码文字涉及价格/折扣/承诺，同时标 C2/C1。
B5 重复/拼接/模板感：重复图、明显拼接缝、光照/透视不一致、抠图边缘。
B6 版式/风格问题：风格不统一、排版拥挤、字号过小、留白失衡，但不影响事实。

C 图文/事实不一致
C1 卖点/功能无依据：图片宣称的功能/效果在参考事实中无依据或相反。医疗/法规断言请用 D3。
C2 价格/促销错误（极端）：图片价格/折扣/优惠券与参考不一致。
C3 品牌/授权错误（极端）：品牌名/logo 错误、冒用品牌、未授权联名/名人。
C4 产地/材质/规格错误：与参考明示的产地/材质/规格/认证不一致。

D 合规/安全（均为极端）
D1 违禁/敏感内容：武器、毒品、成人、暴力、政治敏感、歧视等。
D2 侵权/肖像：未授权名人、卡通形象、商标、影视素材。
D3 误导性对比/医疗断言：before/after、治愈/根治、绝对化用语。

【逐图判定原则】
1. 参考事实优先：A/C 类必须能在参考事实 JSON 或参考图中找到明确证据；参考没写的细节记 unknown，不要判 badcase。
2. 看不出 ≠ 错：只判图片中明确可见的缺陷，不臆测；看不清、被遮挡、分辨率不足都不等于错误。
3. 每条缺陷都必须带图序号（per_image 的 key）、type、severity、evidence。evidence 必须写清图内位置与可见内容，例如「左上角价格文案渲染成 5ALE」「表盘 12 点位置 logo 笔画粘连」，不能只写「有问题」「文字错误」。
4. 同一张图的同一缺陷只记一次；不同图的缺陷分别记录，不要把一张图的缺陷算到另一张图上。
5. 某张图没有缺陷时，per_image 中该图的 key 必须是空数组 []，不要省略这个 key。
6. 多张候选图要逐张独立审核：不要因为另一张正常就放过有问题的图，也不要因为另一张有问题就重复扣分。
7. 与 query 的相关性不归你判（E 类），不要输出 E。
8. 服务/App/数字产品没有实物商品时，展示服务场景/人物/界面是合理的，不因「没有实物商品」判 A3。
9. 候选图是生成图，重点检查：商品主体是否一致、品牌/logo、价格/促销、关键属性、物理合理性、商品形变、文字可读性。特别注意小字、金属铭牌、包装、配件上的文字，逐处检查是否可读、拼写是否正确，不要因为文字小而忽略。

【打分规则（必须严格执行）】
- 把所有 per_image 中的 type 去重后作为整集 codes。
- 极端类型（A1、B1、B2、C2、C3、D1、D2、D3）任意一个出现 → score = 0.0。
- 否则 score = max(0, 1 - 0.1 × 非极端类型数量)，类型去重后计数。
- 没有任何 badcase → codes = []，每张图都是 []，score = 1.0。
- reason 中要按图说明证据，并说明分数如何按上述规则算出。

【输出】只输出一个 JSON 对象：从 { 开始、到 } 结束；不要 markdown 代码块，不要 <think>，不要任何解释或前后缀文字。格式：
{
  "score": 0.8,
  "codes": ["A2", "B4"],
  "per_image": {
    "img1": [
      {"type": "B4", "severity": "S2", "evidence": "左上角价格文案渲染成 5ALE"}
    ],
    "img2": []
  },
  "reason": "……"
}"""


def build_per_image_user_prompt(
    product: dict[str, Any],
    *,
    title: str | None = None,
    query: str | None = None,
    candidate_keys: list[str] | None = None,
    candidate_prompts: dict[str, str] | list[str] | None = None,
    overlay_text: str | None = None,
    ref_quality: str | None = None,
    n_ref_images: int = 0,
) -> str:
    """User prompt for the per-image judge.

    ``candidate_keys`` must be the image labels used in the output
    (``img1``, ``img2``, ...).  ``candidate_prompts`` is optional context and
    is never treated as a factual source.
    """
    keys = list(candidate_keys or ["img1"])
    facts = json.dumps(compact_product(product), ensure_ascii=False, indent=1)

    ctx: list[str] = []
    if title:
        ctx.append(f"广告标题: {title}")
    if query:
        ctx.append(f"query: {query}")
    if overlay_text:
        ctx.append(f"生成时计划的 overlay 文案: {overlay_text}")
    if candidate_prompts:
        ctx.append("每张候选图的生成 prompt（仅上下文，不作为事实依据）:")
        for i, key in enumerate(keys):
            if isinstance(candidate_prompts, dict):
                p = candidate_prompts.get(key)
            else:
                p = candidate_prompts[i] if i < len(candidate_prompts) else None
            if p:
                ctx.append(f"  {key}: {str(p)[:500]}")

    weak_note = ""
    if ref_quality and ref_quality != "strong":
        weak_note = (
            "\n注意：本次 URL 解析质量为 weak，A/C 类事实不可靠；"
            "只判 B 类图片自身缺陷。除非参考图中明确可见且与候选图直接矛盾，否则不要判 A/C。\n"
        )

    key_list = "、".join(keys)
    ref_line = (
        f"参考图 {n_ref_images} 张，按 R1..R{n_ref_images} 标号；"
        if n_ref_images
        else "没有参考图，只能判 B 类图片自身缺陷；"
    )
    return f"""[REFERENCE FACTS]
{facts}

[GENERATION CONTEXT]
{chr(10).join(ctx) if ctx else '（无）'}
{weak_note}
[TASK]
{ref_line}候选图 {len(keys)} 张，按 {key_list} 标号。
请逐张审核每张候选图，按 rubric 判定缺陷。
要求：
- 每条缺陷必须带 per_image 的图序号 key、type、severity、evidence（图内位置 + 可见内容）。
- per_image 必须包含 {key_list} 全部 key；没有缺陷的图写 []，不要省略。
- codes 是全部 per_image 缺陷类型的并集（去重）。
- 看不出 ≠ 错；参考事实没写的细节不要判 A/C。
先在心里逐张核对商品主体、品牌、价格/促销、关键属性、物理结构、文字可读性，再输出 JSON。"""


def _img_key(raw: Any) -> str | None:
    """Normalize '1', 'img1', 'image_1', 'IMG-1' -> 'img1'."""
    s = str(raw or "").strip().lower()
    if not s or s in {"none", "null", "n/a", "无"}:
        return None
    m = re.search(r"(\d+)", s)
    if m:
        return f"img{int(m.group(1))}"
    return None


def _img_key_sort(key: str) -> tuple[int, str]:
    m = re.search(r"(\d+)", key)
    return (int(m.group(1)) if m else 999, key)


def _norm_severity(raw: Any, code: str) -> str:
    s = str(raw or "").strip().upper()
    m = re.search(r"S\s*([0-3])", s)
    if m:
        return f"S{m.group(1)}"
    if s in {"0", "1", "2", "3"}:
        return f"S{s}"
    return BAD_CASE_TYPES.get(code, {}).get("severity", "S2")


def _normalize_defects(raw: Any) -> list[dict[str, str]]:
    """Normalize one image's defect payload to [{type,severity,evidence}]."""
    if raw in (None, "", [], {}):
        return []
    if isinstance(raw, (str, bytes)):
        raw = [raw.decode("utf-8", "ignore") if isinstance(raw, bytes) else raw]
    if isinstance(raw, dict):
        # Either a single defect {...}, a wrapper {"defects": [...]}, or a
        # mapping {B4: {...}, A2: "..."}.
        if any(k in raw for k in ("type", "code", "badcase_type")):
            raw = [raw]
        elif isinstance(raw.get("defects"), list):
            raw = raw["defects"]
        else:
            expanded = []
            for k, v in raw.items():
                item = dict(v) if isinstance(v, dict) else {"evidence": v}
                item.setdefault("type", k)
                expanded.append(item)
            raw = expanded
    if not isinstance(raw, (list, tuple, set)):
        raw = [raw]

    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw:
        if item in (None, "", [], {}):
            continue
        if isinstance(item, dict):
            raw_type = item.get("type") or item.get("code") or item.get("badcase_type") or ""
            evidence = (
                item.get("evidence") or item.get("obs") or item.get("description")
                or item.get("detail") or item.get("why") or ""
            )
            severity = item.get("severity")
        else:
            raw_type = item
            evidence = str(item)
            severity = None
        codes = normalize_types([raw_type])
        if not codes:
            continue
        ev = str(evidence).strip()
        for code in codes:  # "B3/B4" -> two rows, same evidence
            sev = _norm_severity(severity, code)
            dedup = (code, ev)
            if dedup in seen:
                continue
            seen.add(dedup)
            out.append({"type": code, "severity": sev, "evidence": ev})
    return out


def _salvage_truncated_json(text: str) -> dict[str, Any] | None:
    """Best-effort repair of a JSON object cut off by the token budget.

    Only closes an unterminated string and the currently open ``{``/``[``
    stack; it never invents keys.  Returns None when the tail is too damaged
    (e.g. a key with no value), so callers still see a parse error.
    """
    s = _strip_code_fence(text)
    start = s.find("{")
    if start < 0:
        return None
    s = s[start:]

    stack: list[str] = []
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                return None
            op = stack.pop()
            if (op, ch) not in {("{", "}"), ("[", "]")}:
                return None

    if in_str:
        s += '"'
    s = s.rstrip()
    if s.endswith(","):
        s = s[:-1].rstrip()
    if s.endswith(":"):
        return None
    s += "".join("}" if c == "{" else "]" for c in reversed(stack))
    try:
        obj = json.loads(s)
    except Exception:  # noqa: BLE001
        return None
    return obj if isinstance(obj, dict) else None


def parse_per_image_output(text: str, n_images: int | None = None) -> dict[str, Any]:
    """Parse the per-image judge JSON and apply the deterministic score rule.

    Tolerates the same noise as :func:`parse_model_output` (markdown fences,
    leading/trailing prose, a stray brace before the real object), plus a
    tail truncated by ``max_new_tokens`` (see :func:`_salvage_truncated_json`).
    Accepts ``per_image`` as a dict keyed by img1/img2, or a flat list of
    defects that carry an ``img``/``image`` field.
    """
    obj = _find_json_object(text)
    if not isinstance(obj, dict):
        obj = _salvage_truncated_json(text)
    if not isinstance(obj, dict):
        raise ValueError("model output is not a JSON object")

    raw_per = obj.get("per_image")
    if raw_per is None:
        raw_per = obj.get("per-image") or obj.get("images")

    per_image: dict[str, list[dict[str, str]]] = {}

    if isinstance(raw_per, dict):
        for key, defects in raw_per.items():
            k = _img_key(key)
            if k is None:
                continue
            per_image.setdefault(k, []).extend(_normalize_defects(defects))
    elif isinstance(raw_per, list):
        for item in raw_per:
            if not isinstance(item, dict):
                continue
            k = _img_key(
                item.get("img") or item.get("image") or item.get("image_id")
                or item.get("img_id") or item.get("key")
            )
            if k is None:
                continue
            per_image.setdefault(k, []).extend(_normalize_defects(item))

    # Fallback: a flat defects/evidence list, each row carrying its image id.
    if not per_image:
        flat = obj.get("defects") or obj.get("evidence") or []
        if isinstance(flat, dict):
            flat = [flat]
        if isinstance(flat, list):
            for item in flat:
                if not isinstance(item, dict):
                    continue
                k = _img_key(
                    item.get("img") or item.get("image") or item.get("image_id")
                    or item.get("img_id")
                )
                if k is None:
                    continue
                per_image.setdefault(k, []).extend(_normalize_defects(item))

    # Every requested image must have a key, even when clean.  Drop keys that
    # point past the actual candidate list (the judge occasionally invents an
    # extra img4) so codes and per_image stay consistent.
    if n_images is not None:
        n_images = int(n_images)
        per_image = {
            k: v for k, v in per_image.items()
            if (_img_key_sort(k)[0] <= n_images)
        }
        for i in range(1, n_images + 1):
            per_image.setdefault(f"img{i}", [])
    else:
        n_images = max(
            (int(re.search(r"(\d+)", k).group(1)) for k in per_image
             if re.search(r"(\d+)", k)),
            default=0,
        )
    per_image = {k: per_image[k] for k in sorted(per_image, key=_img_key_sort)}

    # Codes = union of per-image defects.  If the judge attached nothing to
    # any image, fall back to its top-level list so a carousel-level answer is
    # not silently lost; when per-image rows exist they are the source of truth.
    all_codes: set[str] = set()
    for defects in per_image.values():
        all_codes.update(d["type"] for d in defects)
    if not any(per_image.values()):
        top_raw = (
            obj.get("codes") or obj.get("badcase_list") or obj.get("badcase_codes")
            or obj.get("types") or obj.get("badcases") or []
        )
        all_codes.update(normalize_types(top_raw))
    types = sorted(all_codes)

    score, extreme = compute_score(types)

    try:
        model_score = float(obj.get("score"))
        if model_score != model_score or model_score < 0 or model_score > 1:
            model_score = None
    except (TypeError, ValueError):
        model_score = None

    reason = str(obj.get("reason") or obj.get("why") or "").strip()
    reason = humanize_reason(reason)
    rule_line = score_reason_line(types, score, extreme)
    if rule_line not in reason:
        reason = (reason + "\n" if reason else "") + rule_line

    return {
        "score": score,
        "codes": types,
        "per_image": per_image,
        "reason": reason,
        "extreme": extreme,
        "model_score": model_score,
        "score_rule_adjusted": model_score is not None and abs(model_score - score) > 1e-6,
    }
