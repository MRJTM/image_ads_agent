#!/bin/bash
# -*- coding: utf-8 -*-
# 批量训练 + arnold pod 回收自动恢复（调试机 4×H100 约 4–5h 被回收一次）。
#
# 做的事：
#   1. 按 runs 文件顺序跑 run；`done.json` 已存在的 run 直接跳过；
#   2. 每个 run 启动前检查 pod 是否存活（`mlx worker login <id> -- nvidia-smi`），
#      不存活就重新 `mlx worker launch` 申请 arnold 4×H100，等 ready 后继续，新 pod id 写入状态文件；
#   3. 单 run 统一用 `--resume auto` 拉起：有 `trainer_state.pt` 就续，没有就从头开始；
#   4. run 进程退出但没有 `done.json`、pod 掉线、或超时 → 记一次 attempt，重新 ensure pod 后再拉起；
#      同一 run 超过 `--max-attempts` 次仍未完成 → 标记 failed 并继续下一个 run（最终退出码 2）。
#
# runs 文件格式（每行一个 run，`|` 分隔，`#` 开头为注释）：
#   <run_id>|<out_dir>|<done_json>|<训练命令模板>
#   - 命令模板里用 `{out}` 占位 out_dir，`{resume}` 占位 `--resume auto`；
#   - `<done_json>` 写成 `-` 时默认用 `<out_dir>/done.json`。
#
# 示例（runs.txt）：
#   img_s42|tmp/output/20261212_ctr_img/img_s42|tmp/output/20261212_ctr_img/img_s42/dual_s42/seed42/done.json|.venv/bin/python -m code.reward.ctr.train.train_ctr_rm_v5_img --config code/reward/ctr/config/ctr_rm_v5_img_formal.yaml --name dual_s42 --seeds 42 --out {out} --device cuda {resume}
#
# 设备规则（owner 硬规则）：训练入口禁止静默回落 CPU。命令模板里没写 `--device` 时本脚本兜底补
# `--device cuda`；要 CPU smoke 必须自己显式写 `--device cpu --allow-cpu`。
#
# 用法：
#   bash code/reward/ctr/train/run_batch_with_recovery.sh --runs runs.txt
#   bash code/reward/ctr/train/run_batch_with_recovery.sh --runs runs.txt --dry-run
#   bash code/reward/ctr/train/run_batch_with_recovery.sh --status --state-dir tmp/output/_runtime_logs/ctr_recovery
#
# 可调（都有默认值）：
#   --state-dir DIR     状态文件 / 远程脚本 / exit code 的落盘目录（必须在共享盘 $M 下，默认见下）
#   --pod-wait SEC      重建 pod 后等待 ready 的上限（默认 1800）
#   --run-timeout SEC   单个 run 一次 attempt 的上限（默认 21600 = 6h；arnold 硬上限约 5h）
#   --max-relaunch N    整批最多重建 pod 次数（默认 10）
#   --max-attempts N    单个 run 最多 attempts（默认 3）
#   --poll SEC          监控轮询间隔（默认 30）
#   --no-relaunch       只监控现有 pod，不自动申请新 pod（用于人工换机后接管）
#
# 凭据/环境：
#   - `mlx` 需要在 PATH 中；如需 TLS 代理可先 `source $M/tmp/mlxenv.sh`（脚本会自动 source）；
#   - 重建命令可用环境变量 `CTR_RECOVERY_LAUNCH_CMD` 覆盖（默认 = shared_context 里验证过的 arnold 命令）。
#
# 已知边界：
#   - pod 换了 IP / 本地盘内容丢失都不影响续训：`trainer_state.pt` 与日志必须落在共享盘（本脚本用 $M 下路径）；
#   - 若 run 的 out_dir 在 pod 本地盘（/mnt/local/...），pod 回收后状态丢失，本脚本无法恢复——务必写共享盘；
#   - `mlx worker login` 的返回码不可靠（常态 143/255），存活判断只看 `nvidia-smi` 输出内容；
#   - 训练入口跑满 steps 后会删掉 trainer_state.pt（完成标记是 done.json）：若进程在「训练完 → 写 done.json 之前」
#     被杀，重试会从头训（打分/harness 阶段被杀也同理），这是已知取舍，避免状态文件常驻共享盘。
set -u

M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
cd "$M" || exit 1
[ -f "$M/tmp/mlxenv.sh" ] && source "$M/tmp/mlxenv.sh" 2>/dev/null

RUNS=""
STATE_DIR="$M/tmp/output/_runtime_logs/ctr_recovery"
POD_WAIT=1800
RUN_TIMEOUT=21600
MAX_RELAUNCH=10
MAX_ATTEMPTS=3
POLL=30
DRY_RUN=0
STATUS_ONLY=0
ALLOW_RELAUNCH=1
RUN_TAG=$(date -u +%Y%m%dT%H%M%S)
LAUNCH_CMD=${CTR_RECOVERY_LAUNCH_CMD:-"mlx worker launch --resourcetype arnold --usergroup creativity --queuename compute-375-aliyun.va-cloudnative-aigcp-creativity.minipod.malivagcppd.b-guarantee --gpu 4 --type H100-SXM-80GB --cpu 48 --memory 400 -- bash -lc 'sleep 36000'"}

# 只写 stderr + 日志文件（不要写 stdout：launch_pod/ensure_pod 用 $(...) 捕获函数输出，
# stdout 混进日志行会把 worker id 污染成整段文字）
log() { local m="[$(date -u +%FT%TZ)] $*"; printf '%s\n' "$m" >&2; printf '%s\n' "$m" >> "$STATE_DIR/recovery.log"; }

usage() { sed -n '2,50p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --runs) RUNS=${2:?}; shift 2 ;;
    --state-dir) STATE_DIR=${2:?}; shift 2 ;;
    --pod-wait) POD_WAIT=${2:?}; shift 2 ;;
    --run-timeout) RUN_TIMEOUT=${2:?}; shift 2 ;;
    --max-relaunch) MAX_RELAUNCH=${2:?}; shift 2 ;;
    --max-attempts) MAX_ATTEMPTS=${2:?}; shift 2 ;;
    --poll) POLL=${2:?}; shift 2 ;;
    --no-relaunch) ALLOW_RELAUNCH=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --status) STATUS_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "未知参数：$1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "$STATE_DIR" "$STATE_DIR/scripts" "$STATE_DIR/exit" "$STATE_DIR/logs"
STATE_FILE="$STATE_DIR/state.env"
touch "$STATE_FILE"

state_get() { sed -n "s/^$1=//p" "$STATE_FILE" 2>/dev/null | tail -1; }
relaunches=$(state_get relaunches); relaunches=${relaunches:-0}
state_set() {
  local k=$1 v=$2
  if grep -q "^$k=" "$STATE_FILE" 2>/dev/null; then
    sed -i "s|^$k=.*|$k=$v|" "$STATE_FILE"
  else
    printf '%s=%s\n' "$k" "$v" >> "$STATE_FILE"
  fi
}

print_status() {
  echo "state file: $STATE_FILE"
  sed -n '1,200p' "$STATE_FILE"
  if [ -n "$RUNS" ] && [ -f "$RUNS" ]; then
    echo "--- runs ---"
    while IFS='|' read -r id out donef cmd; do
      case "$id" in ''|\#*) continue ;; esac
      [ "$donef" = "-" ] && donef="$out/done.json"
      if [ -e "$donef" ]; then echo "  $id  DONE    ($donef)"; else echo "  $id  PENDING"; fi
    done < "$RUNS"
  fi
}

if [ "$STATUS_ONLY" = 1 ]; then print_status; exit 0; fi
[ -n "$RUNS" ] || { echo "缺少 --runs <file>（或 --status）" >&2; usage; exit 2; }
[ -f "$RUNS" ] || { echo "runs 文件不存在：$RUNS" >&2; exit 2; }

# ------------------------------------------------------------------ pod 存活 / 重建
pod_alive() {
  local w=$1 out
  [ -n "$w" ] || return 1
  out=$(timeout 90 mlx worker login "$w" -- nvidia-smi 2>&1) || true
  printf '%s' "$out" | grep -qE 'NVIDIA-SMI|H100|A100|GPU [0-9]'
}

worker_ids() { mlx worker list 2>/dev/null | awk 'NR>1 && $1 ~ /^[0-9]+$/ {print $1}' | sort -u; }

launch_pod() {
  local before after out id cand tries=0
  before=$(worker_ids)
  log "重建 pod：$LAUNCH_CMD"
  out=$(eval "$LAUNCH_CMD" 2>&1) || true
  printf '%s\n' "$out" >> "$STATE_DIR/relaunch.log"
  while [ "$tries" -lt 6 ]; do
    sleep 10
    after=$(worker_ids)
    # 首选：worker list 里新出现的 id（最可靠，不受 launch 输出格式影响）
    id=$(comm -13 <(printf '%s\n' "$before") <(printf '%s\n' "$after") | sort -n | tail -1)
    # 次选：launch 输出里最后一个数字，且确实出现在 worker list（防止把时间戳当 id）
    if [ -z "$id" ]; then
      cand=$(printf '%s' "$out" | grep -oE '[0-9]{6,}' | tail -1)
      if [ -n "$cand" ] && printf '%s\n' "$after" | grep -qx "$cand"; then id=$cand; fi
    fi
    [ -n "$id" ] && break
    tries=$((tries + 1))
  done
  [ -n "$id" ] || { log "重建失败：解析不到新 worker id（见 $STATE_DIR/relaunch.log）"; return 1; }
  state_set worker_id "$id"
  state_set worker_started_at "$(date -u +%FT%TZ)"
  echo "$id"
}

ensure_pod() {
  local w deadline
  w=$(state_get worker_id)
  if pod_alive "$w"; then echo "$w"; return 0; fi
  [ "$ALLOW_RELAUNCH" = 1 ] || { log "pod ${w:-?} 不可用，且 --no-relaunch 已禁用重建"; return 1; }
  relaunches=$(( ${relaunches:-0} + 1 ))
  [ "$relaunches" -le "$MAX_RELAUNCH" ] || { log "已达 --max-relaunch=$MAX_RELAUNCH，放弃"; return 1; }
  state_set relaunches "$relaunches"
  w=$(launch_pod) || return 1
  deadline=$(( $(date +%s) + POD_WAIT ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if pod_alive "$w"; then log "pod $w ready"; echo "$w"; return 0; fi
    sleep 20
  done
  log "pod $w 在 ${POD_WAIT}s 内未 ready"
  return 1
}

# ------------------------------------------------------------------ 单 run
run_one() {
  local id=$1 out=$2 donef=$3 cmd=$4
  local exitf="$STATE_DIR/exit/${id}.code"
  local script="$STATE_DIR/scripts/${id}.sh"
  local attempt prev real
  prev=$(state_get "run.${id}.attempts"); attempt=${prev:-0}
  real=${cmd//\{out\}/$out}
  real=${real//\{resume\}/--resume auto}
  # 模板里没写 {resume} / --resume 时兜底补上：本脚本的存在意义就是「每次都带 auto 续训」
  case " $real " in *" --resume "*) ;; *) real="$real --resume auto" ;; esac
  # 训练入口默认必须是 GPU：模板没写 --device 时兜底补 --device cuda（CPU 只能显式 --device cpu --allow-cpu）
  case " $real " in *" --device "*) ;; *) real="$real --device cuda" ;; esac
  if [ "$DRY_RUN" = 1 ]; then
    # 干跑：只打印解析后的命令，绝不碰 pod（不 login、不 launch）
    log "[dry-run] run $id out=$out done=$donef"
    log "[dry-run]   cmd: $real"
    return 0
  fi
  while :; do
    if [ -e "$donef" ]; then
      log "run $id 已有 done.json：跳过"
      state_set "run.${id}.status" done
      return 0
    fi
    attempt=$((attempt + 1))
    state_set "run.${id}.attempts" "$attempt"
    if [ "$attempt" -gt "$MAX_ATTEMPTS" ]; then
      log "run $id 超过 --max-attempts=$MAX_ATTEMPTS，标记 failed"
      state_set "run.${id}.status" failed
      return 1
    fi
    local w
    w=$(ensure_pod) || { log "run $id：无法获得可用 pod"; state_set "run.${id}.status" failed; return 1; }

    local rlog="$STATE_DIR/logs/${id}.attempt${attempt}.log"
    {
      echo '#!/bin/bash'
      printf 'cd %q\n' "$M"
      printf '%s\n' "$real"
      printf 'echo $? > %q\n' "$exitf"
    } > "$script"
    rm -f "$exitf"
    log "run $id attempt $attempt on pod $w → $rlog"
    log "  cmd: $real"
    timeout 120 mlx worker login "$w" -- bash -lc "setsid nohup bash $script > $rlog 2>&1 < /dev/null &" \
      >/dev/null 2>&1 || true

    local start rc
    start=$(date +%s)
    while :; do
      sleep "$POLL"
      if [ -e "$donef" ]; then
        log "run $id 完成（done.json 已出现）"
        state_set "run.${id}.status" done
        return 0
      fi
      if [ -f "$exitf" ]; then
        rc=$(cat "$exitf" 2>/dev/null || echo 1)
        log "run $id attempt $attempt 退出 rc=$rc 但没有 done.json；将重试"
        break
      fi
      if [ $(( $(date +%s) - start )) -gt "$RUN_TIMEOUT" ]; then
        log "run $id attempt $attempt 超过 --run-timeout=${RUN_TIMEOUT}s；将重试"
        break
      fi
      if ! pod_alive "$w"; then
        log "pod $w 在 run $id 运行中掉线；下一轮重建"
        state_set worker_id ""
        break
      fi
    done
  done
}

# ------------------------------------------------------------------ 主循环
log "=== recovery $RUN_TAG runs=$RUNS state=$STATE_DIR ==="
failed=0
while IFS='|' read -r id out donef cmd; do
  case "$id" in ''|\#*) continue ;; esac
  if [ -z "${out:-}" ] || [ -z "${cmd:-}" ]; then
    log "runs 文件行格式错误（需要 id|out|done|cmd）：$id"
    failed=$((failed + 1)); continue
  fi
  [ "$donef" = "-" ] && donef="$out/done.json"
  run_one "$id" "$out" "$donef" "$cmd" || failed=$((failed + 1))
done < "$RUNS"

if [ "$failed" -gt 0 ]; then
  log "批量结束：$failed 个 run 失败（见 $STATE_FILE）"
  exit 2
fi
log "批量结束：全部 run 完成"
exit 0