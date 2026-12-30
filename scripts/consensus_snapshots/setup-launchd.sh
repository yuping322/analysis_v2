#!/bin/zsh
# Idempotent installer for consensus_snapshot_collect + healthcheck launchd jobs (macOS).
# 装/查/卸本目录下所有 com.example.analysis_v2.*.plist。
# 用法:
#   ./setup-launchd.sh install   # 装 plist + launchctl load -w
#   ./setup-launchd.sh verify    # 检查 launchd / plist / log-dir 状态
#   ./setup-launchd.sh remove    # launchctl unload + 删 plist
#   ./setup-launchd.sh logs      # tail logs/consensus_snapshot_collect.{out,err}
set -euo pipefail

# SCRIPT_DIR = scripts/consensus_snapshots -> :h:h 退两级得到 analysis_v2 root
SCRIPT_DIR="${0:A:h}"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRIPT_DIR:h:h}}"
LAUNCH_AGENTS="${HOME}/Library/LaunchAgents"
LOG_DIR="${PROJECT_ROOT}/logs"
# 安装本目录下所有 com.example.analysis_v2.*.plist (collect + healthcheck)。
# collect: 工作日 16:35 触发, 抓 akshare 分析师评级快照
# healthcheck: 工作日 17:00 触发, 检查 collect 是否真有数据落盘
PLIST_FILES=(
  "${SCRIPT_DIR}/com.example.analysis_v2.consensus-snapshot-collect.plist"
  "${SCRIPT_DIR}/com.example.analysis_v2.consensus-snapshot-healthcheck.plist"
)

# zsh 默认 print 不解析 \033; 用 -e 显式开启 escape
# 不带 -r: 让 \033 被解析为 ESC (zsh 默认行为)
_red() { print -- "\033[31m$*\033[0m"; }
_green() { print -- "\033[32m$*\033[0m"; }
_yellow() { print -- "\033[33m$*\033[0m"; }

ensure_log_dir() {
  if [[ ! -d "${LOG_DIR}" ]]; then
    mkdir -p "${LOG_DIR}"
    _green "created ${LOG_DIR}"
  fi
}

ensure_launch_agents() {
  if [[ ! -d "${LAUNCH_AGENTS}" ]]; then
    mkdir -p "${LAUNCH_AGENTS}"
    _green "created ${LAUNCH_AGENTS}"
  fi
}

do_install() {
  ensure_log_dir
  ensure_launch_agents
  local plist label
  for plist in "${PLIST_FILES[@]}"; do
    label=$(basename "${plist}" .plist)
    dst="${LAUNCH_AGENTS}/${label}.plist"
    local rendered
    rendered=$(mktemp "${dst}.XXXXXX")
    if ! python3 "${SCRIPT_DIR}/../launchd/render_plist.py" "${plist}" "${PROJECT_ROOT}" > "${rendered}"; then
      rm -f "${rendered}"
      return 1
    fi
    if [[ -e "${dst}" ]] && cmp -s "${rendered}" "${dst}"; then
      rm -f "${rendered}"
      _green "${dst} already up-to-date"
    else
      mv "${rendered}" "${dst}"
      _green "updated ${dst}"
    fi
    launchctl load -w "${dst}" 2>&1 || _yellow "launchctl load returned non-zero for ${label} (maybe already loaded)"
  done
  _green "\nDone. Verify with: $0 verify"
}

do_verify() {
  local all_ok=1 plist label
  # launchctl list 会截断 > 52 字符的 label（macOS 已知行为）,
  # 改用 launchctl print 的 exit code 来判 loaded
  for plist in "${PLIST_FILES[@]}"; do
    label=$(basename "${plist}" .plist)
    if launchctl print "gui/$(id -u)/${label}" >/dev/null 2>&1; then
      _green "✓ ${label} loaded"
    else
      _red "✗ ${label} NOT loaded"
      all_ok=0
    fi
    dst="${LAUNCH_AGENTS}/${label}.plist"
    if [[ -e "${dst}" ]]; then
      _green "✓ ${dst} exists"
    else
      _red "✗ ${dst} missing"
      all_ok=0
    fi
  done
  [[ -d "${LOG_DIR}" ]] && _green "✓ ${LOG_DIR} exists" || { _red "✗ ${LOG_DIR} missing"; all_ok=0; }
  return $((1 - all_ok))
}

do_remove() {
  local plist label
  for plist in "${PLIST_FILES[@]}"; do
    label=$(basename "${plist}" .plist)
    # launchctl list 会截断长 label, 用 launchctl print 判 loaded
    if launchctl print "gui/$(id -u)/${label}" >/dev/null 2>&1; then
      launchctl unload "${LAUNCH_AGENTS}/${label}.plist" 2>&1 || true
    fi
    dst="${LAUNCH_AGENTS}/${label}.plist"
    [[ -e "${dst}" ]] && rm -f "${dst}" && _green "removed ${dst}"
  done
}

do_logs() {
  if [[ ! -d "${LOG_DIR}" ]]; then
    _yellow "${LOG_DIR} not present yet; no logs to tail"
    return 0
  fi
  ls -1 "${LOG_DIR}"/consensus_snapshot_collect.{out,err,log} 2>/dev/null | xargs -I {} tail -F {}
}

case "${1:-help}" in
  install) do_install ;;
  verify) do_verify ;;
  remove) do_remove ;;
  logs) do_logs ;;
  help|--help|-h|"") cat <<'USAGE'
usage: setup-launchd.sh {install|verify|remove|logs}
install   copy plist to ~/Library/LaunchAgents and launchctl load -w
verify    show launchctl / plist / log-dir status
remove    launchctl unload and rm plist
logs      tail logs/consensus_snapshot_{collect,healthcheck}.{out,err,log}
USAGE
  ;;
  *) _red "unknown command: $1"; exit 2 ;;
esac
