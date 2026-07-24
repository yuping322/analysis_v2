#!/bin/zsh
# Idempotent installer for the auction_0925 / open_0930 launchd jobs (macOS).
# usage:  ./setup-launchd.sh install   # 装并 load
#         ./setup-launchd.sh verify   # 查 launchctl list + plist 文件存在
#         ./setup-launchd.sh remove   # unload + 删 plist
#         ./setup-launchd.sh logs     # tail logs/auction-*.err / auction-*.out
#
# 默认 PROJECT_ROOT 用脚本所在仓库根；如不在标准位置，可通过 PROJECT_ROOT=... 覆盖。
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRIPT_DIR:h:h}}"
LAUNCH_AGENTS="${HOME}/Library/LaunchAgents"
LOG_DIR="${PROJECT_ROOT}/logs"
PLIST_0925="${SCRIPT_DIR}/com.example.analysis_v2.auction-0925.plist"
PLIST_0930="${SCRIPT_DIR}/com.example.analysis_v2.open-0930.plist"
LABEL_0925="com.example.analysis_v2.auction-0925"
LABEL_0930="com.example.analysis_v2.open-0930"

_red()   { print -r -- "\033[31m$*\033[0m"; }
_green() { print -r -- "\033[32m$*\033[0m"; }
_yellow() { print -r -- "\033[33m$*\033[0m"; }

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
  for src_label in "${PLIST_0925}:${LABEL_0925}" "${PLIST_0930}:${LABEL_0930}"; do
    src="${src_label%%:*}"
    label="${src_label##*:}"
    dst="${LAUNCH_AGENTS}/$(basename "${src}")"
    if [[ -e "${dst}" ]] && ! diff -q "${src}" "${dst}" > /dev/null 2>&1; then
      _yellow "updating ${dst} (content changed)"
    elif [[ -e "${dst}" ]]; then
      _green "${dst} already up-to-date"
    else
      _green "copying ${src} -> ${dst}"
    fi
    cp "${src}" "${dst}"
    launchctl load -w "${dst}" 2>&1 || _yellow "launchctl load returned non-zero for ${label} (maybe already loaded)"
  done
  _green "\nDone. Verify with: $0 verify"
}

do_verify() {
  local all_ok=1
  for label in "${LABEL_0925}" "${LABEL_0930}"; do
    if launchctl list | grep -q "${label}"; then
      _green "✓ ${label} loaded"
    else
      _red "✗ ${label} NOT loaded"
      all_ok=0
    fi
  done
  for plist in "${LAUNCH_AGENTS}/com.example.analysis_v2.auction-0925.plist" \
               "${LAUNCH_AGENTS}/com.example.analysis_v2.open-0930.plist"; do
    if [[ -e "${plist}" ]]; then
      _green "✓ ${plist} exists"
    else
      _red "✗ ${plist} missing"
      all_ok=0
    fi
  done
  [[ -d "${LOG_DIR}" ]] && _green "✓ ${LOG_DIR} exists" || { _red "✗ ${LOG_DIR} missing"; all_ok=0; }
  return $((1 - all_ok))
}

do_remove() {
  for label in "${LABEL_0925}" "${LABEL_0930}"; do
    if launchctl list | grep -q "${label}"; then
      launchctl unload "${LAUNCH_AGENTS}/$(echo "${label}" | tr ':' '/').plist" 2>&1 || true
    fi
    plist="${LAUNCH_AGENTS}/${label}.plist"
    [[ -e "${plist}" ]] && rm -f "${plist}" && _green "removed ${plist}"
  done
}

do_logs() {
  if [[ ! -d "${LOG_DIR}" ]]; then
    _yellow "${LOG_DIR} not present yet; no logs to tail"
    return 0
  fi
  ls -1 "${LOG_DIR}"/auction-*.{out,err} 2>/dev/null | xargs -I {} tail -F {}
}

case "${1:-help}" in
  install) do_install ;;
  verify)  do_verify ;;
  remove)  do_remove ;;
  logs)    do_logs ;;
  help|--help|-h|"")
    cat <<'USAGE'
usage: setup-launchd.sh {install|verify|remove|logs}
  install   copy plists to ~/Library/LaunchAgents and launchctl load -w
  verify    show launchctl / plist / log-dir status
  remove    launchctl unload and rm plists
  logs      tail logs/auction-*.{out,err}
USAGE
    ;;
  *) _red "unknown command: $1"; exit 2 ;;
esac
