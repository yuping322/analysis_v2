#!/bin/zsh
# Idempotent installer for st_history PIT backfill launchd job (macOS).
# 装/查/卸本目录下 com.example.analysis_v2.st-history-backfill.plist.
# 用法: ./setup-launchd.sh {install|verify|remove|logs}
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRIPT_DIR:h:h}}"
LAUNCH_AGENTS="${HOME}/Library/LaunchAgents"
LOG_DIR="${PROJECT_ROOT}/logs"
PLIST="${SCRIPT_DIR}/com.example.analysis_v2.st-history-backfill.plist"
LABEL="com.example.analysis_v2.st-history-backfill"

_red()   { print -- "\033[31m$*\033[0m"; }
_green() { print -- "\033[32m$*\033[0m"; }
_yellow(){ print -- "\033[33m$*\033[0m"; }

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
  dst="${LAUNCH_AGENTS}/${LABEL}.plist"
  if [[ -e "${dst}" ]] && ! diff -q "${PLIST}" "${dst}" > /dev/null 2>&1; then
    _yellow "updating ${dst} (content changed)"
  elif [[ -e "${dst}" ]]; then
    _green "${dst} already up-to-date"
  else
    _green "copying ${PLIST} -> ${dst}"
  fi
  cp "${PLIST}" "${dst}"
  launchctl load -w "${dst}" 2>&1 || _yellow "launchctl load returned non-zero (maybe already loaded)"
  _green "\nDone. Verify with: $0 verify"
}

do_verify() {
  local all_ok=1
  if launchctl print "gui/$(id -u)/${LABEL}" >/dev/null 2>&1; then
    _green "✓ ${LABEL} loaded"
  else
    _red "✗ ${LABEL} NOT loaded"
    all_ok=0
  fi
  local dst="${LAUNCH_AGENTS}/${LABEL}.plist"
  if [[ -e "${dst}" ]]; then
    _green "✓ ${dst} exists"
  else
    _red "✗ ${dst} missing"
    all_ok=0
  fi
  [[ -d "${LOG_DIR}" ]] && _green "✓ ${LOG_DIR} exists" || { _red "✗ ${LOG_DIR} missing"; all_ok=0; }
  return $((1 - all_ok))
}

do_remove() {
  if launchctl print "gui/$(id -u)/${LABEL}" >/dev/null 2>&1; then
    launchctl unload "${LAUNCH_AGENTS}/${LABEL}.plist" 2>&1 || true
  fi
  [[ -e "${LAUNCH_AGENTS}/${LABEL}.plist" ]] && rm -f "${LAUNCH_AGENTS}/${LABEL}.plist" && _green "removed"
}

do_logs() {
  if [[ ! -d "${LOG_DIR}" ]]; then
    _yellow "${LOG_DIR} not present yet"
    return 0
  fi
  ls -1 "${LOG_DIR}"/st_history_backfill.{out,err,log} 2>/dev/null | xargs -I {} tail -F {}
}

case "${1:-help}" in
  install) do_install ;;
  verify)  do_verify ;;
  remove)  do_remove ;;
  logs)    do_logs ;;
  help|--help|-h|"") cat <<'USAGE'
usage: setup-launchd.sh {install|verify|remove|logs}
USAGE
  ;;
  *) _red "unknown command: $1"; exit 2 ;;
esac
