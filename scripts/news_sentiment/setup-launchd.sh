#!/bin/zsh
# Idempotent installer for the news_sentiment_collect launchd job (macOS).
# usage: ./setup-launchd.sh install
#        ./setup-launchd.sh verify
#        ./setup-launchd.sh remove
#        ./setup-launchd.sh logs
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRIPT_DIR:h:h}}"
LAUNCH_AGENTS="${HOME}/Library/LaunchAgents"
LOG_DIR="${PROJECT_ROOT}/logs"
PLIST="${SCRIPT_DIR}/com.example.analysis_v2.news-sentiment-collect.plist"
LABEL="com.example.analysis_v2.news-sentiment-collect"

_red() { print -r -- "\033[31m$*\033[0m"; }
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
  dst="${LAUNCH_AGENTS}/$(basename "${PLIST}")"
  if [[ -e "${dst}" ]] && ! diff -q "${PLIST}" "${dst}" > /dev/null 2>&1; then
    _yellow "updating ${dst} (content changed)"
  elif [[ -e "${dst}" ]]; then
    _green "${dst} already up-to-date"
  else
    _green "copying ${PLIST} -> ${dst}"
  fi
  cp "${PLIST}" "${dst}"
  launchctl load -w "${dst}" 2>&1 || _yellow "launchctl load returned non-zero for ${LABEL} (maybe already loaded)"
  _green "\nDone. Verify with: $0 verify"
}

do_verify() {
  local all_ok=1
  if launchctl list | grep -q "${LABEL}"; then
    _green "✓ ${LABEL} loaded"
  else
    _red "✗ ${LABEL} NOT loaded"
    all_ok=0
  fi
  plist="${LAUNCH_AGENTS}/${LABEL}.plist"
  if [[ -e "${plist}" ]]; then
    _green "✓ ${plist} exists"
  else
    _red "✗ ${plist} missing"
    all_ok=0
  fi
  [[ -d "${LOG_DIR}" ]] && _green "✓ ${LOG_DIR} exists" || { _red "✗ ${LOG_DIR} missing"; all_ok=0; }
  return $((1 - all_ok))
}

do_remove() {
  if launchctl list | grep -q "${LABEL}"; then
    launchctl unload "${LAUNCH_AGENTS}/${LABEL}.plist" 2>&1 || true
  fi
  plist="${LAUNCH_AGENTS}/${LABEL}.plist"
  [[ -e "${plist}" ]] && rm -f "${plist}" && _green "removed ${plist}"
}

do_logs() {
  if [[ ! -d "${LOG_DIR}" ]]; then
    _yellow "${LOG_DIR} not present yet; no logs to tail"
    return 0
  fi
  ls -1 "${LOG_DIR}"/news_sentiment_collect.{out,err} 2>/dev/null | xargs -I {} tail -F {}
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
logs      tail logs/news_sentiment_collect.{out,err}
USAGE
  ;;
  *) _red "unknown command: $1"; exit 2 ;;
esac
