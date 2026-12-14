#!/bin/bash
set -eu
umask 077
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
export GH_PROMPT_DISABLED=1 GH_NO_UPDATE_NOTIFIER=1
repo=superAngGao/tileops-weekly-report
root="$HOME/.local/state/tileops-weekly-report"
mkdir -p "$root"
exec 9>"$root/dispatch.lock"
flock -n 9 || exit 0
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
log "starting weekly.yml on main"
if [ -s "$HOME/.config/tileops-weekly-report/token" ]; then
    GH_TOKEN="$(cat "$HOME/.config/tileops-weekly-report/token")"
    export GH_TOKEN
fi
if ! gh auth token --hostname github.com >/dev/null 2>&1 && [ -z "${GH_TOKEN:-}" ]; then
    log "authentication unavailable"
    exit 1
fi
if [ "${1:-}" = "--check" ]; then
    gh api "repos/$repo" --jq '.permissions.push' | grep -qx true || { log "repository write access not confirmed"; exit 1; }
    gh api "repos/$repo/actions/workflows/weekly.yml" --jq .state | grep -qx active || { log "workflow not active"; exit 1; }
    log "access check passed, no dispatch"
    exit 0
fi
if timeout 60 gh workflow run weekly.yml --repo "$repo" --ref main -f snapshot_ref=snapshots; then
    log "dispatch accepted"
else
    log "dispatch failed"
    exit 1
fi
