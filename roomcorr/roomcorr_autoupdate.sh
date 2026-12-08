#!/bin/bash
# RoomCorr automatic update - run every few minutes by the LaunchAgent that 安裝自動更新.command installs.
#   * a new version on GitHub (main)  -> fast-forward this folder to it
#   * RoomCorr was running            -> close it and open the new version (otherwise it is not opened)
#   * nothing new / offline / local edits that the update would overwrite / local commits -> do nothing
# Log: ~/Library/Logs/RoomCorr-autoupdate.log
# (-i: the framework Python on macOS shows up as ".../MacOS/Python roomcorr_app.py", capital P)
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin:$PATH"
HERE="$(cd "$(dirname "$0")" && pwd)"          # .../dsp/roomcorr
REPO="$(cd "$HERE/.." && pwd)"                 # .../dsp
LOG="${ROOMCORR_AUTOUPDATE_LOG:-$HOME/Library/Logs/RoomCorr-autoupdate.log}"
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }
notify() { command -v osascript >/dev/null && osascript -e "display notification \"$1\" with title \"RoomCorr\"" >/dev/null 2>&1; }

cd "$REPO" || exit 0
[ "$(git rev-parse --abbrev-ref HEAD 2>/dev/null)" = "main" ] || exit 0          # only follow main
git fetch -q --no-tags origin main 2>>"$LOG" || exit 0                            # offline: try again later
LOCAL="$(git rev-parse HEAD)"
REMOTE="$(git rev-parse FETCH_HEAD)"
[ "$LOCAL" = "$REMOTE" ] && exit 0
if ! git merge-base --is-ancestor "$LOCAL" "$REMOTE"; then
  log "略過：這個資料夾有自己的 commit（$LOCAL），不會自動更新"
  exit 0
fi
RUNNING=0
pgrep -if "python[^ ]* .*roomcorr_app\.py" >/dev/null 2>&1 && RUNNING=1
# git refuses by itself when the update would overwrite local edits; nothing is lost
if ! OUT="$(git merge --ff-only -q "$REMOTE" 2>&1)"; then
  log "略過：無法更新（多半是有自己改過的檔案）：$(echo "$OUT" | head -3 | tr '\n' ' ')"
  exit 0
fi
NEW="$(git log --oneline -1)"
log "已更新：$NEW"
if [ "$RUNNING" = 1 ]; then
  pkill -if "python[^ ]* .*roomcorr_app\.py" 2>/dev/null
  sleep 2
  if [ -x "$HERE/.venv/bin/python" ]; then
    cd "$HERE" && nohup "$HERE/.venv/bin/python" roomcorr_app.py >/dev/null 2>&1 &
    log "已重新開啟 RoomCorr"
    notify "已更新並重新開啟：$NEW"
  else
    log "找不到 .venv，請先執行 Install_RoomCorr.command"
  fi
else
  notify "已更新到最新版本：$NEW"
fi
exit 0
