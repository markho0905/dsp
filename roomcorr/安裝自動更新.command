#!/bin/bash
# Double-click once: install the background updater (macOS LaunchAgent).  Every 5 minutes it checks GitHub;
# when there is a new version it updates this folder and, if RoomCorr is open, reopens it.
# Remove it with 移除自動更新.command.
cd "$(dirname "$0")" || exit 1
HERE="$(pwd)"
LABEL="com.roomcorr.autoupdate"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
chmod +x "$HERE/roomcorr_autoupdate.sh"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>$HERE/roomcorr_autoupdate.sh</string>
  </array>
  <key>StartInterval</key><integer>300</integer>
  <key>RunAtLoad</key><true/>
  <key>AbandonProcessGroup</key><true/>
  <key>StandardOutPath</key><string>$HOME/Library/Logs/RoomCorr-autoupdate.log</string>
  <key>StandardErrorPath</key><string>$HOME/Library/Logs/RoomCorr-autoupdate.log</string>
</dict>
</plist>
EOF
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null
if launchctl bootstrap "gui/$(id -u)" "$PLIST"; then
  echo "✓ 已安裝自動更新：每 5 分鐘檢查一次 GitHub。"
  echo "  有新版本時會自動更新；RoomCorr 開著的話會關掉再用新版本開啟。"
  echo "  紀錄檔：~/Library/Logs/RoomCorr-autoupdate.log"
  echo "  要停用：雙擊 移除自動更新.command"
else
  echo "✗ 安裝失敗（上面是原因）。"
fi
read -p "按 Enter 關閉"
