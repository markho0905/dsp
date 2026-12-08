#!/bin/bash
# Double-click: remove the background updater installed by 安裝自動更新.command.  RoomCorr itself is not touched.
LABEL="com.roomcorr.autoupdate"
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null
rm -f "$HOME/Library/LaunchAgents/$LABEL.plist"
echo "✓ 已移除自動更新。之後要更新，雙擊 更新並開啟_RoomCorr.command。"
read -p "按 Enter 關閉"
