#!/bin/bash
# Double-click to run RoomCorr straight from this folder's source code (no rebuild needed after git pull).
# Needs the .venv that Install_RoomCorr.command creates in this folder.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "這個資料夾還沒有 Python 環境（.venv）。請先執行一次："
  echo "    bash \"$(pwd)/Install_RoomCorr.command\""
  read -p "按 Enter 關閉"; exit 1
fi
pkill -f roomcorr_app.py 2>/dev/null        # close a copy that is already running from source, if any
pkill -f RoomCorr.app 2>/dev/null
sleep 1
echo "從原始碼啟動 RoomCorr：$(pwd)"
exec .venv/bin/python roomcorr_app.py
