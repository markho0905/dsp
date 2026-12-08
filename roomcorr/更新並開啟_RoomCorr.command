#!/bin/bash
# Double-click: update this folder to the latest version on GitHub (main), close a running RoomCorr, open it again.
# Same as 啟動_RoomCorr.command plus the update.  Needs the .venv that Install_RoomCorr.command creates.
cd "$(dirname "$0")" || exit 1
echo "更新 RoomCorr 到最新版本…"
if git -C .. pull --ff-only origin main; then
  echo "✓ 已是最新版本：$(git -C .. log --oneline -1)"
else
  echo
  echo "⚠ 無法自動更新（上面是原因）。常見原因："
  echo "  • 沒有網路，或連不到 GitHub"
  echo "  • 這個資料夾有自己改過、還沒存進 git 的檔案（git 不會覆蓋它們）"
  echo "    可以先執行：  cd \"$(cd .. && pwd)\" && git stash   再雙擊一次"
  read -p "按 Enter 用目前的版本開啟，或關閉視窗取消 "
fi
if [ ! -x .venv/bin/python ]; then
  echo "這個資料夾還沒有 Python 環境（.venv）。請先執行一次："
  echo "    bash \"$(pwd)/Install_RoomCorr.command\""
  read -p "按 Enter 關閉"; exit 1
fi
pkill -f roomcorr_app.py 2>/dev/null        # close the copy that is already running, if any
pkill -f RoomCorr.app 2>/dev/null
sleep 1
echo "從原始碼啟動 RoomCorr：$(pwd)"
exec .venv/bin/python roomcorr_app.py
