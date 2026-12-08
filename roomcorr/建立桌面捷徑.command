#!/bin/bash
# Double-click once: put a "RoomCorr" app on the Desktop.  Double-clicking it opens RoomCorr from this folder
# (first quietly updating to the latest version on GitHub when it can).  Delete it from the Desktop to remove it.
cd "$(dirname "$0")" || exit 1
HERE="$(pwd)"
APP="$HOME/Desktop/RoomCorr.app"
if [ ! -x "$HERE/.venv/bin/python" ]; then
  echo "這個資料夾還沒有 Python 環境（.venv）。請先執行一次 Install_RoomCorr.command"
  read -p "按 Enter 關閉"; exit 1
fi
cat > "$HERE/.desktop_launch.sh" <<EOF
#!/bin/bash
# Run by ~/Desktop/RoomCorr.app (made by 建立桌面捷徑.command).
cd "$HERE" || exit 1
if pgrep -if "python[^ ]* .*roomcorr_app\.py" >/dev/null 2>&1; then
  osascript -e 'display notification "RoomCorr 已經開著了（在選單列圖示裡）" with title "RoomCorr"'
  exit 0
fi
[ "\$(git -C .. rev-parse --abbrev-ref HEAD 2>/dev/null)" = "main" ] && \
  GIT_TERMINAL_PROMPT=0 git -C .. pull -q --ff-only origin main >/dev/null 2>&1
nohup "$HERE/.venv/bin/python" roomcorr_app.py >/dev/null 2>&1 &
EOF
chmod +x "$HERE/.desktop_launch.sh"
rm -rf "$APP"
if osacompile -o "$APP" -e "do shell script quoted form of \"$HERE/.desktop_launch.sh\""; then
  [ -f "$HERE/icon.icns" ] && cp "$HERE/icon.icns" "$APP/Contents/Resources/applet.icns" && touch "$APP"
  echo "✓ 已在桌面建立 RoomCorr。雙擊它就會開啟 RoomCorr（會先自動更新到最新版本）。"
else
  echo "✗ 建立失敗（上面是原因）。"
fi
read -p "按 Enter 關閉"
