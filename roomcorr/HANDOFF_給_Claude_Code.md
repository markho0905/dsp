# RoomCorr 交接說明（給 Claude Code）

更新：2026-11-12 02:30。原始碼在 ~/Desktop/dsp/roomcorr（git repo 根目錄是 ~/Desktop/dsp，roomcorr 是其中的子資料夾；本檔也在此資料夾）。使用者以繁體中文溝通；回覆請用中文。
優先順序（使用者指示）：先把軟體的演算法與介面做好，做「通用」的功能；不要針對他房間的特定頻率做研究或調整，報告數據即可。

## 現況
- macOS 房間校正 App：PySide6 + numpy/scipy + sounddevice。量測 → 分析 → 目標曲線 → 濾波器 → 低頻控制 → 匯出，可即時切換校正。
- 聆聽鏈：Roon → BlackHole 2ch → RoomCorr → Audiolab 2.0（Omnia），48 kHz，緩衝 4096。裝置問題已解決。
- 安裝／重建：`bash Install_RoomCorr.command`（建 .venv、PyInstaller 打包到 /Applications/RoomCorr.app，約 5 分鐘）。
  重建前先 `pkill -f RoomCorr.app`。啟動／當機記錄在 ~/Library/Logs/RoomCorr.log。
- 直接以原始碼執行：`.venv/bin/python roomcorr_app.py`。
- 量測資料：~/Library/Application Support/RoomCorr/sessions；設定檔：…/profiles/<標準|夜間|電影>/；QSettings 網域 com.roomcorr.RoomCorr。
- REW 5.40 beta 的 API 開在 http://localhost:4735（/measurements、/measurements/{id}/impulse-response 等），可直接抓 IR 來分析。

## 檔案
- roomcorr.py：量測／FIR 設計核心（CLI：`python roomcorr.py selftest`）
- roomcorr_measure.py：掃頻與量測工作階段；roomcorr_analysis.py：Analysis（分析、報告、濾波器設計、auto_settings）
- roomcorr_dsp.py：rePhase 式區塊（分頻、PEQ、全通、延遲）、MSO／Bass Control 最佳化、低音管理組裝
- roomcorr_tf.py：光譜圖（每個頻率各自的高斯視窗）、瀑布圖（CSD）、decay_times、schroeder_rt、clarity、modal_decay
- roomcorr_firopt.py：FIR 工具的預測模型（Model）與一鍵最佳化（optimise）、評估表（metrics_table）
- roomcorr_engine.py：即時分割卷積引擎（單一程序、sd.Stream duplex）；Profile 載入
- roomcorr_app.py：MainWindow、頂欄、對話框（音訊、量測設定、進階設定）、匯出、自動最佳化
- roomcorr_pages.py：六頁（量測／分析／目標曲線／濾波器／低頻控制／匯出）
- roomcorr_tabs.py：FirToolTab（FIR 工具）、Worker、dspin（舊的 BassTab 已刪除）
- roomcorr_widgets.py：CurveWidget（曲線＋懸停讀值）、SpectrogramWidget、WaterfallWidget（3D）、LevelMeter
- roomcorr_theme.py：主題與自訂元件（Card、Segmented、Toggle、ToggleBanner、CapsuleToggle…）

## 介面（2026-11-12 整理後）
- **頂欄**（每頁共用）：標準／夜間／電影、校正開關、Bypass 按鈕。鍵盤 **B** 在任何頁面與對話框切換 Bypass：
  由 MainWindow.eventFilter 在 **ShortcutOverride** 階段處理（Qt 在交給輸入法之前送出，所以注音開著也有效）；
  焦點在真正的文字欄位（QLineEdit／可編輯 QTextEdit，非數字欄）時放行讓字母輸入。各頁原本重複的切換／Bypass 都已移除。
- **分析**：頻率響應／光譜圖／瀑布圖，可選校正前／後、全頻／低頻 15–500 Hz；量測矩陣；分析報告（含設計結果文字）。
  光譜圖 REW 式色階，圖上方「消散」色帶（降 20 dB 的時間，越久越紅）。瀑布圖為 REW 式 3D 曲面（2026-11-12 02:10 改為 numpy 軟體光柵：
  逐像素 Gouraud 色階、法線打光、Z 緩衝、每片切片描邊、前排與兩側布幕；低頻 61 片×420 點、全頻 41 片；0 ms 在最後方、頻率左低右高）：
  右鍵拖曳旋轉（拖曳中降解析度）、滾輪縮放、雙擊重設。注意深度比較要用 float32（曾因 float64/float32 混用造成整片網紋破洞）。
  校正後＝量測 IR 卷積目前濾波器的預測。計算在 Worker 執行緒，結果快取。
- **目標曲線**：預設／自訂（低頻增強、轉折、高頻傾斜、校正上限）、可拖曳的目標點。
- **濾波器**：相位類型、taps、取樣率、平滑、最大提升／衰減、MIMO、保留低頻能量；按鈕：進階設定…、FIR 工具…、預覽（到分析頁）、自動最佳化並套用。
- **低頻控制**：MSO（多低音砲）／Bass Control（衰減控制、限制最大提升；目標與提升上限改到目標曲線／濾波器頁）。
- **匯出**：資料夾、檔名預覽、確認儲存（同時存成目前模式設定檔並啟用）、存檔前試聽開關。
- **FIR 工具**（濾波器頁 → FIR 工具…）：區塊清單選取即可直接改數值，圖表 40 ms、試聽 400 ms 內更新；區塊可指定左／右／雙聲道；
  幅度／相位／群延遲 ×「預測聽感」／「只看這條鏈」；一鍵最佳化（參數：最大提升／衰減、EQ 數、IIR／線性相位分界、
  左右相位對齊、左右音量對齊、語音加權、低頻衰減加權）；評估表（RMS 偏差、左右差、L+R 一致性、群延遲起伏、
  低頻衰減、T20、C50／D50）；匯出 FIR（_L／_R 兩檔）、套用到設定檔（原檔 .bak）。鏈即時套用在播放上，按 B 比較。
- 所有圖表都有滑鼠懸停讀值。

## 演算法重點
- 音量對齊（2026-11-12 02:30）：Profile.mid_gain＝濾波器 300 Hz–3 kHz 的線性增益；level_match 開啟時引擎在 **Bypass 路徑**乘上
  這個增益（只衰減、不削波），濾波路徑不再提升。Engine.select(prof, ref) 的 ref 是 Bypass 要對齊的設定檔；頂欄 Bypass 按鈕顯示對齊 dB。
- Bypass 時間對齊（2026-12-03）：Profile.latency＝主聲道濾波器脈衝峰值位置（混合相位≈delay_ms、線性相位≈taps/2，
  取左右較小者，左右對齊延遲仍留在濾波器內）。引擎把輸入寫進 2 秒環形緩衝，Bypass 路徑讀延遲 latency 後的訊號，
  所以按 B 切換不會跳時間、交叉淡化不會疊出回音。Bypass 期間參考設定檔的卷積器持續運算，切回來即無縫；
  閒置過的卷積器重新啟用時先清空歷史。測試：`python roomcorr/tests/test_engine_bypass.py`。
- 預振鈴保護（2026-12-03，參考 Acourate 報告）：進階設定新增兩個選項，預設關閉，關閉時濾波器與舊版相同。
  · 分頻段縮小（guard_pre_bands）：先像舊版用一個共同比例縮到過關，再讓每個 octave 頻段各自把相位修正加回去
    （roomcorr_guard.limit_preringing_bands），結果保證不少於單一比例。報告列出每個頻段保留的百分比。
  · 濾波器本身的預振鈴（guard_pre_self，上限預設 −20 dB）：除了「濾波器×房間」在量測點的可聽預振鈴，也要求
    濾波器自己的可聽預振鈴（masked_preringing）在上限內；耳朵不在量測點時，房間抵消不一定成立（Naganov 的案例）。
  · 兩種模式共同修正：每個頻段的上限不會比「純最小相位濾波器在該頻段的水準 + 1 dB」更嚴，相位修正改不了的
    底噪（例如合成房間 31.5 Hz 約 −34 dB）不再讓整條相位修正被砍光。guard 結果多了 pre_floor。
- ICCC（roomcorr_tf.iccc）：左右喇叭在聆聽位置的反應，各自從直達聲前 1 ms 起算，0–10／0–20／0–80 ms 與 80 ms 後
  的正規化互相關（±1 ms 內取最大、只算同極性），FIR 工具評估表多四列。Acourate 的目標是 0–10 ms 超過 80%。
- 測試：`python roomcorr/tests/test_preringing_iccc.py`（約 10 秒）。
- 保留低頻能量（設定 keep_bass，roomcorr.design_filter）：300 Hz 以下以 1/f 加權讓修正量平均為 0（含 1.7 倍八度的過渡），
  目標曲線在低頻同步平移，回報用的 tgt 也跟著移；info['bass_off'] 記錄平移量。離線測試：左低頻平均 8.0→7.0 dB（關閉時 2.2）。
- 一鍵最佳化（roomcorr_firopt.optimise）：每聲道貪婪加 PEQ（f_iir 以下自然相位，以上線性相位），每個再用 L-BFGS-B 微調，最後聯合微調；
  誤差加權：凹陷 0.35、位置間差異大的頻段降權、300 Hz–4 kHz ×1.6、餘音長的頻段 ×1–3；提升碰到上限的區域不再重複加提升；
  相近濾波器合併。左右音量只衰減較大聲的一邊。左右相位：差分演化搜尋延遲（±1.5 ms）＋最多兩個全通（Q ≤ 1.2），
  目標是 30 Hz–1 kHz 的 L+R 合成一致性，群延遲增加有懲罰；全通若讓預測低頻餘音變長 >8% 就只保留延遲。
- ToggleBanner 曾在 paintEvent 內 setStyleSheet 造成無限重繪（GUI 100% CPU，音訊斷音），已改為狀態變化時才 restyle。
- Worker（QThread）曾在 run() 還沒結束時被 Python 回收（擁有者在 done/failed 槽裡把參照設為 None）→ Qt fatal「QThread: Destroyed
  while thread is still running」SIGABRT（2026-11-12 02:09 的崩潰）。現在 Worker 自己放在 Worker._alive 集合，finished 後才移除。

## 測試方法
- 離線 GUI：`QT_QPA_PLATFORM=offscreen`，patch `RA.MainWindow.start_audio = lambda self,*a,**k: None`，`w.save_cfg = lambda: None`；
  等 w.analysis／w.design_result 就緒後操作頁面、`grab().save()` 看圖。按鍵用 `QtTest.QTest.keyClick`。
- 計算 paint 事件數可抓重繪迴圈（每頁靜止時應只有個位數）。
- 實機：computer-use 的背景 AXPress 按不到自訂 NavButton，要用全螢幕滑鼠點擊；每批動作前先 `osascript -e 'tell application "RoomCorr" to activate'`。

## REW 1111 / 1111.2 分析（2026-11-11 量測）
- 1111.2（目前的濾波器）比 1111 好：20–80 Hz 平整度（去斜率標準差）左 3.3→0.8、右 4.0→1.5 dB；前振鈴 −57～−63 dB
  （1111 為 −31 dB）；C50 左 +18.1、右 +18.0 dB。
- 兩版共同：濾波後 20–200 Hz 比 bypass 低 8–10 dB；左右差 20–200 Hz 約 5 dB；左右 500 Hz–2 kHz 音量差約 3 dB（左大聲）；
  低頻 T20 63–125 Hz 約 0.4–0.5 s，其餘約 0.2 s。（只報告，不針對特定頻率調整。）

## 待確認／待辦
- B 鍵在注音輸入法下的實機驗證：離線測試通過，實機因螢幕休眠尚未親眼確認（最後一次重建 01:50 左右）。
- 3D 瀑布圖在實機的大小／流暢度；一鍵最佳化的結果只在離線預測驗證，尚未用 REW 重新量測。
- 低音砲功能沒有真實資料可測。

## MIMO 支援喇叭（2026-11-12，雲端 session）
- 舊版 `Analysis._mimo` 的問題（使用者回報「開 MIMO 後頻響更差」）：它只求解「左＋右總和」在三個量測點平坦（目標振幅 2×、所有位置共用同一個複數目標相位），
  再把解出的兩條濾波器當成左右各自的校正；單獨看任一喇叭時並沒有被校正，而且 300–510 Hz 用複數混合 SISO 與 MIMO 兩個不相干的解，會產生梳狀凹陷。
- 新版（Dirac ART 式）：每個來源聲道保留自己的 SISO 濾波器，另一顆喇叭多一條「支援路徑」（ds.hx["LR"]＝左聲道→右喇叭、["RL"]），
  在每個同時量到 L、R 的位置上以最小平方聯合求解（逐頻點 2×2），目標振幅不超過 SISO 平均已達到的 +3 dB（不硬填共同深谷），
  增益上限用「逐頻點加大正則化直到合規」而不是裁切。帶寬 `mimo_fmax`（預設 150 Hz，進階設定 60–300）、`mimo_support`（支援強度 0–100%）、
  `mimo_mode`：space＝空間一致（目標相位沿用 SISO 的相位，只修每個位置的幅度，預設）、decay＝餘音控制（目標為主喇叭直達聲相位，
  也抵消模態餘音；餘量多耗 3–5 dB，平均曲線可能略差）。
- 引擎本來就支援任意 input→output 路徑（MatrixConv／Profile outputs）；匯出時多兩個檔 `<slot>_L_fromR.wav`、`<slot>_R_fromL.wav`，
  設定檔資料夾改存 profile.json（save_multi_profile 支援每條路徑各自的 FIR：path 4-tuple (input, gain, h, suffix)）。
  試聽／預覽用 MainWindow.design_profile；低音管理 build_bass_system 的 main_h 可含 "LR"/"RL"，交叉路徑套同樣的高通與延遲。
- 顯示／預測都含支援路徑：Analysis.curves_for、_achieved、per[ch].after／stats（pairs 視窗）、AnalysisPage.ir_for（光譜圖／瀑布圖）、
  firopt.Model(hx=…)（FIR 工具的預測與評估表）。
- 測試：`python3 mimo_selftest.py`（合成矩形房間、兩喇叭共用模態、3 個位置；印出 SISO／兩種 MIMO 的每喇叭誤差、位置間差異、餘音）；
  `QT_QPA_PLATFORM=offscreen python3 mimo_gui_check.py --shots 目錄`（真的跑 MainWindow：分析→開 MIMO→匯出→Profile.from_folder→Engine 卷積，
  驗證左聲道單獨輸入時右喇叭在 40–120 Hz 有輸出、400 Hz 以上沒有）。合成房間結果（25–300 Hz）：
  SISO 每喇叭 RMS 7.1 dB／位置間 1.9 dB → 空間一致 6.0／1.5（餘量 −2 dB）→ 餘音控制 5.3／1.1、餘音 −6%（餘量 −5 dB）。
- 主喇叭目前只在位置 1–3（±30 cm）量測；MIMO 的效益隨位置數與分布增加，若要像 Dirac 一樣，量測流程應讓主喇叭也量 npos 個位置（待辦）。

## 模態等化（2026-11-30，雲端 session）
- 新模組 roomcorr_modal.py（Mäkivirta／Karjalainen 式）：不用房間尺寸，從量測 IR 直達聲後 30–730 ms 的低頻自由衰減（降取樣 1 kHz）
  用 matrix pencil 擬合衰減正弦，取多個模型階數都穩定出現的極點；以「150 ms 後還剩多少」排序強弱（大阻尼大振幅的共振不算）。
  detect_modes 分群容差 1.2 Hz（相鄰模態要保持分開，曾把 33／36 Hz 併成 34.3 Hz，零點落空反而讓餘音看起來更長）。
- 每段 = 零點放在該喇叭自己量到的極點、新極點同頻率但 T60 縮到目標（預設＝250 Hz–1 kHz 中頻餘音，限 0.2–0.5 s；
  進階設定可指定）；在模態頻率的衰減量 σ/σ' 最多 12 dB；每段都用該喇叭的量測驗證（1/6 倍頻程降 20 dB 時間至少縮短 10% 才採用）。
- Analysis.design：先把模態等化乘進量測（R.prep(Hs×M)）再設計原本的幅度／相位修正，最後兩者串接，避免同一個峰被削兩次。
  ds.modal_used、ds.decay（中央位置預測餘音）、design_text 與分析報告（房間模態清單、中頻正常餘音）。設定：modal、modal_t60（0＝自動）、modal_fmax。
- 測試：`python3 modal_selftest.py`（合成房間：偵測對照理論模態、餘音 −4%）；mimo_gui_check.py 也開模態等化跑完整流程。
  使用者 11/29 REW Bypass 量測（單一位置）預測：右喇叭 30–250 Hz 最長餘音 265→227 ms、中位數 137→133 ms（混合相位）；
  最小相位 268→233、130→119 ms；增益不變。左喇叭只採用 63 Hz 一段（其他段驗證未通過）。
- 注意：MIMO「空間一致」會抵銷部分餘音改善（設計文字會提示）；以縮短餘音為主時只開模態等化或用 MIMO「餘音控制」。
- 主喇叭量測位置數（量測設定 npos_main，3–9，預設 3）：tasks_for(n_subs, n_pos, n_main) 讓主喇叭在位置 4..n_main 也量 L、R（不量 L+R），
  分析、MIMO、模態等化自動使用所有位置；位置 4 以後統一叫「位置 N（聆聽區內自訂）」。MainWindow.tasks() 是唯一的任務清單來源。
- 自訂名稱（2026-11-30）：量測頁上方「量測資料」下拉選單可切換舊量測，按鈕「新量測…／重新命名…／另存新檔…」都會問名稱
  （roomcorr_measure.safe_name 去掉 / \ : * ? " < > | 等字元，同名自動加 -2）；第一次量測時也會先問名稱。
  匯出頁新增「檔名」欄（export_cfg["names"][slot]，每個模式各自記住），按「確認儲存」時會再問一次；檔案是 檔名_L.wav、檔名_R.wav（MIMO 另有 _fromR／_fromL）。
  切換量測時背景分析／設計若還在跑，結果會被丟棄並重算（a_for／d_for），不會把舊資料的結果蓋到新資料上。

## 保護機制（2026-12-01，全部是選項，預設關閉；關閉時濾波器與之前逐位元相同，已驗證 20 組設計）
- 新模組 roomcorr_guard.py，接在 roomcorr.design_filter 內，順序：位置一致性 → 低頻只削不補 → 軟限幅 → 提升斜率 → 預振鈴。
  設定：guard_confidence、guard_bass（guard_bass_hz 0＝自動：1 倍頻程平滑後回到中頻 −6 dB 以內的最低頻率）、guard_soft、
  guard_slope_on／guard_slope（只限制提升的斜率，削減不限，房間模態仍可窄削）、guard_pre／guard_pre_db（預設值 −30 dB）。
  info[ch]["guard"] 記錄每一步做了什麼，design_text 有「保護機制」一行。
- 預振鈴的定義（研究後決定）：不用單一的「主峰前能量比」（被低頻主導，又把用來抵消房間延遲能量的濾波器前響應也算進去）。
  改為「聆聽位置聽到的、超出遮蔽時間的預振鈴」：濾波器 × 每個量測位置的響應，分 31.5 Hz–8 kHz 八度頻段（因果帶通＋Hilbert 包絡），
  取比主到達早於該頻段預遮蔽時間（≤100 Hz 20 ms，≥1 kHz 2 ms，中間對數內插）的最大包絡，相對該頻段峰值的 dB，取所有位置與頻段最差者。
  超過上限就把超額相位修正依 1, .8, .64 … 0 縮小。依據：預遮蔽約 1.5–20 ms；群延遲 200 Hz 以下 >10 ms 不易察覺、300 Hz 以上 1–3 ms 可察覺
  （Blauert & Laws；Liski/Mäkivirta/Välimäki）；Dirac 論文稱約 −30 dB 以下不敏感（未經證實）。
  量法驗證：未校正量測 −63～−78 dB、最小相位 −38～−54 dB、預設混合相位 −15～−22 dB（63／125 Hz）；使用者 REW 實測 1129 版 −12～−19 dB，吻合。


## 新增功能（2026-12-01，參考 DRC-FIR／DRCDesigner；全部預設關閉＝原演算法逐位元相同）
在「濾波器 → 進階設定…」下方「新增功能」區塊，設定存在各模式的 slot settings：
- **校正強度** `strength`（原本／輕／中／強）：DRC minimal/soft/normal/strong 概念。同時設定幅度視窗（Analysis.data_for(cycles,tmax)，有快取）、
  相位視窗、後振鈴截斷（STRENGTHS 表）。個別勾選的相位視窗／頻率相依截斷優先。
- **相位修正改用較短視窗** `ep_window/ep_cycles/ep_tmax_ms`：excess_phase 改用短視窗的 Hv/coh（DRC 的 EP 視窗），幅度仍用原視窗。
- **頻率相依截斷** `fd_trunc/fd_pre_cycles/fd_post_cycles`：roomcorr.fd_truncate，DRC 的 ISPE（預振鈴）／RT（後振鈴）；
  以 fdw 相同手法（多視窗頻譜依頻率內插）。混合相位的預振鈴上限＝min(30 ms, 延遲)。
- （軟性增益上限 soft_knee 已移除：與 Mac 版保護機制的「軟限幅」guard_soft 重複，保留原本的 guard_soft。）
- **預留餘量計算方式** `headroom_mode`（原本＝原始峰值／建議＝ERB 平滑正增益第 95 百分位 +1 dB，DRCDesigner 式）。
  ds.risk 永遠計算（不影響濾波器）：ERB 濾波器增益曲線、需要／建議衰減、sum|h| 最壞情況；濾波器頁「削波風險」檢視、分析報告文字。
- **重採樣保持濾波器增益** `fix_resample`：roomcorr.resample_fir。原本 resample_poly 處理濾波器在 48→96 kHz 會 +6.0 dB、
  24 kHz 以上被切掉（44.1→48 +0.74 dB）。用於匯出、預覽與 Profile.from_folder（切換時自動重載設定檔）。建議開啟。
- 合成房間離線比較（4 點、混合相位）：短相位視窗讓 >2 ms 的預振鈴 100–400 Hz −29.5→−32.3 dB、1–4 kHz −51.5→−59.3 dB；
  線性相位加頻率相依截斷 1–4 kHz 預振鈴 −40.7→−50.6 dB，但低頻 RMS 誤差 0.71→0.90 dB（截斷的代價）。

## 濾波器頁「目前掛上去的濾波器」與自動最佳化防呆（2026-12-02）
- 濾波器頁右下新卡片：顯示目前模式的已存檔設定檔（引擎載入的那組）——狀態（播放中／校正關閉／Bypass／試聽中）、
  來源與存檔時間（設定檔資料夾 mounted.json；舊資料夾沒有時用 wav 檔時間、來源「未知」）、輸出、長度、取樣率、
  中頻／最高增益、settings.json 的相位與上下限，以及 L/R 濾波器幅度（1/12 oct）。
- 自動最佳化：結果直接覆蓋該模式設定檔，前一組不保留（export_current(replace=True)：寫完新檔後刪掉資料夾裡
  其他 .wav／.bak／profile.json）。防呆：每按一次 _auto_req +1；計算中再按不會並行，正在算的那次結束後丟掉並以
  最新設定重算，只套用最後一次請求的結果；計算期間切換模式或重新分析則捨棄結果。套用時 _design_gen +1，
  之前啟動的一般設計結果（dworker）回來會被丟棄，不會蓋掉最佳化結果。

## 相位工具（2026-12-04，依「全通濾波器相位配對」筆記；全部預設關閉，關閉時濾波器與 main 逐位元相同，已驗證 6 組設計）
- 新模組 `roomcorr_phase.py`；設計流程在 MIMO 之後、時間對齊之前呼叫 `phase_stage()`，順序：分頻相位 → VBA → 左右全通配對。全通作用在驅動該喇叭的所有路徑（本身＋MIMO 交叉路徑）。
- **分析頁「相位（excess）」**：左（500 ms）、右（1000 ms）長矩形視窗，第一個峰移到 t=0（含次取樣）；各位置的 excess phase 做圓形平均；畫左、右、平均與偏差（右−左），±30° 線，列出 20 Hz–2 kHz 超過 30° 的頻段。可切校正前／後。
- **左右全通配對**（`ap_match`, `ap_q`, `ap_fmax`, `ap_rev`, `ap_pre_db`）：貪婪擬合二階全通（頻率、Q、一般或時間反轉、哪一聲道；成對相反方向自然會被選到），權重＝各位置相位一致度。時間反轉的每一段用 `roomcorr_guard.masked_preringing` 檢查可聽前回音，超過上限時 Q×0.8 直到通過或放棄；振鈴長度限制在濾波器延遲的 80% 內（最小相位模式不允許時間反轉）。
- **分頻相位線性化**（`xo_phase`, `xo_hz` 0＝300 Hz–4 kHz 自動搜尋）：40 ms 視窗的 excess phase，用 1 或 2 階全通模型擬合（圓形誤差、允許殘餘延遲），殘差降到 70% 以下才採用，套用時間反轉版本。
- **VBA**（`vba`, `vba_fc`）：校正後的低頻脈衝響應上搜尋延遲 2–40 ms、強度 0.2–1.0，目標是 80 ms 後的 20–150 Hz 能量；不能讓幅度更不平、至少改善 1 dB 才採用，否則不使用（模態主導的房間通常不會啟用）。
- **麥克風校正最小相位**（mcfg `mic_minphase`）：`Analysis(..., cal_minphase=True)` 時除以校正幅度的最小相位版本（幅度不變，只多修相位）。改變後自動重新分析。
- **重複掃頻**（mcfg `sweep_robust`；CLI `measure --robust`）：`roomcorr_measure.robust_average()`：直達聲 32 倍上取樣互相關得到次取樣偏移、頻域分數延遲對齊；≥3 次時剔除 1/3 倍頻程幅度偏差 >2.5×中位數（且 >1 dB）的一次；2 次且差 >1.5 dB 時保留峰後能量較低的一次。
- UI：「進階設定」新增「相位工具」與「量測與分析」兩段（對話框改成可捲動）。
- 測試：`tests/test_phase_tools.py`。
- 2026-12-08：excess phase 檢視新增「左 500／右 1000 ms ↔ 左右都 500 ms」切換（左右視窗不同時，餘音長的房間低頻會多出假的相位差）；偏差曲線依各位置相位一致度（左×右 ≥ 0.6）分成實線與淡色，只列出一致頻段的 >30° 偏差並說明淡色比例。設計端對應選項 `ap_same_win`。之後改成預設「左右都 500 ms」（檢視與 `ap_same_win=True`），筆記的 500／1000 ms 保留為選項；只在打開全通配對時影響設計。

## CamillaDSP 播放引擎（2026-12-08，選項；預設仍是內建 Python 引擎）
- `roomcorr_camilla.py`：`CamillaEngine` 介面和 `Engine` 相同；每次變更（模式、Bypass、預覽、微調）寫出各路徑 FIR 的 WAV 和設定檔（JSON 格式，YAML 相容），用 SIGHUP 讓 camilladsp 重新載入。路由：expand mixer（每條 FIR 路徑一聲道，含路徑增益／反相）→ 每路徑 Conv → collect mixer → 總微調、左右微調；Bypass 為直通＋中頻音量對齊＋濾波器延遲。
- 依 `camilladsp --version` 產生對應語法：v2 `channel`、v3+ `channels`、v5 `delay_unit`；v3+ 用 AsyncSinc Balanced（BlackHole 與 DAC 時脈不同），v2 用 BalancedAsync。
- 「輸出裝置」對話框：播放引擎、camilladsp 位置（空白＝自動找 PATH、~/camilladsp、~/Downloads…）。
- 測試 `tests/test_camilla.py`：設定結構（v2/v3/v5）；有 binary 時（`CAMILLADSP=路徑`）用 File 後端端到端比對：輸出與內建卷積誤差 < −100 dB（L、R、低音砲），Bypass 延遲與音量逐樣本正確。雲端用 `cargo install camilladsp --version 5.0.0-beta.1 --no-default-features --features dummy-backend`（需 libasound2-dev）驗證過。
- 2026-12-08 補充：`find_binary` 只接受編譯好的執行檔（Mach-O／ELF），設定成啟動腳本（.command）時改用自動搜尋；搜尋加上 `~/.local/bin`（使用者 Mac 上的 camilladsp 4.1.3 在這裡）。「左右喇叭音量」也放進「輸出裝置」視窗，與匯出頁同步（`MainWindow.balanceChanged`）。

## 一鍵最佳化：自動分界、綜合評分、交叉漸變混合相位（2026-12-08，全部是選項，預設關閉；關閉時 optimise／metrics／chain_fir／chain_response 與 main 逐位元相同）
- 交叉漸變混合相位：區塊 `phase="mixed"`（`fb` 分界 Hz、`xw` 漸變寬度 oct）。`roomcorr_dsp.block_response` 把該區塊的 log 幅度用對數頻率 raised-cosine 權重拆成低頻（最小相位）＋高頻（零相位），幅度完全不變；最小相位對 log 幅度是線性的，所以逐區塊處理＝整串一起處理。`chain_response` 把 mixed 視為含線性部分（taps//2 延遲）。
- `Model.metrics` 只新增 `pre_ring`（峰值前 1 ms 以前的能量 %）；評估表多一列。
- `score_parts(before, after)`：五項都是 after/before 比值（1＝不變），每項有「可忽略」下限（0.25 dB、10 ms、0.1 %、2 %、1 ms、2 %），避免很小的殘差把比值放大；`total_score` 依權重（預設 頻響 30／衰減 25／脈衝 15／群延遲 15／合成 15，使用者指定）加權平均，缺的項目自動重新正規化。
- `optimise_auto`：候選 200/250/315/400/500/630/800 Hz；第一階段不含左右相位對齊全部評估，第二階段前三名含對齊完整評估；回傳 (chain, notes, ranking)，notes 列前三名與各項分數。合成房間約 27 秒。
- FIR 工具「一鍵最佳化」卡片：兩個新開關（預設關）、漸變寬度、五個權重；結果文字改成可捲動。區塊相位選單多「混合」。
- 測試 `tests/test_firopt_auto.py`（7 個）。

## Acourate 式幅度設計（2026-12-08，依使用者上傳的 Acourate 研究；全部預設關閉，關閉時濾波器與報告和 main 相同，已驗證 9 組設計）
- 對照結果：Acourate 的多數做法 main 已有（依頻段預振鈴保護＝PRC/acouStep 的角色、濾波器本身預振鈴檢查、ICCC、VBA、
  左右全通配對≈ICPA（Q 規則由預回音檢查涵蓋）、相位專用短視窗＝EP window、頻率相依截斷、模態等化≈IIR 前置濾波器）。
  缺的是 Acourate 的幅度核心，這次加入：
- **追峰包絡** `env_smooth`／`env_width`（預設 1/6 oct）：roomcorr.peak_envelope_db（對數頻率格上 moving max → moving mean，
  不低於原曲線），由 roomcorr.measured_db 統一取得設計用的量測曲線（原本 smooth_oct 邏輯原封搬過去）。
- **目標放在量測下方（只削不補）** `target_under`／`target_under_pct`（預設 20%）：roomcorr.target_under_shift 在對數頻率格上
  取 (目標−量測) 的 (1−比例) 分位數＝位移量，L/R 取最大值共用；Analysis.design 用 SimpleNamespace 複製參數並設 max_boost=0、
  under_shift（design_filter 把 max_cut 加上正的位移，因為它只是音量偏移）。ds.under 記錄位移。
  第一版用「只允許 3% 頻段提升」→ 會把目標壓到喇叭自然衰減區之下、中頻被削 15 dB，相對等於補凹陷 16 dB（錯）；已改成 Acourate 原意。
- **相位修正容量**（報告文字，不改濾波器）：Analysis.phase_capacity：混合相位時，相位視窗 N 週期 × 濾波器延遲 →
  N/延遲 以下的相位修正需要比延遲更長的預響應而被截掉（預設 15 週期、30 ms → 整個 25–400 Hz）。
- 驗證（tests/test_acourate_style.py 與手動）：使用者 11/29 Bypass（單一位置）目標下方 20%：相對中頻最大提升 3.9/6.5→2.0/2.4 dB、
  低頻誤差 2.0/2.1→1.9/2.3 dB、輸出增益 −7.7→−2.0 dB。合成房間（位置 1–3 設計、4–5 驗證）：未量位置誤差 9.1/9.0→9.0/8.9 dB、
  輸出增益 −9.6→−3.6 dB。追峰包絡在兩組數據都沒有明顯好處（單點誤差變大是設計使然：凹陷不補），保留為選項。


## 匯入 REW 測量（2026-12-09，雲端 session）
- 量測頁「匯入 REW…」（roomcorr_rewui.RewImportDialog → MainWindow.import_rew → roomcorr_rew.to_session）：
  把 Room EQ Wizard 的測量變成一般的 RoomCorr 量測資料（同樣的 .npz），之後分析／濾波器／匯出完全照原流程。
- 來源：REW 開著時讀 API（REW「Preferences → API → Start server」，預設 http://localhost:4735）裡**全部**的測量：
  `GET /measurements`（清單）、`GET /measurements/{id}/impulse-response?normalised=false`。資料是 Base64 的
  **big-endian float32**；不加 normalised=false 每筆峰值都被正規化成 1（左右音量差會不見）。startTime＝第一個樣本的時間，
  REW 的 t=0 是時間基準（Acoustic timing reference 時左右的時間差保留）；splOffsetdB 不同時以相對值補回。
  也可讀 REW 匯出的脈衝響應 .txt（有 Sample interval／Start time）或 .wav（沒有時間資訊，視為同一時刻開始）；.mdat 讀不了。
- 名稱自動判斷喇叭／位置（roomcorr_rew.guess/assign：L/左、R/右、L+R/雙聲道、Sub n、pos n/P n/位置 n；同一喇叭沒寫位置的依序 1、2、3…）。
- **比重**：每個測量一個比重（0＝不匯入）。存在 session.json 的 weights；Analysis(weights=…) → R.prep(wts=…) 以加權平均合併各位置
  （功率平均與向量平均都加權）。沒有 weights 或全部 1 → 走原本的 np.mean，濾波器逐位元相同（已比對 std/night × 一般/MIMO/模態）。
  目前加權只作用在主要的幅度／相位設計（prep）；MIMO 聯合求解、模態偵測、FIR 工具評估仍是各位置等權。
- session.json 的 cal_applied＝true（預設勾選「REW 量測時已套用麥克風校正檔」）時，run_analysis 不再套用 RoomCorr 的麥克風校正檔。
- 實機（2026-12-09）：使用者 REW 5.40 beta 裡兩筆（L/R 1124bypass）讀取→分析→設計 0.8 秒，左右到達差 0.17 ms 與 REW 記錄一致。
- 量測矩陣只顯示設定的位置數；匯入超過的位置仍全部參與分析。
- 測試：`python -m pytest -q tests/test_rew_import.py`（含假的 REW API 伺服器）。
- **失真保護**（2026-12-09，進階設定 → 保護機制「失真高的頻段減少提升」guard_thd，上限 guard_thd_pct 預設 3%，預設關閉）：
  匯入 REW 時一併讀 `GET /measurements/{id}/distortion`（THD vs 頻率，欄位 Freq/THD (%)/H2…），存在 session.json 的
  distortion（每個 kind+pos 一條）；run_analysis 用 roomcorr_rew.combine_distortion 依比重平均成每喇叭一條 → Analysis(distortion=…)。
  design_filter 的 shape() 在 guard_thd 開啟時把提升上限換成 roomcorr_guard.thd_boost_cap：THD ≤ 上限一半＝原本的最大提升，
  ≥ 上限＝不提升，中間線性（對數頻率內插，量測範圍外沿用端點值）。報告列「失真保護：x–y Hz 減少提升」。
  關閉或沒有失真資料時與原本逐位元相同；左右共用的音量餘量可能讓另一聲道整體縮放（形狀不變）。

## 自動最佳化：綜合評分（2026-12-09，雲端 session）
- 進階設定新卡片「自動最佳化（綜合評分）」：auto_score（預設關）＋比重 auto_w_freq 30／auto_w_decay 25／auto_w_impulse 15／
  auto_w_gd 15／auto_w_coh 15（%）。開啟時 auto_settings 對每個候選（最大衰減×平滑，再加相位修正上限 400/200/0 Hz ×
  低頻衰減控制開/關，共 36 組）用 FIR 工具同一套指標（firopt.Model.metrics：RMS 偏差、modal decay、預振鈴＋D50、
  30–300 Hz 群延遲起伏、40–400 Hz L+R 合成）算修正後／修正前的比值（firopt.score_parts），依比重加權（total_score）選最小；
  另加 0.1×conservative×修正量。報告多兩行（各項分數、選定的相位上限與衰減控制）。需要 an.center（同位置的 L、R）。
- 關閉時 auto_settings 的候選、結果、文字與 main 逐位元相同（已比對）。合成房間上，原本的選擇在群延遲／合成兩項是變差的（1.26／1.25）。
- 測試：`python -m pytest -q tests/test_auto_score.py`（約 70 秒）。

### 失真保護嚴格化 / 綜合評分比重全 0（verify 後的兩個修正）
- 失真保護：`design_filter` 在 1/12 oct 平滑之後再做一次 `np.minimum(corr, thd_cap)`，THD ≥ 上限的頻段提升嚴格為 0
  （之前平滑會帶回最多約 0.3 dB）。只在 `guard_thd` 開啟時作用；關閉時逐位元相同（bitcheck 驗證）。
- 綜合評分：五項比重全為 0 時 `score_weights` 改用預設 30/25/15/15/15，報告多一行說明；進階設定對話框顯示紅字提示。
  測試：`test_distortion_guard_strict_after_smoothing`、`test_all_zero_weights_fall_back_to_defaults`。

### 頂列狀態提示：「尚未套用」與「播放已中斷」（只顯示，不改聲音）
- 「尚未套用」：`MainWindow.design_pending()` 把畫面上的設計 `ds.h` 和目前模式存檔的 `profiles/<slot>/L.wav、R.wav`
  比對（容許 1e-5×峰值 的浮點誤差；有 `profile.json` 的多輸出設定檔不比對）。結果 "diff"／"none"／"preview"（試聽中）
  → 頂列橘色按鈕，按下到匯出頁。designChanged / stateChanged / set_preview 時更新。
  背景：使用者調了目標曲線卻聽不到差別，因為改目標只改設計，要「匯出」或「試聽」才會播放。
- 「播放已中斷」：每 2 秒 `check_audio()`。引擎 handle 還在（CamillaEngine.proc／Engine.stream）但 `running` 為假，
  或內建引擎約 4 秒沒有音訊 callback（`Engine.cb_count`，新增的計數器）→ 紅色按鈕＋非強制視窗＋選單列通知，
  CamillaDSP 會附上 camilladsp.log 最後一行 ERROR。按紅色按鈕會 `start_audio()`。刻意停止時 handle 是 None，不會警告。
  背景：DAC 斷線後 CamillaDSP 結束（"Playback device is no longer alive"），使用者不知道聲音沒經過校正。
- 測試：`tests/test_status_notes.py`（子行程跑 `tests/status_notes_check.py`，隔離 HOME）。

### 進階設定的 MIMO 開關
- 「MIMO 支援喇叭」卡片加上「使用 MIMO 聯合校正」勾選框（`AdvancedDialog.mimo_on`），寫回同一個 `mimo` 設定，和濾波器頁的
  ToggleBanner 連動（settingsChanged → FilterPage.sync）。子選項不因關閉而變灰（保持原本隨時可調）。
- MIMO 打開且支援強度 0％ 時顯示提示（強度 0 等於沒有 MIMO；使用者「標準」曾把強度設成 0 想關掉 MIMO）。
- 不動對話框按「完成」設定不變（測試在 `tests/status_notes_check.py`）。已知原本就有的小問題：`env_width` 欄位只有 2 位小數，
  1/6 會被存成 0.17（平滑包絡預設關閉，未修改）。

### 所有濾波器運算都依照目標曲線（使用者明確要求，改變了舊行為）
- 使用者回報：改目標曲線後按「自動最佳化」，目標曲線變回預設。原因：`auto_settings` 會把 bass/tilt/knee 歸零，並把
  「平坦」或沒有拖點的「自訂」換成 `AUTO_TARGET`。使用者要求「一切濾波器的運算都要隨著目標曲線」，所以這裡**刻意改變舊行為**：
  `auto_settings` 不再動 preset/points/bass/knee/tilt，每個候選都用使用者的目標曲線設計；報告多一行「目標曲線：沿用…」。
  （`AUTO_TARGET` 常數保留但不再使用。fmin/fmax＝校正範圍仍由資料自動決定。）
- 低頻控制 MSO：原本目標只看「自訂」的低頻增強滑桿（固定 50 Hz 轉折），預設組與手動拖點都被當成平的。現在
  `BassPage.target_lift()` = `R.target_db(f, params_from_settings(cur))`，目標曲線改變時 `sync()` 會更新 `opt.tgt`。
- 目標曲線頁「確定目標曲線」按鈕：每個模式的 `target_locked`（沒按過就沒有這個鍵）。鎖住時不能拖點、預設組與滑桿停用
  （`CurveWidget.locked`），校正上限頻率仍可調。只影響介面與報告文字，濾波器不變。
- 仍會限制目標的保護（使用者可自行關閉）：低頻保護 guard_bass（喇叭滾降以下不提升）、最大提升、柔性限制、保留低頻能量 keep_bass。
- bitcheck：所有設計路徑逐位元相同，只有 auto 結果因目標不再被換掉而不同。測試 `tests/test_target_lock.py`、`status_notes_check.py`。
- 校正範圍也保留（使用者要求「自動最佳化要以我的設定下去算」）：`auto_settings` 用設定裡的 fmin/fmax 計算所有候選
  （位置間差異 spread 也用使用者的 fmin），量測推導的範圍只在報告裡當建議（「校正範圍：沿用你的設定…（量測資料建議…）」）。
  自動最佳化仍會決定：最大提升、避免填深谷、相位類型／相位上限、衰減控制、左右對齊、最大衰減、平滑。

### 結束程式時的當機（Fatal Python error: Aborted）
- 症狀：結束（選單「結束」、更新腳本 pkill／SIGTERM）時若 Worker 還在計算（啟動後的分析／設計、自動最佳化），
  Python 收尾銷毀執行中的 QThread → "QThread: Destroyed while thread is still running" → abort，記錄在 RoomCorr.log。
- 修正：`main()` 改呼叫 `roomcorr_tabs.exit_after_quit(rc, sync=w.cfg.sync)`：事件迴圈結束後最多等 1.5 秒讓 Worker 算完；
  仍在算就先 `QSettings.sync()`、flush，再 `os._exit(rc)` 跳過直譯器收尾。播放引擎在 aboutToQuit 已停止（CamillaDSP 也結束）。
  沒有計算在跑時照舊 `sys.exit(rc)`。測試 `tests/test_quit.py`（子行程 `tests/quit_check.py`）。

## 分頻段校正與「暖色下傾」目標（2026-12-11，雲端 session；預設關閉，關閉時與 main 逐位元相同）
- 來源：使用者分享的 ChatGPT 對話「改善DRC平面感」。要點：目標曲線不要全平；分段校正（低頻積極、200–500 Hz 謹慎、
  500 Hz 以上保留喇叭）；只削峰不補谷；只修多位置一致的相位；「校正強度」要同時縮放 EQ、相位與時間域修正。
  另外讀了兩份參考資料：
  - Toole, "The Measurement and Calibration of Sound Reproducing Systems", JAES 63(7/8) 2015
    （https://linkwitzlab.com/Toole-Room%20calibration.pdf）。小房間轉換頻率約 200–300 Hz：以下駐波主導、等化有效
    （低頻駐波可在單一位置削峰；200–300 Hz 的鄰近邊界效應用多位置平均修）；以上是喇叭指向性與反射主導，1/3 oct 以上解析度
    的峰谷是非最小相位現象，照幾個量測點去修會產生新的頻譜起伏、「讓好喇叭變差」。等化修不了喇叭指向性。
    受偏好的穩態室內曲線是向低頻上升、整體下傾（Olive 等人），但聽者差異大 → 建議保留低音／高音調整。
    低頻量測需要高解析度（約 1/20 oct），中高頻看寬趨勢即可；±3 dB 容差太寬。
  - Dirac：官網白皮書頁面有 Vercel 防機器人擋住；讀了 NAD 轉載的 Dirac Live 白皮書（產品摘要：多位置、混合相位、
    同時修頻率與脈衝響應）與 Dirac Research 的 M. Johansson, "On room correction and equalization of sound systems"
    （cdn.sanity.io 上的 PDF）。要點：只修多位置都一致、可穩健反轉的零點（隨位置移動的不要修）；幅度修正要用「穩態」的
    感知頻響、脈衝／相位修正要用「暫態」的表示（去掉晚期反射），兩者不要混用；濾波器在高頻不應有快速起伏（代表在修晚期
    殘響的細節，會讓左右去相關、音像擴散）；高頻的相位修正在幾公分外就失效；正前／正後 5–10 ms 內的反射多位置一致、可修，
    側向反射有益、修不了也不該修；預振鈴約 −30 dB 以下可接受；超低音用最小相位就夠。
- 對照：RoomCorr 原本就有大部分做法 —— FDW（15 週期，低頻長、高頻短）、平滑寬度 300 Hz 以下 1/12 oct → 6 kHz 1/2 oct、
  相位只用多位置向量平均並以 coherence² 加權、相位上限 phase_fmax、預振鈴保護、目標放在量測下方（只削不補）、低音／高音滑桿。
  缺的是「依頻段縮小修正量」，這次加入：
- `band_strength`（預設 False）、`bs_f1` 200 Hz、`bs_low` 100%、`bs_f2` 500 Hz、`bs_mid` 50%、`bs_high` 0%。
  `roomcorr.band_strength_curve(f, a)`：bs_f1 以下 bs_low，對數頻率線性漸變到 bs_f2 的 bs_mid，再漸變到校正上限 fmax 的
  bs_high（fmax 以上原本就不修）。關閉時回傳 None，什麼都不動。
  `design_filter`：平滑（與 thd_cap）之後 `corr *= bs`；`excess_phase` 結果也 `phi *= bs`。
  `Analysis.modal_sections`：每個模態的目標衰減時間依強度內插 `t60 * (tn/t60) ** k`（k=1 原本、k=0 不修，k<1 時只留比 t60 短的段）。
  報告多一行「分頻段校正：…」。進階設定新卡片「分頻段校正（改善校正後聲音變平）」，說明文字引用 Toole／Dirac。
  強度 100/100/100 時與關閉逐位元相同（測試）。
- 目標曲線預設組「暖色下傾」：(20,+4) (40,+3) (80,+2) (200,+1) (500,0) (1k,0) (5k,−2) (10k,−3) (20k,−4)。
  只是新增一個選項，原本的預設組不變。
- 沒做的：全通配對 ap_match 是左右配對（Dirac 也認為左右差異會破壞音像），有自己的上限 ap_fmax，不跟分頻段強度連動。
  轉換頻率沒有自動估算（需要房間容積；報告已有 RT60 粗估）。
- 測試：`python -m pytest -q tests/test_band_strength.py`（6 項）；bitcheck（std/night × 一般/MIMO/模態、M、auto、auto 候選與文字）全部相同。

### 分頻段校正改為預設開啟，所有設計路徑與自動最佳化都依此運作（2026-12-11，使用者明確要求，改變了舊行為）
- 使用者：「所有濾波器的設計跟自動最佳化都要按照這方式去運作」。所以 `BASE_SETTINGS.band_strength=True`，
  `params_from_settings` 缺鍵時也當開啟。進階設定的勾選框保留：取消勾選＝原本的全頻等強度校正。
- 舊安裝的一次性遷移：`MainWindow.load_cfg` 呼叫 `A.enable_band_strength_once(settings, done)`，QSettings 旗標
  `band_strength_default` 未設時把三個模式都打開並立刻寫回；之後尊重使用者在進階設定的選擇。
  （匯出的設定檔不會自動改；頂列會顯示「尚未套用」，要按匯出／試聽才聽得到。）
- 各路徑（`R.band_strength_curve` 回傳 None＝關閉時全部原封不動）：
  - 幅度／相位 `design_filter`、模態 `modal_sections`：上一段已有。
  - MIMO `_mimo`：MIMO 頻段權重 w 乘上強度（支援喇叭與主喇叭修正量一起縮小）。
  - 相位工具 `phase_stage`：分頻相位與左右全通配對用「強度 × 量到的 excess phase」去擬合；VBA 強度 g 乘上 vba_fc 處的強度。
  - 低音砲 EQ（低頻控制頁 `bass_eq` 的結果）乘上強度（預設 200 Hz 以下 100% → 不變）。
  - FIR 工具：`A.band_model_args(an, ds)` → `FO.Model(tgt_ch=, wband=)`。每聲道目標＝量測＋強度×(目標−量測)
    （設計想要的結果），EQ 搜尋權重乘上強度，所以一鍵最佳化不會把刻意保留的高頻又用 PEQ 補回去；
    偏差指標也對這個目標算。畫面上的「目標」線仍是使用者的目標曲線。`_cost` 分母加 1e-30 下限（強度全 0 時）。
  - `auto_settings`：每組候選本來就沿用使用者的分頻段設定；評分改為對「量測＋強度×(目標−量測)」算誤差
    （保留原本聲音的頻段不算誤差），綜合評分模式的 Model 也用同一個目標；報告多一行。
- bitcheck（`band_strength=False` vs main e2d827b）：std/night × 一般/MIMO/模態/相位工具/線性相位 的濾波器、交叉濾波器、
  報告文字，M，FIR 工具 optimise 的鏈與指標，auto 與 auto_score 的結果／候選／文字 —— 38 項全部相同。
- 測試：`tests/test_band_strength.py`（10 項：預設開、一次性遷移、強度 100% ＝關閉、MIMO、FIR 工具、auto 評分…）。

## 兩個錯誤修正（2026-12-11，雲端 session，程式碼審閱後使用者同意修正）
- **播放可能用到舊濾波器**：`Engine` 以 `id(prof)` 快取卷積器，但 app 從不呼叫 `forget()`，而 `reload_profiles`／
  `set_preview`／`_audition_profile` 每次都建新的 Profile。舊 Profile 被釋放後，新的 Profile 可能拿到同一個 id，
  引擎就播舊卷積器（模擬 60 次切換有 38 次播錯），卷積器也一直累積。修正：`_convs[id] = (weakref, MatrixConv)`，
  查詢走 `_conv_for(prof)`，必須 `weakref() is prof` 才算命中；Profile 被釋放時 weakref 回呼把卷積器一起移除。
  CamillaEngine 有自己的 prepare/forget，沒有動。測試 `tests/test_engine_bypass.py::test_reloaded_profile_never_plays_a_freed_profiles_filter`。
- **REW 位置比重沒進到幅度修正**：`measured_db` 在有 smooth_oct（app 一定有）時用不加權的 `np.mean` 重算，比重只影響
  `d["M"]`、參考電平與 excess phase。新增 `roomcorr.power_avg(d)`：有 `d["wts"]` 時加權，沒有時就是原本的 `np.mean`。
  用在 `measured_db`、`band_report`、`plot_channel` 與 `Analysis.design` 的 after 曲線（MIMO 路徑沒有比重，不變）。
  這是修錯（比重本來就該影響設計），沒有比重時輸出與 main 逐位元相同（已驗證 std/night × plain/MIMO/modal、M、auto_settings）。
  測試 `tests/test_rew_import.py::test_weights_reach_the_designed_correction`。
- **分頻段校正讓高頻左右音量差不被修正**（同日，使用者同意一起修進 PR #37）：`design_filter` 原本 `corr = corr * bs`，
  連每聲道的整體音量調整（自己的電平拉到共同電平，維持左右平衡）也一起打折。右喇叭大 2 dB 的測試裡，300–450 Hz 對齊，
  1–2 kHz 仍差 1.6 dB、3–4.5 kHz 差 1.9 dB。修正：`lvl = (common_ref - d["ref"]) * g`，`corr = corr * bs + lvl * (1 - bs)`，
  強度只縮放曲線形狀；bs = 1 時與不縮放逐位元相同，關閉分頻段校正時與之前逐位元相同。自動最佳化評分與 FIR 工具的
  「預期響應」改用 `R.band_strength_intended`（量測先扣掉自己的電平再套強度），與設計一致。
  測試 `tests/test_band_strength.py::test_lr_level_difference_corrected_in_every_band`。
- **#37 review 後的兩個補修**（2026-12-11，使用者同意）：
  - FIR 工具／綜合評分的預測模型 `firopt.Model` 改用和設計相同的加權位置平均（`an.data[c]["wts"]`，np.average；
    MIMO pairs 路徑沒有比重，不變）。否則有 REW 比重時，設計用加權平均、模型用等權平均，一鍵最佳化會加 PEQ 把比重的效果拉回去。
    沒有比重時逐位元相同（bitcheck 38 項）。測試 `tests/test_rew_import.py::test_fir_tool_model_uses_the_weighted_average`。
  - 引擎 `select(None, ref)` 也 `prepare(ref)`，`forget()` 不丟 `_ref`：在 bypass 中重新匯出／重新載入後，新的參考 Profile
    沒有卷積器，按 B 切回時濾波器從冷啟動開始（前 ~延遲 的輸出幾乎無聲，交叉漸變時音量凹陷）。現在 bypass 期間參考濾波器
    持續運轉，切回時無縫。測試 `tests/test_engine_bypass.py::test_unbypass_after_reload_is_seamless`。
  - review 其他發現（原本就存在，未修）：MIMO 路徑的 after／統計沒有比重；位置一致性保護與預振鈴保護不看比重；
    `band_report` 的各位置誤差（auto 的 pos_lo）不看比重；weakref 回呼可能在音訊執行緒釋放舊卷積器（小緩衝可能 xrun）；
    `_drop` 的閉包形成循環參照，換到 CamillaDSP 引擎後舊卷積器要等 gc 才釋放。


## 2026-12-14 聲學時間參考＋時脈漂移補償（量測）
- 起因：2026-11-08 的 3 點量測（UMIK-1 錄、Omnia 播）脈衝響應被抹開：2–8 kHz 直達聲／之後 1–30 ms 只有 13–16 dB，
  同一房間 REW（acoustic timing reference）是 24 dB；雙聲道量測和左＋右複數和在 150 Hz 以上對不起來（0.11–0.82）。
  `sd.playrec(device=(mic, out))` 兩個裝置各用各的時脈，`Session.save` 假設延遲固定。
- 新增（預設關閉，`mcfg["sweep_timing"]`，進階設定「量測與分析」）：`roomcorr_measure.run_sweep_timed`：
  掃頻前後由左喇叭（`lout`）播 50 ms 1–16 kHz 短掃頻當標記；`timed_align` 用兩個標記求延遲與時脈比，
  以 windowed-sinc（`_warp`）把錄音重取樣到 DAC 的時間軸，參考喇叭的直達聲落在 IR 的 `TIMING_OFFSET_S`（0.1 s）。
  找不到標記（信心 < 20 dB 或時脈差 > 1000 ppm）時改回原本的峰值對齊並提示。`run_sweep` 原封不動（測試比對 origin/main）。
- 新增檢查（只顯示提示，不改任何檔案；`session.json` 的 `timing` 只在選項打開時寫入）：`MainWindow.measure_checks`
  → `ir_quality`（單喇叭量測：直達／早期 ≥ 18 dB 且 直達／之前 ≥ 30 dB）、`lr_consistency`（同位置 L、R、LR 都有時，
  150–1000 Hz 一致性 < 0.9 就提示）。
- 注意：模擬中單純的線性時脈差不會把 IR 抹開；11/8 的抹開可能還有兩裝置串流的掉樣／補樣（PortAudio 分開的輸入輸出裝置），
  標記只能修延遲與線性漂移。掉樣的偵測：`sd.get_status()` 的 over/underflow（`info["xrun"]`）、時脈差 > 100 ppm 提示。
- 參考（avnirvana REW 論壇，REW 作者 John Mulcahy）：REW 的 acoustic timing reference 是 5–20 kHz 掃頻，「Adjust clock with
  acoustic ref」在掃頻後再播一次，用兩者間隔修時脈——本功能同一做法；標記因此也改成 5–20 kHz。
  macOS＋UMIK-1＋另一台輸出裝置連續量測 IR 不一致的案例：作者建議掃頻縮短（256k 就夠）、打開時間參考與時脈修正；
  時脈修正到 -170～-190 ppm 以上代表有掉樣；**不推薦聚集裝置**（OS 無法可靠地讓不同裝置同步，可能更糟）。
  UMIK-1 用 USB 時脈，長 USB 線、某些 USB 控制器會影響時脈。
- 測試：`tests/test_timing_ref.py`（假的 USB 麥克風：每次延遲不同＋60 ppm）。
- 2026-12-14 第二輪（壓力測試後的改良）：
  - 時脈比改由「錄到的標記 A 對標記 B」直接互相關（`_segment_lag`，同一聲學路徑），不再用兩次各自的最大峰：
    參考喇叭 5–20 kHz 有和直達一樣強的反射時，舊法時脈誤差 278 ppm、直達位置跳 17 樣本；新法 0.04 ppm、0 樣本。
  - 延遲取「最大值 -6 dB 內的第一個峰」（最先抵達），每次選擇一致。
  - `_warp` 核心 half 16→32（18 kHz 誤差 -59→-77 dB），只重取樣要解卷積的那段（約 0.5 s → 更少）。
  - 標記 B 後留 1.0 s，可容許約 0.9 s 的輸出延遲。
  - 「錄音與播放分開串流」（`mcfg["sweep_split"]`，預設關，需時間參考）：`split_playrec` 各開 InputStream／OutputStream
    （REW 的做法），起始差由標記校正；開不起來自動改回 `sd.playrec` 並提示。**尚未在實機驗證**。
  - `band_arrival_spread`：500 Hz–8 kHz 各倍頻帶直達聲抵達時間差。對數掃頻時間對應頻率，掉樣會讓其後的頻帶整體提早。
    REW 好資料 0.19 ms；11/8 壞資料 0.9–12.8 ms → 門檻 0.5 ms，納入 `ir_quality`；重複掃頻時剔除超標的那幾次
    （原本 `robust_average` 只比幅度，抓不到幅度相同、時間軸斷裂的情形——REW 論壇也有同樣案例）。


## 2026-12-14 相位修正不扭曲幅度（`guard_mag`，預設打開——owner 明確要求改變原有行為）
- 問題：混合相位濾波器的超額相位修正，預響應比濾波器延遲（預設 30 ms）長時會被截掉，濾波器幅度因此偏離設計。
  owner 12/14 的 REW 量測（27 筆，3 位置 × L/R/LR × 3 次）用 main 設計：左聲道 65 Hz 預測 -12.5 dB 的凹洞
  （原本 +17 dB 的峰被削過頭；自動最佳化的最大衰減 9 dB 也擋不住，因為不是幅度設計的問題）。
- 做法（來自 owner 本機的 patch `roomcorr_本機修改備份.patch`，重新套到目前的 main）：`design_filter` 在 mixed 模式下，
  以同幅度的最小相位版本為參考，`roomcorr_guard.limit_magnitude_error` 逐頻段（`PRE_BANDS`）縮小相位修正，
  直到幅度誤差 ≤ `guard_mag_db`（預設 1 dB）。`design_text` 報告前後的最大偏差與各頻段保留的相位修正比例。
- 同一份 REW 資料、自動最佳化：左 25–300 Hz 誤差 7.2 → 2.8 dB（main）→ 0.9 dB（guard_mag）；右 6.5 → 1.5 → 0.7 dB。
  左聲道幅度偏差 18.0 → 1.0 dB（最嚴重在 66 Hz）。
- 介面：進階設定「保護機制」→「相位修正不扭曲幅度」＋「幅度容許誤差」。舊的設定沒有這個鍵 → 視為打開。
- 驗證：`tests/test_guard_mag.py`；`guard_mag=False` 時 std/night × plain/MIMO/modal 的濾波器與 `Analysis` M 和 main 逐點相同。

## 2026-12-15 左右聲道分別設定延遲（`split_delay`，預設關閉）
- 起因：owner 在中間位置實測（REW、開著校正）比較全部 30 ms 與全部 60 ms：60 ms 左聲道 63 Hz 拖尾 151→79 ms，
  但右聲道低頻離目標更遠（80–100 Hz −6.6→−8.3 dB）。想要左 60、右 30。
- 設定：`split_delay`、`delay_ms_L`（預設 60）、`delay_ms_R`（預設 30）；進階設定「濾波器設計」裡，延遲下方。
- `params_from_settings`：打開時 `p.delay_by_ch = {L, R}`，`p.delay_ms = max`（總延遲；`pre_ms` 依它判斷，
  `design_filter` 再以各聲道自己的延遲判斷是否截預響應）。
- `Analysis.design`：每聲道用 `delay_ms = delay_by_ch[ch]` 的參數複本呼叫 `design_filter`（含模態等化那條路）；
  `_mimo` 的目標相位延遲 `lat` 依「來源聲道」取，所以主濾波器和它送出的支援濾波器用同一個延遲。
  MIMO 之後、相位工具與左右時間對齊之前，延遲較短的聲道把 `hs[ch]` 和來源是它的 `hx[ch+oth]` 前面補差值
  （`ds.delay_pad`）→ 兩聲道峰值都在較長的延遲；`engine.filter_latency` 因此自動得到正確的 bypass 延遲。
- 驗證：`tests/test_split_delay.py`（關閉＝原設計；左右相同延遲＝一般設計；左 60／右 30 時右聲道＝30 ms 設計右移 30 ms、
  左聲道＝60 ms 設計，MIMO 支援濾波器亦同；兩聲道峰值與 filter_latency 都是 60 ms）。選項關閉時 std/night ×
  plain/MIMO/modal 與 `Analysis` M 和 main 逐點相同。
- owner 12/14 三點資料試算（MIMO 150 Hz 90%、餘量 3 dB）：3 點平均幅度的預測三種設定都在 0.2 dB 內，差異在時域與單點，需實測。
