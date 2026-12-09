"""roomcorr_rewui.py - added: 「匯入 REW」 dialog (measurement page).

Lists every measurement in the running REW (through its API) and / or in exported impulse-response files; each row
gets a speaker, a position and a weight (比重: its share when the positions are averaged for the filter design;
0 = not used).  On 「匯入並設計濾波器」 the main window writes them into a new session and analyses it, after which the
filter is designed as for RoomCorr's own measurements (MainWindow.import_rew)."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QProgressDialog, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

import roomcorr_rew as RW
from roomcorr_theme import BG, CARD_BORDER, MUTED, TEXT, GradientButton

KIND_CHOICES = [(None, "（不使用）"), ("L", "左喇叭"), ("R", "右喇叭"), ("LR", "雙聲道"),
                ("S1", "低音砲 1"), ("S2", "低音砲 2"), ("S3", "低音砲 3"), ("S4", "低音砲 4")]
COLS = ["REW 測量", "時間基準", "取樣率", "喇叭", "位置", "比重"]


class RewImportDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("匯入 REW 測量")
        self.setMinimumSize(900, 560)
        self.rows = []                 # dicts: title, source ('api', id) / ('file', ir, fs, t0), timing, fs, spl
        self.setStyleSheet(f"QDialog {{ background: {BG}; }} QLabel {{ color: {TEXT}; }}"
                           f"QTableWidget {{ background: white; color: {TEXT}; gridline-color: {CARD_BORDER};"
                           f" border: 1px solid {CARD_BORDER}; border-radius: 8px; }}"
                           f"QHeaderView::section {{ background: {BG}; color: {MUTED}; border: none;"
                           f" border-bottom: 1px solid {CARD_BORDER}; padding: 6px; font-weight: 600; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(10)
        intro = QLabel("讀取 Room EQ Wizard 的測量來設計濾波器。REW 開著時直接讀取裡面<b>全部</b>的測量"
                       "（REW「Preferences → API」要按「Start server」），也可以加入 REW 匯出的脈衝響應檔"
                       "（Export impulse response as text / WAV）。<br>每個測量指定喇叭、位置和<b>比重</b>："
                       "設計濾波器時各位置依比重平均，比重 0 不使用。")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        top = QHBoxLayout()
        self.b_api = GradientButton("從 REW 程式讀取", "primary")
        self.b_api.clicked.connect(self.load_api)
        top.addWidget(self.b_api)
        b_file = GradientButton("加入檔案…", "outline")
        b_file.clicked.connect(self.add_files)
        top.addWidget(b_file)
        top.addSpacing(12)
        top.addWidget(QLabel("REW API："))
        self.ed_api = QLineEdit(RW.DEFAULT_API)
        self.ed_api.setMinimumWidth(200)
        top.addWidget(self.ed_api)
        top.addStretch(1)
        b_all = GradientButton("比重全部設 1", "outline")
        b_all.clicked.connect(lambda: [r["w"].setValue(1.0) for r in self.rows])
        top.addWidget(b_all)
        lay.addLayout(top)

        self.tbl = QTableWidget(0, len(COLS))
        self.tbl.setHorizontalHeaderLabels(COLS)
        self.tbl.verticalHeader().setVisible(False)
        hh = self.tbl.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, len(COLS)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        lay.addWidget(self.tbl, 1)

        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(f"color: {MUTED};")
        lay.addWidget(self.hint)

        opt = QHBoxLayout()
        opt.addWidget(QLabel("存成量測名稱："))
        import time
        self.ed_name = QLineEdit("REW-" + time.strftime("%Y%m%d-%H%M"))
        opt.addWidget(self.ed_name, 1)
        self.cb_cal = QCheckBox("REW 量測時已套用麥克風校正檔（RoomCorr 不再套用）")
        self.cb_cal.setChecked(True)
        opt.addWidget(self.cb_cal)
        lay.addLayout(opt)

        bot = QHBoxLayout()
        bot.addStretch(1)
        b_cancel = GradientButton("取消", "outline")
        b_cancel.clicked.connect(self.reject)
        bot.addWidget(b_cancel)
        self.b_ok = GradientButton("匯入並設計濾波器", "primary")
        self.b_ok.clicked.connect(self.do_import)
        bot.addWidget(self.b_ok)
        lay.addLayout(bot)
        self.update_hint()

    # ---- rows
    def add_rows(self, entries):
        titles = [e["title"] for e in entries]
        taken = {(r["kind"].currentData(), r["pos"].value()) for r in self.rows if r["kind"].currentData()}
        guesses = RW.assign([r["title"] for r in self.rows] + titles)[len(self.rows):]
        for e, (kind, pos) in zip(entries, guesses):
            while kind and (kind, pos) in taken and pos < RW.MAX_POS:
                pos += 1
            if kind:
                taken.add((kind, pos))
            i = self.tbl.rowCount()
            self.tbl.insertRow(i)
            it = QTableWidgetItem(e["title"])
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.tbl.setItem(i, 0, it)
            for c, txt in ((1, e.get("timing") or ("檔案開頭" if e.get("t0") is None and e["src"][0] == "file"
                                                     else "檔案內的時間")),
                           (2, f"{int(round(e['fs']))} Hz")):
                cell = QTableWidgetItem(txt)
                cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
                self.tbl.setItem(i, c, cell)
            cb = QComboBox()
            for k, label in KIND_CHOICES:
                cb.addItem(label, k)
            cb.setCurrentIndex([k for k, _ in KIND_CHOICES].index(kind))
            cb.currentIndexChanged.connect(self.update_hint)
            self.tbl.setCellWidget(i, 3, cb)
            sp = QDoubleSpinBox()
            sp.setDecimals(0)
            sp.setRange(1, RW.MAX_POS)
            sp.setValue(pos)
            sp.setPrefix("位置 ")
            sp.valueChanged.connect(self.update_hint)
            self.tbl.setCellWidget(i, 4, sp)
            w = QDoubleSpinBox()
            w.setDecimals(2)
            w.setRange(0.0, 10.0)
            w.setSingleStep(0.25)
            w.setValue(1.0)
            w.setToolTip("這個測量在多位置平均裡的份量：2 = 算兩倍，0.5 = 一半，0 = 不使用")
            w.valueChanged.connect(self.update_hint)
            self.tbl.setCellWidget(i, 5, w)
            self.rows.append(dict(title=e["title"], src=e["src"], fs=e["fs"], spl=e.get("spl", 0.0),
                                  snr=e.get("snr"), kind=cb, pos=sp, w=w))
        self.update_hint()

    def load_api(self):
        base = self.ed_api.text().strip() or RW.DEFAULT_API
        try:
            lst = RW.api_list(base)
        except RW.RewError as e:
            QMessageBox.warning(self, "讀不到 REW", str(e))
            return
        have = {r["src"][1] for r in self.rows if r["src"][0] == "api"}
        new = [dict(title=m["title"], src=("api", m["id"], base), fs=m["fs"], timing=m["timing"],
                    spl=m["spl_offset"], snr=m["snr"]) for m in lst if m["id"] not in have]
        if not lst:
            QMessageBox.information(self, "REW 沒有測量", "REW 目前沒有載入任何測量。")
            return
        self.add_rows(new)

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "選擇 REW 匯出的脈衝響應", "",
                                                "REW 脈衝響應 (*.txt *.wav);;所有檔案 (*)")
        entries, errs = [], []
        for p in paths:
            try:
                for e in RW.read_file(p):
                    entries.append(dict(title=e["title"], src=("file", e["ir"], e["fs"], e["t0"]), fs=e["fs"],
                                        t0=e["t0"]))
            except RW.RewError as e:
                errs.append(str(e))
        if entries:
            self.add_rows(entries)
        if errs:
            QMessageBox.warning(self, "有檔案無法讀取", "\n\n".join(errs))

    def update_hint(self, *_):
        used = [(r["kind"].currentData(), int(r["pos"].value()), r["w"].value()) for r in self.rows]
        used = [u for u in used if u[0] and u[2] > 0]
        keys = [(k, p) for k, p, _ in used]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        nL = sum(1 for k, *_ in used if k == "L")
        nR = sum(1 for k, *_ in used if k == "R")
        msg = f"使用 {len(used)} 個測量：左喇叭 {nL} 個位置、右喇叭 {nR} 個位置。"
        ok = nL > 0 and nR > 0 and not dup
        if dup:
            msg += "　⚠ 重複：" + "、".join(f"{dict(KIND_CHOICES)[k]} 位置 {p}" for k, p in dup)
        elif not (nL and nR):
            msg += "　至少要有左、右喇叭各一個測量。"
        if any(r["src"][0] == "file" and r["src"][3] is None for r in self.rows):
            msg += "　WAV 檔沒有時間資訊：左右喇叭的時間差以「每個檔案從同一時刻開始」計算。"
        msg += "　有套用舊濾波器量的測量（例如「濾波後」）請設比重 0。"
        self.hint.setText(msg)
        self.b_ok.setEnabled(ok)

    # ---- import
    def do_import(self):
        chosen = [r for r in self.rows if r["kind"].currentData() and r["w"].value() > 0]
        if not chosen:
            return
        ref_spl = next((r["spl"] for r in chosen if r["src"][0] == "api"), 0.0)
        prog = QProgressDialog("從 REW 讀取脈衝響應…", "取消", 0, len(chosen), self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(300)
        items = []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for i, r in enumerate(chosen):
                prog.setValue(i)
                prog.setLabelText(f"讀取 {r['title']}（{i + 1}/{len(chosen)}）")
                QApplication.processEvents()
                if prog.wasCanceled():
                    return
                if r["src"][0] == "api":
                    ir, fs, t0 = RW.api_ir(r["src"][1], r["src"][2])
                    gain = float(r["spl"]) - float(ref_spl)        # keep REW's SPL calibration relative
                    thd = RW.api_distortion(r["src"][1], r["src"][2])   # for the distortion guard (optional)
                else:
                    _, ir, fs, t0 = r["src"]
                    gain, thd = 0.0, None
                items.append(dict(kind=r["kind"].currentData(), pos=int(r["pos"].value()), ir=ir, fs=fs, t0=t0,
                                  gain_db=gain, weight=r["w"].value(), title=r["title"], snr=r["snr"], thd=thd))
            prog.setValue(len(chosen))
            self.win.import_rew(items, self.ed_name.text(), self.cb_cal.isChecked())
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "匯入失敗", str(e))
            return
        finally:
            if QApplication.overrideCursor() is not None:
                QApplication.restoreOverrideCursor()
        self.accept()
