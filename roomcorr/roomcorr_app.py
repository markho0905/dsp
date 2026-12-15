#!/usr/bin/env python3
"""RoomCorr - 房間修正（量測 → 分析 → 目標曲線 → 濾波器 → 低頻控制 → 匯出）with one-click correction switch."""
import json
import os
import sys
import time
import traceback
from math import gcd

import numpy as np
from PySide6.QtCore import QEvent, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGraphicsOpacityEffect, QGridLayout, QHBoxLayout, QInputDialog, QLabel,
                               QMainWindow, QMenu, QMessageBox,
                               QProgressBar, QScrollArea, QFrame, QLineEdit,
                               QPushButton, QSlider, QSpinBox, QStackedWidget, QSystemTrayIcon, QVBoxLayout,
                               QWidget)
from scipy import signal
from scipy.io import wavfile

import roomcorr as R
import roomcorr_analysis as A
import roomcorr_dsp as D
from roomcorr_engine import Engine, Profile
from roomcorr_measure import (Session, kinds_for, level_check, list_sessions, run_sweep, safe_name, tasks_for,
                              positions_for, unique_dir)
from roomcorr_pages import (AnalysisPage, BassPage, ExportPage, FilterPage, LabeledSlider, MeasurePage, TargetPage,
                            kind_name, pos_name)
from roomcorr_paths import APP_DIR, LOG_FILE, PROFILE_DIR, SESS_DIR
from roomcorr_tabs import FirToolTab, Worker
from roomcorr_theme import (BG, COBALT, MUTED, STYLE, CapsuleToggle, Card, DeviceCard, GradientButton, NavButton,
                            Segmented, nav_icon, paint_gradient_rect)

RATES = [44100, 48000, 88200, 96000, 176400, 192000]
BLOCKS = [256, 512, 1024, 2048, 4096]
PAGES = [("measure", "mic", "量測"), ("analysis", "chart", "分析"), ("target", "wave", "目標曲線"),
         ("filter", "sliders", "濾波器"), ("bass", "pulse", "低頻控制"), ("export", "download", "匯出")]
DEFAULT_FOLDER = os.path.expanduser("~/Desktop/AutoEq_Project/filters")


def dot_icon(color):
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.NoPen)
    p.drawEllipse(10, 10, 44, 44)
    p.end()
    return QIcon(pm)


def logo_pixmap(size=34):
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    from PySide6.QtCore import QRectF
    paint_gradient_rect(p, QRectF(0, 0, size * 2, size * 2), size * 0.5, glow=False)
    ic = nav_icon("logo", "white", size)
    p.drawPixmap(int(size * 0.5), int(size * 0.5), ic)
    p.end()
    pm.setDevicePixelRatio(2)
    return pm


# ====================================================================================== dialogs
class AudioDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.setWindowTitle("輸出裝置與播放設定")
        self.win = win
        a = win.acfg
        f = QFormLayout(self)
        self.cb_in, self.cb_out = QComboBox(), QComboBox()
        for i, n in win.play_in:
            self.cb_in.addItem(n, i)
        for i, n in win.play_out:
            self.cb_out.addItem(n, i)
        self.cb_in.setCurrentIndex(max(self.cb_in.findText(a["in"]), 0))
        self.cb_out.setCurrentIndex(max(self.cb_out.findText(a["out"]), 0))
        self.cb_rate, self.cb_block = QComboBox(), QComboBox()
        for r in RATES:
            self.cb_rate.addItem(f"{r} Hz", r)
        for b in BLOCKS:
            self.cb_block.addItem(f"{b} samples", b)
        self.cb_rate.setCurrentIndex(max(self.cb_rate.findData(a["rate"]), 0))
        self.cb_block.setCurrentIndex(max(self.cb_block.findData(a["block"]), 0))
        self.match = QCheckBox("Bypass 時把原始聲音衰減到濾波器的中頻音量（公平 A/B，不會削波）")
        self.match.setChecked(a["match"])
        self.trim = QSlider(Qt.Horizontal)
        self.trim.setRange(-200, 0)
        self.trim.setValue(int(a["trim"]))
        self.lb_trim = QLabel(f"{a['trim'] / 10:.1f} dB")
        self.trim.valueChanged.connect(lambda v: self.lb_trim.setText(f"{v / 10:.1f} dB"))
        row = QHBoxLayout()
        row.addWidget(self.trim, 1)
        row.addWidget(self.lb_trim)
        f.addRow("輸入（BlackHole）", self.cb_in)
        f.addRow("輸出（DAC）", self.cb_out)
        self.b_rescan = QPushButton("找不到裝置？重新掃描")
        self.b_rescan.clicked.connect(self.rescan)
        f.addRow("", self.b_rescan)
        self.devlist = QLabel(win.device_report())
        self.devlist.setWordWrap(True)
        self.devlist.setStyleSheet("color:#55617A;font-size:11px;")
        f.addRow("系統看到的裝置", self.devlist)
        f.addRow("取樣率", self.cb_rate)
        f.addRow("緩衝", self.cb_block)
        f.addRow("", self.match)
        f.addRow("輸出微調", row)
        # added: left / right speaker level, the same setting as the card on the Export page (kept in sync)
        self.bal = []
        brow = QHBoxLayout()
        brow.setContentsMargins(0, 0, 0, 0)
        for key, text in (("trim_l", "左喇叭"), ("trim_r", "右喇叭")):
            sl = LabeledSlider(text, -20.0, 6.0, a.get(key, 0) / 10, step=0.1)
            sl.valueChanged.connect(self.on_balance)
            self.bal.append(sl)
            brow.addWidget(sl, 1)
        b0 = QPushButton("歸零")
        b0.clicked.connect(self.reset_balance)
        brow.addWidget(b0, 0, Qt.AlignBottom)
        bw = QWidget()
        bw.setLayout(brow)
        f.addRow("左右喇叭音量", bw)
        win.balanceChanged.connect(self.sync_balance)
        self.finished.connect(lambda _r: win.balanceChanged.disconnect(self.sync_balance))
        # added: playback engine (built-in = original)
        self.cb_engine = QComboBox()
        self.cb_engine.addItem("內建（Python）", "builtin")
        self.cb_engine.addItem("CamillaDSP（編譯好的卷積引擎，較穩定）", "camilladsp")
        self.cb_engine.setCurrentIndex(max(self.cb_engine.findData(a.get("engine", "builtin")), 0))
        f.addRow("播放引擎", self.cb_engine)
        self.cam_bin = QLineEdit(a.get("camilla_bin", ""))
        self.cam_bin.setPlaceholderText("camilladsp 程式的位置（留空＝自動尋找）")
        b_cam = QPushButton("選擇…")
        b_cam.clicked.connect(self.choose_camilla)
        rc = QHBoxLayout()
        rc.addWidget(self.cam_bin, 1)
        rc.addWidget(b_cam)
        self.cam_row = QWidget()
        self.cam_row.setLayout(rc)
        rc.setContentsMargins(0, 0, 0, 0)
        f.addRow("CamillaDSP 位置", self.cam_row)
        self.cam_label = f.labelForField(self.cam_row)
        self.cam_note = QLabel("")
        self.cam_note.setWordWrap(True)
        self.cam_note.setStyleSheet("color:#55617A;font-size:11px;")
        f.addRow("", self.cam_note)
        self.cb_engine.currentIndexChanged.connect(self.engine_note)
        self.cam_bin.editingFinished.connect(self.engine_note)
        self.engine_note()
        self.meters = []
        for n in ("L", "R"):
            pb = QProgressBar()
            pb.setRange(0, 600)
            pb.setTextVisible(False)
            self.meters.append(pb)
            f.addRow(n, pb)
        self.warn = QLabel("")
        self.warn.setWordWrap(True)
        self.warn.setStyleSheet("color:#C2570A;")
        f.addRow(self.warn)
        self.b = GradientButton("")
        self.b.clicked.connect(self.toggle)
        f.addRow(self.b)
        self.tm = QTimer(self)
        self.tm.timeout.connect(self.tick)
        self.tm.start(60)
        self.refresh()

    def on_balance(self, _v=None):
        self.win.set_balance(self.bal[0].value(), self.bal[1].value())

    def reset_balance(self):
        for sl in self.bal:
            sl.set(0.0)
        self.on_balance()

    def sync_balance(self):
        a = self.win.acfg
        for sl, key in zip(self.bal, ("trim_l", "trim_r")):
            sl.set(a.get(key, 0) / 10)

    def choose_camilla(self):
        p, _ = QFileDialog.getOpenFileName(self, "選擇 camilladsp 程式", os.path.expanduser("~"))
        if p:
            self.cam_bin.setText(p)
            self.engine_note()

    def engine_note(self):
        cam = self.cb_engine.currentData() == "camilladsp"
        self.cam_row.setVisible(cam)
        if self.cam_label is not None:
            self.cam_label.setVisible(cam)
        if not cam:
            self.cam_note.setText("")
            return
        from roomcorr_camilla import binary_version, find_binary, is_program
        hint = self.cam_bin.text().strip()
        bad = ""
        if hint and not is_program(hint):
            bad = f"「{os.path.basename(hint)}」不是 camilladsp 程式本身（可能是啟動腳本或資料夾），不會執行它。"
            hint = ""
        b = find_binary(hint)
        if b is None:
            self.cam_note.setText(bad + "找不到 camilladsp：下載 macOS 版解壓縮到 ~/camilladsp/，或按「選擇…」指定。")
            return
        if bad:
            self.cam_bin.setText(b)
            bad += "已改用自動找到的："
        try:
            ver = binary_version(b)[2]
        except Exception as e:  # noqa: BLE001
            self.cam_note.setText(str(e))
            return
        self.cam_note.setText(bad + f"使用 {b}（{ver}）。播放時音量表不會動（由 CamillaDSP 處理）；"
                              f"切換模式、Bypass、左右音量都會即時套用。")

    def rescan(self):
        w = self.win
        was = w.engine.running
        if was:
            w.engine.stop()
        w.scan_devices(rescan=True)
        cur_in, cur_out = self.cb_in.currentText(), self.cb_out.currentText()
        self.cb_in.clear()
        self.cb_out.clear()
        for i, n in w.play_in:
            self.cb_in.addItem(n, i)
        for i, n in w.play_out:
            self.cb_out.addItem(n, i)
        self.cb_in.setCurrentIndex(max(self.cb_in.findText(cur_in), 0))
        self.cb_out.setCurrentIndex(max(self.cb_out.findText(cur_out), 0))
        self.devlist.setText(w.device_report())
        if was:
            self.apply()
            w.start_audio()
        self.refresh()

    def apply(self):
        a = self.win.acfg
        a.update({"in": self.cb_in.currentText(), "out": self.cb_out.currentText(), "rate": self.cb_rate.currentData(),
                  "block": self.cb_block.currentData(), "match": self.match.isChecked(), "trim": self.trim.value(),
                  "engine": self.cb_engine.currentData(), "camilla_bin": self.cam_bin.text().strip()})
        self.win.set_engine_kind()
        self.win.engine.level_match = a["match"]
        self.win.engine.gain_db = a["trim"] / 10
        self.win.engine.ch_gain_db = [a.get("trim_l", 0) / 10, a.get("trim_r", 0) / 10]
        self.win.save_cfg()
        self.win.update_device_card()

    def toggle(self):
        self.apply()
        if self.win.engine.running:
            self.win.engine.stop()
        else:
            self.win.start_audio()
        self.win.update_device_card()
        self.refresh()

    def refresh(self):
        self.b.setText("停止音訊" if self.win.engine.running else "開始音訊")

    def tick(self):
        e = self.win.engine
        for pb, p in zip(self.meters, e.peak):
            pb.setValue(int(np.clip((20 * np.log10(max(p, 1e-6)) + 60) * 10, 0, 600)))
        pr = self.win.profiles.get(self.win.slot)
        msg = ""
        if pr is not None:
            peak = 20 * np.log10(pr.peak_gain)
            if peak > 0.5:
                msg = f"此濾波器最大提升 +{peak:.1f} dB，大音量時可能削波：把「輸出微調」調到約 -{peak:.0f} dB 以下。"
        self.warn.setText(msg)

    def done(self, r):
        self.apply()
        super().done(r)


class MeasureDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.setWindowTitle("測量設定")
        self.win = win
        m = win.mcfg
        f = QFormLayout(self)

        def spin(lo, hi, v, suf=""):
            s = QSpinBox()
            s.setRange(lo, hi)
            s.setValue(int(v))
            s.setSuffix(suf)
            return s
        self.out = QComboBox()
        for n in win.out_devices:
            self.out.addItem(n)
        self.out.setCurrentIndex(max(self.out.findText(m["m_out"]), 0))
        self.micch, self.lout, self.rout = spin(1, 16, m["mic_ch"]), spin(1, 64, m["lout"]), spin(1, 64, m["rout"])
        self.rate = QComboBox()
        for r in RATES:
            self.rate.addItem(f"{r} Hz", r)
        self.rate.setCurrentIndex(max(self.rate.findData(m["rate"]), 0))
        self.dur = QComboBox()
        for d in (6, 8, 12):
            self.dur.addItem(f"{d} 秒", d)
        self.dur.setCurrentIndex(max(self.dur.findData(m["dur"]), 0))
        self.level = spin(-60, -3, m["level"], " dBFS")
        self.rep = spin(1, 4, m["rep"])
        self.nsub = spin(0, 4, m["nsub"])
        self.npos = spin(3, 9, m["npos"])
        self.npos_main = spin(3, 9, m.get("npos_main", 3))
        self.subch = [spin(1, 64, v) for v in m["subch"]]
        f.addRow("輸出裝置（DAC）", self.out)
        b_rs = QPushButton("找不到裝置？重新掃描")
        b_rs.clicked.connect(self.rescan)
        f.addRow("", b_rs)
        f.addRow("麥克風聲道", self.micch)
        f.addRow("左喇叭輸出聲道", self.lout)
        f.addRow("右喇叭輸出聲道", self.rout)
        f.addRow("取樣率", self.rate)
        f.addRow("掃頻長度", self.dur)
        f.addRow("掃頻音量", self.level)
        f.addRow("每項重複次數", self.rep)
        f.addRow("主喇叭量測位置數（3＝中央與左右 30 cm；多量幾個聆聽區內的位置，多點／MIMO／模態等化會更穩）", self.npos_main)
        f.addRow("低音砲數量（0＝不量）", self.nsub)
        f.addRow("低音砲測量位置數", self.npos)
        for i, s in enumerate(self.subch):
            f.addRow(f"低音砲 {i + 1} 輸出聲道", s)
        b = GradientButton("完成")
        b.clicked.connect(self.accept)
        f.addRow(b)

    def rescan(self):
        w = self.win
        cur = self.out.currentText()
        if not w.engine.running:
            w.scan_devices(rescan=True)
        else:
            w.scan_devices()
        self.out.clear()
        for n in w.out_devices:
            self.out.addItem(n)
        self.out.setCurrentIndex(max(self.out.findText(cur), 0))
        w.measureChanged.emit()

    def accept(self):
        m = self.win.mcfg
        m.update(m_out=self.out.currentText(), mic_ch=self.micch.value(), lout=self.lout.value(), rout=self.rout.value(),
                 rate=self.rate.currentData(), dur=self.dur.currentData(), level=self.level.value(),
                 rep=self.rep.value(), nsub=self.nsub.value(), npos=self.npos.value(), npos_main=self.npos_main.value(),
                 subch=[s.value() for s in self.subch])
        self.win.save_cfg()
        self.win.measureChanged.emit()
        super().accept()


class AdvancedDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.setWindowTitle("進階設定")
        self.win = win
        s = win.cur
        outer = QVBoxLayout(self)                 # scrollable: the list of options no longer fits small screens
        outer.setContentsMargins(16, 16, 16, 12)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        body.setObjectName("advbody")
        # the main window's background, whatever the system colour scheme (macOS dark mode made this black)
        body.setStyleSheet(f"QWidget#advbody {{ background: {BG}; }}")
        sc.viewport().setStyleSheet(f"background: {BG};")
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 8, 0)
        col.setSpacing(14)
        sc.setWidget(body)
        outer.addWidget(sc, 1)
        CTRL_W = 230

        def card(title, subtitle):
            c = Card(title, subtitle)
            c.v.itemAt(c.v.count() - 1).widget().setWordWrap(True)
            col.addWidget(c)
            return c

        def row(c, widget, name="", help_text="", sub=False):
            """name + control on one line, a short explanation below.  Checkboxes carry their own name."""
            w = QWidget()
            g = QGridLayout(w)
            g.setContentsMargins(26 if sub else 0, 2, 0, 4)
            g.setHorizontalSpacing(14)
            g.setVerticalSpacing(2)
            if name:
                lb = QLabel(name)
                lb.setWordWrap(True)
                lb.setStyleSheet("font-weight:600;")
                g.addWidget(lb, 0, 0)
                widget.setFixedWidth(CTRL_W) if not isinstance(widget, QComboBox) else widget.setMinimumWidth(CTRL_W)
                g.addWidget(widget, 0, 1, Qt.AlignRight)
                g.setColumnStretch(0, 1)
            else:
                widget.setStyleSheet("font-weight:600;")
                g.addWidget(widget, 0, 0, 1, 2)
            if help_text:
                h = QLabel(help_text)
                h.setWordWrap(True)
                h.setStyleSheet(f"color:{MUTED};font-size:12px;")
                g.addWidget(h, 1, 0, 1, 2)
            c.v.addWidget(w)
            return w

        def follow(master, rows):
            """Sub-options look disabled while their switch is off (display only; values are kept and saved)."""
            masters = master if isinstance(master, (list, tuple)) else [master]

            def upd(*_):
                on = any(m.isChecked() for m in masters)
                for r in rows:
                    r.setEnabled(on)
                    eff = r.graphicsEffect() or QGraphicsOpacityEffect(r)
                    eff.setOpacity(1.0 if on else 0.4)
                    r.setGraphicsEffect(eff)
            for m in masters:
                m.toggled.connect(upd)
            upd()

        def dsp(lo, hi, v, suf="", step=1.0):
            d = QDoubleSpinBox()
            d.setRange(lo, hi)
            d.setValue(float(v))
            d.setSuffix(suf)
            d.setSingleStep(step)
            return d
        self.delay = dsp(5, 100, s["delay_ms"], " ms")
        self.split = QCheckBox("左右聲道分別設定延遲")                    # added: per-channel delay
        self.split.setChecked(bool(s.get("split_delay", False)))
        self.delay_l = dsp(5, 100, s.get("delay_ms_L", 60.0), " ms")
        self.delay_r = dsp(5, 100, s.get("delay_ms_R", 30.0), " ms")
        self.pfmax = dsp(0, 20000, s["phase_fmax"], " Hz", 100)
        self.dip = dsp(0, 30, s["dip"], " dB")
        self.pre = dsp(1, 100, s["pre_ms"], " ms")
        self.head = dsp(0, 12, s["headroom"], " dB", 0.5)
        self.align = QCheckBox("左右時間對齊")
        self.align.setChecked(bool(s["align"]))
        self.mimo_fmax = dsp(60, 300, s.get("mimo_fmax", 150.0), " Hz", 10)
        self.mimo_sup = dsp(0, 100, 100 * float(s.get("mimo_support", 1.0)), " %", 10)
        self.mimo_mode = QComboBox()
        self.mimo_mode.addItem("空間一致（只修每個位置的幅度，較保守）", "space")
        self.mimo_mode.addItem("餘音控制（也抵消低頻餘音，Dirac ART 式）", "decay")
        self.mimo_mode.setCurrentIndex(1 if s.get("mimo_mode", "space") == "decay" else 0)
        c = card("濾波器設計", "目前模式的基本參數；改了會重新設計濾波器。")
        row(c, self.delay, "混合相位的濾波器延遲",
            "混合相位模式下濾波器的延遲（播放會晚這麼多）。越長能修正的相位越多，但延遲越大。建議 20–40 ms。")
        row(c, self.split, help_text="打開後左右聲道各用自己的延遲設計（上面的延遲不用），延遲較短的一邊在濾波器前面"
                                     "補上差值（MIMO 支援濾波器一起補），兩邊總延遲都等於較長的那個，左右時間不會錯開。")
        rs = [row(c, self.delay_l, "左聲道延遲", "左聲道（含它送到右喇叭的 MIMO 支援）設計用的延遲。", sub=True),
              row(c, self.delay_r, "右聲道延遲", "右聲道（含它送到左喇叭的 MIMO 支援）設計用的延遲。", sub=True)]
        follow(self.split, rs)
        row(c, self.pfmax, "相位修正上限",
            "只修正這個頻率以下的相位（0＝不修相位，最高可到 20 kHz）。高頻相位受位置影響大，建議 300–500 Hz。")
        row(c, self.dip, "避免填深谷",
            "量測上比目標低超過這麼多的深谷不補（通常是房間抵消，補了只會浪費功率）。0＝關閉。")
        row(c, self.pre, "預振鈴上限",
            "濾波器在主峰之前允許的長度，需小於上面的延遲。越短前振鈴越少，但低頻相位修正越少。")
        row(c, self.head, "預留餘量", "整體先降低這麼多，避免提升的頻段削波。")
        row(c, self.align, help_text="依量測的到達時間差延遲較近的喇叭，讓左右同時到達聆聽位置。")
        c = card("MIMO 支援喇叭", "讓另一邊喇叭幫忙修正低頻。開關和「濾波器」頁的 MIMO 是同一個。")
        self.mimo_on = QCheckBox("使用 MIMO 聯合校正")          # added: on/off here too (same setting as the filter page)
        self.mimo_on.setChecked(bool(s.get("mimo", False)))
        row(c, self.mimo_on, help_text="打開：低頻由另一顆喇叭發出支援訊號，一起修平每個量測點。關閉：左右各自校正（原本的做法）。"
                                       "改變後要按「匯出」才會套用到播放。")
        row(c, self.mimo_fmax, "支援喇叭頻率上限", "只在這個頻率以下使用另一邊喇叭幫忙（駐波範圍），建議 120–200 Hz。", sub=True)
        row(c, self.mimo_sup, "支援強度", "另一邊喇叭幫忙的程度：100％＝完整，越低越保守、越接近不用 MIMO。", sub=True)
        row(c, self.mimo_mode, "模式",
            "空間一致：讓各量測位置的幅度更一致。餘音控制：也抵消低頻餘音（類似 Dirac ART），效果強但較不保守。", sub=True)
        self.mimo_warn = QLabel("支援強度是 0％：MIMO 打開也沒有效果，等於關閉。")
        self.mimo_warn.setWordWrap(True)
        self.mimo_warn.setStyleSheet("color:#B54708;font-size:12px;")
        c.v.addWidget(self.mimo_warn)

        def _mimo_check(*_):
            self.mimo_warn.setVisible(self.mimo_on.isChecked() and self.mimo_sup.value() <= 0)
        self.mimo_on.toggled.connect(_mimo_check)
        self.mimo_sup.valueChanged.connect(_mimo_check)
        _mimo_check()
        self.modal_t60 = dsp(0, 1.0, s.get("modal_t60", 0.0), " s", 0.05)
        self.modal_t60.setDecimals(2)
        self.modal_fmax = dsp(60, 300, s.get("modal_fmax", 200.0), " Hz", 10)
        c = card("模態等化", "在「濾波器」頁打開模態等化後才有作用：縮短駐波的餘音。")
        row(c, self.modal_t60, "目標餘音", "駐波的餘音要縮短到多長。0＝自動，跟中頻的殘響時間一樣。")
        row(c, self.modal_fmax, "頻率上限", "只處理這個頻率以下的房間模態，建議 150–250 Hz。")
        self.g_pre = QCheckBox("混合相位預振鈴上限")
        self.g_pre.setChecked(bool(s.get("guard_pre", False)))
        self.g_pre_db = dsp(-60, -10, s.get("guard_pre_db", -30.0), " dB", 1)
        self.g_pre_bands = QCheckBox("分頻段縮小")
        self.g_pre_bands.setChecked(bool(s.get("guard_pre_bands", False)))
        self.g_pre_self = QCheckBox("也檢查濾波器本身的預振鈴")
        self.g_pre_self.setChecked(bool(s.get("guard_pre_self", False)))
        self.g_pre_self_db = dsp(-60, -6, s.get("guard_pre_self_db", -20.0), " dB", 1)
        self.g_bass = QCheckBox("低頻只削不補")
        self.g_bass.setChecked(bool(s.get("guard_bass", False)))
        self.g_bass_hz = dsp(0, 100, s.get("guard_bass_hz", 0.0), " Hz", 5)
        self.g_slope_on = QCheckBox("限制提升的斜率")
        self.g_slope_on.setChecked(bool(s.get("guard_slope_on", False)))
        self.g_slope = dsp(6, 96, s.get("guard_slope", 24.0), " dB/oct", 6)
        self.g_soft = QCheckBox("軟限幅")
        self.g_soft.setChecked(bool(s.get("guard_soft", False)))
        self.g_conf = QCheckBox("各位置不一致的頻段減少修正")
        self.g_conf.setChecked(bool(s.get("guard_confidence", False)))
        self.g_mag = QCheckBox("相位修正不扭曲幅度")                       # added: magnitude fidelity (default on)
        self.g_mag.setChecked(bool(s.get("guard_mag", True)))
        self.g_mag_db = dsp(0.2, 6, s.get("guard_mag_db", 1.0), " dB", 0.2)
        self.g_thd = QCheckBox("失真高的頻段減少提升")                     # added: distortion guard
        self.g_thd.setChecked(bool(s.get("guard_thd", False)))
        self.g_thd_pct = dsp(0.5, 20, s.get("guard_thd_pct", 3.0), " %", 0.5)
        c = card("保護機制", "選用；除了「相位修正不扭曲幅度」預設打開，其他預設關閉，關閉時濾波器和原本完全相同。")
        row(c, self.g_pre, help_text="可聽的預振鈴超過上限時，縮小相位修正（依各頻段的聽覺遮蔽時間判斷）。")
        r1 = row(c, self.g_pre_db, "預振鈴上限", "建議 −30 dB；越低越嚴格。", sub=True)
        r2 = row(c, self.g_pre_self, help_text="耳朵不在量測點時，房間的抵消不一定成立，所以也限制濾波器本身的預振鈴。")
        r3 = row(c, self.g_pre_self_db, "濾波器本身的預振鈴上限", "建議 −20 dB。", sub=True)
        r4 = row(c, self.g_pre_bands, help_text="只縮小超過上限的頻段，其他頻段保留完整的相位修正。", sub=True)
        follow(self.g_pre, [r1])
        follow(self.g_pre_self, [r3])
        follow([self.g_pre, self.g_pre_self], [r4])
        row(c, self.g_bass, help_text="在喇叭本身的低頻極限以下不提升，只衰減（避免推不動的低頻造成失真）。")
        r = row(c, self.g_bass_hz, "只削不補的頻率", "0＝依量測自動偵測喇叭的低頻極限。", sub=True)
        follow(self.g_bass, [r])
        row(c, self.g_slope_on, help_text="去掉很窄、很陡的提升（這種提升通常只在單一位置有效）。")
        r = row(c, self.g_slope, "提升的斜率上限", "每八度最多提升這麼多，建議 24 dB/oct。", sub=True)
        follow(self.g_slope_on, [r])
        row(c, self.g_soft, help_text="接近最大提升／衰減時平順收斂，不會突然被截平。")
        row(c, self.g_conf, help_text="各量測位置差異大的頻段減少修正，避免只對一個點好、其他位置變差。")
        row(c, self.g_mag, help_text="混合相位時，相位修正需要的預響應比濾波器延遲長，超出的部分被截掉，"
                                     "濾波器的幅度就偏離設計（低頻共振處可能多削十幾 dB、挖出凹洞）。"
                                     "打開後逐頻段縮小相位修正，直到幅度回到設計值的容許誤差內。")
        r = row(c, self.g_mag_db, "幅度容許誤差", "建議 1 dB。", sub=True)
        follow(self.g_mag, [r])
        row(c, self.g_thd, help_text="用 REW 量到的失真（THD）：失真越高提升越少，超過上限的頻段不提升，"
                                     "避免把喇叭推到更失真。需要從「匯入 REW…」匯入的測量（REW 有失真資料）。")
        r = row(c, self.g_thd_pct, "失真上限", "THD 到這個值就不再提升，一半以下照常提升；建議 3%。", sub=True)
        follow(self.g_thd, [r])
        # ---- added features (defaults keep the original behaviour)
        self.strength = QComboBox()
        for k in ("原本", "輕", "中", "強"):
            self.strength.addItem(k)
        self.strength.setCurrentText(s.get("strength", "原本"))
        self.strength.setToolTip("DRC 式校正強度：同時設定幅度視窗、相位視窗與後振鈴截斷。\n"
                                 "輕＝較短視窗、只修直達聲附近；強＝較長視窗、修到更多房間殘響。下面個別勾選的項目優先。")
        c = card("校正強度與截斷", "參考 DRC-FIR／DRCDesigner 的新增功能；預設關閉＝原本的演算法。")
        row(c, self.strength, "校正強度",
            "一次設定幅度視窗、相位視窗與後振鈴截斷。輕＝只修直達聲附近；強＝修到更多房間殘響。下面個別勾選的項目優先。")
        self.epw = QCheckBox("相位修正改用較短視窗")
        self.epw.setChecked(bool(s.get("ep_window", False)))
        self.epc = dsp(1, 30, s.get("ep_cycles", 4.0), " 週期", 0.5)
        self.ept = dsp(5, 500, s.get("ep_tmax_ms", 30.0), " ms", 5)
        row(c, self.epw, help_text="只修直達聲與早期反射的相位，不追房間後段的反射（換位置時較穩定）。")
        ra = row(c, self.epc, "相位視窗長度", "每個頻率看幾個週期；越短越只看直達聲。", sub=True)
        rb = row(c, self.ept, "相位視窗上限", "低頻視窗最長不超過這個時間。", sub=True)
        follow(self.epw, [ra, rb])
        self.fdt = QCheckBox("頻率相依截斷")
        self.fdt.setChecked(bool(s.get("fd_trunc", False)))
        self.fdpre = dsp(0.5, 50, s.get("fd_pre_cycles", 6.0), " 週期", 0.5)
        self.fdpost = dsp(2, 200, s.get("fd_post_cycles", 15.0), " 週期", 1)
        row(c, self.fdt, help_text="濾波器的振鈴長度依頻率決定：低頻長、高頻短（DRC 的 ISPE／RT 作法）。")
        ra = row(c, self.fdpre, "預振鈴保留", "主峰之前保留幾個週期。", sub=True)
        rb = row(c, self.fdpost, "後振鈴保留", "主峰之後保留幾個週期。", sub=True)
        follow(self.fdt, [ra, rb])
        self.hmode = QComboBox()
        self.hmode.addItem("原本（以最高峰值計算）", "原本")
        self.hmode.addItem("建議（ERB 平滑第 95 百分位 + 1 dB）", "建議")
        self.hmode.setCurrentIndex(max(self.hmode.findData(s.get("headroom_mode", "原本")), 0))
        row(c, self.hmode, "預留餘量的計算方式",
            "原本：以濾波器最高的那個尖峰決定降多少。建議：用聽覺平滑後的增益，不會因為很窄的尖峰降太多音量。")
        self.fixrs = QCheckBox("重採樣保持濾波器增益")
        self.fixrs.setChecked(bool(s.get("fix_resample", False)))
        row(c, self.fixrs, help_text="播放取樣率和設計時不同需要重採樣時，修正升頻 +6 dB 的問題並保留舊 Nyquist 以上的頻段。")
        # ---- all-pass phase notes (defaults keep the original behaviour)
        c = card("相位工具", "全通配對、分頻相位、VBA；預設關閉。")
        self.apm = QCheckBox("左右全通配對")
        self.apm.setChecked(bool(s.get("ap_match", False)))
        self.apm.setToolTip("自動找全通濾波器（頻率、Q、一般或時間反轉、必要時成對相反方向），\n讓左右喇叭的 excess phase 一致；每一段都檢查可聽的前回音。")
        self.apq = dsp(1, 30, s.get("ap_q", 10.0), "", 0.5)
        self.apf = dsp(200, 5000, s.get("ap_fmax", 2000.0), " Hz", 100)
        self.aprev = QCheckBox("允許時間反轉全通")
        self.aprev.setChecked(bool(s.get("ap_rev", True)))
        self.aprev.setToolTip("時間反轉全通會產生前回音，每一段都會檢查可聽度；超過上限就降低 Q 或放棄。")
        self.appre = dsp(-60, -10, s.get("ap_pre_db", -30.0), " dB", 1)
        row(c, self.apm, help_text="自動找全通濾波器，讓左右喇叭的 excess phase 一致（可在「分析」頁的相位（excess）圖確認）。"
                                   "每一段都檢查可聽的前回音。")
        ra = row(c, self.apq, "全通 Q 上限", "越高越能修窄的相位差，但振鈴越長。建議 10。", sub=True)
        rb = row(c, self.apf, "配對頻率上限", "只配對這個頻率以下的相位差，建議 2000 Hz。", sub=True)
        rc = row(c, self.aprev, help_text="時間反轉全通能修正更多相位但會產生前回音；超過下面的上限就降低 Q 或放棄。", sub=True)
        rd = row(c, self.appre, "前回音上限", "建議 −30 dB。", sub=True)
        self.apsame = QCheckBox("左右用同樣的視窗長度（都 500 ms，建議）")
        self.apsame.setChecked(bool(s.get("ap_same_win", True)))
        self.apsame.setToolTip("比較左右相位時兩邊應該用同樣的視窗；房間低頻餘音比 500 ms 長時，\n"
                               "左右視窗不同本身就會造成假的低頻相位差。\n"
                               "取消勾選＝筆記的設定（左 500 ms、右 1000 ms）。")
        re_ = row(c, self.apsame, help_text="左右視窗不同本身就會造成假的低頻相位差。取消勾選＝筆記的設定（左 500 ms、右 1000 ms）。",
                  sub=True)
        follow(self.apm, [ra, rb, rc, rd, re_])
        self.xo = QCheckBox("分頻相位線性化")
        self.xo.setChecked(bool(s.get("xo_phase", False)))
        self.xo.setToolTip("自動找出喇叭分頻器造成的相位轉動（1 或 2 階全通模型），用時間反轉全通抵消。")
        self.xohz = dsp(0, 5000, s.get("xo_hz", 0.0), " Hz", 50)
        row(c, self.xo, help_text="自動找出喇叭分頻器造成的相位轉動（1 或 2 階全通模型），用時間反轉全通抵消。")
        r = row(c, self.xohz, "分頻點", "0＝自動搜尋；Tannoy Arden 約 1100 Hz。", sub=True)
        follow(self.xo, [r])
        self.vba = QCheckBox("VBA 低頻模組")
        self.vba.setChecked(bool(s.get("vba", False)))
        self.vba.setToolTip("加一個延遲、反相、低通的副本，抵消後牆等強烈的低頻反射；\n延遲與強度依量測自動搜尋，沒有改善就不使用。")
        self.vbafc = dsp(40, 300, s.get("vba_fc", 120.0), " Hz", 10)
        row(c, self.vba, help_text="加一個延遲、反相、低通的副本，抵消後牆等強烈的低頻反射；延遲與強度依量測自動搜尋，沒有改善就不使用。")
        r = row(c, self.vbafc, "VBA 低通頻率", "副本只含這個頻率以下的低頻，建議 120 Hz。", sub=True)
        follow(self.vba, [r])
        # ---- Acourate-inspired magnitude design (defaults keep the original behaviour)
        c = card("Acourate 式幅度設計", "追峰包絡與「目標放在量測下方」：修正以削峰為主、幾乎不補；預設關閉。")
        self.envs = QCheckBox("追峰包絡平滑")
        self.envs.setChecked(bool(s.get("env_smooth", False)))
        self.envw = dsp(0.05, 1.0, s.get("env_width", 1 / 6), " oct", 0.05)
        self.envw.setDecimals(2)
        # the box shows 2 decimals (1/6 -> 0.17): keep the stored value unless the user changes it
        self._envw_orig, self._envw_shown = float(s.get("env_width", 1 / 6)), self.envw.value()
        row(c, self.envs, help_text="量測曲線改用貼著峰值走、跨過凹陷的包絡再設計修正：峰會被削，"
                                    "比包絡寬度窄的凹陷（通常隨位置變化）不會被補。")
        r = row(c, self.envw, "包絡寬度", "比這個寬度窄的凹陷會被跨過；建議 1/6 倍頻程（0.17）。", sub=True)
        follow(self.envs, [r])
        self.tund = QCheckBox("目標放在量測下方（只削不補）")
        self.tund.setChecked(bool(s.get("target_under", False)))
        self.tundp = dsp(0, 60, s.get("target_under_pct", 20.0), " %", 5)
        row(c, self.tund, help_text="目標自動貼在量測曲線稍下方：目標以上的峰全部削掉，目標以下的凹陷完全不補"
                                    "（Acourate 的作法）。不耗餘量、不推喇叭。左右用同一個位移量，保留左右平衡。")
        r = row(c, self.tundp, "目標以下、不修正的頻段比例", "目標跨過的凹陷與喇叭自然衰減區的比例；建議 20%。", sub=True)
        follow(self.tund, [r])
        # ---- added: 分頻段校正 (DRC 平面感改善; default off = original behaviour)
        c = card("分頻段校正（改善校正後聲音變平）",
                 "低頻積極修正、中頻適度修正、高頻保留喇叭原本的聲音。預設開啟：所有濾波器設計（幅度、相位、模態、"
                 "MIMO、相位工具、低音砲 EQ、FIR 工具）與自動最佳化都依此運作；取消勾選＝原本的全頻等強度校正。")
        self.bs_on = QCheckBox("依頻段調整校正強度")
        self.bs_on.setChecked(bool(s.get("band_strength", False)))
        self.bs_f1 = dsp(60, 1000, s.get("bs_f1", 200.0), " Hz", 10)
        self.bs_low = dsp(0, 100, s.get("bs_low", 100.0), " %", 5)
        self.bs_f2 = dsp(100, 5000, s.get("bs_f2", 500.0), " Hz", 50)
        self.bs_mid = dsp(0, 100, s.get("bs_mid", 50.0), " %", 5)
        self.bs_high = dsp(0, 100, s.get("bs_high", 0.0), " %", 5)
        row(c, self.bs_on, help_text="修正量依頻率縮小：幅度、相位修正與模態等化都照同一個比例，不只是把 EQ 增益打折。"
                                     "全頻都修到很平時，聲音容易變平、變薄、少了深度。轉換頻率以下是房間駐波主導，等化"
                                     "有效；以上主要是喇叭本身的指向性與反射，量到的峰谷多半換個位置就不同，硬修反而讓好"
                                     "喇叭變差（Toole）；高頻的相位修正也只在麥克風那一點成立（Dirac）。")
        rows_bs = [row(c, self.bs_f1, "低頻段上限",
                       "這個頻率以下照「低頻強度」修正：房間駐波主導的範圍（轉換頻率，一般家用房間約 200–300 Hz）。",
                       sub=True),
                   row(c, self.bs_low, "低頻強度", "建議 100%：削掉駐波峰值（深谷仍由「避免填深谷」決定不補）。", sub=True),
                   row(c, self.bs_f2, "中頻段上限", "從低頻段上限到這裡，強度平順漸變到「中頻強度」；建議 500 Hz。", sub=True),
                   row(c, self.bs_mid, "中頻強度", "建議 50%：中低頻謹慎修正，避免把厚度削掉。", sub=True),
                   row(c, self.bs_high, "高頻強度（到校正上限頻率）",
                       "從中頻段上限到「校正上限頻率」平順漸變到這個值。0%＝高頻保留原本的聲音；可逐步加到 25–50% 比較。",
                       sub=True)]
        follow(self.bs_on, rows_bs)
        # ---- added: 自動最佳化 chooses by the weighted overall score
        c = card("自動最佳化（綜合評分）", "按「自動最佳化並套用」時怎麼挑濾波器；預設關閉＝原本只看頻率響應誤差。")
        self.ascore = QCheckBox("用綜合評分挑選濾波器")
        self.ascore.setChecked(bool(s.get("auto_score", False)))
        row(c, self.ascore, help_text="分析量測資料（REW 匯入的也可以）的頻率響應、低頻衰減、Impulse、Group Delay、"
                                      "左右合成，依下面的比重算總分，選最好的；也會試相位修正上限 0／200／400 Hz 與低頻衰減控制開關"
                                      "（共 36 組，約半分鐘；需要左右喇叭在同一位置都有量測）。")
        self.aw = {}
        rows_w = []
        for key, name, dflt, hlp in (("auto_w_freq", "頻率響應", 30.0, "各頻段與目標曲線的偏差（RMS）。"),
                                     ("auto_w_decay", "低頻衰減", 25.0, "聆聽位置低頻駐波的餘音時間。"),
                                     ("auto_w_impulse", "Impulse", 15.0, "脈衝響應：預振鈴能量與 D50（前 50 ms 能量比例）。"),
                                     ("auto_w_gd", "Group Delay", 15.0, "30–300 Hz 群延遲的起伏。"),
                                     ("auto_w_coh", "左右合成", 15.0, "40–400 Hz 左右喇叭一起播放時的合成一致性。")):
            sp = dsp(0, 100, s.get(key, dflt), " %", 5)
            self.aw[key] = sp
            rows_w.append(row(c, sp, name, hlp, sub=True))
        self.aw_warn = QLabel("五項比重都是 0：至少要有一項大於 0，否則會改用預設比重（30/25/15/15/15）。")
        self.aw_warn.setWordWrap(True)
        self.aw_warn.setStyleSheet("color:#C0392B;font-size:12px;")
        c.v.addWidget(self.aw_warn)
        rows_w.append(self.aw_warn)

        def _aw_check(*_):
            self.aw_warn.setVisible(not any(v.value() > 0 for v in self.aw.values()))
        for sp in self.aw.values():
            sp.valueChanged.connect(_aw_check)
        _aw_check()
        follow(self.ascore, rows_w)
        m = win.mcfg
        c = card("量測與分析", "全部模式共用；預設關閉。")
        self.micmp = QCheckBox("麥克風校正檔用最小相位版本")
        self.micmp.setChecked(bool(m.get("mic_minphase", False)))
        self.micmp.setToolTip("原本只修正麥克風的幅度；打開後也修正它的相位（由幅度推算最小相位）。改變後會重新分析。")
        self.robust = QCheckBox("重複掃頻：次取樣對齊＋剔除異常")
        self.robust.setChecked(bool(m.get("sweep_robust", False)))
        self.robust.setToolTip("重複次數 2 以上才有作用：每次掃頻以次取樣精度對齊，\n和其他次差異太大（噪音、有人走動）的一次不列入平均。")
        self.timing = QCheckBox("聲學時間參考＋時脈漂移補償（USB 麥克風建議打開）")
        self.timing.setChecked(bool(m.get("sweep_timing", False)))
        self.timing.setToolTip("每次掃頻前後由左喇叭播一段短掃頻當時間標記，\n用來對齊延遲並修正麥克風與 DAC 的時脈差。")
        row(c, self.micmp, help_text="原本只修正麥克風的幅度；打開後也修正它的相位（由幅度推算最小相位）。改變後會重新分析。")
        self.split = QCheckBox("錄音與播放分開串流（實驗性，需打開聲學時間參考）")
        self.split.setChecked(bool(m.get("sweep_split", False)))
        row(c, self.timing, help_text="UMIK-1 之類的 USB 麥克風和 DAC 各用自己的時脈，每次掃頻的延遲都不同，"
                                      "左、右、雙聲道的量測就對不齊。打開後每次掃頻前後由左喇叭播一段短掃頻（時間標記），"
                                      "所有量測都以它對齊，並依兩個標記的間隔修正時脈差。找不到標記時自動改回原本的方法並提示。")
        row(c, self.split, help_text="麥克風和 DAC 是不同裝置時，原本用一個雙向串流同時錄放，系統要在兩個時脈之間搬資料，"
                                     "可能掉樣或補樣（脈衝響應被抹開）。打開後改成錄音、播放各開一個串流（REW 的做法），"
                                     "兩者的起始時間差由時間標記校正。開不起來時自動改回原本的方式並提示。")
        row(c, self.robust, help_text="「測量設定」的重複次數 2 以上才有作用：每次掃頻精確對齊，"
                                      "和其他次差異太大（噪音、有人走動）的一次不列入平均。")
        col.addStretch(1)
        ok = GradientButton("完成")
        ok.clicked.connect(self.accept)
        outer.addWidget(ok)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scr = self.screen().availableGeometry() if self.screen() else None
        wmax = int(scr.width() * 0.9) if scr else 1200
        hmax = int(scr.height() * 0.85) if scr else 820
        self.resize(min(max(body.sizeHint().width() + sc.verticalScrollBar().sizeHint().width() + 40, 760), wmax),
                    min(body.sizeHint().height() + 90, hmax))

    def accept(self):
        self.win.update_many(dict(split_delay=self.split.isChecked(), delay_ms_L=self.delay_l.value(),
                                  delay_ms_R=self.delay_r.value(), delay_ms=self.delay.value(), phase_fmax=self.pfmax.value(), dip=self.dip.value(),
                                  pre_ms=self.pre.value(), headroom=self.head.value(), align=self.align.isChecked(),
                                  mimo=self.mimo_on.isChecked(),
                                  mimo_fmax=self.mimo_fmax.value(), mimo_support=self.mimo_sup.value() / 100.0,
                                  mimo_mode=self.mimo_mode.currentData(), modal_t60=self.modal_t60.value(),
                                  modal_fmax=self.modal_fmax.value(), guard_pre=self.g_pre.isChecked(),
                                  guard_pre_db=self.g_pre_db.value(), guard_pre_bands=self.g_pre_bands.isChecked(),
                                  guard_pre_self=self.g_pre_self.isChecked(),
                                  guard_pre_self_db=self.g_pre_self_db.value(), guard_bass=self.g_bass.isChecked(),
                                  guard_bass_hz=self.g_bass_hz.value(), guard_slope_on=self.g_slope_on.isChecked(),
                                  guard_slope=self.g_slope.value(), guard_soft=self.g_soft.isChecked(),
                                  guard_confidence=self.g_conf.isChecked(),
                                  guard_mag=self.g_mag.isChecked(), guard_mag_db=self.g_mag_db.value(),
                                  guard_thd=self.g_thd.isChecked(), guard_thd_pct=self.g_thd_pct.value(),
                                  strength=self.strength.currentText(), ep_window=self.epw.isChecked(),
                                  ep_cycles=self.epc.value(), ep_tmax_ms=self.ept.value(), fd_trunc=self.fdt.isChecked(),
                                  fd_pre_cycles=self.fdpre.value(), fd_post_cycles=self.fdpost.value(),
                                  headroom_mode=self.hmode.currentData(),
                                  fix_resample=self.fixrs.isChecked(),
                                  ap_match=self.apm.isChecked(), ap_q=self.apq.value(), ap_fmax=self.apf.value(),
                                  ap_rev=self.aprev.isChecked(), ap_pre_db=self.appre.value(),
                                  ap_same_win=self.apsame.isChecked(),
                                  auto_score=self.ascore.isChecked(), **{k: v.value() for k, v in self.aw.items()},
                                  xo_phase=self.xo.isChecked(), xo_hz=self.xohz.value(),
                                  vba=self.vba.isChecked(), vba_fc=self.vbafc.value(),
                                  env_smooth=self.envs.isChecked(), env_width=(self._envw_orig if self.envw.value() == self._envw_shown
                                             else self.envw.value()),
                                  target_under=self.tund.isChecked(), target_under_pct=self.tundp.value(),
                                  band_strength=self.bs_on.isChecked(), bs_f1=self.bs_f1.value(), bs_f2=self.bs_f2.value(),
                                  bs_low=self.bs_low.value(), bs_mid=self.bs_mid.value(), bs_high=self.bs_high.value()))
        m = self.win.mcfg
        re_an = bool(m.get("mic_minphase", False)) != self.micmp.isChecked()
        m["mic_minphase"], m["sweep_robust"] = self.micmp.isChecked(), self.robust.isChecked()
        m["sweep_timing"], m["sweep_split"] = self.timing.isChecked(), self.split.isChecked()
        self.win.save_cfg()
        if re_an and self.win.session is not None:
            self.win.run_analysis()
        super().accept()


# ====================================================================================== main window
class MainWindow(QMainWindow):
    stateChanged = Signal()
    measureChanged = Signal()
    analysisChanged = Signal()
    designChanged = Signal()
    settingsChanged = Signal()
    balanceChanged = Signal()          # added: left / right speaker level changed (any window)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("roomcorr")
        self.cfg = QSettings("RoomCorr", "RoomCorr")
        self.engine = Engine()
        self.audition_h, self.audition_bypass = None, False
        self.preview_prof, self.preview_bypass = None, False
        self.global_bypass = False
        self.profiles = {}
        self.enabled = False
        self.slot = "std"
        self.session = None
        self.analysis = None
        self.design_result = None
        self.dworker = self.aworker = self.mworker = None
        self.d_dirty = False
        self.measuring = False
        self.current_task = None
        self.m_aborted = False
        self.engine_was_running = False
        self.mqueue = []
        os.makedirs(PROFILE_DIR, exist_ok=True)
        os.makedirs(SESS_DIR, exist_ok=True)

        self.load_cfg()

        root = QWidget()
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        h.addWidget(self._build_sidebar())
        main = QWidget()
        mv = QVBoxLayout(main)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(0)
        mv.addWidget(self._build_topbar())
        self.stack = QStackedWidget()
        self.pages = {}
        for key, cls in (("measure", MeasurePage), ("analysis", AnalysisPage), ("target", TargetPage),
                         ("filter", FilterPage), ("bass", BassPage), ("export", ExportPage)):
            self.pages[key] = cls(self)
            self.stack.addWidget(self.pages[key])
        mv.addWidget(self.stack, 1)
        h.addWidget(main, 1)
        # one-key bypass: B anywhere in the app, including dialogs and while a spin box has focus
        # (an application event filter, because a focused QLineEdit/spin box would otherwise swallow the key)
        QApplication.instance().installEventFilter(self)
        self.stateChanged.connect(self.sync_topbar)

        # tray
        self.tray = QSystemTrayIcon(dot_icon("#9AA5BB"), self)
        self.tray_menu = QMenu()
        self.a_toggle = QAction("校正 開／關", self)
        self.a_toggle.triggered.connect(lambda: self.set_enabled(not self.enabled))
        self.tray_menu.addAction(self.a_toggle)
        self.tray_menu.addSeparator()
        self.slot_actions = {}
        for sid, name in A.SLOTS:
            act = QAction(name, self)
            act.setCheckable(True)
            act.triggered.connect(lambda _=False, s=sid: self.set_slot(s))
            self.tray_menu.addAction(act)
            self.slot_actions[sid] = act
        self.tray_menu.addSeparator()
        for text, fn in (("顯示視窗", self.show_raise), ("結束", QApplication.quit)):
            a = QAction(text, self)
            a.triggered.connect(fn)
            self.tray_menu.addAction(a)
        self.tray.setContextMenu(self.tray_menu)
        self.tray.activated.connect(lambda r: self.set_enabled(not self.enabled) if r == QSystemTrayIcon.Trigger else None)
        self.tray.show()

        self.design_timer = QTimer(self)
        self.design_timer.setSingleShot(True)
        self.design_timer.timeout.connect(self.run_design)
        self.designChanged.connect(self.update_pending_note)       # added: 「尚未套用」 note
        self.stateChanged.connect(self.update_pending_note)
        self.audio_watch = QTimer(self)                            # added: playback watchdog
        self.audio_watch.timeout.connect(self.check_audio)
        self.audio_watch.start(2000)
        self.reload_profiles()
        last = self.cfg.value("session", "")
        if last and os.path.isdir(os.path.join(SESS_DIR, last)):
            try:
                self.session = Session(os.path.join(SESS_DIR, last))
            except Exception as e:  # noqa: BLE001
                print("ignoring unreadable session", last, e)
        self.set_engine_kind()                   # added: built-in (default) or CamillaDSP playback
        self.engine.level_match = self.acfg["match"]
        self.engine.gain_db = self.acfg["trim"] / 10
        self.engine.ch_gain_db = [self.acfg.get("trim_l", 0) / 10, self.acfg.get("trim_r", 0) / 10]
        self.goto("measure")
        self.refresh_all()
        self.statusBar().setStyleSheet(f"color:{MUTED};background:{BG};")
        if self.session is not None and self.session.has("L", 1):
            QTimer.singleShot(400, self.run_analysis)
        if self.cfg.value("autostart", True, bool):
            QTimer.singleShot(500, self.start_audio)

    # ------------------------------------------------------------ global top bar (mode, correction, bypass)
    def _build_topbar(self):
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(28, 14, 28, 0)
        lay.setSpacing(12)
        # added: status notes — design not yet applied / playback stopped (display only, never changes the audio)
        self.top_audio = QPushButton("")
        self.top_audio.setCursor(Qt.PointingHandCursor)
        self.top_audio.setStyleSheet("QPushButton{background:#FDECEA;color:#B42318;border:1px solid #F5C2BC;"
                                     "border-radius:14px;padding:5px 14px;font-weight:600;}")
        self.top_audio.clicked.connect(self._restart_audio_clicked)
        self.top_audio.hide()
        self.top_pending = QPushButton("")
        self.top_pending.setCursor(Qt.PointingHandCursor)
        self.top_pending.setStyleSheet("QPushButton{background:#FFF4E5;color:#B54708;border:1px solid #F7D9A8;"
                                       "border-radius:14px;padding:5px 14px;font-weight:600;}")
        self.top_pending.clicked.connect(lambda: self.goto("export"))
        self.top_pending.hide()
        lay.addWidget(self.top_audio)
        lay.addWidget(self.top_pending)
        lay.addStretch(1)
        self.top_slots = Segmented([(n, k) for k, n in A.SLOTS], self.slot)
        self.top_slots.changed.connect(self.set_slot)
        self.top_enable = CapsuleToggle()
        self.top_enable.toggled.connect(self.set_enabled)
        self.top_bypass = GradientButton("Bypass（B）", "outline")
        self.top_bypass.setMinimumWidth(170)
        self.top_bypass.setToolTip("一鍵比較原始聲音；任何頁面按鍵盤 B 也可以切換")
        self.top_bypass.clicked.connect(self.toggle_bypass)
        lay.addWidget(self.top_slots)
        lay.addWidget(self.top_enable)
        lay.addWidget(self.top_bypass)
        return bar

    def eventFilter(self, obj, ev):
        """B = bypass, app-wide.  Handled at ShortcutOverride, which Qt delivers BEFORE handing the key to the input
        method, so it also works with 注音／拼音 input sources active (a plain KeyPress never arrives then)."""
        t = ev.type()
        if t in (QEvent.ShortcutOverride, QEvent.KeyPress) and ev.key() == Qt.Key_B and not ev.isAutoRepeat() \
                and ev.modifiers() in (Qt.NoModifier, Qt.KeypadModifier):
            fw = obj if not isinstance(obj, QApplication) else QApplication.focusWidget()
            from PySide6.QtWidgets import QAbstractSpinBox, QLineEdit, QTextEdit
            if isinstance(fw, (QLineEdit, QTextEdit)) and not isinstance(fw.parent(), (QAbstractSpinBox, QComboBox)) \
                    and not (isinstance(fw, QTextEdit) and fw.isReadOnly()):
                return False                                  # a real text field: let the letter through
            if t == QEvent.ShortcutOverride:                 # Qt sends this first for every physical press
                self.toggle_bypass()
            ev.accept()                                       # the KeyPress (if any) is swallowed, no second toggle
            return True
        return super().eventFilter(obj, ev)

    def sync_topbar(self):
        if not hasattr(self, "top_slots"):
            return
        self.top_slots.set_value(self.slot)
        self.top_enable.set_on(self.enabled)
        on = bool(self.global_bypass)
        self.top_bypass.variant = "primary" if on else "outline"
        g = self.engine.bypass_gain_db() if self.engine.level_match else 0.0
        self.top_bypass.setText(("Bypass 中（B 恢復）" if on else "Bypass（B）") + (f"  {g:+.1f} dB" if abs(g) >= 0.05 else ""))
        self.top_bypass.setToolTip("一鍵比較原始聲音；任何頁面按鍵盤 B 也可以切換。"
                                   + (f"\nBypass 時原始聲音衰減 {g:+.1f} dB，對齊濾波器的中頻音量（公平 A/B，可在「輸出裝置」關閉）"
                                      if abs(g) >= 0.05 else ""))
        self.top_bypass.update()

    def toggle_bypass(self):
        self.set_bypass(not self.global_bypass)

    # ------------------------------------------------------------ added: 「尚未套用」 note
    def _profile_raw(self, sid):
        """The slot's saved L/R filters as written by 匯出 ({} = nothing saved, None = multi-output, not compared)."""
        sf = self.slot_folder(sid)
        if os.path.exists(os.path.join(sf, "profile.json")):
            return None
        paths = [os.path.join(sf, f"{c}.wav") for c in "LR"]
        if not all(os.path.exists(p) for p in paths):
            return {}
        key = tuple(os.path.getmtime(p) for p in paths)
        cache = self.__dict__.setdefault("_praw_cache", {})
        if sid in cache and cache[sid][0] == key:
            return cache[sid][1]
        try:
            raw = {c: np.asarray(wavfile.read(p)[1], np.float32) for c, p in zip("LR", paths)}
        except Exception:  # noqa: BLE001
            return None
        cache[sid] = (key, raw)
        return raw

    def design_pending(self):
        """None = what plays is the current design (or can't tell); "none" = slot has no saved filter;
        "diff" = the design on screen differs from the saved filter that is playing; "preview" = 試聽 of it."""
        ds = getattr(self, "design_result", None)
        if ds is None or self.analysis is None:
            return None
        raw = self._profile_raw(self.slot)
        if raw is None:
            return None
        def same(h, r):                          # float rounding (1 ulp) is not a different filter
            h = np.asarray(h, np.float32)
            return h.shape == r.shape and float(np.max(np.abs(h - r))) <= 1e-5 * max(float(np.max(np.abs(r))), 1e-12)
        if raw and all(same(ds.h[c], raw[c]) for c in "LR"):
            return None
        if getattr(self, "preview_prof", None) is not None:
            return "preview"
        return "diff" if raw else "none"

    def update_pending_note(self, *_):
        if not hasattr(self, "top_pending"):
            return
        st = self.design_pending()
        if st is None:
            self.top_pending.hide()
            return
        when = ""
        try:
            when = json.load(open(os.path.join(self.slot_folder(), "mounted.json"))).get("time", "")[5:16]
        except Exception:  # noqa: BLE001
            pass
        txt = {"diff": "⚠ 設計已改變，尚未套用 — 按這裡到「匯出」",
               "none": f"⚠「{self.slot_name()}」還沒有匯出濾波器 — 按這裡到「匯出」",
               "preview": "試聽中：正在播放尚未匯出的設計"}[st]
        tip = {"diff": "畫面上的設計（目標曲線、設定）和正在播放的濾波器不同。"
                       f"喇叭播放的仍是{('「' + when + '」') if when else '上次'}匯出的濾波器；"
                       "按「匯出」或打開匯出頁的「試聽」才聽得到新的設計。",
               "none": "這個模式還沒有存過濾波器，開啟校正也聽不到效果。",
               "preview": "匯出頁的「試聽」開著：聽到的是目前的設計，但還沒存檔；按「匯出」才會保留。"}[st]
        self.top_pending.setText(txt)
        self.top_pending.setToolTip(tip)
        self.top_pending.show()

    # ------------------------------------------------------------ added: playback watchdog (DAC gone / engine died)
    def _engine_problem(self):
        """None while playback is fine or intentionally stopped; else a short reason."""
        e = self.engine
        h = getattr(e, "proc", None) if hasattr(e, "proc") else getattr(e, "stream", None)
        if h is None or self.measuring or self.mworker is not None:
            self._wd_cb = None
            return None
        if not e.running:
            return "stopped"
        n = getattr(e, "cb_count", None) if hasattr(e, "stream") else None
        if n is not None:                        # built-in engine: no audio callbacks for ~4 s = stalled device
            prev, stall = getattr(self, "_wd_cb", None) or (None, 0)
            stall = stall + 1 if n == prev else 0
            self._wd_cb = (n, stall)
            if stall >= 2:
                return "stalled"
        return None

    def _camilla_error(self):
        try:
            import re
            import roomcorr_camilla as C
            lines = [ln for ln in open(C.LOG, errors="ignore").read().splitlines() if "ERROR" in ln]
            if lines:
                return re.sub(r"\x1b\[[0-9;]*m", "", lines[-1]).split("> ")[-1].strip()
        except Exception:  # noqa: BLE001
            pass
        return ""

    def check_audio(self):
        prob = self._engine_problem()
        if prob is None:
            if getattr(self, "_wd_alerted", False):
                self._wd_alerted = False
                self.top_audio.hide()
                self.update_device_card()
            return
        if getattr(self, "_wd_alerted", False):
            return
        self._wd_alerted = True
        why = self._camilla_error() if hasattr(self.engine, "proc") else ""
        dac = self.acfg.get("out") or "DAC"
        msg = (f"播放已中斷：「{dac.strip()}」可能已斷線、關機或被其他程式占用，現在聽到的聲音沒有經過校正"
               "（系統輸出是 BlackHole 時可能完全沒聲音）。" + (f"\n\nCamillaDSP：{why}" if why else "")
               + "\n\n接好 DAC 後按上方紅色提示，或在「輸出裝置」重新啟動。")
        self.top_audio.setText("⚠ 播放已中斷 — 按這裡重新啟動")
        self.top_audio.setToolTip(msg)
        self.top_audio.show()
        self.device_card.set_status("已中斷", False)
        try:
            if self.tray.isVisible():
                self.tray.showMessage("RoomCorr：播放已中斷", f"「{dac.strip()}」可能已斷線，聲音沒有經過校正。")
        except Exception:  # noqa: BLE001
            pass
        box = QMessageBox(QMessageBox.Warning, "播放已中斷", msg, QMessageBox.Ok, self)
        box.setModal(False)
        box.show()
        self._wd_box = box

    def _restart_audio_clicked(self):
        self._wd_alerted = False
        self._wd_cb = None
        self.top_audio.hide()
        self.start_audio()
        QTimer.singleShot(2500, self.check_audio)

    # ------------------------------------------------------------ sidebar
    def _build_sidebar(self):
        from PySide6.QtWidgets import QFrame
        sb = QFrame()
        sb.setObjectName("sidebar")
        sb.setFixedWidth(232)
        v = QVBoxLayout(sb)
        v.setContentsMargins(14, 20, 14, 16)
        v.setSpacing(6)
        row = QHBoxLayout()
        lg = QLabel()
        lg.setPixmap(logo_pixmap())
        lg.setFixedSize(36, 36)
        t = QLabel("roomcorr")
        t.setStyleSheet("font-size:19px;font-weight:800;")
        row.addWidget(lg)
        row.addWidget(t)
        row.addStretch(1)
        v.addLayout(row)
        v.addSpacing(14)
        self.nav = {}
        for key, icon, text in PAGES:
            b = NavButton(icon, text)
            b.clicked.connect(lambda _=False, k=key: self.goto(k))
            v.addWidget(b)
            self.nav[key] = b
        v.addStretch(1)
        self.device_card = DeviceCard()
        self.device_card.clicked.connect(self.open_audio)
        v.addWidget(self.device_card)
        return sb

    def goto(self, key):
        if key != "export" and "export" in self.pages:
            self.pages["export"].stop_listen()
        self.stack.setCurrentWidget(self.pages[key])
        for k, b in self.nav.items():
            b.setChecked(k == key)
        if key == "analysis" and self.analysis is None and self.session is not None and self.aworker is None \
                and self.session.has("L", 1):
            self.run_analysis()
        if key == "bass":
            self.pages["bass"].reload_if_visible()

    # ------------------------------------------------------------ config
    def scan_devices(self, rescan=False):
        """(Re)read the CoreAudio device list.  rescan=True re-initialises PortAudio so devices plugged in or
        switched on after launch show up."""
        import sounddevice as sd
        if rescan and not self.engine.running:
            try:
                sd._terminate()
                sd._initialize()
            except Exception as e:  # noqa: BLE001
                print("portaudio re-init failed", e)
        self.devs = sd.query_devices()
        ins = [(i, d["name"]) for i, d in enumerate(self.devs) if d["max_input_channels"] >= 2]
        outs = [(i, d["name"]) for i, d in enumerate(self.devs) if d["max_output_channels"] >= 1]
        self.play_in = ins
        self.play_out = [(i, n) for i, n in outs if self.devs[i]["max_output_channels"] >= 2]
        self.mic_devices = [d["name"] for d in self.devs if d["max_input_channels"] >= 1 and "blackhole" not in d["name"].lower()]
        self.out_devices = [n for i, n in self.play_out if "blackhole" not in n.lower()]
        self.dev_index = {d["name"]: i for i, d in enumerate(self.devs)}

    def dev_id(self, name, what="裝置"):
        """PortAudio index for a device name; rescans and falls back to a case-insensitive / prefix match."""
        if name in self.dev_index:
            return self.dev_index[name]
        self.scan_devices(rescan=not self.engine.running)
        if name in self.dev_index:
            return self.dev_index[name]
        low = (name or "").strip().lower()
        for n, i in self.dev_index.items():
            if n.strip().lower() == low or (low and (n.lower().startswith(low) or low.startswith(n.lower()))):
                return i
        raise RuntimeError(f"找不到{what}「{name}」。請確認它已開機並接上，然後到左下角「輸出裝置」按「重新掃描」重新選擇。"
                           "\n\n目前系統看到的裝置：\n" + self.device_report())

    def device_report(self):
        lines = []
        for i, d in enumerate(self.devs):
            lines.append(f"{d['name']}　輸入 {d['max_input_channels']} 聲道／輸出 {d['max_output_channels']} 聲道"
                         f"　{d['default_samplerate'] / 1000:g} kHz")
        return "\n".join(lines) if lines else "（沒有找到任何音訊裝置）"

    def load_cfg(self):
        c = self.cfg
        self.scan_devices()
        ins, outs = self.play_in, self.play_out

        def first(lst, words):
            return next((n for n in lst if any(w in n.lower() for w in words)), None)
        saved = json.loads(c.value("acfg", "{}") or "{}")
        a_in = saved.get("in") or first([n for _, n in ins], ("blackhole",)) or (ins[0][1] if ins else "")
        a_out = saved.get("out") or next((n for n in self.out_devices), "")
        self.acfg = dict(rate=48000, block=1024, trim=0, match=True, trim_l=0, trim_r=0, engine="builtin", camilla_bin="")
        self.acfg.update(saved)
        self.acfg.update({"in": a_in, "out": a_out})
        saved = json.loads(c.value("mcfg", "{}") or "{}")
        m_in = saved.get("m_in") or first(self.mic_devices, ("umik", "mic", "minidsp", "usb"))
        if not m_in:
            m_in = next((d["name"] for d in self.devs if d["max_input_channels"] >= 1 and d["max_output_channels"] == 0
                         and "blackhole" not in d["name"].lower()), self.mic_devices[0] if self.mic_devices else "")
        self.mcfg = dict(m_in=m_in, m_out=a_out, mic_ch=1, lout=1, rout=2, rate=48000, dur=8, level=-24, rep=1,
                         nsub=0, npos=5, npos_main=3, subch=[3, 4, 5, 6])
        self.mcfg.update(saved)
        self.mcfg["m_in"] = saved.get("m_in") or m_in
        self.bass_cfg = dict(fc=80.0, fam="linkwitz-riley", order=4, phase="linear", method="mso", main="design",
                             eq=True, max_delay=20.0, channels=[1, 2, 3, 4, 5, 6])
        self.bass_cfg.update(json.loads(c.value("bass_cfg", "{}") or "{}"))
        self.export_cfg = dict(folder=DEFAULT_FOLDER, ask=True)
        self.export_cfg.update(json.loads(c.value("export_cfg", "{}") or "{}"))
        saved = json.loads(c.value("slot_settings", "{}") or "{}")
        self.settings = {sid: A.slot_settings(sid, saved.get(sid)) for sid, _ in A.SLOTS}
        if A.enable_band_strength_once(self.settings, c.value("band_strength_default", False, bool)):
            c.setValue("band_strength_default", True)             # owner request 2026-12-11: done once per install,
            c.setValue("slot_settings", json.dumps(self.settings))  # afterwards the user's own choice is kept
        self.slot = c.value("slot", "std")
        if self.slot not in self.settings:
            self.slot = "std"
        self.enabled = c.value("enabled", False, bool)
        self.mic_cal = c.value("mic_cal", "") or None

    def save_cfg(self):
        c = self.cfg
        c.setValue("acfg", json.dumps(self.acfg))
        c.setValue("mcfg", json.dumps(self.mcfg))
        c.setValue("bass_cfg", json.dumps(self.bass_cfg))
        c.setValue("export_cfg", json.dumps(self.export_cfg))
        c.setValue("slot_settings", json.dumps(self.settings))
        c.setValue("slot", self.slot)
        c.setValue("enabled", self.enabled)
        c.setValue("mic_cal", self.mic_cal or "")
        c.setValue("session", self.session.name if self.session else "")

    @property
    def cur(self):
        return self.settings[self.slot]

    def set_mcfg(self, k, v):
        self.mcfg[k] = v
        self.save_cfg()

    def set_export(self, k, v):
        self.export_cfg[k] = v
        self.save_cfg()
        self.stateChanged.emit()

    def audio_rate(self):
        return int(self.acfg["rate"])

    def status(self, msg):
        self.statusBar().showMessage(msg, 6000)

    # ------------------------------------------------------------ slot / settings
    def update_setting(self, key, value, clear_points=False, preset=None):
        s = self.cur
        s[key] = value
        if clear_points:
            s["points"] = None
        if preset:
            s["preset"] = preset
        self.save_cfg()
        self.settingsChanged.emit()
        self.schedule_design()

    def update_many(self, d):
        rs = "fix_resample" in d and bool(d["fix_resample"]) != bool(self.cur.get("fix_resample", False))
        self.cur.update(d)
        self.save_cfg()
        if rs:                                  # added: saved profiles are resampled on load, reload them
            self.reload_profiles()
            self.apply_selection()
        self.settingsChanged.emit()
        self.schedule_design()

    def set_slot(self, sid):
        if sid == self.slot:
            return
        self.slot = sid
        self.save_cfg()
        self.apply_selection()
        self.settingsChanged.emit()
        self.stateChanged.emit()
        self.schedule_design()

    def slot_name(self, sid=None):
        return dict(A.SLOTS)[sid or self.slot]

    def slot_folder(self, sid=None):
        return os.path.join(PROFILE_DIR, self.slot_name(sid))

    def refresh_all(self):
        self.update_device_card()
        self.update_tray()
        self.measureChanged.emit()
        self.stateChanged.emit()

    def update_tray(self):
        self.tray.setIcon(dot_icon(COBALT if self.enabled else "#9AA5BB"))
        self.tray.setToolTip("roomcorr：" + (f"校正 開（{self.slot_name()}）" if self.enabled else "校正 關"))
        self.a_toggle.setText("校正 關閉" if self.enabled else "校正 開啟")
        for sid, a in self.slot_actions.items():
            a.setChecked(sid == self.slot)

    def set_engine_kind(self):
        """Use the playback engine chosen in the audio settings: built-in Python convolver (default, the original)
        or CamillaDSP.  Switching stops the running engine; start it again from 「輸出裝置」."""
        want = self.acfg.get("engine", "builtin")
        cur = getattr(self.engine, "kind", "builtin")
        if want == cur:
            if cur == "camilladsp":
                self.engine.binary = self.acfg.get("camilla_bin", "")
            return
        self.engine.stop()
        if want == "camilladsp":
            from roomcorr_camilla import CamillaEngine
            self.engine = CamillaEngine(self.acfg.get("camilla_bin", ""))
        else:
            self.engine = Engine()
        self.engine.level_match = self.acfg["match"]
        self.engine.gain_db = self.acfg["trim"] / 10
        self.engine.ch_gain_db = [self.acfg.get("trim_l", 0) / 10, self.acfg.get("trim_r", 0) / 10]

    def set_balance(self, left_db, right_db):
        """Left / right speaker level (dB, 0 = unchanged); takes effect at once and is remembered."""
        self.acfg["trim_l"], self.acfg["trim_r"] = int(round(left_db * 10)), int(round(right_db * 10))
        self.engine.ch_gain_db = [self.acfg["trim_l"] / 10, self.acfg["trim_r"] / 10]
        self.save_cfg()
        self.balanceChanged.emit()

    def update_device_card(self):
        self.device_card.name.setText(self.acfg["out"] or "（未選擇）")
        run = self.engine.running
        self.device_card.set_status("已連接" if run else "未啟動", run)

    def show_raise(self):
        self.show()
        self.raise_()
        self.activateWindow()

    # ------------------------------------------------------------ profiles / engine
    def reload_profiles_and_apply(self):
        self.reload_profiles()
        self.apply_selection()
        self.stateChanged.emit()

    def after_profile_change(self):
        self.reload_profiles_and_apply()

    def set_enabled(self, v):
        if v and self.slot not in self.profiles:
            self.status(f"「{self.slot_name()}」還沒有匯出濾波器：請先到「濾波器」或「匯出」按「套用並匯出」。")
        self.enabled = bool(v)
        if self.enabled and not self.engine.running and not self.measuring:
            self.start_audio()                      # turning correction on should make it audible
        self.apply_selection()
        self.save_cfg()
        self.update_tray()
        self.stateChanged.emit()

    def apply_selection(self):
        prof = self.profiles.get(self.slot) if self.enabled else None
        if prof is not None and prof.n_out > self.engine.n_out and self.engine.running:
            return self.start_audio()
        ref = prof
        if getattr(self, "preview_prof", None) is not None:
            ref = prof = self.preview_prof
        elif getattr(self, "preview_bypass", False):
            prof = None
        elif getattr(self, "audition_h", None) is not None:
            ref = prof = self._audition_profile(prof, self.audition_h)
            if getattr(self, "audition_bypass", False):
                prof = None
        if getattr(self, "global_bypass", False):
            prof = None
        self.engine.select(prof, ref)
        self.update_tray()
        self.sync_topbar()

    def _audition_profile(self, base, h):
        """Temporary profile = current output filters convolved with the FIR-tool chain (live audition).
        h: one FIR for both channels, or {"L": hL, "R": hR}."""
        fs = self.audio_rate()
        hh = h if isinstance(h, dict) else {"L": h, "R": h}
        if base is None:
            return Profile("試聽 FIR", hh["L"], hh["R"], fs)
        outs = []
        for o in base.outputs:
            hc = hh.get(o["name"])
            paths = [(inp, signal.fftconvolve(np.asarray(x, float), hc) if hc is not None else x, g) for inp, x, g in o["paths"]]
            outs.append(dict(name=o["name"], channel=o["channel"], paths=paths))
        return Profile("試聽 FIR", None, None, fs, outputs=outs)

    def design_outputs(self, ds, fs_from, fs_to):
        """Engine output set for a design result: L/R own filters plus, for a MIMO design, the support path from the
        other source channel (input index 0 = L programme, 1 = R programme)."""
        fx = bool(self.cur.get("fix_resample", False))
        rs = lambda h: self._resample(np.asarray(h, float), fs_from, fs_to, fx)  # noqa: E731
        hx = getattr(ds, "hx", None) or {}
        outs = []
        for i, c in enumerate("LR"):
            oth = "R" if c == "L" else "L"
            paths = [(i, rs(ds.h[c]), 1.0)]
            if (oth + c) in hx:
                paths.append((1 - i, rs(hx[oth + c]), 1.0))
            outs.append(dict(name=c, channel=i, paths=paths))
        return outs

    def design_profile(self, ds, fs_from, fs_to, name):
        return Profile(name, None, None, fs_to, outputs=self.design_outputs(ds, fs_from, fs_to))

    def set_preview(self, on, bypass=False):
        """Export page: play the currently designed (not yet saved) filter through the engine."""
        ds, an = self.design_result, self.analysis
        if not on or ds is None:
            self.preview_prof, self.preview_bypass = None, False
            self.apply_selection()
            self.update_pending_note()
            return
        fs = self.audio_rate()
        self.preview_prof = None if bypass else self.design_profile(ds, an.fs, fs, "預覽")
        self.preview_bypass = bypass
        if not self.engine.running and not self.measuring:
            self.start_audio()
        self.engine.select(self.preview_prof)
        self.update_tray()
        self.update_pending_note()

    def set_bypass(self, on):
        """One-click bypass of whatever is playing (saved correction, unsaved preview or FIR-tool audition)."""
        self.global_bypass = bool(on)
        if on and not self.engine.running and not self.measuring:
            self.start_audio()
        self.apply_selection()
        self.status("Bypass：原始聲音（按 B 恢復）" if on else "已恢復校正")
        self.stateChanged.emit()

    def set_audition(self, h="keep", bypass=None):
        """Called by the FIR tool: h = chain FIR to audition (None = stop, "keep" = unchanged); bypass = A/B switch."""
        if not isinstance(h, str):
            self.audition_h = h
        if bypass is not None:
            self.audition_bypass = bool(bypass)
        if (self.audition_h is not None) and not self.engine.running and not self.measuring:
            self.start_audio()
        self.apply_selection()
        self.status("FIR 工具：" + ("Bypass" if self.audition_bypass else ("這條鏈正即時套用" if self.audition_h is not None else "未套用")))

    def start_audio(self):
        if self.measuring or self.mworker is not None:
            return
        try:
            a = self.acfg
            if not a["in"] or not a["out"]:
                raise RuntimeError("請先在左下角「輸出裝置」選擇輸入（BlackHole）與輸出（DAC）。")
            if a["in"] == a["out"] or "blackhole" in a["out"].lower():
                raise RuntimeError("輸出必須是你的 DAC／喇叭，不能是輸入裝置或 BlackHole（會造成回授）。")
            self.engine.stop()
            in_id, out_id = self.dev_id(a["in"], "輸入裝置"), self.dev_id(a["out"], "輸出裝置")
            self.reload_profiles()
            n_out = max([2] + [p.n_out for p in self.profiles.values()])
            have = self.devs[out_id]["max_output_channels"]
            if n_out > have:
                raise RuntimeError(f"設定檔需要 {n_out} 個輸出聲道，但「{a['out']}」只有 {have} 個。"
                                   "請改用多聲道 DAC／音訊介面，或移除含低音砲的設定檔。")
            self.engine.configure(int(a["rate"]), int(a["block"]), n_out)
            self.engine._want = None
            self.engine._cur = None
            self.engine.level_match = a["match"]
            self.engine.gain_db = a["trim"] / 10
            self.engine.ch_gain_db = [a.get("trim_l", 0) / 10, a.get("trim_r", 0) / 10]
            self.apply_selection()
            self.engine.start(in_id, out_id)
            self.save_cfg()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "音訊錯誤", str(e))
        self.update_device_card()

    def open_audio(self):
        AudioDialog(self).exec()
        self.update_device_card()

    def open_measure_settings(self):
        MeasureDialog(self).exec()

    def open_advanced(self):
        AdvancedDialog(self).exec()

    def open_fir_tool(self):
        d = QDialog(self)
        d.setWindowTitle("FIR 工具")
        v = QVBoxLayout(d)
        v.setContentsMargins(12, 12, 12, 12)
        tab = FirToolTab(self)
        v.addWidget(tab)
        d.resize(1380, 920)
        d.finished.connect(lambda *_: tab.stop_audition())
        self.fir_dialog = d
        d.exec()
        self.fir_dialog = None

    def reload_profiles(self, *a):
        self.profiles = {}
        fs = int(self.acfg["rate"])
        for sid, name in A.SLOTS:
            p = self.slot_folder(sid)
            if os.path.isdir(p):
                try:
                    self.profiles[sid] = Profile.from_folder(p, fs, bool(self.settings[sid].get("fix_resample", False)))
                except Exception as e:  # noqa: BLE001
                    print("skip profile", name, e)

    # ------------------------------------------------------------ measurement
    def pick_cal(self):
        p, _ = QFileDialog.getOpenFileName(self, "麥克風校正檔（頻率 dB 兩欄文字檔）", "", "Text (*.txt *.cal *.csv);;All (*)")
        if p:
            try:
                R.load_curve(p)
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "無法讀取", str(e))
                return
            self.mic_cal = p
            self.save_cfg()
            self.measureChanged.emit()

    def sweep_args(self, kind):
        m = self.mcfg
        outs = {"L": [m["lout"]], "R": [m["rout"]], "LR": [m["lout"], m["rout"]]}.get(kind) \
            or [m["subch"][int(kind[1:]) - 1]]
        return dict(fs=int(m["rate"]), mic_dev=self.dev_id(m["m_in"], "麥克風輸入裝置"), mic_ch=int(m["mic_ch"]),
                    out_dev=self.dev_id(m["m_out"], "量測輸出裝置"), out_chs=outs)

    def _pause_engine(self):
        self.engine_was_running = self.engine.running
        self.engine.stop()
        self.update_device_card()

    def _resume_engine(self):
        if self.engine_was_running:
            self.engine_was_running = False
            self.start_audio()

    def do_level_check(self):
        if self.mworker is not None:
            return
        if QMessageBox.warning(self, "測試音量", "將從左右喇叭播放 2 秒掃頻。請先把放大器音量調低。繼續？",
                               QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return
        try:
            a = self.sweep_args("LR")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "裝置", str(e))
            return
        self._pause_engine()
        lvl = self.mcfg["level"]
        self.pages["measure"].lb_level.setText("測試中…")
        self.mworker = Worker(lambda prog: level_check(a["fs"], a["mic_dev"], a["mic_ch"], a["out_dev"], a["out_chs"], lvl))
        self.mworker.done.connect(self._level_done)
        self.mworker.failed.connect(self._level_failed)
        self.mworker.start()

    def _level_done(self, peak):
        self.mworker = None
        hint = "太大聲，請降低" if peak > -6 else ("太小聲，請提高" if peak < -45 else "OK")
        self.pages["measure"].lb_level.setText(f"麥克風峰值 {peak:.0f} dBFS（{hint}）")
        self._resume_engine()

    def _level_failed(self, msg):
        self.mworker = None
        self.pages["measure"].lb_level.setText("")
        QMessageBox.warning(self, "測試失敗", msg)
        self._resume_engine()

    def ensure_session(self):
        if self.session is None:
            self.new_session(self.ask_name("新量測", "這次量測要叫什麼名字？", time.strftime("%Y%m%d-%H%M%S")))
        return self.session

    def ask_name(self, title, label, default):
        """Ask for a file / folder name; returns a safe name (default when cancelled or empty)."""
        text, ok = QInputDialog.getText(self, title, label, text=default)
        return safe_name(text, default) if ok else default

    def new_session(self, name=None):
        name = safe_name(name or "", time.strftime("%Y%m%d-%H%M%S"))
        self.session = Session(unique_dir(SESS_DIR, name))
        self.analysis = None
        self.design_result = None
        self.save_cfg()
        self.measureChanged.emit()

    # ---- measurement data (sessions): new / open / rename / save as, each with a user-chosen name
    def prompt_new_session(self):
        if self.measuring:
            return
        name, ok = QInputDialog.getText(self, "新量測", "這次量測要叫什麼名字？（例如：客廳 5 點 1130）",
                                        text=time.strftime("%Y%m%d-%H%M%S"))
        if ok:
            self.new_session(name)
            self.status(f"已建立新量測「{self.session.name}」")

    def open_session(self, name):
        if self.measuring or not name or (self.session is not None and self.session.name == name):
            return
        path = os.path.join(SESS_DIR, name)
        if not os.path.isdir(path):
            return
        self.session = Session(path)
        self.analysis = None
        self.design_result = None
        self.save_cfg()
        self.measureChanged.emit()
        s = self.session
        if any(s.has("L", p) for p in (1, 2, 3)) and any(s.has("R", p) for p in (1, 2, 3)):
            self.run_analysis()

    def rename_session(self):
        s = self.session
        if s is None or self.measuring:
            return
        name, ok = QInputDialog.getText(self, "重新命名量測", "新的名稱：", text=s.name)
        name = safe_name(name, "")
        if not ok or not name or name == s.name:
            return
        dst = unique_dir(SESS_DIR, name)
        try:
            os.rename(s.root, dst)
        except OSError as e:
            QMessageBox.warning(self, "無法重新命名", str(e))
            return
        self.session = Session(dst)
        self.save_cfg()
        self.measureChanged.emit()
        self.status(f"已重新命名為「{self.session.name}」")

    def save_session_as(self):
        import shutil
        s = self.session
        if s is None or self.measuring:
            return
        name, ok = QInputDialog.getText(self, "另存量測資料", "存成的名稱：", text=f"{s.name} 副本")
        name = safe_name(name, "")
        if not ok or not name:
            return
        dst = unique_dir(SESS_DIR, name)
        try:
            shutil.copytree(s.root, dst)
        except OSError as e:
            QMessageBox.warning(self, "無法另存", str(e))
            return
        self.session = Session(dst)                 # keep working on the copy; the analysis is the same data
        self.save_cfg()
        self.measureChanged.emit()
        self.status(f"已另存為「{self.session.name}」")

    # ---- added: measurements made in Room EQ Wizard
    def prompt_import_rew(self):
        if self.measuring:
            return
        from roomcorr_rewui import RewImportDialog
        RewImportDialog(self).exec()

    def import_rew(self, items, name, cal_applied):
        """Create a new session from REW impulse responses (roomcorr_rew.to_session), open it and analyse it; the
        filter is then designed from it exactly as from RoomCorr's own measurements."""
        import roomcorr_rew as RW
        name = safe_name(name or "", "REW-" + time.strftime("%Y%m%d-%H%M%S"))
        s = Session(unique_dir(SESS_DIR, name))
        try:
            fs = RW.to_session(s, items, cal_applied=cal_applied)
        except Exception:
            import shutil
            shutil.rmtree(s.root, ignore_errors=True)
            raise
        self.session = s
        self.analysis = None
        self.design_result = None
        self.save_cfg()
        self.measureChanged.emit()
        n = len([it for it in items if float(it.get("weight", 1)) > 0])
        self.status(f"已從 REW 匯入 {n} 個測量到「{s.name}」（{fs} Hz），分析並設計濾波器中…")
        self.run_analysis()
        return s

    def tasks(self):
        m = self.mcfg
        return tasks_for(m["nsub"], m["npos"], int(m.get("npos_main", 3)))

    def start_measure(self, only=None):
        if self.measuring or self.mworker is not None:
            return
        s = self.ensure_session()
        every = self.tasks()
        queue = [x for x in every if (x == only if only else not s.has(*x))]
        if only is None and not queue:
            if QMessageBox.question(self, "重新測量", "所有項目都已測量。要全部重測嗎？") != QMessageBox.Yes:
                return
            for x in every:
                s.delete(*x)
            queue = every
        if QMessageBox.warning(self, "開始測量", "掃頻會以目前放大器音量播放。請先把音量調低，並讓房間保持安靜。繼續？",
                               QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return
        self._pause_engine()
        self.mqueue, self.m_total, self.m_done, self.mcur_pos, self.m_aborted = queue, len(queue), 0, None, False
        self.measuring = True
        self.measureChanged.emit()
        self._next_task()

    def _next_task(self):
        if self.m_aborted or not self.mqueue:
            return self._finish_measure()
        kind, pos = self.mqueue[0]
        self.current_task = (kind, pos)
        desc = pos_name(pos)
        if pos != self.mcur_pos:
            r = QMessageBox.information(self, "移動麥克風", f"請把麥克風放到：\n\n    {desc}\n\n（耳朵高度）放好後按 OK 開始。",
                                        QMessageBox.Ok | QMessageBox.Cancel)
            if r != QMessageBox.Ok:
                self.m_aborted = True
                return self._finish_measure()
            self.mcur_pos = pos
        try:
            a = self.sweep_args(kind)
        except Exception as e:  # noqa: BLE001
            self.m_aborted = True
            QMessageBox.warning(self, "裝置", str(e))
            return self._finish_measure()
        m = self.mcfg
        dur, lvl, rep = int(m["dur"]), int(m["level"]), int(m["rep"])
        pg = self.pages["measure"]
        pg.sel = (kind, pos)
        pg.set_progress(self.m_done / self.m_total,
                        f"[{self.m_done + 1}/{self.m_total}] {desc} · {kind_name(kind)}　掃頻中（約 {(dur + 2) * rep:.0f} 秒）…")
        self.measureChanged.emit()
        if m.get("sweep_timing"):                # added: acoustic timing reference from the left speaker
            import roomcorr_measure as RM
            ref = int(m["lout"])
            self.mworker = Worker(lambda prog: RM.run_sweep_timed(
                a["fs"], a["mic_dev"], a["mic_ch"], a["out_dev"], a["out_chs"], ref, dur, lvl, rep,
                robust=bool(m.get("sweep_robust", False)), split=bool(m.get("sweep_split", False))))
        else:
            self.mworker = Worker(lambda prog: run_sweep(a["fs"], a["mic_dev"], a["mic_ch"], a["out_dev"], a["out_chs"],
                                                         dur, lvl, rep, robust=bool(m.get("sweep_robust", False))))
        self.mworker.done.connect(self._task_done)
        self.mworker.failed.connect(self._task_failed)
        self.mworker.start()

    def _task_done(self, res):
        self.mworker = None
        if self.m_aborted:
            return self._finish_measure()
        full, peak, snr = res
        kind, pos = self.mqueue[0]
        if peak > -0.5:
            self.m_aborted = True
            QMessageBox.warning(self, "麥克風輸入削波", "麥克風輸入過大（削波）。請降低掃頻音量或麥克風增益後重測。")
            return self._finish_measure()
        self.mqueue.pop(0)
        self.session.save(kind, pos, full, int(self.mcfg["rate"]), snr)
        self.m_done += 1
        self.pages["measure"].set_progress(self.m_done / self.m_total, f"完成 {pos_name(pos)} · {kind_name(kind)}")
        import roomcorr_measure as RM
        if self.mcfg.get("sweep_robust") and RM.LAST_SWEEP.get("rejected"):
            self.pages["measure"].status.setText(f"{pos_name(pos)} · {kind_name(kind)}：第 {RM.LAST_SWEEP['rejected']} 次掃頻"
                                                 f"和其他次差異太大，已剔除（採用 {RM.LAST_SWEEP['used']}/{RM.LAST_SWEEP['n']} 次）。")
            RM.LAST_SWEEP.clear()
        if isinstance(snr, (int, float)) and snr == snr and snr < 30:
            self.pages["measure"].status.setText(f"⚠ {pos_name(pos)} · {kind_name(kind)} 的 SNR 只有 {snr:.0f} dB，建議提高音量或減少噪音後重測。")
        warn = self.measure_checks(kind, pos, full)       # added: timing reference / direct sound / L+R checks
        if warn:
            low = isinstance(snr, (int, float)) and snr == snr and snr < 30
            st = self.pages["measure"].status
            st.setText("\n".join(([st.text()] if low else []) + warn))
        self.measureChanged.emit()
        QTimer.singleShot(250, self._next_task)

    def measure_checks(self, kind, pos, full):
        """Added: warnings about the measurement just saved (no effect on any file except session.json 'timing',
        which is only written with the timing reference on)."""
        import roomcorr_measure as RM
        fs, out = int(self.mcfg["rate"]), []
        where = f"{pos_name(pos)} · {kind_name(kind)}"
        if self.mcfg.get("sweep_timing"):
            t = dict(RM.LAST_TIMING)
            rep = t.get("repeats") or [{}]
            self.session.meta.setdefault("timing", {})[f"{kind}{pos}"] = rep
            self.session._save_meta()
            if isinstance(t.get("split"), str):
                out.append(f"⚠ {where}：分開串流開不起來（{t['split'][8:]}），這次改用原本的雙向串流。")
            if not t.get("ok"):
                out.append(f"⚠ {where}：找不到時間標記（左喇叭的短掃頻），這次改用原本的方法對齊。請確認左喇叭有聲音、音量足夠。")
            elif any(abs(r.get("drift_ppm") or 0) > 100 for r in rep):
                # REW's author: corrections of -170..-190 ppm or more point to dropouts; a normal UMIK is tens of ppm
                out.append(f"⚠ {where}：麥克風和 DAC 的時脈差 {max(abs(r['drift_ppm']) for r in rep):.0f} ppm，偏大"
                           "（正常約幾十 ppm），多半是錄音中有掉樣。請把 UMIK-1 直接插在 Mac 上（不經 USB Hub、線不要太長），"
                           "掃頻長度改短（約 5 秒）後重測。")
            if t.get("dropped"):
                out.append(f"{where}：第 {t['dropped']} 次掃頻的時間軸不連續（掉樣），已剔除，用其餘幾次平均。")
            if any(r.get("xrun") for r in rep):
                out.append(f"⚠ {where}：掃頻時音訊緩衝區溢位／欠載（掉樣），這次量測不可靠，請關掉其他用到音訊的程式後重測。")
        try:
            if kind != "LR":
                q = RM.ir_quality(full, fs)
                if not q["ok"]:
                    out.append(f"⚠ {where}：脈衝響應不乾淨（直達／早期 {q['direct_early_db']:.0f} dB、直達／之前 "
                               f"{q['direct_pre_db']:.0f} dB、各頻帶抵達時間差 {q['band_spread_ms']:.1f} ms；正常約 "
                               "20 dB 以上／30 dB 以上／0.5 ms 以下），量測可能被抹開或錄音中掉樣，建議重測。")
            if all(self.session.has(k, pos) for k in ("L", "R", "LR")) and kind in ("L", "R", "LR"):
                ld = {k: np.load(self.session.path(k, pos))["ir"] for k in ("L", "R", "LR")}
                c = RM.lr_consistency(ld["L"], ld["R"], ld["LR"], fs)
                if c < 0.9:
                    out.append(f"⚠ {pos_name(pos)}：雙聲道量測和左＋右對不起來（一致性 {c:.2f}，正常 0.9 以上），"
                               "三次量測的時間基準不同。USB 麥克風請在進階設定打開「聲學時間參考」後重測這個位置。")
        except Exception as e:  # noqa: BLE001
            out.append(f"（量測檢查失敗：{e}）")
        return out

    def _task_failed(self, msg):
        self.mworker = None
        self.m_aborted = True
        QMessageBox.warning(self, "測量失敗", msg)
        self._finish_measure()

    def abort_measure(self):
        self.m_aborted = True
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:  # noqa: BLE001
            pass

    def _finish_measure(self):
        if self.mworker is not None:
            return
        self.measuring = False
        self.current_task = None
        pg = self.pages["measure"]
        self._resume_engine()
        s = self.session
        ready = s is not None and any(s.has("L", p) for p in (1, 2, 3)) and any(s.has("R", p) for p in (1, 2, 3))
        if self.m_aborted:
            pg.set_progress(0, "已中止。")
        else:
            pg.set_progress(1.0, "測量完成。")
        self.measureChanged.emit()
        if ready and not self.m_aborted:
            self.analysis = None
            self.goto("analysis")
            self.run_analysis()

    # ------------------------------------------------------------ analysis / design
    def run_analysis(self):
        if self.aworker is not None:
            self.a_dirty = True                  # re-run for the current session when the running one finishes
            return
        s = self.session
        if s is None:
            return
        self.a_for = s.root
        meas, both, fs = s.load()
        if not meas["L"] or not meas["R"]:
            self.status("至少需要左、右喇叭各一個位置的測量。")
            return
        self.status("分析中…")
        cal = self.mic_cal
        cmp = bool(self.mcfg.get("mic_minphase", False))
        if s.meta.get("cal_applied"):            # added: REW import whose data REW already calibrated
            cal = None
        extra = {}                               # added (REW import): per-measurement weights, measured THD
        if s.meta.get("weights"):
            extra["weights"] = s.meta["weights"]
        if s.meta.get("distortion"):
            import roomcorr_rew as RW
            extra["distortion"] = RW.combine_distortion(s.meta)
        if extra:
            self.aworker = Worker(lambda prog: A.Analysis(meas, both, fs, cal, progress=prog, cal_minphase=cmp,
                                                          **extra))
        else:
            self.aworker = Worker(lambda prog: A.Analysis(meas, both, fs, cal, progress=prog, cal_minphase=cmp))
        self.aworker.progress.connect(self.status)
        self.aworker.done.connect(self._analysis_done)
        self.aworker.failed.connect(self._analysis_failed)
        self.aworker.start()

    def _analysis_done(self, an):
        self.aworker = None
        if getattr(self, "a_dirty", False) or self.session is None or self.session.root != getattr(self, "a_for", None):
            self.a_dirty = False                 # the session changed while this analysis ran: discard, analyse again
            self.run_analysis()
            return
        self.analysis = an
        self.design_result = None
        self.status("分析完成")
        self.analysisChanged.emit()
        if getattr(self, "_auto_pending", False):
            self._auto_pending = False
            self.auto_optimize()
            return
        self.run_design()

    def _analysis_failed(self, msg):
        self.aworker = None
        QMessageBox.warning(self, "分析失敗", msg)

    def schedule_design(self):
        if self.analysis is not None:
            self.design_timer.start(250)

    def run_design(self):
        if self.analysis is None:
            return
        if self.dworker is not None:
            self.d_dirty = True
            return
        p = A.params_from_settings(self.cur)
        an = self.analysis
        gen = getattr(self, "_design_gen", 0)
        self.d_for = an
        self.dworker = Worker(lambda prog: an.design(p))
        self.dworker.done.connect(lambda ds, g=gen: self._design_done(ds, g))
        self.dworker.failed.connect(self._design_failed)
        self.dworker.start()

    def _design_done(self, ds, gen=None):
        self.dworker = None
        if self.analysis is not getattr(self, "d_for", None):   # designed for an analysis that has been replaced
            if self.analysis is not None:
                self.run_design()
            return
        if gen is not None and gen != getattr(self, "_design_gen", 0):
            if self.d_dirty:                        # settings changed after the optimisation: recompute
                self.d_dirty = False
                self.run_design()
            return                                  # started before the last auto-optimisation: stale
        self.design_result = ds
        self.designChanged.emit()
        if self.d_dirty:
            self.d_dirty = False
            self.run_design()

    def _design_failed(self, msg):
        self.dworker = None
        QMessageBox.warning(self, "計算失敗", msg)

    # ------------------------------------------------------------ export
    def export_prefix(self):
        """File-name prefix of the exported filters for the current slot (user-chosen, default std/night/movie)."""
        names = self.export_cfg.get("names") or {}
        return safe_name(names.get(self.slot, ""), {"std": "std", "night": "night", "movie": "movie"}[self.slot])

    def set_export_prefix(self, text):
        names = dict(self.export_cfg.get("names") or {})
        names[self.slot] = safe_name(text, "")
        self.export_cfg["names"] = names
        self.save_cfg()
        self.stateChanged.emit()

    def export_file_names(self):
        pre = self.export_prefix()
        names = [f"{pre}_L.wav", f"{pre}_R.wav"]
        ds = getattr(self, "design_result", None)
        if ds is not None and getattr(ds, "hx", None):
            names += [f"{pre}_L_fromR.wav", f"{pre}_R_fromL.wav"]
        bp = self.pages.get("bass") if hasattr(self, "pages") else None
        if bp is not None and bp.applied:
            names += [f"{pre}_{nm}.wav" for nm, _ in bp.applied["G"]]
        return names

    @staticmethod
    def _resample(h, fs_from, fs_to, fix=False):
        if fs_from == fs_to:
            return h
        if fix:                                 # added: gain-preserving FIR resampling (see roomcorr.resample_fir)
            return R.resample_fir(h, fs_from, fs_to)
        g = gcd(int(fs_from), int(fs_to))
        return signal.resample_poly(h, int(fs_to) // g, int(fs_from) // g)

    def auto_optimize(self):
        """One button: derive settings from the measurement, pick the best candidate, save into the slot, enable."""
        if self.analysis is None:
            if self.session is None:
                QMessageBox.information(self, "還沒有量測", "請先到「量測」完成左右喇叭的量測，再按自動最佳化。")
                return
            self.run_analysis()
            self._auto_pending = True
            return
        if self.aworker is not None:                # analysis still running: optimise right after it
            self._auto_pending = True
            self.status("分析中，完成後會自動最佳化")
            return
        # 防呆：每按一次就是一個新請求；只有最後一次請求算出來的結果會被套用
        self._auto_req = getattr(self, "_auto_req", 0) + 1
        if getattr(self, "oworker", None) is not None:
            self.status("自動最佳化重新開始：只會套用最後一次按下所算出的濾波器")
            return                                  # the running job is discarded and restarted when it ends
        self._start_auto()

    def _start_auto(self):
        req, slot = self._auto_req, self.slot
        an, s0 = self.analysis, dict(self.cur)
        cons = float(self.cfg.value("auto_conservative", 0.5))
        self.status("自動最佳化中…")
        self.oworker = Worker(lambda prog: A.auto_settings(an, s0, cons, prog))
        self.oworker.progress.connect(self.status)
        self.oworker.done.connect(lambda res, r=req, sl=slot, a=an: self._auto_done(res, r, sl, a))
        self.oworker.failed.connect(lambda m, r=req, sl=slot, a=an: self._auto_failed(m, r, sl, a))
        self.oworker.start()

    def _auto_stale(self, req, slot, an):
        """True (and handled) when a finished job is not the latest request: restart or drop it."""
        if slot != self.slot or an is not self.analysis:
            self.status("模式或量測資料已變更，這次自動最佳化的結果已捨棄（請再按一次）")
            return True
        if req != getattr(self, "_auto_req", req):
            self._start_auto()                      # newer press happened while computing: recompute, discard this one
            return True
        return False

    def _auto_failed(self, msg, req, slot, an):
        self.oworker = None
        if not self._auto_stale(req, slot, an):
            QMessageBox.warning(self, "自動最佳化失敗", msg)

    def _auto_done(self, res, req=None, slot=None, an=None):
        self.oworker = None
        if req is not None and self._auto_stale(req, slot, an):
            return
        cand, lines, ds = res
        self.cur.update(cand)
        self.save_cfg()
        # any design computed before this result is stale: drop it so it can't replace the optimised filter
        self._design_gen = getattr(self, "_design_gen", 0) + 1
        self.design_timer.stop()
        self.d_dirty = False
        self.design_result = ds
        self.settingsChanged.emit()
        self.designChanged.emit()
        self.export_current(quiet=True, replace=True, source="自動最佳化")
        self.set_enabled(True)
        self.goto("analysis")
        QMessageBox.information(self, "自動最佳化完成",
                                "\n".join(lines) + f"\n\n濾波器已存入「{self.slot_name()}」並開啟校正。"
                                "可到「分析」頁比較曲線，或用 REW 重新量測驗證。")

    def export_current(self, quiet=False, replace=False, source="匯出"):
        ds, an = self.design_result, self.analysis
        if ds is None or an is None:
            QMessageBox.information(self, "還沒有濾波器", "請先完成量測與分析。")
            return
        s = self.cur
        if not quiet:
            name, ok = QInputDialog.getText(self, "儲存濾波器", "檔名（會存成 檔名_L.wav、檔名_R.wav …）：",
                                            text=self.export_prefix())
            if not ok:
                return
            self.set_export_prefix(name)
        pre = self.export_prefix()
        outs, info = None, None
        bp = self.pages["bass"]
        hx = getattr(ds, "hx", None) or {}
        if bp.applied:
            main_h = None
            if self.bass_cfg["main"] == "design":
                main_h = {c: ds.h[c] / ds.scale for c in "LR"}
                main_h.update({k: v / ds.scale for k, v in hx.items()})
            outs, info = bp.build_outputs(main_h, int(s["taps"]))
            sc = min(1.0, 10 ** (-1.0 / 20) / D.output_peak_gain(outs))
            D.scale_outputs(outs, sc)
            files = {}
            for o in outs:
                files[f"{pre}_{o['name']}.wav"] = o["h"]
                for pth in o["paths"]:
                    if len(pth) >= 4:
                        files[f"{pre}_{o['name']}{pth[3]}.wav"] = pth[2]
        else:
            files = {f"{pre}_L.wav": ds.h["L"], f"{pre}_R.wav": ds.h["R"]}
            if "RL" in hx:
                files[f"{pre}_L_fromR.wav"] = hx["RL"]          # right programme -> left speaker (support)
            if "LR" in hx:
                files[f"{pre}_R_fromL.wav"] = hx["LR"]          # left programme -> right speaker (support)
            if hx:
                outs = [dict(name="L", channel=1, h=ds.h["L"], paths=[(0, 1.0)] + ([(1, 1.0, hx["RL"], "_fromR")] if "RL" in hx else [])),
                        dict(name="R", channel=2, h=ds.h["R"], paths=[(1, 1.0)] + ([(0, 1.0, hx["LR"], "_fromL")] if "LR" in hx else []))]
        out_fs = int(s["out_fs"])
        folder = self.export_cfg["folder"]
        exist = [n for n in files if os.path.exists(os.path.join(folder, n))]
        if self.export_cfg["ask"] and not quiet:
            txt = f"將寫入資料夾：\n{folder}\n\n" + "\n".join(files) + f"\n\n取樣率 {out_fs / 1000:g} kHz；同一組濾波器也會存成「{self.slot_name()}」設定檔。"
            if hx:
                txt += "\n（MIMO：_fromL／_fromR 是另一聲道送到這顆喇叭的支援濾波器，外部卷積器需以 2×2 矩陣載入。）"
            if exist:
                txt += "\n\n⚠ 以下檔案已存在，會被覆蓋：\n" + "\n".join(exist)
            if QMessageBox.question(self, "確認儲存", txt) != QMessageBox.Yes:
                return
        t_write = time.time() - 1.0
        try:
            os.makedirs(folder, exist_ok=True)
            for n, h in files.items():
                wavfile.write(os.path.join(folder, n), out_fs, self._resample(np.asarray(h, float), an.fs, out_fs,
                                                                             bool(s.get("fix_resample", False))).astype(np.float32))
            sf = self.slot_folder()
            if outs:
                D.save_multi_profile(sf, an.fs, outs)
            else:
                os.makedirs(sf, exist_ok=True)
                for ch in "LR":
                    wavfile.write(os.path.join(sf, f"{ch}.wav"), an.fs, np.asarray(ds.h[ch], np.float32))
                pj = os.path.join(sf, "profile.json")
                if os.path.exists(pj):
                    os.remove(pj)
            with open(os.path.join(sf, "settings.json"), "w") as fh:
                json.dump(self.cur, fh, ensure_ascii=False, indent=1)
            with open(os.path.join(sf, "mounted.json"), "w") as fh:
                json.dump(dict(source=source, time=time.strftime("%Y-%m-%d %H:%M:%S"), fs=int(an.fs)), fh,
                          ensure_ascii=False, indent=1)
            if replace:                             # 直接覆蓋：前一組濾波器（舊的多輸出檔、.bak）不保留
                for fn in os.listdir(sf):           # anything this export did not just write is the previous set
                    fp = os.path.join(sf, fn)
                    if (fn.endswith((".wav", ".bak")) or fn == "profile.json") and os.path.getmtime(fp) < t_write:
                        os.remove(fp)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "儲存失敗", str(e))
            return
        self.pages["export"].stop_listen()
        self.reload_profiles()
        self.apply_selection()
        self.status(f"已匯出 {len(files)} 個檔案到 {folder}，並更新「{self.slot_name()}」設定檔")
        self.stateChanged.emit()

    # ------------------------------------------------------------ window
    def closeEvent(self, e):
        self.save_cfg()
        if self.tray.isVisible() and self.engine.running:
            self.hide()
            e.ignore()
        else:
            self.engine.stop()
            e.accept()


def _install_crash_log():
    import faulthandler
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    log = open(LOG_FILE, "a", buffering=1)
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start =====\n")
    faulthandler.enable(file=log)

    def hook(et, ev, tb):
        log.write("".join(traceback.format_exception(et, ev, tb)))
        try:
            QMessageBox.critical(None, "roomcorr 發生錯誤", f"{ev}\n\n詳細內容已記錄在：\n{LOG_FILE}")
        except Exception:  # noqa: BLE001
            pass
    sys.excepthook = hook
    return log


def _quit_on_signals(app):
    """Added: `kill` / pkill (used by the update launchers) and closing the terminal quit RoomCorr normally, so a
    running CamillaDSP is stopped too instead of being left playing on its own."""
    import signal as _sig

    def quit_(*_):
        app.quit()
    for s in ("SIGTERM", "SIGHUP", "SIGINT"):
        if hasattr(_sig, s):
            try:
                _sig.signal(getattr(_sig, s), quit_)
            except (ValueError, OSError):
                pass
    t = QTimer(app)                                        # lets Python run the handler while Qt's loop runs
    t.timeout.connect(lambda: None)
    t.start(300)
    app._sig_timer = t


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("roomcorr")
    _install_crash_log()
    app.setStyleSheet(STYLE)
    app.setQuitOnLastWindowClosed(False)
    app.aboutToQuit.connect(lambda: w.engine.stop())
    _quit_on_signals(app)
    w = MainWindow()
    w.resize(1240, 880)
    w.show()
    rc = app.exec()
    from roomcorr_tabs import exit_after_quit         # added: no abort when a computation is still running at quit
    exit_after_quit(rc, sync=w.cfg.sync)


if __name__ == "__main__":
    main()
