# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Working with the owner

- The owner communicates in Traditional Chinese; reply in Chinese. UI strings are Chinese too.
- **Standing rule: never change existing behaviour — only add.** Every new feature is an option that defaults off,
  and with it off the output (filters, configs, settings written back) must stay bit-identical to before.
  If a new feature conflicts with an old one, keep the old one. Verify "option off ⇒ unchanged" in tests.
- Exception: when the owner explicitly asks to change an existing behaviour, do it, say so plainly in the PR, and log it
  in HANDOFF. Done so far: all filter computations follow the user's target curve — `auto_settings` keeps the target
  (preset / dragged points / sliders) and the correction range `fmin`/`fmax` (measured values only appear as
  suggestions in its report), and MSO aims at the full target curve (`BassPage.target_lift`).
  Also: 分頻段校正 (`band_strength`, per-band correction strength) is on by default and every design path follows it —
  magnitude/phase (`design_filter`), modal EQ, MIMO, phase tools, sub EQ, the FIR tool (`band_model_args`) and
  `auto_settings` scoring; existing installs are switched on once (`enable_band_strength_once`). The "option off ⇒
  unchanged" check therefore compares main against this tree with `band_strength=False`.
  Also (2026-12-14): 相位修正不扭曲幅度 (`guard_mag`, magnitude fidelity of mixed-phase filters) is on by default;
  settings saved without the key count as on. The "option off ⇒ unchanged" check also sets `guard_mag=False`.
- Build general-purpose features; don't tune the algorithms to the owner's particular room — report data instead.
- The owner's PRs are auto-merged (standing authorisation); the Mac picks up `main` via the updater / launchers below.
- `roomcorr/HANDOFF_給_Claude_Code.md` is the detailed running log of design decisions, algorithm notes and past
  bugs. Read the relevant section before changing an algorithm, and append to it when you add something notable.

## Repository layout

- `roomcorr/` — the product: RoomCorr, a macOS room-correction app (PySide6 + numpy/scipy + sounddevice).
  Flow: measure → analyse → target curve → filter design → bass control → export, with live switchable correction.
  Listening chain: player → BlackHole 2ch → RoomCorr (FIR convolution) → DAC. Measurement plays sweeps straight to the DAC.
- `tools/mimo_roomcorr.py` — standalone multipoint MIMO ("support loudspeaker") prototype.
- `vst3sdk/` — vendored Steinberg VST3 SDK; not used by RoomCorr. Leave it alone.
- `roomcorr/build`, `roomcorr/dist` — PyInstaller output; not source.

## Commands (run from `roomcorr/`)

```bash
python -m pytest -q tests                        # whole suite
python -m pytest -q tests/test_firopt_auto.py    # one file
python -m pytest -q tests/test_camilla.py -k leftover
python roomcorr.py selftest                      # core FIR design self-test
python mimo_selftest.py                          # synthetic 2-speaker room: SISO vs MIMO
python modal_selftest.py                         # modal EQ on the synthetic room
QT_QPA_PLATFORM=offscreen python mimo_gui_check.py   # builds the GUI in an isolated HOME
.venv/bin/python roomcorr_app.py                 # run the app from source (macOS)
bash Install_RoomCorr.command                    # create .venv + PyInstaller build to /Applications (~5 min)
```

- CamillaDSP end-to-end tests in `tests/test_camilla.py` need a real binary: set `CAMILLADSP=/path/to/camilladsp`
  (they skip otherwise).
- Offline GUI work: `QT_QPA_PLATFORM=offscreen`; patch `MainWindow.start_audio` to a no-op and `w.save_cfg` to avoid
  touching real devices/settings, then `widget.grab().save(...)` to inspect. Without PortAudio (Linux containers)
  `sounddevice` fails to import; `mimo_gui_check.py` and `tests/status_notes_check.py` stub it so MainWindow still builds.
- GUI tests run the window in a subprocess with an isolated `HOME` (set before importing `roomcorr_paths`):
  `tests/test_status_notes.py` → `status_notes_check.py`, `tests/test_quit.py` → `quit_check.py`. Avoid flows that open a
  modal `QMessageBox` (e.g. `export_current()` without `quiet=True`, the end of `auto_optimize`) — offscreen they block.
- "Option off ⇒ unchanged" check: extract `origin/main` with `git archive origin/main roomcorr | tar -x -C <tmp>`, run the
  same script (designs for `std`/`night` × plain/MIMO/modal, `Analysis` M, `auto_settings`) against each tree with
  `python3 -I` and only that tree on `sys.path`, and compare arrays with `np.array_equal`. Without `-I` / a clean
  `sys.path` both runs silently import the working tree.

## Architecture (big picture)

- `roomcorr.py` — measurement/FIR-design core (`design_filter`). `roomcorr_measure.py` — sweeps and measurement sessions.
- `roomcorr_analysis.py` — `Analysis`: report, `design()` (uses settings from `params_from_settings` / `slot_settings`),
  `auto_settings`. `roomcorr_guard.py` — pre-ringing guards. `roomcorr_modal.py` — modal EQ. `roomcorr_phase.py` —
  excess phase / all-pass matching / crossover fit / VBA.
- `roomcorr_dsp.py` — rePhase-style blocks (crossovers, PEQ, all-pass, delay; phase `natural`/`linear`/`mixed`),
  `block_response`/`chain_response`/`chain_fir`, MSO / bass-control optimisation, bass-management assembly.
- `roomcorr_firopt.py` — FIR tool prediction model (`Model`), one-click `optimise` / `optimise_auto` (boundary search,
  weighted score), `metrics_table`.
- `roomcorr_rew.py` / `roomcorr_rewui.py` — 「匯入 REW…」: reads all measurements from the running REW over its API
  (port 4735, `impulse-response?normalised=false`, Base64 big-endian float32) or exported IR .txt/.wav, writes a normal
  session with per-measurement weights (`session.json` `weights`, `cal_applied`); `Analysis(weights=...)` averages
  positions by weight (absent = original equal average).
- `roomcorr_tf.py` — spectrogram, waterfall (CSD), decay times, Schroeder RT, clarity, ICCC.
- Playback engines share one interface (`configure / prepare / forget / select / start / stop / running / gain_db /
  ch_gain_db / level_match / bypass_gain_db`):
  - `roomcorr_engine.py` `Engine` — built-in partitioned convolver (default). `Profile` loads exported filters;
    bypass is level-matched (`mid_gain`) and time-aligned (`latency`, ring buffer) so toggling B is seamless.
  - `roomcorr_camilla.py` `CamillaEngine` — optional: writes WAV FIRs + a JSON config, runs `camilladsp`, reloads with
    SIGHUP on every change (debounced). It ends leftover camilladsp processes on its config before starting.
- GUI: `roomcorr_app.py` (MainWindow, top bar with slots 標準/夜間/電影 + correction toggle + Bypass, dialogs incl.
  audio/output device and 進階設定, export, `main()`), `roomcorr_pages.py` (the six pages), `roomcorr_tabs.py`
  (FIR tool + `Worker` QThread), `roomcorr_widgets.py` (plots), `roomcorr_theme.py` (colours `BG` etc., `Card`, toggles).
  Global key **B** toggles bypass via `MainWindow.eventFilter` on ShortcutOverride.
- What plays is the current slot's **saved profile** (`profiles/<slot>/L.wav, R.wav, settings.json, mounted.json`).
  Changing the target or any setting only re-runs `design()` for the screen; it becomes audible after 匯出
  (`export_current`) or with 試聽 on the export page (`set_preview`). `design_pending()` compares the design with the saved
  files and drives the top bar's 「尚未套用」 note; `check_audio()` (2 s timer) warns when the engine died (DAC gone).
  `target_locked` (目標曲線「確定」) only locks the target page's editing.
- Long computations run in `roomcorr_tabs.Worker` (QThread, kept alive in `Worker._alive`). `main()` ends with
  `exit_after_quit()`: a thread still running at quit would otherwise make Qt abort the process.
- Persistent state: app data under `roomcorr_paths.APP_DIR` (`~/Library/Application Support/RoomCorr`: sessions,
  profiles/<slot>, camilladsp/); crash/start log `~/Library/Logs/RoomCorr.log`. Settings are QSettings domain
  `com.roomcorr.RoomCorr` with JSON-string keys (`acfg` incl. `engine` = `builtin`|`camilladsp`, `slot_settings` =
  per-slot `std`/`night`/`movie` settings, `mcfg`, `bass_cfg`, `export_cfg`). The app writes them on every change, not at
  quit: to edit them on the Mac, quit RoomCorr first, `defaults write com.roomcorr.RoomCorr <key> -string '<json>'`,
  then reopen.

## Mac launch / update scripts (`roomcorr/*.command`, `roomcorr_autoupdate.sh`)

- `更新並開啟_RoomCorr.command` (pull + reopen), `安裝自動更新.command` / `移除自動更新.command` (LaunchAgent
  `com.roomcorr.autoupdate`, every 5 min, fast-forward only), `建立桌面捷徑.command` (Desktop `RoomCorr.app`).
- On the owner's Mac the app process shows as `.../MacOS/Python roomcorr_app.py` (capital P): match it with
  `pgrep -if` / `pkill -if`. After a merge (project at `~/Desktop/dsp`):
  `git pull --ff-only origin main`, `pkill -if "python[^ ]* .*roomcorr_app\.py"`, `open ~/Desktop/RoomCorr.app`.
- The owner also has separate CamillaDSP tools (CamillaDSPSwitchLR, `~/camilladsp/*.command`); never launch or
  configure those from RoomCorr — two engines feeding the DAC cause echo / "settings do nothing".
