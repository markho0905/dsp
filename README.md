# dsp
所有運算都要隨著目標曲線 包括自動最佳化

## 硬體

| 項目 | 型號 |
|------|------|
| 量測麥克風 | miniDSP UMIK-1（USB） |
| DAC | Audiolab Omnia |
| 喇叭 | Tannoy Arden |

UMIK-1 是獨立的 USB 錄音裝置，和 Omnia 各用自己的時脈，不能接電子迴路當時間參考。量測時請在
「進階設定 → 量測與分析」打開「聲學時間參考＋時脈漂移補償」，並載入對應序號的 UMIK-1 校正檔。

## 參考資料

分頻段校正（低頻積極修正、中頻謹慎、高頻保留喇叭原本的聲音）與相關設計參考：

- [Toole – The Measurement and Calibration of Sound Reproducing Systems (PDF)](https://linkwitzlab.com/Toole-Room%20calibration.pdf)
- [Dirac Live White Paper（NAD 轉載 PDF）](https://s3.ca-central-1.amazonaws.com/content-nadelectronics-com/downloads/Dirac-Live-White-Paper.pdf)
- [Dirac Research – On Room Correction and Equalization of Sound Systems (PDF)](https://cdn.sanity.io/files/tq9n76g3/production/5a644b79458b660dc5f83df49855c469abd21837.pdf)
- [Dirac Live: Technical Overview White Paper（Scribd）](https://www.scribd.com/document/846659353/Dirac-Live-a-Technical-Overview-White-Paper)
