# 環境設置

[← 回到 README](README.md)

作業系統為 Windows 10／11，以 [Miniconda](https://docs.conda.io/en/latest/miniconda.html) 建立 Python 環境。依用途分成兩個環境：

| 環境 | 用途 | Python |
|---|---|---|
| `py39` | 模型訓練、格式轉換、`scripts/` 與 `camera_system/` 的程式 | 3.9 |
| `lipcall` | 通話系統（MediaPipe ＋ ONNX INT8，不需 TensorFlow） | 3.10 |

## 1. 訓練與實驗環境（py39）

```bash
conda create -n py39 python=3.9 -y
conda activate py39
pip install tensorflow==2.10.1 numpy==1.23.5 opencv-python onnx onnxruntime==1.19.2 tf2onnx==1.14.0 ultralytics==8.3.184 PyQt5==5.15.11 googletrans==4.0.0rc1
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
```

- TensorFlow 2.10 是 Windows 上最後一個能直接使用 GPU 的版本；要用 GPU 訓練需另外安裝對應的 CUDA 11.2 與 cuDNN 8.1，只用 CPU 則不必
- PyTorch 只有 YOLO 嘴唇偵測（ultralytics）才需要

## 2. 通話系統環境（lipcall）

```bash
conda create -n lipcall python=3.10 -y
conda activate lipcall
pip install numpy==1.26.4 mediapipe==0.10.21 onnxruntime==1.19.2 PyQt5==5.15.11 psutil==7.0.0 googletrans==4.0.0rc1
```

- Python 必須是 3.10、mediapipe 必須是 0.10.21：更新版的 mediapipe 拿掉了程式用到的 Face Mesh（`mediapipe.solutions`）
- mediapipe 需要 protobuf 4 以上，與 TensorFlow 2.10 衝突，所以通話系統另開環境

## 3. 雙向通話設定

1. 兩台電腦都安裝 [ZeroTier](https://www.zerotier.com/download/)，加入同一個網路，記下兩台的 ZeroTier IP
2. 兩台都開放防火牆 UDP 埠號（以系統管理員身分開啟 PowerShell 執行）：

   ```powershell
   New-NetFirewallRule -DisplayName "LipNet UDP" -Direction Inbound -Protocol UDP -LocalPort 8081,8082,9081,9082 -Action Allow -Profile Any
   ```

3. 啟動程式後，在介面輸入對方的 IP，按 Connect 開始通話

## 資料

GRID 資料庫：<https://spandh.dcs.shef.ac.uk/gridcorpus/>（影片與對齊檔需自行下載，未放在本專案中）。
