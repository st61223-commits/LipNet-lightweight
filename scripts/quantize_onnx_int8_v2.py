import os
import time

BASE_DIR = r'C:\Users\Tno\OneDrive\Lipnet_nchu\LipNet'
os.chdir(BASE_DIR)

from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort
import numpy as np

SRC = os.path.join(BASE_DIR, 'models', 'width05_yolov8.onnx')
DST = os.path.join(BASE_DIR, 'models', 'width05_yolov8_int8_uint8w.onnx')

print(f'onnxruntime 版本: {ort.__version__}')
print(f'原始模型大小: {os.path.getsize(SRC) / 1024 / 1024:.2f} MB\n')

print('執行INT8動態量化（weight_type=QUInt8，跟前一次QInt8不同）...')
t0 = time.time()
quantize_dynamic(SRC, DST, weight_type=QuantType.QUInt8)
print(f'  量化耗時: {time.time()-t0:.1f}秒')
print(f'  量化後大小: {os.path.getsize(DST) / 1024 / 1024:.2f} MB')
print(f'  縮小比例: {(1 - os.path.getsize(DST)/os.path.getsize(SRC))*100:.1f}%\n')

print('嘗試載入量化後模型並跑一次推論...')
try:
    session = ort.InferenceSession(DST, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    dummy = np.random.rand(1, 75, 46, 140, 1).astype(np.float32)

    for _ in range(3):
        session.run(None, {input_name: dummy})

    times = []
    for _ in range(20):
        t0 = time.time()
        session.run(None, {input_name: dummy})
        times.append((time.time() - t0) * 1000)
    times = np.array(times)
    print(f'[成功] 成功載入並推論！平均 {times.mean():.1f}ms, 中位數 {np.median(times):.1f}ms, '
          f'最快 {times.min():.1f}ms, 最慢 {times.max():.1f}ms')

    session_fp32 = ort.InferenceSession(SRC, providers=['CPUExecutionProvider'])
    input_name_fp32 = session_fp32.get_inputs()[0].name
    for _ in range(3):
        session_fp32.run(None, {input_name_fp32: dummy})
    times_fp32 = []
    for _ in range(20):
        t0 = time.time()
        session_fp32.run(None, {input_name_fp32: dummy})
        times_fp32.append((time.time() - t0) * 1000)
    times_fp32 = np.array(times_fp32)
    print(f'\n原始float32模型: 平均 {times_fp32.mean():.1f}ms')
    print(f'量化uint8模型:   平均 {times.mean():.1f}ms')
    print(f'速度比: {times_fp32.mean()/times.mean():.2f}x')
except Exception as e:
    print(f'[失敗] 仍然失敗: {type(e).__name__}: {e}')
