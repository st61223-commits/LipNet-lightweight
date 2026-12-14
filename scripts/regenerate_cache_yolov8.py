import argparse
import os
import sys
import glob
import shutil
import time
import pathlib
import warnings

pathlib.PosixPath = pathlib.WindowsPath
warnings.simplefilter("ignore", category=FutureWarning)

BASE_DIR = r'C:\Users\Tno\OneDrive\Lipnet_nchu\LipNet'
os.chdir(BASE_DIR)

DEFAULT_MIN_FREE_GB = 15

SPEAKER_DIRS = [
    's1', 's2', 's3', 's4', 's5', 's6', 's7', 's8', 's13',
    's99_1', 's99_6', 's99_6_new', 's99_7', 's99_7_new', 's99_8', 's34_3',
]

CACHE_SUFFIX = '_cached_yolov8'
CONF_THRESHOLD = 0.5
input_shape = (75, 46, 140, 1)

def free_gb(path):
    return shutil.disk_usage(path).free / 1e9

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', nargs='*', default=None, help='只處理指定的說話者資料夾名稱')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--min-free-gb', type=float, default=DEFAULT_MIN_FREE_GB,
                         help=f'磁碟防呆門檻(GB)，預設{DEFAULT_MIN_FREE_GB}；只剩少量說話者要補時可調低')
    args = parser.parse_args()
    min_free_gb = args.min_free_gb

    speakers = [s for s in SPEAKER_DIRS if (args.only is None or s in args.only)]

    total_videos = 0
    for spk in speakers:
        pattern = os.path.join('data', spk, '*.mpg')
        total_videos += len(glob.glob(pattern))

    est_gb = total_videos * (75 * 46 * 140 * 4) / 1e9
    print(f'預計處理 {len(speakers)} 位說話者，共 {total_videos} 支影片')
    print(f'預估新增快取空間需求: 約 {est_gb:.1f} GB')
    print(f'目前剩餘空間: {free_gb(BASE_DIR):.1f} GB')

    if args.dry_run:
        print('\n[dry-run模式，未實際執行任何偵測/寫入]')
        return

    if free_gb(BASE_DIR) < min_free_gb:
        print(f'\n[中止] 剩餘空間({free_gb(BASE_DIR):.1f}GB) 低於安全門檻({min_free_gb}GB)，'
              f'請先執行 scripts\\cleanup_old_checkpoints.ps1 -Confirm 清出空間，'
              f'或用 --min-free-gb 調低門檻（如果確定剩下要處理的資料量很小）後再重新執行。')
        sys.exit(1)

    import cv2
    import numpy as np
    from ultralytics import YOLO

    print('\n載入 YOLOv8（跟 LipNetConnect1.py 部署用同一顆權重）...')
    yolo_model = YOLO(r'C:\Users\Tno\OneDrive\Lipnet_nchu\yolov8_lip\lip_detect\weights\best.pt')
    print('載入完成！\n')

    t_start = time.time()
    aborted = False
    for spk in speakers:
        if free_gb(BASE_DIR) < min_free_gb:
            print(f'[中止] 處理到 {spk} 時空間不足，停止')
            aborted = True
            break

        cache_dir = os.path.join('data', f'{spk}{CACHE_SUFFIX}')
        os.makedirs(cache_dir, exist_ok=True)
        videos = sorted(glob.glob(os.path.join('data', spk, '*.mpg')))
        print(f'=== {spk}（{len(videos)}支影片）===', flush=True)

        for vi, video_path in enumerate(videos, 1):
            file_name = os.path.splitext(os.path.basename(video_path))[0]
            cache_path = os.path.join(cache_dir, f'{file_name}.npy')
            if os.path.exists(cache_path):
                continue

            cap = cv2.VideoCapture(video_path)
            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                results = yolo_model(frame, verbose=False)
                for r in results:
                    matched = False
                    for box in r.boxes:
                        if float(box.conf[0]) >= CONF_THRESHOLD:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            lip = frame[y1:y2, x1:x2]
                            if lip.size == 0:
                                continue
                            lip = cv2.resize(lip, (input_shape[2], input_shape[1]))
                            lip = cv2.cvtColor(lip, cv2.COLOR_BGR2GRAY)
                            frames.append(lip.astype(np.float32))
                            matched = True
                            break
                    if matched:
                        break
            cap.release()

            T = 75
            frames = frames[:T]
            if not frames:
                frames = [np.zeros((input_shape[1], input_shape[2]), dtype=np.float32)]
            while len(frames) < T:
                frames.append(frames[-1])
            arr = np.expand_dims(np.array(frames), -1)
            np.save(cache_path, arr)

            if vi % 100 == 0:
                print(f'  {spk}: {vi}/{len(videos)}（剩餘空間 {free_gb(BASE_DIR):.1f}GB）', flush=True)

        print(f'  {spk} 完成', flush=True)

    if aborted:
        print(f'\n⚠️ 因空間不足中途中止，並未處理完全部指定的說話者！耗時 {(time.time()-t_start)/60:.1f} 分鐘')
        print(f'剩餘空間: {free_gb(BASE_DIR):.1f} GB')
        print('請清理空間或用 --min-free-gb 調低門檻後，針對還沒完成的說話者用 --only 補跑。')
    else:
        print(f'\n✅ 全部完成，總耗時 {(time.time()-t_start)/60:.1f} 分鐘')
        print(f'剩餘空間: {free_gb(BASE_DIR):.1f} GB')
        print('\n下一步：需另外寫暖啟動訓練腳本，改讀 *_cached_yolov8 快取重新訓練，'
              '才能讓模型真正對齊YOLOv8的裁切風格。')

if __name__ == '__main__':
    main()
