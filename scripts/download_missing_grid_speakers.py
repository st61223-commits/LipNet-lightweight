import argparse
import os
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile

BASE_DIR = r'C:\Users\Tno\OneDrive\Lipnet_nchu\LipNet' if os.name == 'nt' else '/mnt/c/Users/Tno/OneDrive/Lipnet_nchu/LipNet'
DATA_DIR = os.path.join(BASE_DIR, 'data')
ALIGN_DIR = os.path.join(DATA_DIR, 'alignments')
TMP_DIR = os.path.join(BASE_DIR, '_grid_download_tmp')

ALL_SPEAKERS = [n for n in range(1, 35) if n != 21]
VIDEO_URL = 'https://spandh.dcs.shef.ac.uk/gridcorpus/s{n}/video/s{n}.mpg_vcd.zip'
ALIGN_URL = 'https://spandh.dcs.shef.ac.uk/gridcorpus/s{n}/align/s{n}.tar'

EST_MB_PER_SPEAKER = 410
MIN_FREE_GB = 15

def get_missing_speakers():
    existing = set()
    for name in os.listdir(DATA_DIR):
        if name.startswith('s') and name[1:].isdigit():
            existing.add(int(name[1:]))
    return [n for n in ALL_SPEAKERS if n not in existing]

def free_gb(path):
    return shutil.disk_usage(path).free / 1e9

def download(url, dest_path, label):
    print(f'    下載 {label} ...', flush=True)
    t0 = time.time()
    urllib.request.urlretrieve(url, dest_path)
    size_mb = os.path.getsize(dest_path) / 1e6
    dt = time.time() - t0
    print(f'    完成：{size_mb:.1f}MB，耗時{dt:.1f}秒', flush=True)

def process_speaker(n):
    spk = f's{n}'
    print(f'\n=== {spk} ===', flush=True)

    os.makedirs(TMP_DIR, exist_ok=True)
    align_tar = os.path.join(TMP_DIR, f'{spk}_align.tar')
    video_zip = os.path.join(TMP_DIR, f'{spk}_video.zip')

    download(ALIGN_URL.format(n=n), align_tar, f'{spk} 對齊檔')
    align_extract_tmp = os.path.join(TMP_DIR, f'{spk}_align_extract')
    with tarfile.open(align_tar) as tf:
        tf.extractall(align_extract_tmp)
    src_align_dir = os.path.join(align_extract_tmp, 'align')
    dest_align_dir = os.path.join(ALIGN_DIR, spk)
    if os.path.exists(src_align_dir):
        shutil.move(src_align_dir, dest_align_dir)
    os.remove(align_tar)
    shutil.rmtree(align_extract_tmp, ignore_errors=True)
    print(f'    對齊檔已歸位: {dest_align_dir}', flush=True)

    if free_gb(BASE_DIR) < MIN_FREE_GB:
        print(f'    [中止] 剩餘空間低於 {MIN_FREE_GB}GB，停止下載影片', flush=True)
        return False
    download(VIDEO_URL.format(n=n), video_zip, f'{spk} 影片')
    video_extract_tmp = os.path.join(TMP_DIR, f'{spk}_video_extract')
    with zipfile.ZipFile(video_zip) as zf:
        zf.extractall(video_extract_tmp)
    dest_video_dir = os.path.join(DATA_DIR, spk)
    os.makedirs(dest_video_dir, exist_ok=True)
    moved = 0
    for root, dirs, files in os.walk(video_extract_tmp):
        for f in files:
            if f.endswith('.mpg'):
                shutil.move(os.path.join(root, f), os.path.join(dest_video_dir, f))
                moved += 1
    os.remove(video_zip)
    shutil.rmtree(video_extract_tmp, ignore_errors=True)
    print(f'    影片已歸位: {dest_video_dir}（{moved} 支.mpg）', flush=True)
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', type=int, nargs='*', default=None, help='只處理指定的說話者編號（測試用）')
    parser.add_argument('--dry-run', action='store_true', help='只列出缺哪些說話者+預估空間，不實際下載')
    args = parser.parse_args()

    missing = get_missing_speakers()
    if args.only:
        missing = [n for n in missing if n in args.only]

    est_total_gb = len(missing) * EST_MB_PER_SPEAKER / 1000
    print(f'缺少的說話者（共{len(missing)}位）: {missing}')
    print(f'預估下載總量: 約 {est_total_gb:.1f} GB')
    print(f'目前 {BASE_DIR} 所在磁碟剩餘空間: {free_gb(BASE_DIR):.1f} GB')

    if args.dry_run:
        print('\n[dry-run模式，未實際下載任何檔案]')
        return

    if free_gb(BASE_DIR) < MIN_FREE_GB:
        print(f'\n[中止] 剩餘空間({free_gb(BASE_DIR):.1f}GB) 低於安全門檻({MIN_FREE_GB}GB)，'
              f'請先執行 scripts\\cleanup_old_checkpoints.ps1 -Confirm 清出空間後再重新執行本腳本。')
        sys.exit(1)

    ok, fail = 0, 0
    for n in missing:
        try:
            if process_speaker(n):
                ok += 1
            else:
                fail += 1
                break
        except Exception as e:
            print(f'  [失敗] s{n}: {type(e).__name__}: {e}', flush=True)
            fail += 1

    print(f'\n完成：成功 {ok} 位，失敗/中止 {fail} 位')
    print(f'目前剩餘空間: {free_gb(BASE_DIR):.1f} GB')
    print('\n提醒：下載完的影片還需要跑現有的嘴唇偵測前處理產生 _cached 快取才能用於訓練，'
          '這支腳本只負責下載歸位原始資料。')

    shutil.rmtree(TMP_DIR, ignore_errors=True)

if __name__ == '__main__':
    main()
