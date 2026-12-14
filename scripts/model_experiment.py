import os
import csv
import gc
import glob
import random
import time
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

for _gpu in tf.config.experimental.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(_gpu, True)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv3D, LSTM, Dense, Dropout, Bidirectional,
    MaxPool3D, Activation, TimeDistributed, Flatten,
    BatchNormalization
)
from tensorflow.keras.optimizers import Adam

CACHE_DIR   = r'C:\Users\Tno\OneDrive\Lipnet_nchu\LipNet\data\s1_cached'
ALIGN_DIR   = r'C:\Users\Tno\OneDrive\Lipnet_nchu\LipNet\data\alignments\s1'
N_SAMPLES   = 80
EPOCHS      = 15
BATCH_SIZE  = 1
RESULT_IMG  = 'experiment_loss.png'

VOCAB = [x for x in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
char_to_num = tf.keras.layers.StringLookup(vocabulary=VOCAB, oov_token='')
VOCAB_SIZE  = char_to_num.vocabulary_size()

def CTCLoss(y_true, y_pred):
    batch_len    = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    return tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)

def model_original():
    m = Sequential([
        Conv3D(128, 3, input_shape=(75, 46, 140, 1), padding='same'), Activation('relu'), MaxPool3D((1,2,2)),
        Conv3D(256, 3, padding='same'), Activation('relu'), MaxPool3D((1,2,2)),
        Conv3D(75,  3, padding='same'), Activation('relu'), MaxPool3D((1,2,2)),
        TimeDistributed(Flatten()),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Dense(VOCAB_SIZE + 1, kernel_initializer='he_normal', activation='softmax'),
    ], name='A_Original')
    return m

def model_vshape():
    m = Sequential([
        Conv3D(128, 3, input_shape=(75, 46, 140, 3), padding='same'), Activation('relu'), MaxPool3D((1,2,2)),
        Conv3D(256, 3, padding='same'), Activation('relu'), MaxPool3D((1,2,2)),
        Conv3D(75,  3, padding='same'), Activation('relu'), MaxPool3D((1,2,2)),
        TimeDistributed(Flatten()),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Dense(VOCAB_SIZE + 1, kernel_initializer='he_normal', activation='softmax'),
    ], name='B_VShape')
    return m

def model_bn():
    m = Sequential([
        Conv3D(128, 3, input_shape=(75, 46, 140, 1), padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)),
        Conv3D(256, 3, padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)),
        Conv3D(75,  3, padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)),
        TimeDistributed(Flatten()),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Dense(VOCAB_SIZE + 1, kernel_initializer='he_normal', activation='softmax'),
    ], name='C_BN')
    return m

def model_bn_drop():
    m = Sequential([
        Conv3D(128, 3, input_shape=(75, 46, 140, 1), padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)), Dropout(0.2),
        Conv3D(256, 3, padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)), Dropout(0.2),
        Conv3D(75,  3, padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)),
        TimeDistributed(Flatten()),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Dense(VOCAB_SIZE + 1, kernel_initializer='he_normal', activation='softmax'),
    ], name='D_BN_Drop')
    return m

def model_bn_dsconv():
    m = Sequential([
        Conv3D(128, 3, input_shape=(75, 46, 140, 1), padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)),

        Conv3D(128, 3, padding='same', groups=128), BatchNormalization(), Activation('relu'),
        Conv3D(256, 1, padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)),

        Conv3D(256, 3, padding='same', groups=256), BatchNormalization(), Activation('relu'),
        Conv3D(75, 1, padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)),

        TimeDistributed(Flatten()),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Dense(VOCAB_SIZE + 1, kernel_initializer='he_normal', activation='softmax'),
    ], name='E_DSConv')
    return m

def model_bn_width(width_mult=0.5):
    c1 = max(8, int(128 * width_mult))
    c2 = max(8, int(256 * width_mult))
    c3 = max(8, int(75 * width_mult))
    m = Sequential([
        Conv3D(c1, 3, input_shape=(75, 46, 140, 1), padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)),
        Conv3D(c2, 3, padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)),
        Conv3D(c3, 3, padding='same'), BatchNormalization(), Activation('relu'), MaxPool3D((1,2,2)),
        TimeDistributed(Flatten()),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)), Dropout(0.5),
        Dense(VOCAB_SIZE + 1, kernel_initializer='he_normal', activation='softmax'),
    ], name=f'F_Width{width_mult}')
    return m

def load_alignment(path):
    with open(path, 'r') as f:
        lines = f.readlines()
    tokens = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 3 and parts[2] != 'sil':
            tokens.append(parts[2])
    text = ' '.join(tokens)
    nums = char_to_num(tf.strings.unicode_split(text, 'UTF-8'))
    nums = nums[:40]
    pad = tf.zeros([40 - tf.shape(nums)[0]], dtype=tf.int64)
    return tf.concat([nums, pad], axis=0).numpy()

def load_dataset(n_samples, use_vshape=False):
    npy_files = sorted(glob.glob(os.path.join(CACHE_DIR, '*.npy')))
    random.shuffle(npy_files)
    npy_files = npy_files[:n_samples]

    X_list, Y_list = [], []
    skipped = 0
    for p in npy_files:
        stem = os.path.splitext(os.path.basename(p))[0]
        align_path = os.path.join(ALIGN_DIR, stem + '.align')
        if not os.path.exists(align_path):
            skipped += 1
            continue
        try:
            frames = np.load(p).astype(np.float32)

            mean, std = frames.mean(), frames.std() + 1e-6
            frames = (frames - mean) / std

            if frames.ndim == 3:
                frames = frames[..., np.newaxis]

            if use_vshape:
                ch = frames[..., 0]
                prev_f = np.concatenate([ch[:1], ch[:-1]], axis=0)
                next_f = np.concatenate([ch[1:], ch[-1:]], axis=0)
                frames = np.stack([prev_f, ch, next_f], axis=-1)
            else:
                frames = frames[..., :1]

            label = load_alignment(align_path)
            X_list.append(frames)
            Y_list.append(label)
        except Exception as e:
            skipped += 1

    print(f"  載入 {len(X_list)} 筆，跳過 {skipped} 筆")
    return np.array(X_list), np.array(Y_list)

def run_experiment(model_fn, X, Y, use_vshape=False):
    tf.keras.backend.clear_session()
    gc.collect()

    model = model_fn()
    model.compile(optimizer=Adam(learning_rate=0.0001), loss=CTCLoss)
    model.summary(line_length=80)

    total_params = model.count_params()

    start_time = time.time()
    history = model.fit(
        X, Y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )
    elapsed_sec = time.time() - start_time

    return {
        'loss_history': history.history['loss'],
        'total_params': total_params,
        'train_time_sec': elapsed_sec,
        'time_per_epoch_sec': elapsed_sec / EPOCHS,
    }

if __name__ == '__main__':
    print("=" * 60)
    print("載入資料（1 通道，A/C/D 用）...")
    X1, Y = load_dataset(N_SAMPLES, use_vshape=False)
    print(f"  X shape: {X1.shape}, Y shape: {Y.shape}")

    print("\n載入資料（3 通道，B V-shape 用）...")
    X3, _ = load_dataset(N_SAMPLES, use_vshape=True)
    print(f"  X shape: {X3.shape}")

    results = {}
    configs = [
        ('A_Original', model_original, X1),
        ('B_VShape',   model_vshape,   X3),
        ('C_BN',       model_bn,       X1),
        ('D_BN_Drop',  model_bn_drop,  X1),
        ('E_DSConv',   model_bn_dsconv, X1),
        ('F_Width0.5', lambda: model_bn_width(0.5), X1),
    ]

    for name, fn, X in configs:
        print(f"\n{'='*60}")
        print(f"訓練模型：{name}")
        print(f"{'='*60}")
        result = run_experiment(fn, X, Y)
        results[name] = result
        losses = result['loss_history']
        print(f"  最終 loss：{losses[-1]:.4f}  最低 loss：{min(losses):.4f}")
        print(f"  參數量：{result['total_params']:,}  每 epoch 耗時：{result['time_per_epoch_sec']:.1f} 秒")

    plt.figure(figsize=(10, 6))
    styles = {
        'A_Original': 'b-o', 'B_VShape': 'r-s', 'C_BN': 'g-^', 'D_BN_Drop': 'm-D',
        'E_DSConv': 'c-v', 'F_Width0.5': 'y-*',
    }
    for name, result in results.items():
        plt.plot(range(1, EPOCHS+1), result['loss_history'], styles.get(name, '-'), label=name, linewidth=2)

    plt.xlabel('Epoch')
    plt.ylabel('CTC Loss')
    plt.title('模型架構 Loss 比較')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULT_IMG, dpi=150)
    print(f"\n結果圖已儲存：{RESULT_IMG}")

    print("\n【結果總覽】")
    for name, result in results.items():
        losses = result['loss_history']
        print(f"  {name}: 起始={losses[0]:.2f} → 最低={min(losses):.2f} （第{losses.index(min(losses))+1}epoch）"
              f"  參數量={result['total_params']:,}  每epoch={result['time_per_epoch_sec']:.1f}秒")

    best = min(results, key=lambda k: min(results[k]['loss_history']))
    print(f"\n★ loss 下降最多的模型：{best}")

    csv_path = 'experiment_results.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow([
            '模型', '參數量', '每epoch耗時(秒)', '總訓練耗時(秒)',
            '起始loss', '最終loss', '最低loss', '最低loss所在epoch',
        ])
        for name, result in results.items():
            losses = result['loss_history']
            writer.writerow([
                name,
                result['total_params'],
                round(result['time_per_epoch_sec'], 2),
                round(result['train_time_sec'], 2),
                round(losses[0], 4),
                round(losses[-1], 4),
                round(min(losses), 4),
                losses.index(min(losses)) + 1,
            ])
    print(f"結果數據表已儲存：{csv_path}")

    if 'C_BN' in results:
        baseline = results['C_BN']
        print("\n【輕量化前後對照，基準 = C_BN】")
        for name in ('E_DSConv', 'F_Width0.5'):
            if name not in results:
                continue
            r = results[name]
            param_ratio = r['total_params'] / baseline['total_params']
            speed_ratio = baseline['time_per_epoch_sec'] / r['time_per_epoch_sec']
            loss_diff = min(r['loss_history']) - min(baseline['loss_history'])
            print(f"  {name}: 參數量為基準的 {param_ratio:.2%}"
                  f"　訓練速度為基準的 {speed_ratio:.2f} 倍"
                  f"　最低loss差異 {loss_diff:+.4f}（正值代表比基準差）")
