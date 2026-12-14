import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import pathlib, sys
from collections import deque
pathlib.PosixPath = pathlib.WindowsPath

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vocab_correction import correct_sentence

import warnings
warnings.simplefilter("ignore", category=FutureWarning)

SLIDE_STEP = 15
MIN_FRAMES = 15

import cv2
import tensorflow as tf
import numpy as np
from ultralytics import YOLO
import time
import pickle
import threading
import math
import socket
import struct
import pyaudio
import sounddevice as sd
import psutil

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from typing import List
from googletrans import Translator
import httpx

from PyQt5.QtWidgets import (
    QWidget, QLabel, QLineEdit, QPushButton, QHBoxLayout, QVBoxLayout,
    QGridLayout, QGroupBox, QSizePolicy, QGraphicsDropShadowEffect, QComboBox, QApplication, QFileDialog
)
from PyQt5.QtGui import QIcon, QImage, QPixmap, QFont
from PyQt5.QtCore import Qt, QThread, pyqtSignal

translator = Translator(timeout=httpx.Timeout(5.0))

LANGUAGES = {
    '不翻譯': None,
    '繁體中文': 'zh-tw',
    '簡體中文': 'zh-cn',
    '日文': 'ja',
    '韓文': 'ko',
    '法文': 'fr',
    '德文': 'de',
    '西班牙文': 'es',
    '越南文': 'vi',
}

physical_devices = tf.config.list_physical_devices('GPU')
USE_ONNX = len(physical_devices) == 0
try:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
except:
    pass
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')

def get_zerotier_ip_pair():
    zerotier_ips = []
    local_ip = None
    target_ip = '172.29.132.124'
    for interface_name, interface_addresses in psutil.net_if_addrs().items():
        if "zerotier" in interface_name.lower():
            for address in interface_addresses:
                if address.family.name == "AF_INET":
                    zerotier_ips.append(address.address)
    if len(zerotier_ips) > 0:
        local_ip = zerotier_ips[0]
        if len(zerotier_ips) > 1:
            target_ip = zerotier_ips[1]
    return local_ip, target_ip

my_zerotier_ip, target_zerotier_ip = get_zerotier_ip_pair()
local_ip = my_zerotier_ip
video_port = 8082
local_text_port = 9082
target_ip = target_zerotier_ip
target_port = 8081
target_text_port = 9081

optimizer = Adam()

vocab = [x for x in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
char_to_num = tf.keras.layers.StringLookup(vocabulary=vocab, oov_token="")
num_to_char = tf.keras.layers.StringLookup(vocabulary=char_to_num.get_vocabulary(), oov_token="", invert=True)

def CTCLoss(y_true, y_pred):
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss

H5_MODEL_PATH = 'C:\\Users\\Tno\\OneDrive\\Lipnet_nchu\\LipNet\\models\\trained_model_grid_multi_width05_yolov8.h5'
ONNX_MODEL_PATH = 'C:\\Users\\Tno\\OneDrive\\Lipnet_nchu\\LipNet\\models\\width05_yolov8.onnx'

lipnet_model = None
onnx_session = None
onnx_input_name = None
onnx_output_name = None

try:
    if USE_ONNX:
        import onnxruntime as ort
        onnx_session = ort.InferenceSession(ONNX_MODEL_PATH, providers=['CPUExecutionProvider'])
        onnx_input_name = onnx_session.get_inputs()[0].name
        onnx_output_name = onnx_session.get_outputs()[0].name
        print(f'[LipNet] 未偵測到GPU，改用ONNX（CPU）推論：{ONNX_MODEL_PATH}')
    else:
        lipnet_model = load_model(H5_MODEL_PATH, custom_objects={'CTCLoss': CTCLoss}, compile=False)
        print(f'[LipNet] 偵測到GPU，使用原本.h5模型：{H5_MODEL_PATH}')
except Exception as e:
    import traceback
    with open('C:\\Users\\Tno\\error_log.txt', 'w') as f:
        f.write("LipNet載入失敗:\n" + traceback.format_exc())
    raise

def run_lipnet_inference(lip_region_processed):
    x = tf.expand_dims(lip_region_processed, axis=0)
    if USE_ONNX:
        x_np = x.numpy().astype(np.float32)
        return onnx_session.run([onnx_output_name], {onnx_input_name: x_np})[0]
    else:
        return lipnet_model(x, training=False).numpy()

try:
    yolo_model = YOLO('C:\\Users\\Tno\\OneDrive\\Lipnet_nchu\\yolov8_lip\\lip_detect\\weights\\best.pt')
except Exception as e:
    import traceback
    with open('C:\\Users\\Tno\\error_log.txt', 'w') as f:
        f.write("YOLOv8載入失敗:\n" + traceback.format_exc())
    raise

face_cascade = cv2.CascadeClassifier(r'C:\Users\Tno\miniconda3\envs\py39\Library\etc\haarcascades\haarcascade_frontalface_default.xml')

input_shape = (75, 46, 140, 1)
predicted_text = ""

def preprocess_lip_shape(lip_region):
    return tf.image.resize(lip_region, (input_shape[1], input_shape[2]))

def preprocess_lip_std(lip_regionf):
    mean = tf.math.reduce_mean(lip_regionf)
    std = tf.math.reduce_std(tf.cast(lip_regionf, tf.float32))
    return tf.cast((lip_regionf - mean), tf.float32) / std

class VideoDisplay(QThread):
    frame_ready = pyqtSignal(np.ndarray)

    def __init__(self, capture):
        super().__init__()
        self.capture = capture
        self.status = False
        self.enable = True
        self.MAX_DGRAM = 2**16
        self.MAX_IMAGE_DGRAM = self.MAX_DGRAM - 64

    def run(self):
        frame_interval = 1.0 / 25
        while True:
            t_start = time.time()
            ret, frame = self.capture.read()
            if not ret:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(frame_interval)
                continue
            self.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if ret:
                self.frame_ready.emit(self.frame)
                if self.status and self.enable:
                    self.enable = False
                    self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                if self.status and not self.enable:
                    self.transfer_img()
            elapsed = time.time() - t_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

    def transfer_img(self):
        compress_img = cv2.imencode('.jpg', self.frame)[1]
        data = compress_img.tobytes()
        size = len(data)
        num_of_segments = math.ceil(size / self.MAX_IMAGE_DGRAM)
        array_pos_start = 0
        while num_of_segments:
            array_pos_end = min(size, array_pos_start + self.MAX_IMAGE_DGRAM)
            self.client_socket.sendto(
                struct.pack('B', num_of_segments) + data[array_pos_start:array_pos_end],
                (self.ip, self.port)
            )
            array_pos_start = array_pos_end
            num_of_segments -= 1

    def enable_send(self, ip, port):
        self.ip = ip
        self.port = port
        self.status = True

    def disable_send(self):
        self.status = False
        self.enable = True

class VideoReceiver(QThread):
    frame_ready = pyqtSignal(object)

    def __init__(self, port):
        super().__init__()
        self.port = port
        self.server_socket = None
        self.MAX_DGRAM = 2**16

    def run(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.server_socket.bind(("0.0.0.0", self.port))
        data = b''
        last_good_frame = None
        self.dump_buffer(self.server_socket)
        while True:
            seg, _ = self.server_socket.recvfrom(self.MAX_DGRAM)
            if struct.unpack('B', seg[0:1])[0] > 1:
                data += seg[1:]
            else:
                data += seg[1:]
                try:
                    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), 1)
                    if frame is not None:
                        last_good_frame = frame
                        self.frame_ready.emit(frame)
                    elif last_good_frame is not None:
                        self.frame_ready.emit(last_good_frame)
                except:
                    if last_good_frame is not None:
                        self.frame_ready.emit(last_good_frame)
                data = b''

    def dump_buffer(self, s):
        while True:
            seg, _ = s.recvfrom(self.MAX_DGRAM)
            if struct.unpack('B', seg[0:1])[0] == 1:
                break

    def __del__(self):
        if self.server_socket:
            self.server_socket.close()
        self.exit()

class SubtitleSender(threading.Thread):
    def __init__(self, target_ip, subtitle_port, predicted_text):
        super().__init__()
        self.target_ip = target_ip
        self.subtitle_port = subtitle_port
        self.predicted_text = predicted_text
        self.running = True
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.success = False

    def run(self):
        try:
            self.socket.sendto(self.predicted_text.encode('utf-8'), (self.target_ip, self.subtitle_port))
            if self.predicted_text == "*** Connection from Target IP is allowed ***":
                self.socket.settimeout(2)
                try:
                    data, addr = self.socket.recvfrom(1024)
                    if data.decode('utf-8') == "ACK":
                        self.success = True
                except socket.timeout:
                    self.success = False
        except Exception as e:
            self.success = False
        finally:
            self.stop()

    def stop(self):
        self.running = False
        self.socket.close()

class SubtitleReceiver(threading.Thread):
    def __init__(self, subtitle_port, update_ui_callback):
        super().__init__()
        self.subtitle_port = subtitle_port
        self.running = True
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(('0.0.0.0', self.subtitle_port))
        self.update_ui_callback = update_ui_callback

    def run(self):
        while self.running:
            try:
                data, addr = self.socket.recvfrom(1024)
                subtitle = data.decode('utf-8')
                self.update_ui_callback(subtitle)
                self.socket.sendto("ACK".encode('utf-8'), addr)
            except Exception:
                pass

    def stop(self):
        self.running = False
        self.socket.close()

class LipNetInferenceThread(QThread):
    result_ready = pyqtSignal(str, str, float, str)

    def __init__(self, frames_list, mode_tag, selected_lang):
        super().__init__()
        self.frames_list = frames_list
        self.mode_tag = mode_tag
        self.selected_lang = selected_lang

    def run(self):
        t0 = time.time()
        try:
            lip_region_processed = preprocess_lip_std(self.frames_list)
            yhat = run_lipnet_inference(lip_region_processed)
            decoded = tf.keras.backend.ctc_decode(yhat, input_length=[75], greedy=True)[0][0].numpy()
            predicted_texts = [tf.strings.reduce_join([num_to_char(word) for word in sentence]).numpy().decode('utf-8') for sentence in decoded]
            raw_result = " ".join(predicted_texts) if predicted_texts else "No prediction"
            english_result = correct_sentence(raw_result)

            translated_result = ""
            send_text = english_result
            try:
                s = SubtitleSender(target_ip, local_text_port, send_text)
                s.start(); s.join()
            except Exception as e:
                print(f"[LipNet] 字幕傳送失敗（不影響本地顯示）: {e}")
        except Exception as e:
            import traceback
            print(f"[LipNet] 推論執行緒發生例外: {e}")
            traceback.print_exc()
            english_result, translated_result = f"[推論錯誤: {e}]", ""

        self.result_ready.emit(english_result, translated_result, time.time() - t0, self.mode_tag)

class RemoteTranslateThread(QThread):
    result_ready = pyqtSignal(int, str)

    def __init__(self, seq, english_text, dest_lang):
        super().__init__()
        self.seq = seq
        self.english_text = english_text
        self.dest_lang = dest_lang

    def run(self):
        try:
            translated = translator.translate(self.english_text, dest=self.dest_lang).text
        except Exception as e:
            translated = f"翻譯失敗: {e}"
        self.result_ready.emit(self.seq, translated)

class Endpoint(QWidget):
    remote_subtitle_received = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.frame_counter = 0
        self.lip_regions = deque(maxlen=75)
        self.start_time = None
        self.prediction_done = True
        self.box_history = deque(maxlen=1)
        self.last_box = None
        self.no_detect_count = 0
        self.local_ready = True
        self.remote_ready = True
        self.inference_busy = False
        self._infer_thread = None
        global predicted_text
        predicted_text = ""
        self.init_ui()

    def _apply_button_style(self, btn, kind="primary"):
        if kind == "primary":
            style = """
            QPushButton {
                border: none; border-radius: 10px; padding: 10px 18px;
                background-color: #2563eb; color: #f9fafb;
                font-size: 16px; font-weight: 600;
            }
            QPushButton:hover { background-color: #1d4ed8; }
            QPushButton:pressed { background-color: #1e3a8a; }
            """
        else:
            style = """
            QPushButton {
                border: none; border-radius: 10px; padding: 10px 18px;
                background-color: #4b5563; color: #f9fafb;
                font-size: 16px; font-weight: 600;
            }
            QPushButton:hover { background-color: #374151; }
            QPushButton:pressed { background-color: #1f2937; }
            """
        btn.setStyleSheet(style)
        btn.setCursor(Qt.PointingHandCursor)

    def _add_shadow(self, widget):
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(24)
        shadow.setXOffset(0)
        shadow.setYOffset(8)
        shadow.setColor(Qt.black)
        widget.setGraphicsEffect(shadow)

    def init_ui(self):
        self.setWindowTitle('LipNet Connect 1')
        self.setGeometry(80, 60, 1400, 900)
        self.setStyleSheet("""
            QWidget { background: #0f172a; color: #e5e7eb; }
            QLineEdit { background: #111827; border: 1px solid #374151; color: #e5e7eb; border-radius: 10px; padding: 8px 10px; font-size: 16px; }
            QComboBox { background: #111827; border: 1px solid #374151; color: #e5e7eb; border-radius: 10px; padding: 8px 10px; font-size: 16px; }
            QLabel[head="true"] { font-size: 28px; font-weight: 800; color: #f8fafc; }
            QLabel[subtle="true"] { color: #9ca3af; font-size: 14px; }
            QGroupBox { border: 1px solid #293042; border-radius: 14px; margin-top: 18px; }
            QGroupBox::title { subcontrol-origin: margin; left: 16px; padding: 2px 6px; color: #a5b4fc; font-weight: 700; }
        """)

        title = QLabel("LipNet Connect System")
        title.setProperty("head", True)
        title.setAlignment(Qt.AlignCenter)

        self.local_ip_label = QLabel("Local IP:")
        self.local_ip_label.setProperty("subtle", True)
        self.local_ip = QLineEdit(str(local_ip))
        self.local_port_label = QLabel("Local Camera / Text Port:")
        self.local_port_label.setProperty("subtle", True)
        self.local_port = QLineEdit(str(video_port) + " / " + str(local_text_port))
        self.server_button = QPushButton("Start Server")
        self._apply_button_style(self.server_button)
        self.server_button.clicked.connect(self.start_threads)

        row1 = QHBoxLayout()
        row1.setSpacing(12)
        row1.addWidget(self.local_ip_label)
        row1.addWidget(self.local_ip, 1)
        row1.addWidget(self.local_port_label)
        row1.addWidget(self.local_port, 1)
        row1.addWidget(self.server_button)

        self.target_ip_label = QLabel("Target IP:")
        self.target_ip_label.setProperty("subtle", True)
        self.target_ip = QLineEdit(str(target_ip))
        self.target_port_label = QLabel("Target Camera / Text Port:")
        self.target_port_label.setProperty("subtle", True)
        self.target_port = QLineEdit(str(target_port) + " / " + str(target_text_port))
        self.connect_button = QPushButton("Connect")
        self._apply_button_style(self.connect_button)
        self.connect_button.clicked.connect(self.connect_threads)
        self.disconnect_button = QPushButton("Disconnect")
        self._apply_button_style(self.disconnect_button, "secondary")
        self.disconnect_button.clicked.connect(self.disconnect_threads)
        self.predict_button = QPushButton("Start Prediction")
        self._apply_button_style(self.predict_button)
        self.predict_button.clicked.connect(self.start_prediction)

        self.video_file_button = QPushButton("選擇影片")
        self._apply_button_style(self.video_file_button, "secondary")
        self.video_file_button.clicked.connect(self.select_video_file)

        self.lang_label = QLabel("翻譯語言:")
        self.lang_label.setProperty("subtle", True)
        self.lang_combo = QComboBox()
        for lang_name in LANGUAGES.keys():
            self.lang_combo.addItem(lang_name)
        self.lang_combo.setCurrentText('繁體中文')

        self.mode_label = QLabel("辨識模式:")
        self.mode_label.setProperty("subtle", True)
        self.mode_combo = QComboBox()
        backend_label = "CPU / ONNX" if USE_ONNX else "GPU / .h5"
        mode_text = f"F_Width0.5 模型（輕量化，多說話者，{backend_label}）"
        self.mode_combo.addItem(mode_text)
        self.mode_combo.setCurrentText(mode_text)

        row2_inputs = QHBoxLayout()
        row2_inputs.setSpacing(12)
        row2_inputs.addWidget(self.target_ip_label)
        row2_inputs.addWidget(self.target_ip, 1)
        row2_inputs.addWidget(self.target_port_label)
        row2_inputs.addWidget(self.target_port, 1)

        row2_buttons = QHBoxLayout()
        row2_buttons.setSpacing(12)
        row2_buttons.addWidget(self.mode_label)
        row2_buttons.addWidget(self.mode_combo)
        row2_buttons.addWidget(self.lang_label)
        row2_buttons.addWidget(self.lang_combo)
        row2_buttons.addStretch(1)
        row2_buttons.addWidget(self.connect_button)
        row2_buttons.addWidget(self.disconnect_button)
        row2_buttons.addWidget(self.predict_button)
        row2_buttons.addWidget(self.video_file_button)

        self.video_label1 = QLabel("Local Camera\n(Not started)")
        self.video_label1.setAlignment(Qt.AlignCenter)
        self.video_label1.setScaledContents(True)
        self.video_label1.setMinimumSize(640, 480)
        self.video_label1.setStyleSheet("QLabel { background-color: #111827; border: 2px solid #374151; border-radius: 16px; font-size: 18px; color: #9ca3af; }")
        self._add_shadow(self.video_label1)

        self.video_label2 = QLabel("Remote Connection\n(Not started)")
        self.video_label2.setAlignment(Qt.AlignCenter)
        self.video_label2.setScaledContents(True)
        self.video_label2.setMinimumSize(640, 480)
        self.video_label2.setStyleSheet("QLabel { background-color: #111827; border: 2px solid #374151; border-radius: 16px; font-size: 18px; color: #9ca3af; }")
        self._add_shadow(self.video_label2)

        self.predicted_text = QLineEdit()
        self.predicted_text.setReadOnly(True)
        self.remote_text_label = QLabel("對方說:")
        self.remote_text_label.setProperty("subtle", True)
        self.remote_text = QLineEdit()
        self.remote_text.setReadOnly(True)
        self.remote_text.setStyleSheet("QLineEdit { font-size: 24px; font-weight: 600; padding: 10px 12px; }")
        self._translate_seq = 0
        self._translate_threads = set()
        self.translated_text_label = QLabel("翻譯結果:")
        self.translated_text_label.setProperty("subtle", True)
        self.translated_text = QLineEdit()
        self.translated_text.setReadOnly(True)
        self.translated_text.setStyleSheet("QLineEdit { font-size: 24px; font-weight: 600; padding: 10px 12px; }")
        self.subtitle_label = QLabel("")

        group_conn = QGroupBox("Connection")
        conn_box = QVBoxLayout(group_conn)
        conn_box.setSpacing(10)
        conn_box.addLayout(row1)
        conn_box.addLayout(row2_inputs)
        conn_box.addLayout(row2_buttons)

        group_video = QGroupBox("Video")
        video_grid = QGridLayout(group_video)
        video_grid.setHorizontalSpacing(16)
        video_grid.addWidget(self.video_label1, 0, 0)
        video_grid.addWidget(self.video_label2, 0, 1)

        status_bar = QHBoxLayout()
        status_bar.setSpacing(12)
        status_bar.addWidget(self.remote_text_label)
        status_bar.addWidget(self.remote_text, 1)
        status_bar.addWidget(self.translated_text_label)
        status_bar.addWidget(self.translated_text, 1)

        root = QVBoxLayout(self)
        root.setSpacing(18)
        root.addWidget(title)
        root.addWidget(group_conn)
        root.addWidget(group_video, 1)
        root.addLayout(status_bar)
        self.setLayout(root)

        self.capture = cv2.VideoCapture(0)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.capture.set(cv2.CAP_PROP_FPS, 25)

        self.video_display = VideoDisplay(self.capture)
        self.remote_subtitle_received.connect(self.update_subtitle)
        self.subtitle_receiver = SubtitleReceiver(target_text_port, self.remote_subtitle_received.emit)
        self.video_display.frame_ready.connect(self.update_local_video)
        self.video_display.start()
        self.subtitle_receiver.start()

    def update_subtitle(self, subtitle):
        if subtitle == "*** Connection from Target IP is allowed ***":
            self.predicted_text.setText(subtitle)
            return
        english = subtitle.split(" | ")[0].strip()
        self.subtitle_label.setText(english)
        is_status = english.startswith("-----") or english.startswith("***")
        if is_status or english in ["No prediction", ""] or english.startswith("[推論錯誤"):
            return
        self.remote_text.setText(english)
        dest_lang = LANGUAGES.get(self.lang_combo.currentText())
        if not dest_lang:
            self.translated_text.setText("")
            return
        self._translate_seq += 1
        th = RemoteTranslateThread(self._translate_seq, english, dest_lang)
        th.result_ready.connect(self.on_remote_translated)
        self._translate_threads.add(th)
        th.finished.connect(lambda t=th: self._translate_threads.discard(t))
        th.finished.connect(th.deleteLater)
        th.start()

    def on_remote_translated(self, seq, translated):
        if seq == self._translate_seq:
            self.translated_text.setText(translated)

    def start_threads(self):
        sender = SubtitleSender(target_ip, local_text_port, "*** Connection from Target IP is allowed ***")
        sender.start(); sender.join()
        if sender.success:
            self.video_label2.setText("Waiting for remote connection...")
            self.video_receiver = VideoReceiver(video_port)
            self.video_receiver.frame_ready.connect(self.update_remote_video)
            self.video_receiver.start()
        else:
            self.video_label2.setText("Target device is not yet started.")

    def connect_threads(self):
        global target_ip
        target_ip = self.target_ip.text().strip()
        tport = self.target_port.text().split('/')[0].strip()
        if self.predicted_text.text() and self.predicted_text.text() != "----- CONNECTION FAILED -----":
            self.video_display.enable_send(self.target_ip.text(), int(tport))
            s = SubtitleSender(self.target_ip.text(), local_text_port, "----- CONNECTION SUCCESSFUL -----")
            s.start(); s.join()
            self.predicted_text.setText("----- CONNECTION SUCCESSFUL -----")
        else:
            s = SubtitleSender(self.target_ip.text(), local_text_port, "----- CONNECTION FAILED -----")
            s.start(); s.join()
            self.predicted_text.setText("----- CONNECTION FAILED -----")

    def disconnect_threads(self):
        self.predicted_text.setText("----- DISCONNECTED -----")
        s = SubtitleSender(target_ip, local_text_port, "----- DISCONNECTED -----")
        s.start(); s.join()
        threading.Event().wait(1.0)
        self.video_display.disable_send()

    def select_video_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "選擇影片", "", "影片檔案 (*.mp4 *.mpg *.avi *.mov)")
        if path:
            new_cap = cv2.VideoCapture(path)
            self.capture.release()
            self.capture = new_cap
            self.video_display.capture = new_cap
            self.video_label1.setText(f"影片：{os.path.basename(path)}")

    def start_prediction(self):
        if self.prediction_done:
            self.prediction_done = False
            self.frame_counter = 0
            self.lip_regions.clear()
            self.predicted_text.setText("(Prediction in progress...)")
            self.predict_button.setText("Stop Prediction")
        else:
            self.prediction_done = True
            self.predict_button.setText("Start Prediction")

    def update_local_video(self, frame):
        frame = self.process_frame(frame)
        height, width, _ = frame.shape
        text = self.predicted_text.text()
        cv2.rectangle(frame, (0, height - 40), (width, height), (0, 0, 0), -1)
        def draw_centered(t, color):
            (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.putText(frame, t, ((width - tw) // 2, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        if text == "----- CONNECTION SUCCESSFUL -----":
            draw_centered(text, (0, 255, 0))
        elif text in ["----- CONNECTION FAILED -----", "----- DISCONNECTED -----"]:
            draw_centered(text, (255, 0, 0))
        elif text in ["(Prediction in progress...)", "(Waiting for prediction to start...)"]:
            draw_centered(text, (128, 128, 128))
        else:
            draw_centered(text, (255, 255, 255))
        h, w, ch = frame.shape
        self.video_label1.setPixmap(QPixmap.fromImage(QImage(frame.data, w, h, 3 * w, QImage.Format_RGB888)))

    def update_remote_video(self, frame):
        height, width, _ = frame.shape
        subtitle = self.subtitle_label.text()
        cv2.rectangle(frame, (0, height - 40), (width, height), (0, 0, 0), -1)
        if subtitle:
            (tw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.putText(frame, subtitle, ((width - tw) // 2, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        h, w, ch = frame.shape
        self.video_label2.setPixmap(QPixmap.fromImage(QImage(frame.data, w, h, 3 * w, QImage.Format_RGB888)))

    def process_frame(self, frame):
        global predicted_text
        if self.prediction_done:
            return frame
        self.frame_counter += 1
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        detected = False
        results = yolo_model(frame_bgr, verbose=False, stream=True)
        for r in results:
            for box in r.boxes:
                if float(box.conf[0]) >= 0.1:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    self.box_history.append((x1, y1, x2, y2))
                    detected = True
                    break
            if detected:
                break

        if detected:
            self.no_detect_count = 0
        else:
            self.no_detect_count += 1

        if len(self.box_history) > 0 and self.no_detect_count <= 20:
            x1 = int(sum(b[0] for b in self.box_history) / len(self.box_history))
            y1 = int(sum(b[1] for b in self.box_history) / len(self.box_history))
            x2 = int(sum(b[2] for b in self.box_history) / len(self.box_history))
            y2 = int(sum(b[3] for b in self.box_history) / len(self.box_history))
            lip_region = frame[y1:y2, x1:x2]
            if lip_region.size > 0:
                lip_region = preprocess_lip_shape(lip_region)
                lip_region = tf.image.rgb_to_grayscale(lip_region)
                self.lip_regions.append(lip_region)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if len(self.lip_regions) >= MIN_FRAMES and self.frame_counter % SLIDE_STEP == 0:
            if self.inference_busy:
                print(f"[LipNet] 推論還沒跑完，跳過這次（buf={len(self.lip_regions)}）")
            else:
                frames_list = list(self.lip_regions)
                is_early = len(frames_list) < 75
                if is_early:
                    pad_count = 75 - len(frames_list)
                    frames_list = frames_list + [frames_list[-1]] * pad_count
                mode_tag = f"提早預測 {len(self.lip_regions)}/75" if is_early else "完整75幀"
                selected_lang = LANGUAGES.get(self.lang_combo.currentText())
                self.inference_busy = True
                self._infer_thread = LipNetInferenceThread(frames_list, mode_tag, selected_lang)
                self._infer_thread.result_ready.connect(self.on_inference_result)
                self._infer_thread.finished.connect(self._infer_thread.deleteLater)
                self._infer_thread.start()
        buf = len(self.lip_regions)
        cv2.putText(frame, f"Buf: {buf}/75", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return frame

    def on_inference_result(self, english_result, translated_result, elapsed, mode_tag):
        self.predicted_text.setText(english_result)
        self.inference_busy = False
        print(f"辨識[{mode_tag}]: {english_result} | 用時: {elapsed:.2f}s")

if __name__ == '__main__':
    try:
        app = QApplication(sys.argv)
        window = Endpoint()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        import traceback
        with open('C:\\Users\\Tno\\error_log.txt', 'w') as f:
            f.write(traceback.format_exc())
        raise
