import sys
import os
import time
import threading
import pickle
import re
import numpy as np
import pandas as pd
from collections import Counter
from ctypes import c_int
from mbientlab.metawear import MetaWear, libmetawear, parse_value
from mbientlab.metawear.cbindings import *
import tensorflow as tf
from tensorflow.keras.models import load_model
from pyts.image import GramianAngularField

# ==========================================
# CONFIGURATION
# ==========================================
# Default MAC, overridden by CLI argument
DEVICE_MAC = "E3:EB:F8:DD:51:F7"

ACCEL_MODEL_PATH = "imair_accel_model.keras"
GYRO_MODEL_PATH = "imair_gyro_model.keras"
METADATA_PATH = "model_metadata.pkl"
DICTIONARY_PATH = "sample.txt"

RECORD_DURATION = 2.0  # Duration for single gesture
CONFIDENCE_CUTOFF = 0.75  # Minimum fusion confidence required to accept letter

try:
    GyroBoschOdr
except NameError:
    class GyroBoschOdr(c_int):
        _50Hz = 7

try:
    GyroBoschRange
except NameError:
    class GyroBoschRange(c_int):
        _1000dps = 1


# ==========================================
# 1. AUTOCORRECT / SPELL CHECKER LOGIC
# ==========================================
class SpellChecker:
    def __init__(self, file_path):
        self.vocab = set()
        self.word_counts = {}
        self.probs = {}
        self.load_dictionary(file_path)

    def load_dictionary(self, file_path):
        if not os.path.exists(file_path):
            print(f"WARNING: Dictionary '{file_path}' not found. Autocorrect disabled.")
            return
        try:
            with open(file_path, 'r', encoding="utf8") as f:
                data = f.read().lower()
                words = re.findall(r'\w+', data)
                self.vocab = set(words)
                self.word_counts = Counter(words)
                total_words = sum(self.word_counts.values())
                self.probs = {k: v / total_words for k, v in self.word_counts.items()}
            print(f"SpellChecker ready! Loaded {len(self.vocab)} unique words.")
        except Exception as e:
            print(f"Error loading dictionary: {e}")

    def correct(self, word):
        if not self.vocab: return word
        word_lower = word.lower()
        if word_lower in self.vocab: return word
        candidates = (self.known([word_lower]) or
                      self.known(self.edits1(word_lower)) or
                      self.known(self.edits2(word_lower)) or
                      [word_lower])
        best_candidate = max(candidates, key=self.probs.get)
        if word[0].isupper() and best_candidate.islower():
            return best_candidate.capitalize()
        return best_candidate

    def known(self, words):
        return set(w for w in words if w in self.vocab)

    def edits1(self, word):
        letters = 'abcdefghijklmnopqrstuvwxyz'
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes = [L + R[1:] for L, R in splits if R]
        transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
        replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
        inserts = [L + c + R for L, R in splits for c in letters]
        return set(deletes + transposes + replaces + inserts)

    def edits2(self, word):
        return (e2 for e1 in self.edits1(word) for e2 in self.edits1(e1))


# ==========================================
# 2. DATA & IMAIR IMAGE PROCESSING
# ==========================================
FEATURES = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
MAX_TIMESTEPS = 100


def process_live_data(acc_data, gyro_data):
    try:
        acc_df = pd.DataFrame(acc_data, columns=['Epoch', 'acc_x', 'acc_y', 'acc_z'])
        gyro_df = pd.DataFrame(gyro_data, columns=['Epoch', 'gyro_x', 'gyro_y', 'gyro_z'])
        if acc_df.empty or gyro_df.empty: return None

        acc_df = acc_df.sort_values('Epoch')
        gyro_df = gyro_df.sort_values('Epoch')
        merged_df = pd.merge_asof(acc_df, gyro_df, on='Epoch', direction='nearest', tolerance=100)
        merged_df = merged_df.fillna(method='ffill').fillna(method='bfill').fillna(0)

        # Resample logic (pad if too short, truncate if too long)
        data = merged_df[FEATURES].values
        if len(data) >= MAX_TIMESTEPS:
            data = data[:MAX_TIMESTEPS]
        else:
            padding = np.zeros((MAX_TIMESTEPS - len(data), 6))
            data = np.vstack((data, padding))

        return data
    except Exception as e:
        print(f"Data sync error: {e}")
        return None


def generate_gadf_image(channel_data_2d, size=MAX_TIMESTEPS):
    # Channel data must be (1, timesteps)
    gadf = GramianAngularField(method='difference', image_size=size)
    return gadf.fit_transform(channel_data_2d)


# ==========================================
# 3. REAL-TIME APP
# ==========================================
class ImAiRealTimeApp:
    def __init__(self, mac_address):
        self.mac = mac_address
        self.device = None
        self.running = False

        self.current_word = ""
        self.sentence = []

        self.load_models()
        self.spell_checker = SpellChecker(DICTIONARY_PATH)

        self.acc_buffer = []
        self.gyro_buffer = []
        self.is_recording = False
        self.lock = threading.Lock()

    def load_models(self):
        print(f"Loading Metadata from {METADATA_PATH}...")
        with open(METADATA_PATH, 'rb') as f:
            data = pickle.load(f)
            self.le = data['label_encoder']

        print("Loading ImAiR Dual DenseNet Models...")
        self.model_acc = load_model(ACCEL_MODEL_PATH, compile=False)
        self.model_gyro = load_model(GYRO_MODEL_PATH, compile=False)
        print(">>> MODELS LOADED SUCCESSFULLY <<<")

    def connect(self):
        print(f"Connecting to IMU {self.mac}...")
        try:
            self.device = MetaWear(self.mac)
            self.device.connect()
            print("Connected to IMU!")
        except Exception as e:
            print(f"Connection Failed: {e}")
            print("TIP: Make sure the device is paired and ON.")
            sys.exit(1)

    def start_stream(self):
        print("Configuring Sensors (50Hz)...")
        libmetawear.mbl_mw_acc_set_odr(self.device.board, 50.0)
        libmetawear.mbl_mw_acc_set_range(self.device.board, 4.0)
        libmetawear.mbl_mw_acc_write_acceleration_config(self.device.board)

        libmetawear.mbl_mw_gyro_bmi160_set_odr(self.device.board, GyroBoschOdr._50Hz)
        libmetawear.mbl_mw_gyro_bmi160_set_range(self.device.board, GyroBoschRange._1000dps)
        libmetawear.mbl_mw_gyro_bmi160_write_config(self.device.board)

        self.acc_callback_fn = FnVoid_VoidP_DataP(self.acc_handler)
        self.gyro_callback_fn = FnVoid_VoidP_DataP(self.gyro_handler)

        acc_signal = libmetawear.mbl_mw_acc_get_acceleration_data_signal(self.device.board)
        libmetawear.mbl_mw_datasignal_subscribe(acc_signal, None, self.acc_callback_fn)

        gyro_signal = libmetawear.mbl_mw_gyro_bmi160_get_rotation_data_signal(self.device.board)
        libmetawear.mbl_mw_datasignal_subscribe(gyro_signal, None, self.gyro_callback_fn)

        libmetawear.mbl_mw_acc_enable_acceleration_sampling(self.device.board)
        libmetawear.mbl_mw_acc_start(self.device.board)
        libmetawear.mbl_mw_gyro_bmi160_enable_rotation_sampling(self.device.board)
        libmetawear.mbl_mw_gyro_bmi160_start(self.device.board)

        self.running = True
        self.input_loop()

    def input_loop(self):
        print("\n" + "=" * 50)
        print("      ImAiR - REAL-TIME PREDICTION APP")
        print("=" * 50)

        while self.running:
            self.print_status()
            user_input = input(">> Press ENTER to Write (or 'q' to quit): ")

            if user_input.lower() == 'q':
                break
            self.record_gesture()

    def print_status(self):
        print("\n" + "=" * 50)
        print(f"CURRENT WORD:  [{self.current_word}]")
        print(f"FULL SENTENCE: {' '.join(self.sentence)}")
        print("=" * 50)

    def record_gesture(self):
        print("\n3... ", end="", flush=True)
        time.sleep(0.5)
        print("2... ", end="", flush=True)
        time.sleep(0.5)
        print("1... ", end="", flush=True)
        time.sleep(0.5)
        print("\n🔴 GO! WRITE!", flush=True)

        with self.lock:
            self.acc_buffer = []
            self.gyro_buffer = []
            self.is_recording = True

        time.sleep(RECORD_DURATION)

        with self.lock:
            self.is_recording = False
        print("🛑 STOP! Processing using ImAiR Fusion...", flush=True)

        self.process_buffer()

    def acc_handler(self, ctx, data):
        val = parse_value(data)
        with self.lock:
            if self.is_recording:
                self.acc_buffer.append([time.time() * 1000, val.x, val.y, val.z])

    def gyro_handler(self, ctx, data):
        val = parse_value(data)
        with self.lock:
            if self.is_recording:
                self.gyro_buffer.append([time.time() * 1000, val.x, val.y, val.z])

    def process_buffer(self):
        acc_snap, gyro_snap = list(self.acc_buffer), list(self.gyro_buffer)
        if len(acc_snap) < 10:
            print("   (Error: No data recorded. Check IMU connection)")
            return

        raw_data = process_live_data(acc_snap, gyro_snap)
        if raw_data is None:
            return

        try:
            self.predict_and_update(raw_data)
        except Exception as e:
            print(f"Prediction Error: {e}")

        time.sleep(1.0)

    def predict_and_update(self, raw_sequence):
        # 1. Split streams
        acc_data = raw_sequence[:, 0:3]
        gyro_data = raw_sequence[:, 3:6]

        # 2. Convert to GADF Images dynamically
        img_acc = np.zeros((1, MAX_TIMESTEPS, MAX_TIMESTEPS, 3), dtype=np.float32)
        img_gyro = np.zeros((1, MAX_TIMESTEPS, MAX_TIMESTEPS, 3), dtype=np.float32)

        for c in range(3):
            img_acc[0, :, :, c] = generate_gadf_image(acc_data[:, c].reshape(1, -1))
            img_gyro[0, :, :, c] = generate_gadf_image(gyro_data[:, c].reshape(1, -1))

        # 3. Neural Network Prediction
        prob_acc = self.model_acc.predict(img_acc, verbose=0)
        prob_gyro = self.model_gyro.predict(img_gyro, verbose=0)

        # 4. Independent probabilities fusion
        prob_fusion = (prob_acc + prob_gyro) / 2.0

        pred_idx = np.argmax(prob_fusion[0])
        confidence = prob_fusion[0][pred_idx]
        label = self.le.inverse_transform([pred_idx])[0]

        # Debug trace (optional)
        a_pred = self.le.inverse_transform([np.argmax(prob_acc[0])])[0]
        g_pred = self.le.inverse_transform([np.argmax(prob_gyro[0])])[0]
        print(f"   [Debug Trace] Accel guess: '{a_pred}' | Gyro guess: '{g_pred}'")

        print(f"\n>> FUSION PREDICTION: '{label}' (Confidence: {confidence * 100:.1f}%)")

        # 5. Confidence Barrier
        if confidence < CONFIDENCE_CUTOFF:
            print(f"   (IGNORED: Confidence < {CONFIDENCE_CUTOFF * 100}%)")
            return

        # 6. Autocorrect and Append logic
        if label.upper() == "SPACE":
            if self.current_word:
                corrected_word = self.spell_checker.correct(self.current_word)
                if corrected_word != self.current_word:
                    print(f"   ✨ Autocorrected: '{self.current_word}' -> '{corrected_word}'")
                    self.current_word = corrected_word
                self.sentence.append(self.current_word)
                self.current_word = ""

        elif label.upper() == "BACKSPACE":
            self.current_word = self.current_word[:-1]
            print("   (Backspace processed)")
        else:
            self.current_word += label
            print("   (Character Added)")

    def disconnect(self):
        print("\nDisconnecting IMU...")
        if self.device:
            try:
                libmetawear.mbl_mw_acc_stop(self.device.board)
                libmetawear.mbl_mw_gyro_bmi160_stop(self.device.board)
                self.device.disconnect()
            except:
                pass


if __name__ == "__main__":
    mac = DEVICE_MAC
    if len(sys.argv) > 1:
        mac = sys.argv[1]

    app = ImAiRealTimeApp(mac)
    try:
        app.connect()
        app.start_stream()
    except KeyboardInterrupt:
        pass
    finally:
        app.disconnect()
