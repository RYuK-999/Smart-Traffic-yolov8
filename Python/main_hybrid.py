# main_hybrid.py
# Strict hybrid: visual (best.pt) + audio siren (heuristic) -> Arduino serial preemption

import threading
import time
import sys
import cv2
import serial
import sounddevice as sd  # <- force the correct mic device

from visual_detector import VisualDetector          # detect_ambulance(frame)
from audio_siren_detector import SirenDetector      # your working audio detector

# ====== SERIAL / LED CONFIG ======
SERIAL_PORT = "COM7" if sys.platform.startswith("win") else "/dev/ttyACM0"
BAUD_RATE = 115200
AMB_LED_INDEX = 0        # which road LED to hold GREEN (remember: LED OFF = green in your Arduino)

# ====== HYBRID TIMING ======
MIN_HOLD_SEC  = 2.5      # keep preempt ON at least this long once engaged
RELEASE_GRACE = 1.0      # after min hold, require this much time with no BOTH detections to release

class SerialController:
    def __init__(self, port, baud):
        self.port = port
        self.baud = baud
        self.ser = None

    def ensure_open(self):
        if self.ser and self.ser.is_open:
            return True
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0.5)
            print(f"[Serial] Connected to {self.port} @ {self.baud}")
            time.sleep(2)  # allow Uno reset
            return True
        except Exception as e:
            print(f"[Serial] Could not open {self.port}: {e}")
            return False

    def send(self, msg):
        if not self.ensure_open():
            return False
        try:
            self.ser.write((msg.strip() + "\n").encode("utf-8"))
            return True
        except Exception as e:
            print("[Serial] Write failed:", e)
            return False

class HybridSystem:
    def __init__(
        self,
        model_path='best.pt',
        visual_conf=0.4,
        target_names=('ambulance',),
        vehicle_timeout=2.0,
        siren_timeout=2.0,   # will be auto-bumped to >= chunk+0.6 below
        camera_index=0
    ):
        # ---- Visual detector with your tuned filters ----
        self.vd = VisualDetector(
            model_path=model_path,
            conf_threshold=visual_conf,
            target_names=list(target_names),
            min_edge_density=0.03,
            max_white_ratio=0.6,
            need_consecutive=3
        )

        # ---- Audio detector: EXACTLY your working params ----
        self.ad = SirenDetector(
            sr=22050,
            chunk_duration=3.0,
            band=(300, 2500),
            energy_factor=1.6,
            flatness_max=0.70,
            mod_peak_min=1.7,     # you had 1.7 in the good test
            need_consecutive=1
        )
        # Force mic device index (from your list: 13)
        sd.default.device = (None, 13)
        # Calibrate ambient
        self.ad.calibrate_ambient(seconds=2.5)

        # ---- Recent detection timestamps ----
        self.last_ambulance_time = 0.0
        self.last_siren_time = 0.0

        # ---- Settings ----
        self.lock = threading.Lock()
        self.running = True
        self.vehicle_timeout = vehicle_timeout
        # Make siren timeout >= audio chunk + small margin
        self.siren_timeout = max(siren_timeout, self.ad.chunk + 0.6)
        self.camera_index = camera_index

        # ---- Preempt state ----
        self.serial = SerialController(SERIAL_PORT, BAUD_RATE)
        self.preempt_active = False
        self.preempt_engaged_at = 0.0
        self.last_both_true_time = 0.0

    # -------- video thread --------
    def video_loop(self):
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("ERROR: Could not open webcam.")
            self.running = False
            return
        print("Video loop started. Press 'q' to quit.")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            try:
                found, dets, results = self.vd.detect_ambulance(frame)
            except Exception as e:
                print("Visual detection error:", e)
                found, dets, results = False, [], None

            if found:
                with self.lock:
                    self.last_ambulance_time = time.time()

            # overlay status
            with self.lock:
                now = time.time()
                ambulance_recent = (now - self.last_ambulance_time) <= self.vehicle_timeout
                siren_recent     = (now - self.last_siren_time)     <= self.siren_timeout

            annotated = results.plot() if results is not None and hasattr(results, 'plot') else frame
            cv2.putText(annotated, f"Ambulance: {'YES' if ambulance_recent else 'NO'}",
                        (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0,255,0) if ambulance_recent else (0,0,255), 2)
            cv2.putText(annotated, f"Siren: {'YES' if siren_recent else 'NO'}",
                        (10,65), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0,255,0) if siren_recent else (0,0,255), 2)

            cv2.imshow("Hybrid (strict)", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break

        cap.release()
        cv2.destroyAllWindows()

    # -------- audio thread --------
    def audio_loop(self):
        print("Audio loop started.")
        while self.running:
            try:
                y = self.ad.record_chunk()              # ~3.0s blocking read
                siren = self.ad.is_siren(y, debug=False)
            except Exception as e:
                print("Audio error:", e)
                siren = False

            if siren:
                with self.lock:
                    self.last_siren_time = time.time()
            # no extra sleep needed

    # -------- monitor thread (with MIN_HOLD + GRACE) --------
    def monitor_loop(self):
        print("Monitor loop with MIN_HOLD + GRACE started.")
        while self.running:
            with self.lock:
                now = time.time()
                ambulance_recent = (now - self.last_ambulance_time) <= self.vehicle_timeout
                siren_recent     = (now - self.last_siren_time)     <= self.siren_timeout
                both_true = ambulance_recent and siren_recent

            # Engage as soon as BOTH are true
            if both_true and not self.preempt_active:
                print("\n>>> AMBULANCE DETECTED — PREEMPT ON\n")
                ok = self.serial.send(f"P {AMB_LED_INDEX}")
                if not ok:
                    print("WARN: Could not send 'P' to Arduino.")
                self.preempt_active = True
                self.preempt_engaged_at = now
                self.last_both_true_time = now

            # While ON:
            if self.preempt_active:
                if both_true:
                    # keep refreshing last time we saw BOTH
                    self.last_both_true_time = now
                else:
                    held_for   = now - self.preempt_engaged_at
                    absent_for = now - self.last_both_true_time
                    # only release after min hold AND grace with no BOTH
                    if held_for >= MIN_HOLD_SEC and absent_for >= RELEASE_GRACE:
                        print("\n>>> Ambulance cleared — PREEMPT OFF (resume)\n")
                        ok = self.serial.send("R")
                        if not ok:
                            print("WARN: Could not send 'R' to Arduino.")
                        self.preempt_active = False

            time.sleep(0.05)

    def start(self):
        threads = [
            threading.Thread(target=self.video_loop,   daemon=True),
            threading.Thread(target=self.audio_loop,   daemon=True),
            threading.Thread(target=self.monitor_loop, daemon=True),
        ]
        for t in threads:
            t.start()

        try:
            while self.running:
                time.sleep(0.5)
        except KeyboardInterrupt:
            self.running = False
            print("Stopping...")
            # Best-effort release
            try:
                self.serial.send("R")
            except Exception:
                pass

if __name__ == "__main__":
    hs = HybridSystem(
        model_path='best.pt',
        visual_conf=0.4,
        target_names=('ambulance',),
        vehicle_timeout=2.0,
        siren_timeout=2.0,   # will be automatically bumped to >= 3.6s inside __init__
        camera_index=0
    )
    hs.start()
