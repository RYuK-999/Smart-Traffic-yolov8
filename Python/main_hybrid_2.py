# main_hybrid_2.py
import threading
import time
import cv2
import serial
import sys
from visual_detector import VisualDetector
from audio_detecting_2 import SirenMatcher  # 👈 new import

SERIAL_PORT = "COM7" if sys.platform.startswith("win") else "/dev/ttyACM0"
BAUD_RATE = 115200
AMB_LED_INDEX = 0
RELEASE_GRACE = 2.0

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
            print(f"[Serial] Connected to {self.port}")
            time.sleep(2)
            return True
        except Exception as e:
            print(f"[Serial] Could not open {self.port}: {e}")
            return False
    def send(self, msg):
        if not self.ensure_open():
            return False
        try:
            self.ser.write((msg.strip() + "\n").encode())
            return True
        except Exception as e:
            print("[Serial] Write failed:", e)
            return False

class HybridSystem:
    def __init__(self):
        self.vd = VisualDetector(
            model_path='best.pt',
            conf_threshold=0.4,
            target_names=['ambulance'],
            min_edge_density=0.03,
            max_white_ratio=0.6,
            need_consecutive=3
        )
        self.ad = SirenMatcher(reference_path='siren_ref.wav', threshold=0.3)

        self.last_ambulance_time = 0.0
        self.last_siren_time = 0.0
        self.lock = threading.Lock()
        self.running = True
        self.vehicle_timeout = 2.0
        self.siren_timeout = 2.0
        self.serial = SerialController(SERIAL_PORT, BAUD_RATE)
        self.preempt_active = False
        self.last_both_true_time = 0.0

    def video_loop(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Cannot open camera.")
            self.running = False
            return
        while self.running:
            ret, frame = cap.read()
            if not ret:
                break
            found, dets, results = self.vd.detect_ambulance(frame)
            if found:
                with self.lock:
                    self.last_ambulance_time = time.time()
            with self.lock:
                now = time.time()
                ambulance_recent = (now - self.last_ambulance_time) <= self.vehicle_timeout
                siren_recent = (now - self.last_siren_time) <= self.siren_timeout
            annotated = results.plot() if hasattr(results, 'plot') else frame
            cv2.putText(annotated, f"Ambulance: {'YES' if ambulance_recent else 'NO'}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0,255,0) if ambulance_recent else (0,0,255), 2)
            cv2.putText(annotated, f"Siren: {'YES' if siren_recent else 'NO'}",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0,255,0) if siren_recent else (0,0,255), 2)
            cv2.imshow("Hybrid-2 (Audio Match)", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break
        cap.release()
        cv2.destroyAllWindows()

    def audio_loop(self):
        while self.running:
            y = self.ad.record_chunk()
            siren = self.ad.is_siren(y)
            if siren:
                with self.lock:
                    self.last_siren_time = time.time()
            time.sleep(0.05)

    def monitor_loop(self):
        while self.running:
            with self.lock:
                now = time.time()
                ambulance_recent = (now - self.last_ambulance_time) <= self.vehicle_timeout
                siren_recent = (now - self.last_siren_time) <= self.siren_timeout
                both_true = ambulance_recent and siren_recent
            if both_true and not self.preempt_active:
                print("\n>>> AMBULANCE DETECTED (match) — PREEMPT ON\n")
                self.serial.send(f"P {AMB_LED_INDEX}")
                self.preempt_active = True
                self.last_both_true_time = now
            if both_true:
                self.last_both_true_time = now
            if self.preempt_active and (now - self.last_both_true_time >= RELEASE_GRACE):
                print("\n>>> Ambulance cleared — PREEMPT OFF\n")
                self.serial.send("R")
                self.preempt_active = False
            time.sleep(0.1)

    def start(self):
        threads = [
            threading.Thread(target=self.video_loop, daemon=True),
            threading.Thread(target=self.audio_loop, daemon=True),
            threading.Thread(target=self.monitor_loop, daemon=True)
        ]
        for t in threads:
            t.start()
        try:
            while self.running:
                time.sleep(0.5)
        except KeyboardInterrupt:
            self.running = False

if __name__ == "__main__":
    hs = HybridSystem()
    hs.start()
