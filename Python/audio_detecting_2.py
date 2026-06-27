# audio_detecting_2.py
import sounddevice as sd
import numpy as np
import librosa
import time

class SirenMatcher:
    def __init__(self, reference_path='siren_ref.wav', sr=22050, chunk_duration=3.0, threshold=0.35):
        """
        Compare live audio chunks to a reference siren sample using cross-correlation.
        """
        self.sr = sr
        self.chunk = chunk_duration
        self.threshold = threshold
        self.reference, _ = librosa.load(reference_path, sr=self.sr)
        self.reference = self.reference / np.max(np.abs(self.reference) + 1e-9)

        sd.default.samplerate = self.sr
        sd.default.channels = 1

        print(f"[Matcher] Loaded reference '{reference_path}' (len={len(self.reference)} samples).")

    def record_chunk(self):
        """Record a small audio chunk from mic."""
        data = sd.rec(int(self.chunk * self.sr), samplerate=self.sr, channels=1, dtype='float32')
        sd.wait()
        return data.flatten()

    def similarity(self, y):
        """Compute normalized cross-correlation similarity between mic and reference."""
        if y is None or len(y) < 1024:
            return 0.0
        y = y / (np.max(np.abs(y)) + 1e-9)
        ref = self.reference
        if len(y) < len(ref):
            ref = ref[:len(y)]
        else:
            y = y[:len(ref)]
        corr = np.correlate(y, ref, mode='valid')[0]
        sim = corr / (np.linalg.norm(y) * np.linalg.norm(ref) + 1e-9)
        return sim

    def is_siren(self, y, debug=False):
        score = self.similarity(y)
        if debug:
            print(f"[Matcher] Similarity = {score:.3f}")
        return score >= self.threshold


if __name__ == "__main__":
    # Run standalone test
    detector = SirenMatcher(reference_path='siren_ref.wav', threshold=0.3)
    print("Listening... Press Ctrl+C to stop.")
    try:
        while True:
            y = detector.record_chunk()
            if detector.is_siren(y, debug=True):
                print("[ALERT] Siren detected by matching!")
            else:
                print("No siren.")
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("Stopped.")
