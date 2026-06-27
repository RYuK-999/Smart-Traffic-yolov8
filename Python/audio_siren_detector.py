# audio_siren_detector.py
import sounddevice as sd
import numpy as np
import librosa
import time
from scipy.signal import butter, lfilter

class SirenDetector:
    def __init__(
        self,
        sr=22050,
        chunk_duration=3.0,
        band=(300, 2500),          # tighter siren band
        energy_factor=1.6,         # how many x above ambient to accept
        flatness_max=0.70,          # sirens are more tonal -> lower flatness
        mod_band=(0.5, 3.0),       # modulation frequency range (Hz)
        mod_peak_min=1.7,          # modulation SNR (peak/median) threshold
        need_consecutive=1         # consecutive chunks to confirm
    ):
        """
        Robust siren detector:
        - Band-pass 500..1800 Hz
        - Dynamic energy threshold from ambient calibration
        - Require tonal spectral flatness and a strong modulation peak at 0.5–3 Hz
        - Require N consecutive positives
        """
        self.sr = sr
        self.chunk = chunk_duration
        self.band = band
        self.energy_factor = energy_factor
        self.flatness_max = flatness_max
        self.mod_band = mod_band
        self.mod_peak_min = mod_peak_min
        self.need_consecutive = need_consecutive

        self._pos_streak = 0
        self._baseline_energy = None

        sd.default.samplerate = self.sr
        sd.default.channels = 1
        sd.default.device = (None, 13)

        # prepare band-pass filter
        nyq = 0.5 * self.sr
        low = self.band[0] / nyq
        high = self.band[1] / nyq
        self.b_bp, self.a_bp = butter(4, [low, high], btype='band')

    # ----------- I/O -----------
    def record_chunk(self):
        data = sd.rec(int(self.chunk * self.sr), samplerate=self.sr, channels=1, dtype='float32')
        sd.wait()
        return data.flatten()

    def load_wav(self, path):
        y, _ = librosa.load(path, sr=self.sr)
        return y

    # ----------- Helpers -----------
    def _bandpass(self, y):
        if len(y) < 8:
            return y
        return lfilter(self.b_bp, self.a_bp, y)

    def _rms(self, y):
        return float(np.sqrt(np.mean(np.square(y)) + 1e-12))

    def _spectral_flatness(self, y):
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) + 1e-12
        # average flatness across frames
        flat = librosa.feature.spectral_flatness(S=S).mean()
        return float(flat)

    def _modulation_peak_snr(self, envelope, hop_length=512):
        """
        Find modulation peak SNR in 0.5–3 Hz of the amplitude envelope.
        """
        # detrend envelope
        env = envelope - np.mean(envelope)
        if len(env) < 8:
            return 0.0

        # convert envelope frames to time spacing
        env_sr = self.sr / hop_length  # frames per second for the envelope
        # FFT
        spec = np.abs(np.fft.rfft(env))
        freqs = np.fft.rfftfreq(len(env), d=1.0/env_sr)

        # focus on modulation band
        m = (freqs >= self.mod_band[0]) & (freqs <= self.mod_band[1])
        if not np.any(m):
            return 0.0

        band_spec = spec[m]
        if len(band_spec) < 3:
            return 0.0

        peak = np.max(band_spec)
        median = np.median(band_spec) + 1e-9
        snr = float(peak / median)
        return snr

    def _energy_envelope(self, y):
        # STFT in band-limited signal, then mean magnitude per frame as envelope
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        env = S.mean(axis=0)  # simple energy envelope
        return env

    # ----------- Calibration -----------
    def calibrate_ambient(self, seconds=2.0, verbose=True):
        """
        Listen to ambient for a short time to set baseline energy dynamically.
        Call this once at start in your main script.
        """
        if verbose:
            print(f"[Siren] Calibrating ambient noise for {seconds:.1f}s...")
        samples = sd.rec(int(seconds * self.sr), samplerate=self.sr, channels=1, dtype='float32')
        sd.wait()
        y = samples.flatten()
        y = self._bandpass(y)
        self._baseline_energy = self._rms(y)
        if verbose:
            print(f"[Siren] Ambient RMS (band {self.band[0]}–{self.band[1]} Hz): {self._baseline_energy:.6f}")

    # ----------- Decision -----------
    def is_siren_once(self, y, debug=False):
        """
        Process a single chunk and return True/False WITHOUT streak logic.
        """
        if y is None or len(y) < 1024:
            return False

        # band-limit
        yb = self._bandpass(y)

        # energy gate (dynamic)
        rms = self._rms(yb)
        baseline = self._baseline_energy if self._baseline_energy is not None else 0.0005
        energy_ok = rms >= (baseline * self.energy_factor)

        # tonal / flatness gate
        flat = self._spectral_flatness(yb)
        flat_ok = flat <= self.flatness_max

        # modulation gate
        env = self._energy_envelope(yb)
        mod_snr = self._modulation_peak_snr(env, hop_length=512)
        mod_ok = mod_snr >= self.mod_peak_min

        if debug:
            print(f"[Siren] rms={rms:.6f} (>= {baseline*self.energy_factor:.6f}? {energy_ok})  "
                  f"flat={flat:.3f} (<= {self.flatness_max}? {flat_ok})  "
                  f"mod_snr={mod_snr:.2f} (>= {self.mod_peak_min}? {mod_ok})")

        return energy_ok and flat_ok and mod_ok

    def is_siren(self, y, debug=False):
        """
        Debounced decision: require N consecutive positives.
        """
        positive = self.is_siren_once(y, debug=debug)
        if positive:
            self._pos_streak += 1
        else:
            self._pos_streak = 0
        return self._pos_streak >= self.need_consecutive


if __name__ == "__main__":
    detector = SirenDetector()
    detector.calibrate_ambient(seconds=2.5)  # IMPORTANT: run once at start

    print("Listening... Press Ctrl+C to stop.")
    try:
        while True:
            y = detector.record_chunk()
            # debug=True shows live thresholds so you can tune if needed
            if detector.is_siren(y, debug=True):
                print("[ALERT] Siren detected!")
            else:
                print("No siren.")
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("Stopped.")
