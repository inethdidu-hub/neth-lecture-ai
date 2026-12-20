"""
speaker_filter.py — True Deep-Learning Neural Speaker Verification Engine
Powered by WeSpeaker VoxCeleb ResNet34-LM (256-dim ONNX, 0.72% EER / 99.28% VoxCeleb accuracy!)

Pipeline:
1. Exact Kaldi 80-dim Log-Mel Fbank (16kHz, 25ms frame, 10ms hop, preemph=0.97,
   Povey window, 20Hz-7600Hz Mel filterbank, log energy, Cepstral Mean Normalization)
2. ONNXRuntime inference through WeSpeaker ResNet34-LM -> 256-dim speaker embedding
3. L2 normalization + Cosine Similarity:
   - Same speaker (Ineth vs Ineth): typically 0.60 - 0.90 (60% - 90%)
   - Different male speaker (Ineth vs Barack Obama): typically 0.00 - 0.30 (0% - 30%)
   - Calibrated Default Threshold: 0.45 (45%)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from dsp_engine import TARGET_SR

ROOT_DIR = Path(__file__).resolve().parent
ONNX_PATH = ROOT_DIR / "models_cache" / "voxceleb_resnet34_LM.onnx"
ENGINE_TAG = "wespeaker-resnet34-256"
DEFAULT_THRESHOLD = 0.45

_ort_session = None
_mel_fb_cache: Optional[np.ndarray] = None


def get_neural_status() -> Dict:
    return {
        "engine": ENGINE_TAG,
        "model": "Wespeaker/wespeaker-voxceleb-resnet34-LM (ONNX 25.3MB)",
        "loaded": _ort_session is not None,
        "ready": ONNX_PATH.exists(),
        "default_threshold": DEFAULT_THRESHOLD,
    }


def _get_session():
    global _ort_session
    if _ort_session is not None:
        return _ort_session
    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"Speaker verification ONNX model missing: {ONNX_PATH}")

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _ort_session = ort.InferenceSession(str(ONNX_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    return _ort_session


def _kaldi_mel_filterbank(
    sr: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    low_freq: float = 20.0,
    high_freq: float = 7600.0,
) -> np.ndarray:
    """Exact Kaldi-compatible 80-bin triangular Mel filterbank (natural log Mel scale)."""
    global _mel_fb_cache
    if _mel_fb_cache is not None:
        return _mel_fb_cache

    def hz_to_mel(hz):
        return 1127.0 * np.log(1.0 + hz / 700.0)

    nyq = 0.5 * sr
    high = high_freq if high_freq > 0 else nyq + high_freq
    fft_bin_width = sr / n_fft

    mel_low = hz_to_mel(low_freq)
    mel_high = hz_to_mel(high)
    mel_delta = (mel_high - mel_low) / (n_mels + 1)

    bins = np.arange(n_fft // 2 + 1, dtype=np.float32)
    bin_mels = hz_to_mel(bins * fft_bin_width)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        left_mel = mel_low + m * mel_delta
        center_mel = mel_low + (m + 1) * mel_delta
        right_mel = mel_low + (m + 2) * mel_delta

        up_slope = (bin_mels - left_mel) / (center_mel - left_mel + 1e-12)
        down_slope = (right_mel - bin_mels) / (right_mel - center_mel + 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up_slope, down_slope))

    _mel_fb_cache = fb
    return fb


def compute_kaldi_fbank(audio: np.ndarray, sr: int = TARGET_SR) -> Optional[np.ndarray]:
    """
    Compute Kaldi-compatible 80-dim Log-Mel Fbank with utterance-level CMN.
    Matches WeSpeaker training preprocessing:
      - Scale float [-1, 1] -> int16 range (x * 32768.0)
      - 25ms frame (400 samples), 10ms hop (160 samples)
      - DC removal per frame + Pre-emphasis 0.97 + Povey window (Hann^0.85)
      - 512-pt RFFT power spectrum -> 80 Mel bins -> natural log -> CMN
    """
    frame_len = int(0.025 * sr)  # 400
    hop_len = int(0.010 * sr)    # 160
    n_fft = 512

    if audio is None or len(audio) < frame_len + hop_len * 4:
        return None

    # Kaldi expects waveform in 16-bit PCM amplitude scale
    sig = (audio.astype(np.float32)) * 32768.0
    num_frames = 1 + (len(sig) - frame_len) // hop_len
    if num_frames < 8:
        return None

    # Strided frame extraction: (num_frames, 400)
    idx = np.arange(frame_len)[None, :] + (np.arange(num_frames) * hop_len)[:, None]
    frames = sig[idx].astype(np.float32)

    # Remove DC offset per frame (Kaldi default remove_dc_offset=True)
    frames -= np.mean(frames, axis=1, keepdims=True)

    # Pre-emphasis (0.97)
    frames_pe = np.empty_like(frames)
    frames_pe[:, 0] = frames[:, 0] * (1.0 - 0.97)
    frames_pe[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]

    # Povey window (Kaldi default: Hann(N)^0.85)
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(frame_len, dtype=np.float32) / (frame_len - 1))
    povey = np.power(hann, 0.85).astype(np.float32)
    frames_win = frames_pe * povey[None, :]

    # 512-pt RFFT power spectrum
    spec = np.fft.rfft(frames_win, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

    # 80-bin Mel filterbank + natural log
    fb = _kaldi_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=80, low_freq=20.0, high_freq=7600.0)
    mel_energies = np.matmul(power, fb.T)
    mel_energies = np.maximum(mel_energies, np.finfo(np.float32).eps)
    log_fbank = np.log(mel_energies).astype(np.float32)

    # Utterance-level Cepstral Mean Normalization (CMN — critical for WeSpeaker!)
    log_fbank = log_fbank - np.mean(log_fbank, axis=0, keepdims=True)
    return log_fbank


def extract_voiceprint(audio: np.ndarray, sr: int = TARGET_SR) -> Optional[np.ndarray]:
    """
    Extract an L2-normalized 256-dim Neural WeSpeaker ResNet34-LM speaker embedding.
    Returns None if clip is too short (< 0.45s) or silent.
    """
    if audio is None or len(audio) < int(0.45 * sr):
        return None
    if float(np.sqrt(np.mean(audio ** 2))) < 1e-4:
        return None

    # Cap to 15s max for fast inference (~25ms)
    clip = audio[: int(15.0 * sr)].astype(np.float32)
    feats = compute_kaldi_fbank(clip, sr)
    if feats is None:
        return None

    sess = _get_session()
    embs = sess.run(["embs"], {"feats": feats[None, :, :]})[0]  # (1, 256)
    vec = embs[0].astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8 or not np.isfinite(norm):
        return None
    return vec / norm


def voiceprint_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Return cosine similarity clipped to [0.0, 1.0] between two 256-d neural embeddings."""
    sim = float(np.dot(vec_a, vec_b))
    return round(float(np.clip(sim, 0.0, 1.0)), 4)


class LecturerVoiceStore:
    """
    Multi-user isolated store for 256-dim WeSpeaker ResNet34-LM lecturer voiceprints.
    Each user gets their own directory profiles/<user_id>/, and scoring is 100% stateless
    per request so concurrent users never overwrite each other's locked lecturer!
    """

    def __init__(self, profiles_dir: Path):
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _slug(name: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
        return s[:48] or "lecturer"

    def _user_dir(self, user_id: str) -> Path:
        d = self.profiles_dir / self._slug(user_id or "default")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def enroll(self, user_id: str, name: str, audio: np.ndarray, sr: int = TARGET_SR) -> Dict:
        vec = extract_voiceprint(audio, sr)
        if vec is None:
            raise ValueError("Voice sample is too short or silent. Please record 3–8 seconds of clear speech.")
        slug = self._slug(name)
        payload = {
            "id": slug,
            "name": name.strip() or "Lecturer",
            "engine": ENGINE_TAG,
            "dim": int(len(vec)),
            "duration_sec": round(len(audio) / sr, 2),
            "vector": vec.tolist(),
        }
        (self._user_dir(user_id) / f"{slug}.json").write_text(json.dumps(payload), encoding="utf-8")
        return {"id": slug, "name": payload["name"], "duration_sec": payload["duration_sec"], "engine": ENGINE_TAG}

    def list_profiles(self, user_id: str) -> List[Dict]:
        items = []
        for p in sorted(self._user_dir(user_id).glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if data.get("engine") != ENGINE_TAG or len(data.get("vector", [])) != 256:
                    continue
                items.append(
                    {
                        "id": data.get("id", p.stem),
                        "name": data.get("name", p.stem),
                        "duration_sec": data.get("duration_sec", 0),
                        "engine": ENGINE_TAG,
                    }
                )
            except Exception:
                continue
        return items

    def get_profile(self, user_id: str, profile_id: Optional[str]) -> Optional[Dict]:
        if not profile_id:
            return None
        path = self._user_dir(user_id) / f"{self._slug(profile_id)}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("engine") != ENGINE_TAG or len(data.get("vector", [])) != 256:
            return None
        return {
            "id": data["id"],
            "name": data["name"],
            "duration_sec": data.get("duration_sec", 0),
            "vector": np.array(data["vector"], dtype=np.float32),
        }

    def delete_profile(self, user_id: str, profile_id: str) -> None:
        slug = self._slug(profile_id)
        path = self._user_dir(user_id) / f"{slug}.json"
        if path.exists():
            path.unlink()

    @staticmethod
    def score_segment_with_vec(
        audio: np.ndarray,
        start_sec: float,
        end_sec: float,
        ref_vec: Optional[np.ndarray],
        sr: int = TARGET_SR,
    ) -> Optional[float]:
        if ref_vec is None:
            return None
        s = max(0, int(start_sec * sr))
        e = min(len(audio), int(end_sec * sr))
        if e - s < int(1.0 * sr):
            mid = (s + e) // 2
            s = max(0, mid - int(0.55 * sr))
            e = min(len(audio), mid + int(0.55 * sr))
        seg_vec = extract_voiceprint(audio[s:e], sr)
        if seg_vec is None:
            return None
        return voiceprint_similarity(seg_vec, ref_vec)
