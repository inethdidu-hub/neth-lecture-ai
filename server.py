r"""
server.py — NETH.Lecture AI Multi-User Application Server (v3.0)

Features:
- Multi-User Accounts (Register / Login / Instant Guest Workspace) via SQLite (database.py)
- 100% Isolated Per-User Lecturer Voiceprints (stateless per-request profile_id scoring)
- Persistent Saved Lectures Library (Save, Custom Rename Title/Course, Edit, Search, Delete)
- Zero-Wait 8s Live Streaming + Sentence-Boundary Speaker Splitting + RTX 2050 Whisper + Offline AI
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import gc
import os
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models_cache"
PROFILES_DIR = ROOT_DIR / "profiles"
JOBS_DIR = ROOT_DIR / "tmp" / "jobs"
STATIC_DIR = ROOT_DIR / "static"
DB_PATH = ROOT_DIR / "neth_lecture.db"
LOCAL_LLM_DIR = Path(r"D:\Machine Learning\neth_AI\checkpoints\neth_pro_local")

for d in (MODELS_DIR, PROFILES_DIR, JOBS_DIR, STATIC_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Keep ALL Hugging Face / Whisper / temp caches strictly on D: drive
os.environ["HF_HOME"] = str(MODELS_DIR)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TEMP"] = str(ROOT_DIR / "tmp")
os.environ["TMP"] = str(ROOT_DIR / "tmp")

# Expose PyTorch's bundled CUDA 12.4 cuBLAS/cuDNN DLLs to CTranslate2 on Windows
_torch_lib = Path(r"D:\Machine Learning\neth_AI\venv\Lib\site-packages\torch\lib")
if _torch_lib.is_dir():
    os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")
    try:
        os.add_dll_directory(str(_torch_lib))
    except Exception:
        pass

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from database import LectureDatabase
from dsp_engine import TARGET_SR, clean_lecture_audio, compute_visual_analytics, load_audio_mono_16k, save_wav_bytes
from speaker_filter import DEFAULT_THRESHOLD, LecturerVoiceStore, _get_session, get_neural_status

db = LectureDatabase(DB_PATH)
voice_store = LecturerVoiceStore(PROFILES_DIR)
whisper_models: Dict[str, object] = {}
whisper_device_info: Dict[str, str] = {"device": "auto", "compute_type": "auto", "active_model": "distil-large-v3"}
jobs_store: Dict[str, Dict] = {}
stream_sessions: Dict[str, Dict] = {}

_local_llm = {"loaded": False, "model": None, "tokenizer": None, "device": "cpu"}


def _is_distil_large_ready() -> bool:
    mb = MODELS_DIR / "faster-distil-whisper-large-v3" / "model.bin"
    return mb.exists() and mb.stat().st_size >= 1_450_000_000


def _is_small_ready() -> bool:
    sb = MODELS_DIR / "faster-whisper-small.en" / "model.bin"
    return sb.exists() and sb.stat().st_size >= 450_000_000


def _free_local_llm_vram() -> None:
    """Release local 1.5B LLM from RTX 2050 4GB VRAM before loading large Whisper models."""
    if _local_llm["loaded"]:
        _local_llm["model"] = None
        _local_llm["tokenizer"] = None
        _local_llm["loaded"] = False
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _free_whisper_vram() -> None:
    """Release Whisper from RTX 2050 4GB VRAM before running local 1.5B LLM polish/notes."""
    if whisper_models:
        whisper_models.clear()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _default_whisper_size() -> str:
    if _is_distil_large_ready():
        return "distil-large-v3"
    if _is_small_ready():
        return "small.en"
    return "base.en"


def get_whisper_model(model_size: str = "distil-large-v3"):
    valid = ("tiny.en", "base.en", "small.en", "distil-large-v3")
    size = model_size if model_size in valid else _default_whisper_size()
    if size == "distil-large-v3" and not _is_distil_large_ready():
        size = "small.en" if _is_small_ready() else "base.en"
    elif size == "small.en" and not _is_small_ready():
        size = "base.en"

    if size in whisper_models:
        whisper_device_info["active_model"] = size
        return whisper_models[size]

    # Keep only 1 Whisper model in 4GB VRAM at a time and clear local LLM if loaded
    _free_local_llm_vram()
    if whisper_models:
        _free_whisper_vram()

    from faster_whisper import WhisperModel

    if size == "distil-large-v3":
        local_dir = MODELS_DIR / "faster-distil-whisper-large-v3"
        min_bytes = 1_450_000_000
    else:
        local_dir = MODELS_DIR / f"faster-whisper-{size}"
        min_bytes = 450_000_000 if size == "small.en" else 50_000_000

    model_bin = local_dir / "model.bin"
    model_src = str(local_dir) if (model_bin.exists() and model_bin.stat().st_size >= min_bytes) else size

    try:
        import torch

        if torch.cuda.is_available():
            m = WhisperModel(
                model_src,
                device="cuda",
                compute_type="int8_float16",
                download_root=str(MODELS_DIR),
            )
            whisper_models[size] = m
            whisper_device_info.update(
                {
                    "device": f"CUDA ({torch.cuda.get_device_name(0)})",
                    "compute_type": "int8_float16",
                    "active_model": size,
                }
            )
            return m
    except Exception as cuda_err:
        print(f"[Whisper] CUDA init note ({cuda_err}); falling back to fast CPU int8.")

    m = WhisperModel(model_src, device="cpu", compute_type="int8", download_root=str(MODELS_DIR))
    whisper_models[size] = m
    whisper_device_info.update({"device": "CPU (int8)", "compute_type": "int8", "active_model": size})
    return m


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        t0 = time.perf_counter()
        default_size = _default_whisper_size()
        get_whisper_model(default_size)
        _get_session()
        print(
            f"[Startup] Pre-warmed Whisper {default_size} ({whisper_device_info['device']}) "
            f"+ WeSpeaker ONNX in {time.perf_counter()-t0:.2f}s"
        )
    except Exception as e:
        print(f"[Startup] Warm-up note: {e}")
    yield


app = FastAPI(title="NETH.Lecture AI — Multi-User Campus Lecture Studio", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ============================================================
# MULTI-USER AUTH DEPENDENCY
# ============================================================


def _extract_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()


def require_user(authorization: Optional[str] = Header(default=None)) -> Dict:
    token = _extract_token(authorization)
    user = db.get_user_by_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Please sign in or start a Guest session first.")
    return user


def optional_user(authorization: Optional[str] = Header(default=None)) -> Optional[Dict]:
    return db.get_user_by_token(_extract_token(authorization))


def _ensure_local_llm():
    if _local_llm["loaded"]:
        return _local_llm["model"], _local_llm["tokenizer"], _local_llm["device"]
    if not LOCAL_LLM_DIR.exists():
        raise HTTPException(status_code=404, detail="Local offline AI brain not found on D: drive.")

    # Free Whisper VRAM first so 1.5B float16 fits comfortably inside RTX 2050 4GB VRAM!
    _free_whisper_vram()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(str(LOCAL_LLM_DIR), local_files_only=True)
    mod = AutoModelForCausalLM.from_pretrained(
        str(LOCAL_LLM_DIR),
        local_files_only=True,
        torch_dtype=dtype,
    ).to(dev)
    mod.eval()
    _local_llm.update({"loaded": True, "model": mod, "tokenizer": tok, "device": dev})
    return mod, tok, dev


def _fmt_ts(sec: float) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _split_into_sentences(seg) -> List[Dict]:
    words = getattr(seg, "words", None)
    if not words:
        txt = (seg.text or "").strip()
        return [{"start": float(seg.start), "end": float(seg.end), "text": txt}] if txt else []

    out = []
    cur_words = []
    cur_start = None
    prev_end = None

    for w in words:
        wt = (w.word or "").strip()
        if not wt:
            continue
        # Only split on a genuine long pause (>= 0.85s) so natural mid-sentence thinking pauses stay intact!
        if len(cur_words) >= 3 and prev_end is not None and (float(w.start) - prev_end) >= 0.85:
            out.append({"start": cur_start, "end": prev_end, "text": " ".join(cur_words).strip()})
            cur_words = []
            cur_start = None

        if cur_start is None:
            cur_start = float(w.start)
        cur_words.append(wt)
        prev_end = float(w.end)

        if len(cur_words) >= 4 and wt[-1] in ".?!":
            out.append({"start": cur_start, "end": prev_end, "text": " ".join(cur_words).strip()})
            cur_words = []
            cur_start = None

    if cur_words:
        out.append({"start": cur_start, "end": prev_end, "text": " ".join(cur_words).strip()})
    return out


def _norm_dedup(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum() or c == " ").strip()


def _transcribe_and_score(
    clean_audio: np.ndarray,
    sr: int,
    model_size: str,
    subject_keywords: str,
    profile_obj: Optional[Dict],
    sir_threshold: float,
    offset_sec: float = 0.0,
    start_seg_id: int = 0,
) -> List[Dict]:
    """Stateless per-request Whisper GPU transcription (beam_size=5, zero prompt poisoning) + WeSpeaker scoring."""
    model = get_whisper_model(model_size)

    # IMPORTANT: Never stuff unrelated jargon (e.g. MOSFET/Kirchhoff) into initial_prompt —
    # that biases Whisper into hallucinating jargon! Only prime with user-supplied keywords.
    prompt_parts = []
    if subject_keywords.strip():
        prompt_parts.append(f"Technical terms: {subject_keywords.strip()}.")
    initial_prompt = " ".join(prompt_parts) if prompt_parts else None

    seg_iter, _ = model.transcribe(
        clean_audio,
        language="en",
        beam_size=5,
        best_of=5,
        temperature=0.0,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"threshold": 0.25, "min_silence_duration_ms": 420, "speech_pad_ms": 280},
        initial_prompt=initial_prompt,
        condition_on_previous_text=False,
        repetition_penalty=1.08,
        no_speech_threshold=0.72,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.25,
    )

    ref_vec = profile_obj["vector"] if profile_obj else None
    audio_dur = len(clean_audio) / float(sr)
    segments: List[Dict] = []
    seg_counter = 0
    prev_norm = ""

    for seg in seg_iter:
        for sub in _split_into_sentences(seg):
            txt = sub["text"].strip()
            if not txt:
                continue
            cur_norm = _norm_dedup(txt)
            if cur_norm and cur_norm == prev_norm:
                continue
            prev_norm = cur_norm

            if ref_vec is not None:
                # Stabilize WeSpeaker ResNet34 embedding on short (<1.6s) spoken fragments
                s_st, s_en = float(sub["start"]), float(sub["end"])
                if (s_en - s_st) < 1.6:
                    mid = 0.5 * (s_st + s_en)
                    s_st = max(0.0, mid - 0.8)
                    s_en = min(audio_dur, mid + 0.8)
                sim = voice_store.score_segment_with_vec(clean_audio, s_st, s_en, ref_vec, sr)
            else:
                sim = None

            is_sir = True if sim is None else (sim >= sir_threshold)
            abs_start = round(sub["start"] + offset_sec, 2)
            abs_end = round(sub["end"] + offset_sec, 2)
            segments.append(
                {
                    "id": start_seg_id + seg_counter,
                    "start": abs_start,
                    "end": abs_end,
                    "timestamp": _fmt_ts(abs_start),
                    "text": txt,
                    "sir_similarity": sim,
                    "is_sir": is_sir,
                }
            )
            seg_counter += 1
    return segments


# ============================================================
# ROUTES: UI & STATUS
# ============================================================


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>NETH.Lecture AI UI not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/status")
def status(user: Optional[Dict] = Depends(optional_user)):
    profiles = voice_store.list_profiles(user["id"]) if user else []
    lectures_count = len(db.list_lectures(user["id"])) if user else 0
    return {
        "ok": True,
        "user": user,
        "whisper": whisper_device_info,
        "speaker_engine": get_neural_status(),
        "offline_ai_available": LOCAL_LLM_DIR.exists(),
        "profiles": profiles,
        "lectures_count": lectures_count,
    }


# ============================================================
# ROUTES: MULTI-USER AUTHENTICATION
# ============================================================


class RegisterReq(BaseModel):
    username: str
    password: str
    display_name: str = ""


class LoginReq(BaseModel):
    username: str
    password: str


@app.post("/api/auth/register")
def auth_register(req: RegisterReq):
    try:
        res = db.register_user(req.username, req.password, req.display_name)
        return {"ok": True, **res}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/auth/login")
def auth_login(req: LoginReq):
    try:
        res = db.login_user(req.username, req.password)
        return {"ok": True, **res}
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e))


@app.post("/api/auth/guest")
def auth_guest():
    return {"ok": True, **db.create_guest()}


@app.get("/api/auth/me")
def auth_me(user: Dict = Depends(require_user)):
    return {
        "ok": True,
        "user": user,
        "profiles": voice_store.list_profiles(user["id"]),
        "lectures": db.list_lectures(user["id"]),
    }


@app.post("/api/auth/logout")
def auth_logout(authorization: Optional[str] = Header(default=None)):
    token = _extract_token(authorization)
    if token:
        db.delete_session(token)
    return {"ok": True}


# ============================================================
# ROUTES: PER-USER VOICEPRINT PROFILES
# ============================================================


@app.post("/api/voice/enroll")
async def enroll_voice(
    name: str = Form("Lecturer (Sir)"),
    file: UploadFile = File(...),
    user: Dict = Depends(require_user),
):
    raw_bytes = await file.read()
    audio, sr = load_audio_mono_16k(raw_bytes)
    clean, analytics = clean_lecture_audio(audio, sr, remove_mains_hum=True, bandpass=True, denoise_strength=0.6)
    profile = voice_store.enroll(user["id"], name, clean, sr)
    return {
        "ok": True,
        "profile": profile,
        "profiles": voice_store.list_profiles(user["id"]),
        "snr_gain_db": analytics["snr_gain_db"],
    }


@app.delete("/api/voice/{profile_id}")
def delete_voice(profile_id: str, user: Dict = Depends(require_user)):
    voice_store.delete_profile(user["id"], profile_id)
    return {"ok": True, "profiles": voice_store.list_profiles(user["id"])}


class EnrollSegmentReq(BaseModel):
    job_id: str
    name: str = "Lecturer (Sir)"
    start_sec: float
    end_sec: float
    threshold: float = DEFAULT_THRESHOLD


@app.post("/api/voice/enroll-segment")
def enroll_from_segment(req: EnrollSegmentReq, user: Dict = Depends(require_user)):
    job = jobs_store.get(req.job_id)
    clean_path = Path(job["clean_path"]) if job else (JOBS_DIR / f"{req.job_id}_clean.wav")
    if job and job.get("user_id") != user["id"]:
        raise HTTPException(status_code=403, detail="Unauthorized access to this audio session.")
    if not clean_path.exists():
        raise HTTPException(status_code=404, detail="Lecture audio session not found.")

    clean, sr = load_audio_mono_16k(clean_path)
    s = max(0, int(req.start_sec * sr))
    e = min(len(clean), int(req.end_sec * sr))
    if e - s < int(1.0 * sr):
        mid = (s + e) // 2
        s = max(0, mid - int(1.5 * sr))
        e = min(len(clean), mid + int(1.5 * sr))

    profile = voice_store.enroll(user["id"], req.name, clean[s:e], sr)
    prof_obj = voice_store.get_profile(user["id"], profile["id"])
    ref_vec = prof_obj["vector"] if prof_obj else None

    updated = []
    if job:
        for seg in job["segments"]:
            sim = voice_store.score_segment_with_vec(clean, seg["start"], seg["end"], ref_vec, sr)
            seg["sir_similarity"] = sim
            seg["is_sir"] = True if sim is None else (sim >= req.threshold)
            updated.append(seg)
        job["segments"] = updated

    return {
        "ok": True,
        "profile": profile,
        "profiles": voice_store.list_profiles(user["id"]),
        "segments": updated,
    }


# ============================================================
# ROUTES: ZERO-WAIT LIVE STREAMING & FILE UPLOAD (CONCURRENT SAFE!)
# ============================================================


@app.post("/api/stream-chunk")
async def stream_chunk(
    file: UploadFile = File(...),
    session_id: str = Form(...),
    offset_sec: float = Form(0.0),
    start_seg_id: int = Form(0),
    model_size: str = Form("distil-large-v3"),
    remove_mains_hum: bool = Form(True),
    bandpass: bool = Form(True),
    denoise_strength: float = Form(0.3),
    subject_keywords: str = Form(""),
    profile_id: str = Form(""),
    sir_threshold: float = Form(DEFAULT_THRESHOLD),
    user: Dict = Depends(require_user),
):
    t0 = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        return {"ok": True, "segments": [], "timing": {"dsp_ms": 0, "asr_sec": 0, "total_sec": 0}}

    raw_audio, sr = load_audio_mono_16k(raw_bytes)
    if len(raw_audio) < int(0.4 * sr):
        return {"ok": True, "segments": [], "timing": {"dsp_ms": 0, "asr_sec": 0, "total_sec": 0}}

    t_dsp0 = time.perf_counter()
    clean_audio, analytics = clean_lecture_audio(
        raw_audio,
        sr=sr,
        remove_mains_hum=remove_mains_hum,
        bandpass=bandpass,
        denoise_strength=denoise_strength,
    )
    dsp_ms = round((time.perf_counter() - t_dsp0) * 1000.0, 1)

    profile_obj = voice_store.get_profile(user["id"], profile_id) if profile_id.strip() else None

    t_asr0 = time.perf_counter()
    segments = _transcribe_and_score(
        clean_audio=clean_audio,
        sr=sr,
        model_size=model_size,
        subject_keywords=subject_keywords,
        profile_obj=profile_obj,
        sir_threshold=sir_threshold,
        offset_sec=offset_sec,
        start_seg_id=start_seg_id,
    )
    asr_sec = round(time.perf_counter() - t_asr0, 2)

    sess_key = f"{user['id']}::{session_id}"
    sess = stream_sessions.setdefault(sess_key, {"user_id": user["id"], "raw": [], "clean": [], "segments": []})
    sess["raw"].append(raw_audio)
    sess["clean"].append(clean_audio)
    sess["segments"].extend(segments)

    return {
        "ok": True,
        "session_id": session_id,
        "analytics": analytics,
        "timing": {"dsp_ms": dsp_ms, "asr_sec": asr_sec, "total_sec": round(time.perf_counter() - t0, 2)},
        "whisper": whisper_device_info,
        "segments": segments,
    }


class FinalizeStreamReq(BaseModel):
    session_id: str


@app.post("/api/stream-finalize")
def finalize_stream(req: FinalizeStreamReq, user: Dict = Depends(require_user)):
    sess_key = f"{user['id']}::{req.session_id}"
    sess = stream_sessions.pop(sess_key, None)
    if not sess or not sess["clean"]:
        raise HTTPException(status_code=404, detail="No live audio recorded in this session.")

    raw_full = np.concatenate(sess["raw"])
    clean_full = np.concatenate(sess["clean"])

    job_id = uuid.uuid4().hex[:12]
    raw_path = JOBS_DIR / f"{job_id}_raw.wav"
    clean_path = JOBS_DIR / f"{job_id}_clean.wav"
    raw_path.write_bytes(save_wav_bytes(raw_full, TARGET_SR))
    clean_path.write_bytes(save_wav_bytes(clean_full, TARGET_SR))

    analytics = compute_visual_analytics(raw_full, clean_full, TARGET_SR)
    jobs_store[job_id] = {
        "user_id": user["id"],
        "raw_path": str(raw_path),
        "clean_path": str(clean_path),
        "segments": sess["segments"],
    }

    return {
        "ok": True,
        "job_id": job_id,
        "raw_audio_url": f"/api/audio/{job_id}/raw",
        "clean_audio_url": f"/api/audio/{job_id}/clean",
        "analytics": analytics,
    }


@app.post("/api/process-lecture")
async def process_lecture(
    file: UploadFile = File(...),
    model_size: str = Form("distil-large-v3"),
    remove_mains_hum: bool = Form(True),
    bandpass: bool = Form(True),
    denoise_strength: float = Form(0.3),
    subject_keywords: str = Form(""),
    profile_id: str = Form(""),
    sir_threshold: float = Form(DEFAULT_THRESHOLD),
    user: Dict = Depends(require_user),
):
    t0 = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload.")

    try:
        raw_audio, sr = load_audio_mono_16k(raw_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    if len(raw_audio) < int(0.4 * sr):
        raise HTTPException(status_code=400, detail="Audio is too short (< 0.4s).")

    t_dsp0 = time.perf_counter()
    clean_audio, analytics = clean_lecture_audio(
        raw_audio,
        sr=sr,
        remove_mains_hum=remove_mains_hum,
        bandpass=bandpass,
        denoise_strength=denoise_strength,
    )
    dsp_ms = round((time.perf_counter() - t_dsp0) * 1000.0, 1)

    job_id = uuid.uuid4().hex[:12]
    raw_path = JOBS_DIR / f"{job_id}_raw.wav"
    clean_path = JOBS_DIR / f"{job_id}_clean.wav"
    raw_path.write_bytes(save_wav_bytes(raw_audio, sr))
    clean_path.write_bytes(save_wav_bytes(clean_audio, sr))

    profile_obj = voice_store.get_profile(user["id"], profile_id) if profile_id.strip() else None

    t_asr0 = time.perf_counter()
    segments = _transcribe_and_score(
        clean_audio=clean_audio,
        sr=sr,
        model_size=model_size,
        subject_keywords=subject_keywords,
        profile_obj=profile_obj,
        sir_threshold=sir_threshold,
    )
    asr_sec = round(time.perf_counter() - t_asr0, 2)
    total_sec = round(time.perf_counter() - t0, 2)

    jobs_store[job_id] = {
        "user_id": user["id"],
        "raw_path": str(raw_path),
        "clean_path": str(clean_path),
        "segments": segments,
    }

    return {
        "ok": True,
        "job_id": job_id,
        "raw_audio_url": f"/api/audio/{job_id}/raw",
        "clean_audio_url": f"/api/audio/{job_id}/clean",
        "analytics": analytics,
        "timing": {"dsp_ms": dsp_ms, "asr_sec": asr_sec, "total_sec": total_sec},
        "whisper": whisper_device_info,
        "voice_locked": profile_obj is not None,
        "active_lecturer": profile_obj["name"] if profile_obj else None,
        "segments": segments,
    }


@app.get("/api/audio/{job_id}/{kind}")
def get_audio(job_id: str, kind: str):
    if kind not in ("raw", "clean"):
        raise HTTPException(status_code=400, detail="Invalid audio kind.")
    path = JOBS_DIR / f"{job_id}_{kind}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found.")
    return FileResponse(str(path), media_type="audio/wav", filename=f"neth_lecture_{job_id}_{kind}.wav")


# ============================================================
# ROUTES: SAVED LECTURES LIBRARY (SAVE, RENAME, OPEN, DELETE!)
# ============================================================


class SaveLectureReq(BaseModel):
    lecture_id: Optional[str] = None
    title: str
    course: str = ""
    lecturer_name: str = ""
    duration_sec: float = 0.0
    snr_before_db: float = 0.0
    snr_after_db: float = 0.0
    snr_gain_db: float = 0.0
    job_id: str = ""
    segments: List[Dict] = []
    paragraph_text: str = ""
    notes_text: str = ""


class UpdateLectureReq(BaseModel):
    title: Optional[str] = None
    course: Optional[str] = None
    paragraph_text: Optional[str] = None
    notes_text: Optional[str] = None


@app.get("/api/lectures")
def list_lectures(q: str = Query(default=""), user: Dict = Depends(require_user)):
    return {"ok": True, "lectures": db.list_lectures(user["id"], q)}


@app.post("/api/lectures")
def save_lecture(req: SaveLectureReq, user: Dict = Depends(require_user)):
    saved = db.save_lecture(
        user_id=user["id"],
        title=req.title,
        course=req.course,
        lecturer_name=req.lecturer_name,
        duration_sec=req.duration_sec,
        snr_before_db=req.snr_before_db,
        snr_after_db=req.snr_after_db,
        snr_gain_db=req.snr_gain_db,
        job_id=req.job_id,
        segments=req.segments,
        paragraph_text=req.paragraph_text,
        notes_text=req.notes_text,
        lecture_id=req.lecture_id,
    )
    return {"ok": True, "lecture": saved, "lectures": db.list_lectures(user["id"])}


@app.get("/api/lectures/{lecture_id}")
def get_lecture(lecture_id: str, user: Dict = Depends(require_user)):
    lec = db.get_lecture(user["id"], lecture_id)
    if not lec:
        raise HTTPException(status_code=404, detail="Saved lecture not found.")
    jid = lec.get("job_id") or ""
    lec["has_audio"] = bool(jid and (JOBS_DIR / f"{jid}_clean.wav").exists())
    if lec["has_audio"]:
        lec["raw_audio_url"] = f"/api/audio/{jid}/raw"
        lec["clean_audio_url"] = f"/api/audio/{jid}/clean"
    return {"ok": True, "lecture": lec}


@app.patch("/api/lectures/{lecture_id}")
def rename_or_update_lecture(lecture_id: str, req: UpdateLectureReq, user: Dict = Depends(require_user)):
    updated = db.update_lecture_meta(
        user_id=user["id"],
        lecture_id=lecture_id,
        title=req.title,
        course=req.course,
        paragraph_text=req.paragraph_text,
        notes_text=req.notes_text,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Saved lecture not found.")
    return {"ok": True, "lecture": updated, "lectures": db.list_lectures(user["id"])}


@app.delete("/api/lectures/{lecture_id}")
def delete_lecture(lecture_id: str, user: Dict = Depends(require_user)):
    ok = db.delete_lecture(user["id"], lecture_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Saved lecture not found.")
    return {"ok": True, "lectures": db.list_lectures(user["id"])}


# ============================================================
# ROUTES: OFFLINE STUDY AI
# ============================================================


class StudyAIReq(BaseModel):
    transcript: str
    mode: str = "notes"
    question: str = ""


@app.post("/api/study/ai")
def study_ai(req: StudyAIReq, user: Dict = Depends(require_user)):
    transcript = (req.transcript or "").strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="Transcript is empty.")

    clipped = transcript[:4200]
    if req.mode == "notes":
        user_msg = (
            "Create clear, structured exam-ready study notes with bullet points, "
            "key definitions, and important concepts from this university lecture transcript:\n\n"
            f"{clipped}"
        )
    elif req.mode == "quiz":
        user_msg = (
            "Create 5 concise exam revision questions with short answers based strictly "
            "on this university lecture transcript:\n\n"
            f"{clipped}"
        )
    else:
        q = (req.question or "").strip()
        if not q:
            raise HTTPException(status_code=400, detail="Please enter a question.")
        user_msg = (
            "Answer the student's question clearly using ONLY the lecture transcript below. "
            "If the transcript does not cover it, honestly say so.\n\n"
            f"Lecture Transcript:\n{clipped}\n\n"
            f"Student Question: {q}"
        )

    import torch

    model, tokenizer, dev = _ensure_local_llm()
    messages = [
        {"role": "system", "content": "You are NETH.Lecture AI, a clear, accurate university engineering study tutor."},
        {"role": "user", "content": user_msg},
    ]
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_str, return_tensors="pt").to(dev)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=360,
            do_sample=True,
            temperature=0.35,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {"ok": True, "answer": answer}


class PolishReq(BaseModel):
    transcript: str
    subject_keywords: str = ""
    lecturer_name: str = ""


@app.post("/api/study/polish")
def study_polish(req: PolishReq, user: Dict = Depends(require_user)):
    """Offline AI copy-editor: fixes speech-to-text phonetic typos & punctuation without hallucinating."""
    raw_text = (req.transcript or "").strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="Transcript is empty.")

    # Split into paragraph batches (~1300 chars each) so long lectures never get truncated
    paras = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
    batches: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for p in paras:
        if cur and cur_len + len(p) > 1300:
            batches.append("\n\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur:
        batches.append("\n\n".join(cur))

    import torch

    model, tokenizer, dev = _ensure_local_llm()
    hint_bits = []
    if req.lecturer_name.strip():
        hint_bits.append(f"Lecturer name: {req.lecturer_name.strip()}.")
    if req.subject_keywords.strip():
        hint_bits.append(f"Technical keywords: {req.subject_keywords.strip()}.")
    hint_line = ("Context hints: " + " ".join(hint_bits) + "\n") if hint_bits else ""

    polished_parts: List[str] = []
    for batch in batches:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert copy-editor for university engineering lecture transcripts. "
                    "Fix ONLY speech-to-text typos, misheard technical words (such as CUDA, RTX, GPU, CPU, DSP, "
                    "Whisper, .TXT, .MD, AI, NETH-LECTURE), grammar, and punctuation. "
                    "Keep EVERY idea and sentence intact. Do NOT summarize, do NOT add new facts, "
                    "and do NOT include any introduction or explanation — output ONLY the corrected paragraphs."
                ),
            },
            {
                "role": "user",
                "content": f"{hint_line}Correct the speech-to-text transcript below:\n\n{batch}",
            },
        ]
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_str, return_tensors="pt").to(dev)
        max_toks = min(700, max(160, int(inputs["input_ids"].shape[1] * 1.18)))

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_toks,
                do_sample=True,
                temperature=0.15,
                top_p=0.9,
                repetition_penalty=1.06,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        cleaned = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        polished_parts.append(cleaned or batch)

    return {"ok": True, "polished_text": "\n\n".join(polished_parts), "batches": len(batches)}
