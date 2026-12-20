# Neth-Lecture AI : Multi User Campus Lecture Studio

A local GPU accelerated university lecture noise filter, neural speaker-locked transcriber, and offline AI study studio built with Python (FastAPI) and ENTC Digital Signal Processing.

## Architecture Overview

```mermaid
flowchart TD
  A["Microphone / Audio File"]--> B["dsp_engine.py (Notch + Bandpass + Wiener)"]
  B --> C["speaker_filter.py: Kaldi 80-Mel Fbank + WeSpeaker 256-D"]
  B --> D["server.py: Faster-Whisper distil-large-v3 + FastAPI"]
  C --> D
  D --> E["database.py: Multi-User SQLite Studio + Offline AI"] 
  ```

  ## Key Features

  <details>
  <summary><strong>1. ENTC DSP Lecture Hall Noise Filter</strong> - <code>dsp_engine.py</code>
  </summary>

  1.  **Anti Aliased Polyphase Resampling (48 KHz -> 16 KHz)**
  Decimating without low-pass filtering folds energy above the Nyquist frequency ($f_N = 8\text{ kHz}$) back onto speech consonants (`s, t, k, sh`). `scipy.signal.resample_poly` applies a Kaiser-windowed FIR anti-aliasing filter before downsampling.

  2. **Zero phase AC mains Notch Filters (50 / 100 / 150 Hz)**
  Cascaded IIR notch filters ($Q = 30$) applied forward and backward (`filtfilt`) remove 50 Hz AC mains hum and its 2nd/3rd harmonics with **zero phase distortion**.

  3. **4th-Order Butterworth Speech Bandpass (80 Hz to 7.6 KHz)**
  Implemented as Second-Order Sections (`sosfiltfilt`) to cut sub-80 Hz ceiling-fan rumble and ultrasonic hiss while keeping a maximally flat passband across human speech formants.

  4. **Speech-Preserving STFT Wiener Denoiser:**
   Computes the Short-Time Fourier Transform (512-pt Hann window, 75% overlap), estimates per-bin noise PSD via 5th-percentile minimum statistics capped at $0.18 \times p_{90}$ (so continuous speech is never erased), and computes the Wiener gain:
   $$G(f,t) = \text{clip}\!\left(\frac{\xi(f,t)}{\xi(f,t) + 1},\; 0.32,\; 1.0\right), \qquad \xi = \max\!\left(\frac{|X|^2}{\hat{N}} - \alpha,\; 0\right)$$
   Followed by vectorized 3×3 gain smoothing (reducing musical noise) and linear RMS normalization to $-16\text{ dBFS}$.

   </details>
   <details>
   <summary><strong>2. 256-D Neural Speaker Verification ("Sir Lock")</strong> — <code>speaker_filter.py</code></summary>

   1. **Why Deep Embeddings Instead of Classical MFCCs:**
   Hand-crafted MFCC averages overlap heavily across same-gender speakers, leaking background speech. Deep neural embeddings project vocal tract acoustics into a discriminative 256-D hypersphere.

   2. **Pure-NumPy Kaldi 80-Mel Fbank Frontend:**
   25 ms frames (10 ms hop), per-frame DC removal, pre-emphasis ($y[n] = x[n] - 0.97x[n-1]$), Povey window ($\text{Hann}^{0.85}$), 512-pt RFFT power spectrum, 80 triangular Mel bins (20–7600 Hz), natural log, and utterance-level Cepstral Mean Normalization (CMN).

   3. **WeSpeaker VoxCeleb ResNet34-LM (ONNX CPU, 0 MB GPU VRAM):**
   Extracts an L2-normalized embedding $\mathbf{u} \in \mathbb{R}^{256}$ ($\|\mathbf{u}\|_2 = 1$) and scores each transcribed segment against the enrolled lecturer vector $\mathbf{v}$ via cosine similarity:
   $$\text{sim}(\mathbf{u}, \mathbf{v}) = \mathbf{u} \cdot \mathbf{v} \ge 0.45$$
   Short fragments ($< 1.6\text{ s}$) are padded with a symmetric $1.6\text{ s}$ context window to keep embeddings stable.

   </details>

   <details>
   <summary><strong>3. GPU Speech Recognition & 4 GB VRAM Handoff</strong> — <code>server.py</code></summary>

   1. **128-Mel Whisper `distil-large-v3` (CTranslate2 `int8_float16`):**
   Uses the 128-Mel Large-v3 audio encoder (60% finer spectral resolution than 80-Mel models) paired with a fast 2-layer distilled decoder, Silero VAD, word timestamps, and sentence-boundary splitting ($\ge 0.85\text{ s}$ pauses).

   2. **Pause-Aware Live Streaming:**
   Browser Web Audio monitors frame RMS and slices chunks on natural speech pauses (7–14 s) so spoken words are never cut mid-syllable.

   3. **4 GB RTX 2050 VRAM Mutual-Exclusion Manager:**
   Running Whisper (~1.4 GB VRAM) and a local 1.5B FP16 LLM (~3.1 GB VRAM) simultaneously exceeds 4 GB. `_free_whisper_vram()` and `_free_local_llm_vram()` cleanly release GPU memory (`gc.collect()` + `torch.cuda.empty_cache()`) when switching between transcription and offline AI typo polishing / study notes.

   </details>

   <details>
   <summary><strong>4. Multi-User Isolated SQLite Studio</strong> — <code>database.py</code></summary>

   1. **Cryptographic Authentication:**
   Passwords are stored as salted **PBKDF2-SHA256** digests (16-byte random salt, 120,000 iterations) verified in constant time (`hmac.compare_digest`) to prevent timing attacks. Sessions use 256-bit random Bearer tokens (`secrets.token_urlsafe(32)`).

   2. **Stateless Multi-User Concurrency:**
   Each user (registered or instant Guest) has an isolated voiceprint directory (`profiles/<user_id>/`) and SQLite rows scoped by `user_id` with `ON DELETE CASCADE` foreign keys, ensuring simultaneous users never overwrite each other's locked lecturer or saved lectures.

   </details>

   ## Project Structure

```text
neth_lecture_ai/
├── server.py           # FastAPI server, Whisper CUDA & VRAM handoff manager
├── dsp_engine.py       # ENTC DSP noise filter, resampling & SNR/FFT analytics
├── speaker_filter.py   # Kaldi 80-Mel Fbank + WeSpeaker ResNet34-LM ONNX engine
├── database.py         # Multi-user SQLite auth, sessions & Saved Lectures CRUD
├── static/
│   ├── index.html      # Single-page studio UI (Live FFT, charts, transcript, export)
│   ├── logo_full.png
│   └── logo_icon.png
├── requirements.txt
└── .gitignore
```

## How to Run Locally

```bash
# 1. Clone repository & create virtual environment
git clone https://github.com/inethdidu-hub/neth-lecture-ai.git
cd neth-lecture-ai
python -m venv venv

# 2. Activate virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the server
uvicorn server:app --host 0.0.0.0 --port 8000
```

Place `voxceleb_resnet34_LM.onnx` inside `models_cache/` for neural speaker verification (Whisper models download automatically on first run), then open `http://localhost:8000`.

---

## Tech Stack

- **Backend & DB:** Python, FastAPI, Uvicorn, SQLite
- **DSP & Audio:** NumPy, SciPy, SoundFile, PyAV
- **AI / ML:** Faster-Whisper (CTranslate2), ONNX Runtime, PyTorch, Hugging Face Transformers
- **Frontend:** HTML5, CSS3, JavaScript, Web Audio API, Canvas 2D



