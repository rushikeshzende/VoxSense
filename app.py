# app_v3_4_fixed.py
"""
VoxSense V3.4 — Fixed layout, enlarged sidebar, placeholder fixes.
Requirements (minimal): streamlit, sounddevice, numpy, torch, torchaudio, matplotlib, joblib, transformers
Optional: plotly, librosa
"""

import sounddevice as sd
import streamlit as st
import numpy as np
import torch
import torchaudio
import joblib
import io
import tempfile
import time
import threading
import queue
from transformers import AutoProcessor, WhisperModel
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import wave

# -----------------------
# Robust sounddevice initialization
# -----------------------
try:
    devices = sd.query_devices()
    # prefer MacBook device if present
    preferred_idx = None
    for i, d in enumerate(devices):
        name = d.get("name", "").lower()
        if "macbook" in name or "internal microphone" in name or "microphone" in name and "air" in name:
            preferred_idx = i
            break
    # fallback to first input device
    if preferred_idx is None:
        input_indices = [i for i, d in enumerate(devices) if d.get("max_input_channels", 0) > 0]
        preferred_idx = input_indices[0] if input_indices else None

    if preferred_idx is not None:
        try:
            sd.default.device = preferred_idx
        except Exception:
            # some platforms expect (input_index, output_index) tuple
            try:
                sd.default.device = (preferred_idx, None)
            except Exception:
                pass
    sd.default.samplerate = 16000
    sd.default.channels = 1
except Exception:
    # If sounddevice fails to query devices, we'll still continue and show errors at runtime.
    pass

# -----------------------
# PAGE + CSS (sidebar width + styling)
# -----------------------
st.set_page_config(page_title="VoxSense — Emotional Intelligence", layout="wide", page_icon="🎧")

st.markdown(
    """
<style>
:root {
  --accent: #7aa2ff;
  --muted: #9aa7c7;
  --card-bg: rgba(255,255,255,0.03);
  --glass: rgba(255,255,255,0.04);
  --glass-strong: rgba(255,255,255,0.06);
}

/* Explicitly set sidebar width and styling */
[data-testid="stSidebar"] {
  width: 320px !important;
  min-width: 320px !important;
  max-width: 320px !important;
  background: linear-gradient(180deg,#07102a 0%, #0b1220 120%) !important;
  border-right: 1px solid rgba(255,255,255,0.02);
}

/* sidebar content spacing */
.sidebar .sidebar-content {
  padding: 22px 18px !important;
}

/* header/hero */
.header-compact { display:flex; gap:14px; align-items:center; }
.logo-mark { width:48px; height:48px; border-radius:10px; background:linear-gradient(135deg,var(--accent),#8fc1ff); display:inline-grid; place-items:center; font-weight:800; color:#041426; }

/* hero result */
.hero-card {
  background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
  border-radius: 14px;
  padding: 22px;
  border: 1px solid var(--glass-strong);
  box-shadow: 0 20px 60px rgba(2,8,23,0.7);
}
.hero-emotion {
  font-size: 56px;
  font-weight: 900;
  letter-spacing: 1px;
}
.hero-sub { color: var(--muted); margin-top:6px; }

/* processing pill */
.processing {
  display:inline-block; padding:8px 14px; border-radius:999px; background:linear-gradient(135deg,#4b7cff,#8fb8ff); color:#041426; font-weight:700;
  animation: pulse 1.6s infinite;
}
@keyframes pulse { 0%{opacity:.35}50%{opacity:1}100%{opacity:.35} }

/* small cards */
.controls-card { background: var(--card-bg); padding:16px; border-radius:12px; border:1px solid var(--glass); }
.plot-card { background: var(--card-bg); padding:12px; border-radius:12px; border:1px solid var(--glass); }

/* footer */
.footer { text-align:center; color: var(--muted); margin-top:22px; font-size:13px; }
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------
# Optional deps detection
# -----------------------
_have_plotly = False
_have_librosa = False
try:
    import plotly.graph_objects as go  # noqa: F401
    _have_plotly = True
except Exception:
    _have_plotly = False

try:
    import librosa  # noqa: F401
    _have_librosa = True
except Exception:
    _have_librosa = False

# -----------------------
# Load models (cached)
# -----------------------
@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")
    whisper_encoder = WhisperModel.from_pretrained("openai/whisper-large-v3").encoder.to(device)
    whisper_encoder.eval()
    clf = joblib.load("emotion_classifier.pkl")
    try:
        le = joblib.load("label_encoder.pkl")
    except Exception:
        le = None
    return device, processor, whisper_encoder, clf, le

with st.spinner("Initializing VoxSense engine…"):
    device, processor, whisper_encoder, clf, le = load_models()

# -----------------------
# EMOTION COLORS (global)
# -----------------------
EMOTION_STYLE = {
    "happy": "#ffe169",
    "sad": "#7aa2ff",
    "angry": "#ff5c5c",
    "neutral": "#bfc6d1",
    "fear": "#c084fc",
    "surprise": "#ffb86b",
    "disgust": "#70e000"
}

# -----------------------
# Helpers: audio / embedding
# -----------------------
def resample_np_to_16k(samples: np.ndarray, orig_sr: int):
    if orig_sr == 16000:
        return samples
    if _have_librosa:
        return librosa.resample(samples.astype(np.float32), orig_sr=orig_sr, target_sr=16000)
    # fallback to torchaudio
    tensor = torch.from_numpy(samples.astype(np.float32)).unsqueeze(0)
    res = torchaudio.functional.resample(tensor, orig_freq=orig_sr, new_freq=16000)
    return res.squeeze().numpy()


def get_whisper_embedding_from_np(samples_16k: np.ndarray):
    inputs = processor(samples_16k, sampling_rate=16000, return_tensors="pt").input_features
    dtype = whisper_encoder.conv1.weight.dtype
    inputs = inputs.to(device).to(dtype)
    with torch.no_grad():
        h = whisper_encoder(inputs).last_hidden_state
        emb = h.mean(dim=1).squeeze().cpu().numpy()
    return emb


# -----------------------
# UI: Sidebar
# -----------------------
st.sidebar.markdown(
    """
<div style="display:flex;align-items:center;gap:12px">
  <div class="logo-mark">VS</div>
  <div>
    <div style="font-weight:800;font-size:16px">VoxSense</div>
    <div style="color:#9aa7c7;font-size:12px">Emotional Intelligence Scanner</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
<div style="font-weight:700">Quick actions</div>
<div style="color:#9aa7c7;font-size:13px; margin-top:6px">Start/Stop live capture or upload audio for single-shot analysis.</div>
""",
    unsafe_allow_html=True,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
<div style="text-align:center">
  <div style="font-weight:700;color:#fff">VoxSense</div>
  <div style="opacity:0.75;color:#9aa7c7;font-size:13px">Created by Rushikesh Zende</div>
</div>
""",
    unsafe_allow_html=True,
)

# -----------------------
# Header / Main layout
# -----------------------
st.markdown(
    "<div style='display:flex;justify-content:space-between;align-items:center;gap:18px'>"
    "<div style='min-width:420px'><h1 style='margin:0'>VoxSense</h1>"
    "<div style='color:#9aa7c7;margin-top:-6px'>VoxSense — Professional Real-time Analytics</div>"
    "</div>"
    "<div style='text-align:right;color:#9aa7c7'>Engineered for clarity</div>"
    "</div>",
    unsafe_allow_html=True
)
st.markdown("---")

# -----------------------
# Controls + results placeholders
# -----------------------
col_controls, col_results = st.columns([1, 1.4], gap="large")

with col_controls:
    st.markdown("<div class='controls-card'>", unsafe_allow_html=True)
    st.subheader("Capture & Settings")
    st.markdown('<div style="color:#9aa7c7">Tip: 2–3s buffer and 0.5s chunk are balanced defaults.</div>', unsafe_allow_html=True)
    live_buffer = st.slider("Live buffer (sec)", 1.0, 5.0, 2.0, step=0.5)
    chunk_size = st.slider("Chunk size (sec)", 0.25, 1.0, 0.5, step=0.25)
    smoothing_alpha = st.slider("Smoothing α (EMA)", 0.0, 1.0, 0.6, step=0.05)
    st.write("")
    start_btn = st.button("Start Live Capture")
    stop_btn = st.button("Stop Capture")
    st.write("")
    uploaded_file = st.file_uploader("Upload audio (wav/mp3/flac/m4a)", type=["wav", "mp3", "flac", "m4a"])
    st.markdown("</div>", unsafe_allow_html=True)

    # status + waveform + spectrogram placeholders
    status_placeholder = st.empty()
    wave_placeholder = st.empty()
    spec_placeholder = st.empty()

with col_results:
    st.markdown("<div class='hero-card'>", unsafe_allow_html=True)
    # hero emotion placeholders (use placeholders instead of DOM script)
    hero_emotion = st.empty()
    hero_sub = st.empty()
    processing_pill = st.empty()
    # set initial hero
    hero_emotion.markdown("<div class='hero-emotion'>—</div>", unsafe_allow_html=True)
    hero_sub.markdown("<div class='hero-sub'>Detecting subtle cues…</div>", unsafe_allow_html=True)
    processing_pill.markdown("<div class='processing'>Idle</div>", unsafe_allow_html=True)

    # probability cards
    prob_card = st.empty()
    prob_time_card = st.empty()
    stats = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

# spectrogram area below
spectrogram_area = st.container()

# -----------------------
# Audio queue + worker thread
# -----------------------
audio_q = queue.Queue()
control = {"running": False}


def sd_callback(indata, frames, time_info, status):
    if control["running"]:
        try:
            chunk = indata.copy()
            if chunk.ndim > 1:
                chunk = chunk.mean(axis=1)
            audio_q.put(chunk.squeeze().copy())
        except Exception:
            pass


def worker_loop(smoother, clf, le,
                hero_emotion_ph, hero_sub_ph, processing_ph,
                prob_card_ph, prob_time_ph, stats_ph,
                wave_ph, spec_ph, status_ph):
    """
    Main worker updates placeholders passed from UI.
    """
    buffer = np.zeros(int(16000 * live_buffer), dtype=np.float32)
    last_infer = 0.0
    log = []
    class_names = le.classes_ if le is not None else [f"c{i}" for i in range(getattr(clf, "n_classes_", 6))]

    while control["running"]:
        try:
            chunk = audio_q.get(timeout=0.25)
        except queue.Empty:
            continue

        n = len(chunk)
        if n == 0:
            continue

        # slide buffer
        buffer = np.roll(buffer, -n)
        buffer[-n:] = chunk

        # update waveform quickly
        try:
            fig_w = Figure(figsize=(10, 1.2))
            axw = fig_w.subplots()
            t = np.linspace(-live_buffer, 0, buffer.size)
            axw.plot(t, buffer, linewidth=0.6, color="#7aa2ff")
            axw.set_xticks([]); axw.set_yticks([])
            fig_w.tight_layout()
            wave_ph.pyplot(fig_w)
        except Exception:
            pass

        # update spectrogram
        try:
            fig_s = Figure(figsize=(10, 2.0))
            axs = fig_s.subplots()
            if _have_librosa:
                D = librosa.stft(buffer, n_fft=512, hop_length=256)
                S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
                axs.imshow(S_db, origin="lower", aspect="auto", cmap="magma", extent=[-live_buffer, 0, 0, 8000])
                axs.set_yticks([0, 2000, 4000, 6000, 8000])
            else:
                axs.specgram(buffer, NFFT=512, Fs=16000, noverlap=256, cmap="magma")
                axs.set_yticks([])
            axs.set_xticks([])
            fig_s.tight_layout()
            spec_ph.pyplot(fig_s)
        except Exception:
            pass

        # run inference at interval
        if time.time() - last_infer >= chunk_size:
            last_infer = time.time()
            try:
                emb = get_whisper_embedding_from_np(buffer.astype(np.float32))
            except Exception as e:
                status_ph.error(f"Encoder error: {e}")
                continue

            try:
                probs = clf.predict_proba([emb])[0]
            except Exception:
                pred = clf.predict([emb])[0]
                probs = np.zeros(len(class_names), dtype=float)
                try:
                    idxp = list(class_names).index(pred)
                    probs[idxp] = 1.0
                except Exception:
                    probs[0] = 1.0

            # smoothing - smoother exposes update()
            smoothed = smoother.update(probs)
            log.append(smoothed.copy())

            # best label
            idx = int(np.argmax(smoothed))
            label = le.inverse_transform([idx])[0] if le is not None else str(idx)
            conf = smoothed[idx]
            color = EMOTION_STYLE.get(label.lower(), "#7aa2ff")

            # update hero placeholders
            hero_emotion_ph.markdown(f"<div class='hero-emotion' style='color:{color}'>{label.upper()}</div>", unsafe_allow_html=True)
            hero_sub_ph.markdown(f"<div class='hero-sub'>{conf*100:.1f}% confidence</div>", unsafe_allow_html=True)
            processing_ph.markdown("<div class='processing'>Live</div>", unsafe_allow_html=True)

            # probability bar (plotly or matplotlib)
            if _have_plotly:
                try:
                    figp = go.Figure([go.Bar(x=class_names, y=smoothed, marker_color=smoothed, marker=dict(colorscale="Blues"))])
                    figp.update_layout(template="plotly_dark", yaxis=dict(range=[0, 1]), title="Smoothed Probabilities")
                    prob_card_ph.plotly_chart(figp, use_container_width=True)
                except Exception:
                    # fallback to matplotlib
                    figm = Figure(figsize=(8, 2.5))
                    axm = figm.subplots()
                    axm.bar(class_names, smoothed, color="#7aa2ff")
                    axm.set_ylim(0, 1)
                    plt.setp(axm.get_xticklabels(), rotation=35, ha="right")
                    axm.grid(axis="y", linestyle="--", alpha=0.25)
                    figm.tight_layout()
                    prob_card_ph.pyplot(figm)
            else:
                figm = Figure(figsize=(8, 2.5))
                axm = figm.subplots()
                axm.bar(class_names, smoothed, color="#7aa2ff")
                axm.set_ylim(0, 1)
                plt.setp(axm.get_xticklabels(), rotation=35, ha="right")
                axm.grid(axis="y", linestyle="--", alpha=0.25)
                figm.tight_layout()
                prob_card_ph.pyplot(figm)

            # time series
            if len(log) > 1:
                recent = log[-80:]
                arr = np.array(recent)
                figt = Figure(figsize=(8, 2.2))
                axt = figt.subplots()
                for i, cname in enumerate(class_names):
                    axt.plot(arr[:, i], label=cname, linewidth=1)
                axt.set_ylim(0, 1)
                axt.legend(loc="upper right", fontsize="small")
                axt.grid(alpha=0.25)
                figt.tight_layout()
                prob_time_ph.pyplot(figt)

            stats_ph.markdown(f"**Detected:** {label.upper()}  •  **{conf*100:.1f}%**")

    # worker loop ends
    status_ph.info("Live capture stopped.")


# -----------------------
# Start / Stop handling (create smoother and thread)
# -----------------------
smoother = None
stream = None
worker = None

if start_btn and not control["running"]:
    control["running"] = True
    n_classes = len(le.classes_) if le is not None else getattr(clf, "n_classes_", 6)
    # simple EMA smoother object
    class SmootherObj:
        def __init__(self, a, n):
            self.a = a
            self.state = np.zeros(n, dtype=float)
        def update(self, p):
            self.state = self.a * p + (1 - self.a) * self.state
            return self.state
    smoother = SmootherObj(smoothing_alpha, n_classes)

    # clear queue safely
    with audio_q.mutex:
        audio_q.queue.clear()

    try:
        stream = sd.InputStream(callback=sd_callback, channels=1, samplerate=16000,
                                blocksize=int(16000 * chunk_size))
        stream.start()
    except Exception as e:
        control["running"] = False
        status_placeholder.error(f"Failed to start microphone: {e}")
    else:
        status_placeholder.markdown("<div class='processing'>Live capture running…</div>", unsafe_allow_html=True)
        worker = threading.Thread(
            target=worker_loop,
            args=(smoother, clf, le,
                  hero_emotion, hero_sub, processing_pill,
                  prob_card, prob_time_card, stats,
                  wave_placeholder, spec_placeholder, status_placeholder),
            daemon=True,
        )
        worker.start()

if stop_btn and control["running"]:
    control["running"] = False
    try:
        stream.stop(); stream.close()
    except Exception:
        pass
    status_placeholder.success("Stopped live capture.")

# -----------------------
# Upload handling (single-shot)
# -----------------------
if uploaded_file is not None:
    status_placeholder.markdown("<div class='processing'>Processing uploaded audio…</div>", unsafe_allow_html=True)
    data = uploaded_file.read()
    samples = None
    sr = None
    try:
        wav, sr = torchaudio.load(io.BytesIO(data))
        if wav.ndim > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
            sr = 16000
        samples = wav.squeeze().numpy().astype(np.float32)
    except Exception:
        try:
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.write(data); tmp.flush(); tmp.close()
            wav, sr = torchaudio.load(tmp.name)
            if wav.ndim > 1:
                wav = wav.mean(dim=0, keepdim=True)
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
                sr = 16000
            samples = wav.squeeze().numpy().astype(np.float32)
        except Exception as e:
            status_placeholder.error(f"Failed to load upload: {e}")

    if samples is not None:
        # normalize
        if samples.max() > 1.0 or samples.min() < -1.0:
            samples = samples / np.max(np.abs(samples))
        try:
            emb = get_whisper_embedding_from_np(samples)
            try:
                probs = clf.predict_proba([emb])[0]
            except Exception:
                pred = clf.predict([emb])[0]
                probs = np.zeros(len(le.classes_)) if le is not None else np.zeros(6)
                if le is not None:
                    try:
                        idxp = list(le.classes_).index(pred)
                        probs[idxp] = 1.0
                    except Exception:
                        probs[0] = 1.0

            # local smoothing
            state = np.zeros_like(probs)
            sm = smoothing_alpha * probs + (1 - smoothing_alpha) * state

            idx = int(np.argmax(sm))
            label = le.inverse_transform([idx])[0] if le is not None else str(idx)
            conf = sm[idx]
            color = EMOTION_STYLE.get(label.lower(), "#7aa2ff")

            hero_emotion.markdown(f"<div class='hero-emotion' style='color:{color}'>{label.upper()}</div>", unsafe_allow_html=True)
            hero_sub.markdown(f"<div class='hero-sub'>{conf*100:.1f}% confidence</div>", unsafe_allow_html=True)
            processing_pill.markdown("<div class='processing'>Uploaded</div>", unsafe_allow_html=True)

            # spectrogram full width
            try:
                figsp = Figure(figsize=(12, 3))
                axsp = figsp.subplots()
                if _have_librosa:
                    D = librosa.stft(samples, n_fft=512, hop_length=256)
                    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
                    axsp.imshow(S_db, origin="lower", aspect="auto", cmap="magma")
                else:
                    axsp.specgram(samples, NFFT=512, Fs=16000, noverlap=256, cmap="magma")
                axsp.set_xticks([]); axsp.set_yticks([])
                figsp.tight_layout()
                spectrogram_area.pyplot(figsp)
            except Exception:
                pass

            # probability plot
            labels = list(le.classes_) if le is not None else [f"c{i}" for i in range(len(sm))]
            if _have_plotly:
                figp = go.Figure([go.Bar(x=labels, y=sm, marker_color=sm, marker=dict(colorscale="Blues"))])
                figp.update_layout(template="plotly_dark", yaxis=dict(range=[0, 1]), title="Smoothed Probabilities")
                prob_card.plotly_chart(figp, use_container_width=True)
            else:
                figm = Figure(figsize=(8, 3))
                axm = figm.subplots()
                axm.bar(labels, sm, color="#7aa2ff")
                axm.set_ylim(0, 1)
                plt.setp(axm.get_xticklabels(), rotation=35, ha="right")
                axm.grid(axis="y", linestyle="--", alpha=0.25)
                figm.tight_layout()
                prob_card.pyplot(figm)

            stats.markdown(f"**Detected:** {label.upper()} • **{conf*100:.1f}%**")
            status_placeholder.empty()
        except Exception as e:
            status_placeholder.error(f"Inference failed: {e}")

# -----------------------
# Footer
# -----------------------
st.markdown("---")
st.markdown("<div class='footer'>VoxSense V3.4 • Engineered by <b>Rushikesh Zende</b> — Where voice meets intuition.</div>", unsafe_allow_html=True)
