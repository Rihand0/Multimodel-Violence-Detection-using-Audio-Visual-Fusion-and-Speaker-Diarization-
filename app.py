"""
Violence Detection - Streamlit app (Keras .h5 models)
(handles silent videos and audio-only .mp4 files; silent audio windows are skipped)

Keep this file next to the model files:
    best_mel_violence_cnn_keras.h5            audio Mel-CNN (16 kHz, 3 s windows)
    MoBiLSTM_model.h5                         video MobileNetV2 + Bi-LSTM (16 frames, 64x64)
    multimodal_audio_video_violence.h5        gated audio+video fusion (5 s windows)

Run:  streamlit run app.py
Needs: ffmpeg on PATH, streamlit, tensorflow, opencv-python, librosa, scipy,
       torch + torchaudio (log-Mel for the audio CNN), optional pyannote.audio (diarization).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import butter, sosfilt

APP_DIR = Path(__file__).resolve().parent

# ---- audio Mel-CNN (matches the PyTorch training / Keras export) ----
SR = 16_000
HIGHPASS_HZ = 80.0
WIN_SEC, HOP_SEC = 3.0, 1.5
WIN_SAMPLES, HOP_SAMPLES = int(SR * WIN_SEC), int(SR * HOP_SEC)
TARGET_RMS = 0.1
N_MELS, N_FFT, MEL_HOP = 64, 1024, 320

# ---- video MoBiLSTM + multimodal ----
SEQ_LEN, IMG = 16, 64
MM_SR, MM_DUR = 44_100, 5.0
MM_NMELS, MM_NFFT, MM_HOP, MM_SPEC = 128, 2048, 512, 128
VID_WIN, VID_HOP = 5.0, 2.5   # MoBiLSTM was trained on 16 frames spread over whole ~5 s clips
MM_WIN, MM_HOP_SEC = 5.0, 2.5

MODELS = {
    "audio": ("Audio Mel-CNN", "best_mel_violence_cnn_keras.h5", False),
    "video": ("Video MoBiLSTM", "MoBiLSTM_model.h5", True),
    "multi": ("Multimodal audio+video", "multimodal_audio_video_violence.h5", True),
}
SILENCE_RMS = 10 ** (-60 / 20)   # windows quieter than -60 dBFS are not sent to the audio CNN
PRED_CHUNK = 32                  # windows per predict() call, keeps memory flat on long files
FRAME_CACHE_MAX = 1500           # decoded frames kept in memory per file
COLORS = {"audio": "#d62728", "video": "#1f77b4", "multi": "#2ca02c"}
AUDIO_EXTS = {"wav", "mp3", "m4a", "flac"}
VIDEO_EXTS = {"mp4", "mkv", "avi", "mov"}


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
def find_model(folder: str, fname: str) -> Path | None:
    for p in (Path(folder) / fname, Path(folder) / "models" / fname):
        if p.exists():
            return p
    return None


@st.cache_resource(show_spinner="Loading Keras model...")
def load_keras_model(path: str):
    import tensorflow as tf

    try:
        return tf.keras.models.load_model(path, compile=False)
    except Exception:
        try:
            return tf.keras.models.load_model(path, compile=False, safe_mode=False)
        except TypeError:
            raise


@st.cache_resource(show_spinner="Loading pyannote pipeline (first run downloads weights)...")
def load_diarizer(hf_token: str, clustering_threshold: float):
    import torch
    from pyannote.audio import Pipeline

    try:
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
    except TypeError:
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
    if pipe is None:
        raise RuntimeError(
            "Could not load the pipeline. Check the token and accept the conditions for "
            "pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0 on Hugging Face."
        )
    params = pipe.parameters(instantiated=True)
    params["clustering"]["threshold"] = clustering_threshold
    pipe.instantiate(params)
    return pipe.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


# --------------------------------------------------------------------------
# Audio helpers
# --------------------------------------------------------------------------
def decode_audio(path: str, sr: int) -> np.ndarray:
    """Mono float32 at `sr`. Returns an empty array if the file has no audio stream."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        # ffmpeg exits with an error when the input simply has no audio stream
        if b"does not contain any stream" in (exc.stderr or b""):
            return np.zeros(0, np.float32)
        raise
    return np.frombuffer(raw, dtype=np.float32).copy()


def highpass_filter(y: np.ndarray) -> np.ndarray:
    if len(y) == 0:  # no audio stream
        return y.astype(np.float32)
    sos = butter(4, HIGHPASS_HZ, btype="highpass", fs=SR, output="sos")
    return sosfilt(sos, y).astype(np.float32)


def normalize_rms(w: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(w ** 2))) + 1e-8
    return np.clip(w * (TARGET_RMS / rms), -1.0, 1.0)


def make_audio_windows(y: np.ndarray):
    if len(y) < WIN_SAMPLES:
        y = np.pad(y, (0, WIN_SAMPLES - len(y)))
    starts = list(range(0, len(y) - WIN_SAMPLES + 1, HOP_SAMPLES))
    last = len(y) - WIN_SAMPLES
    if starts[-1] != last and (last - starts[-1]) >= SR // 2:
        starts.append(last)
    raw = [y[s:s + WIN_SAMPLES] for s in starts]
    silent = np.array([float(np.sqrt(np.mean(w ** 2))) < SILENCE_RMS for w in raw])
    wins = np.stack([normalize_rms(w) for w in raw]).astype(np.float32)
    ivs = [(round(s / SR, 2), round((s + WIN_SAMPLES) / SR, 2)) for s in starts]
    return wins, ivs, silent


def log_mel_specs(windows: np.ndarray) -> np.ndarray:
    """(N, samples) -> (N, 64, 151), per-window standardised, same as training."""
    import torch
    import torchaudio.transforms as T

    mel = T.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, hop_length=MEL_HOP, f_min=HIGHPASS_HZ, f_max=8000.0, n_mels=N_MELS)
    to_db = T.AmplitudeToDB(stype="power", top_db=80.0)
    out = []
    with torch.no_grad():
        for i in range(0, len(windows), 64):
            s = to_db(mel(torch.from_numpy(windows[i:i + 64]).float()))
            s = (s - s.mean(dim=(1, 2), keepdim=True)) / (s.std(dim=(1, 2), keepdim=True) + 1e-6)
            out.append(s.numpy())
    return np.concatenate(out)


def display_spec(y: np.ndarray) -> np.ndarray:
    import torch
    import torchaudio.transforms as T

    if len(y) < N_FFT:
        y = np.pad(y, (0, N_FFT - len(y)))
    mel = T.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, hop_length=MEL_HOP, f_min=HIGHPASS_HZ, f_max=8000.0, n_mels=N_MELS)
    return T.AmplitudeToDB(stype="power", top_db=80.0)(mel(torch.from_numpy(y))).numpy()


def predict_audio_cnn(model, y16: np.ndarray):
    wins, ivs, silent = make_audio_windows(y16)
    probs = np.zeros(len(wins), np.float32)
    live = np.flatnonzero(~silent)  # RMS normalisation would turn near-silence into loud noise
    if len(live):
        x = log_mel_specs(wins[live])[..., None]  # (N, 64, 151, 1)
        logits = np.asarray(model.predict(x, batch_size=64, verbose=0)).reshape(len(x), -1)[:, 0]
        probs[live] = 1.0 / (1.0 + np.exp(-logits))
    return ivs, probs, silent


# --------------------------------------------------------------------------
# Video helpers
# --------------------------------------------------------------------------
class FrameSource:
    def __init__(self, path: str):
        self.cap = cv2.VideoCapture(path)
        self.ok = self.cap.isOpened()
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.duration = self.total / self.fps if self.total > 0 else 0.0
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._last: tuple[np.ndarray, np.ndarray] | None = None
        self.failed = 0  # frame reads that failed and were replaced

    def _get(self, idx: int):
        if idx in self._cache:
            return self._cache[idx]
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if ok:
            # MoBiLSTM was trained on BGR frames, default (linear) resize, /255
            mobi = cv2.resize(frame, (IMG, IMG)).astype(np.float32) / 255.0
            # Multimodal model was trained on RGB frames, INTER_AREA resize, /255
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mm = cv2.resize(rgb, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            pair = self._last = (mobi, mm)
        else:
            self.failed += 1
            zero = np.zeros((IMG, IMG, 3), np.float32)
            pair = self._last or (zero, zero)
        self._cache[idx] = pair
        while len(self._cache) > FRAME_CACHE_MAX:  # bounded cache: oldest frames go first
            self._cache.pop(next(iter(self._cache)))
        return pair

    def window_frames(self, s: float, e: float, which: int) -> np.ndarray:
        """16 frames spread uniformly over [s, e]; which=0 -> MoBiLSTM format, 1 -> multimodal format."""
        idxs = [min(max(int((s + (i + 0.5) * (e - s) / SEQ_LEN) * self.fps), 0), max(self.total - 1, 0)) for i in range(SEQ_LEN)]
        return np.stack([self._get(i)[which] for i in idxs])

    def close(self):
        self.cap.release()


def make_intervals(dur: float, win: float, hop: float) -> list[tuple[float, float]]:
    if dur <= win:
        return [(0.0, round(dur, 2))]
    starts = list(np.arange(0.0, dur - win + 1e-6, hop))
    if dur - win - starts[-1] >= 0.5:
        starts.append(dur - win)
    return [(round(float(s), 2), round(float(s) + win, 2)) for s in starts]


def predict_video_mobilstm(model, fs: FrameSource):
    ivs = make_intervals(fs.duration, VID_WIN, VID_HOP)
    probs = []
    for i in range(0, len(ivs), PRED_CHUNK):
        x = np.stack([fs.window_frames(s, e, 0) for s, e in ivs[i:i + PRED_CHUNK]])
        p = np.asarray(model.predict(x, batch_size=8, verbose=0))
        probs.append(p[:, 1])  # class order: [NonViolence, Violence]
    return ivs, np.concatenate(probs)


def mm_audio_spec(seg: np.ndarray):
    import librosa

    target = int(MM_SR * MM_DUR)
    if len(seg) == 0 or float(np.max(np.abs(seg))) < 1e-5:
        return np.zeros((MM_SPEC, MM_SPEC, 1), np.float32), 0.0
    seg = np.pad(seg, (0, target - len(seg))) if len(seg) < target else seg[:target]
    mel = librosa.feature.melspectrogram(y=seg, sr=MM_SR, n_fft=MM_NFFT, hop_length=MM_HOP, n_mels=MM_NMELS, fmax=MM_SR // 2)
    lm = librosa.power_to_db(mel, ref=np.max)
    lo, hi = lm.min(), lm.max()
    norm = (lm - lo) / (hi - lo) if hi - lo > 1e-6 else np.zeros_like(lm)
    return cv2.resize(norm, (MM_SPEC, MM_SPEC), interpolation=cv2.INTER_LINEAR)[..., None].astype(np.float32), 1.0


def predict_multimodal(model, fs: FrameSource, y44: np.ndarray):
    ivs = make_intervals(fs.duration, MM_WIN, MM_HOP_SEC)
    fused, vprob, aprob, present = [], [], [], []
    for i in range(0, len(ivs), PRED_CHUNK):
        vid, aud, mask = [], [], []
        for s, e in ivs[i:i + PRED_CHUNK]:
            vid.append(fs.window_frames(s, e, 1))
            spec, m = mm_audio_spec(y44[int(s * MM_SR):int(e * MM_SR)])
            aud.append(spec)
            mask.append([m])
        feed = {
            "video_input": np.stack(vid).astype(np.float32),
            "audio_input": np.stack(aud).astype(np.float32),
            "audio_mask_input": np.asarray(mask, np.float32),
        }
        try:
            preds = model.predict(feed, batch_size=8, verbose=0)
        except Exception:
            preds = model.predict([feed[n] for n in model.input_names], batch_size=8, verbose=0)
        if not isinstance(preds, dict):
            names = list(getattr(model, "output_names", []))
            preds = dict(zip(names, preds)) if isinstance(preds, (list, tuple)) else {"fused_output": preds}
        fused.append(np.asarray(preds["fused_output"])[:, 1])
        if "video_aux" in preds:
            vprob.append(np.asarray(preds["video_aux"])[:, 1])
        if "audio_aux" in preds:
            aprob.append(np.asarray(preds["audio_aux"])[:, 1])
        present.append(np.asarray(mask)[:, 0] > 0.5)
    extra = {
        "video_branch_prob": np.concatenate(vprob).round(4) if vprob else None,
        "audio_branch_prob": np.concatenate(aprob).round(4) if aprob else None,
        "audio_present": np.concatenate(present),
    }
    return ivs, np.concatenate(fused), extra


# --------------------------------------------------------------------------
# Diarization + fusion with audio-CNN windows
# --------------------------------------------------------------------------
def run_diarization(diarizer, y: np.ndarray) -> pd.DataFrame:
    import torch

    result = diarizer({"waveform": torch.from_numpy(y).unsqueeze(0), "sample_rate": SR})
    ann = getattr(result, "speaker_diarization", result)
    rows = [
        {"start_sec": round(float(t.start), 2), "end_sec": round(float(t.end), 2), "speaker": spk}
        for t, _, spk in ann.itertracks(yield_label=True)
    ]
    return pd.DataFrame(rows, columns=["start_sec", "end_sec", "speaker"])


def add_speaker_context(win_df: pd.DataFrame, turns_df: pd.DataFrame, overlap_min: float) -> pd.DataFrame:
    turns = turns_df.to_dict("records")
    ex = []
    for ws, we in zip(win_df["start_sec"], win_df["end_sec"]):
        dur: dict[str, float] = {}
        segs = []
        for t in turns:
            a, b = max(ws, t["start_sec"]), min(we, t["end_sec"])
            if b > a:
                dur[t["speaker"]] = dur.get(t["speaker"], 0.0) + (b - a)
                segs.append((a, b, t["speaker"]))
        ov = 0.0
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                if segs[i][2] != segs[j][2]:
                    o = min(segs[i][1], segs[j][1]) - max(segs[i][0], segs[j][0])
                    ov += max(o, 0.0)
        n, has_ov = len(dur), ov >= overlap_min
        ctx = ("non_vocal_impact_or_noise" if n == 0 else
               "multi_speaker_overlapped_altercation" if n >= 2 and has_ov else
               "multi_speaker_turn_taking" if n >= 2 else "single_speaker_vocal")
        ex.append({"speakers": ", ".join(sorted(dur)) or "NONE", "speaker_count": n,
                   "overlapped_sec": round(ov, 2), "overlapped_speech": has_ov, "acoustic_context": ctx})
    return pd.concat([win_df.reset_index(drop=True), pd.DataFrame(ex)], axis=1)


# --------------------------------------------------------------------------
# Events, scoring, plotting
# --------------------------------------------------------------------------
def merge_events(win_df: pd.DataFrame, thr: float) -> pd.DataFrame:
    pos = win_df[win_df["violence_prob"] >= thr].sort_values("start_sec")
    has_spk = "speakers" in win_df.columns
    events, cur = [], None
    for r in pos.to_dict("records"):
        spk = {s for s in str(r.get("speakers", "NONE")).split(", ") if s != "NONE"} if has_spk else set()
        if cur is not None and r["start_sec"] <= cur["end"]:
            cur["end"] = max(cur["end"], r["end_sec"])
            cur["probs"].append(r["violence_prob"])
            cur["spk"] |= spk
            if has_spk:
                cur["max_spk"] = max(cur["max_spk"], r["speaker_count"])
                cur["overlap"] = cur["overlap"] or bool(r["overlapped_speech"])
        else:
            if cur is not None:
                events.append(cur)
            cur = {"start": r["start_sec"], "end": r["end_sec"], "probs": [r["violence_prob"]], "spk": spk,
                   "max_spk": r.get("speaker_count", 0), "overlap": bool(r.get("overlapped_speech", False))}
    if cur is not None:
        events.append(cur)
    rows = []
    for e in events:
        row = {"event_start_sec": round(e["start"], 2), "event_end_sec": round(e["end"], 2),
               "duration_sec": round(e["end"] - e["start"], 2),
               "max_violence_prob": round(max(e["probs"]), 4),
               "mean_violence_prob": round(float(np.mean(e["probs"])), 4)}
        if has_spk:
            row.update(speakers=", ".join(sorted(e["spk"])) or "NONE", max_speaker_count=e["max_spk"],
                       any_overlapped_speech=e["overlap"])
        rows.append(row)
    return pd.DataFrame(rows)


def clip_score(probs) -> float:
    return float(np.mean(np.sort(np.asarray(probs))[::-1][:2]))


def plot_timeline(dur: float, y16: np.ndarray, results: dict, turns_df, thr: float):
    show_spec = len(y16) > 0
    panels = (["spec"] if show_spec else []) + ["prob"] + (["spk"] if turns_df is not None else [])
    ratios = {"spec": 1.3, "prob": 1.1, "spk": 0.85}
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.7 * len(panels) + 0.5), sharex=True,
                             gridspec_kw={"height_ratios": [ratios[p] for p in panels]}, squeeze=False)
    axes = axes[:, 0]
    for ax, kind in zip(axes, panels):
        if kind == "spec":
            ax.imshow(display_spec(y16), aspect="auto", origin="lower", extent=[0, len(y16) / SR, 0, N_MELS], cmap="magma")
            ax.set_ylabel("Mel bin")
            ax.set_title(f"Log-Mel spectrogram ({dur:.1f} s)")
        elif kind == "prob":
            for key, df in results.items():
                c = 0.5 * (df["start_sec"] + df["end_sec"])
                ax.plot(c, df["violence_prob"], marker="o", lw=2, color=COLORS[key], label=MODELS[key][0])
                ax.fill_between(c, 0, df["violence_prob"], where=df["violence_prob"] >= thr, color=COLORS[key], alpha=0.12)
            ax.axhline(thr, color="black", ls="--", alpha=0.65, label=f"threshold ({thr:.2f})")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("P(violence)")
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(alpha=0.25)
        else:
            if not turns_df.empty:
                spk = sorted(turns_df["speaker"].unique())
                idx = {s: i for i, s in enumerate(spk)}
                cols = plt.cm.tab10.colors
                for r in turns_df.itertuples(index=False):
                    ax.barh(idx[r.speaker], max(r.end_sec - r.start_sec, 0.05), left=r.start_sec, height=0.55,
                            color=cols[idx[r.speaker] % len(cols)], edgecolor="black", linewidth=0.5)
                ax.set_yticks(list(idx.values()))
                ax.set_yticklabels(spk)
            else:
                ax.set_yticks([0])
                ax.set_yticklabels(["No speech"])
            ax.set_ylabel("Speakers")
            ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    axes[-1].set_xlim(0, max(dur, 1e-3))
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.set_page_config(page_title="Violence Detection", page_icon="🔊", layout="wide")
st.title("🔊 Violence Detection")
st.caption("Audio CNN, video MoBiLSTM and multimodal fusion on a shared timeline. Treat results as a triage aid, not a verdict.")

with st.expander("About the models and their limits"):
    st.markdown(
        "- **Audio Mel-CNN** was trained on only 88 audio clips (46 violent, 42 non-violent) and this file is one "
        "cross-validation fold. Fold scores varied a lot (clip AUC 0.89 to 1.0 on about 17 clips each).\n"
        "- **Video MoBiLSTM** was trained on RLVS at 64x64. Its reported 96% comes from a random split that may contain "
        "duplicate or near-duplicate clips, so expect lower accuracy on footage from other sources.\n"
        "- **Multimodal model** was trained on RLVS, where clips with sound are mostly violent and clips without sound are "
        "mostly non-violent. It can use the presence of audio as a shortcut, so compare it with its two branch scores.\n"
        "- The three models use different window lengths and calibrations. A single threshold is only a rough guide, "
        "and a clip verdict from the two highest windows can drift upward on long recordings."
    )

with st.sidebar:
    st.header("Settings")
    model_dir = st.text_input("Model folder", value=str(APP_DIR))
    found = {k: find_model(model_dir, v[1]) for k, v in MODELS.items()}
    selected = []
    for k, (label, fname, needs_video) in MODELS.items():
        suffix = " (video files only)" if needs_video else ""
        if found[k] is None:
            st.checkbox(f"{label}{suffix}", value=False, disabled=True, key=f"use_{k}", help=f"{fname} not found")
            st.caption(f"❌ {fname} not found")
        elif st.checkbox(f"{label}{suffix}", value=True, key=f"use_{k}"):
            selected.append(k)
    threshold = st.slider("Violence threshold", 0.05, 0.95, 0.50, 0.05)

    st.divider()
    use_diar = st.checkbox("Speaker diarization (pyannote 3.1)", value=False, help="Fuses speaker turns with the Audio Mel-CNN windows.")
    hf_token, clustering_thr, overlap_min = "", 0.75, 0.25
    if use_diar:
        hf_token = st.text_input("Hugging Face token", type="password", value=os.environ.get("HF_TOKEN", ""),
                                 help="Accept the conditions for pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0 first.")
        clustering_thr = st.slider("Clustering threshold", 0.50, 0.95, 0.75, 0.05)
        overlap_min = st.slider("Min overlapped speech (s)", 0.05, 1.0, 0.25, 0.05)

if shutil.which("ffmpeg") is None:
    st.error("ffmpeg was not found on PATH. Install ffmpeg and restart the app.")
    st.stop()

uploaded = st.file_uploader("Upload an audio or video file", type=sorted(AUDIO_EXTS | VIDEO_EXTS))

if uploaded is not None:
    ext = Path(uploaded.name).suffix.lower().lstrip(".")
    is_video = ext in VIDEO_EXTS
    (st.video if is_video else st.audio)(uploaded.getvalue())

    if st.button("Analyze", type="primary"):
        run_keys = [k for k in selected if is_video or not MODELS[k][2]]
        skipped = [MODELS[k][0] for k in selected if k not in run_keys]
        if skipped:
            st.info(f"Skipped (need a video file): {', '.join(skipped)}")
        if not run_keys and not use_diar:
            st.error("Select at least one model that can run on this file.")
            st.stop()
        if use_diar and not hf_token.strip():
            st.error("Enter a Hugging Face token or turn diarization off.")
            st.stop()

        tmp_path, fs = None, None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name

            has_video = False
            if is_video:
                fs = FrameSource(tmp_path)
                if fs.ok and fs.duration > 0:
                    has_video = True
                else:  # e.g. an audio-only .mp4: fall back to audio analysis
                    fs.close()
                    fs = None
                    st.info("No readable video stream in this file: analysing the audio only.")
            if not has_video:
                dropped = [MODELS[k][0] for k in run_keys if MODELS[k][2]]
                run_keys = [k for k in run_keys if not MODELS[k][2]]
                if is_video and dropped:
                    st.info(f"Skipped (no video stream): {', '.join(dropped)}")
                if not run_keys and not use_diar:
                    st.error("Select the Audio Mel-CNN or diarization to analyse a file without a video stream.")
                    st.stop()

            need_16k = "audio" in run_keys or use_diar
            y16 = highpass_filter(decode_audio(tmp_path, SR)) if (need_16k or not has_video) else np.zeros(0, np.float32)
            dur = fs.duration if has_video else (len(y16) / SR if len(y16) else 0.0)

            if not has_video and len(y16) < SR // 2:
                st.error("This file has no readable video and less than 0.5 s of audio: nothing to analyse.")
                st.stop()
            if need_16k and len(y16) < SR // 2:
                if "audio" in run_keys:
                    st.warning("No usable audio stream (shorter than 0.5 s): Audio Mel-CNN skipped.")
                    run_keys.remove("audio")
                if use_diar:
                    st.warning("Speaker diarization skipped: no usable audio.")
                use_diar_now = False
            else:
                use_diar_now = use_diar
            if not run_keys and not use_diar_now:
                st.error("Nothing left to run: this file has no usable audio and only audio-based options are selected.")
                st.stop()

            results: dict[str, pd.DataFrame] = {}
            if "audio" in run_keys:
                with st.spinner("Audio Mel-CNN..."):
                    ivs, p, silent = predict_audio_cnn(load_keras_model(str(found["audio"])), y16)
                    results["audio"] = pd.DataFrame({"start_sec": [a for a, _ in ivs], "end_sec": [b for _, b in ivs],
                                                     "violence_prob": p.round(4), "silent_window": silent})
            if "video" in run_keys:
                with st.spinner("Video MoBiLSTM..."):
                    ivs, p = predict_video_mobilstm(load_keras_model(str(found["video"])), fs)
                    results["video"] = pd.DataFrame({"start_sec": [a for a, _ in ivs], "end_sec": [b for _, b in ivs],
                                                     "violence_prob": p.round(4)})
            if "multi" in run_keys:
                with st.spinner("Multimodal fusion model..."):
                    y44 = decode_audio(tmp_path, MM_SR)
                    ivs, p, extra = predict_multimodal(load_keras_model(str(found["multi"])), fs, y44)
                    df = pd.DataFrame({"start_sec": [a for a, _ in ivs], "end_sec": [b for _, b in ivs],
                                       "violence_prob": p.round(4)})
                    for name, vals in extra.items():
                        if vals is not None:
                            df[name] = vals
                    results["multi"] = df

            if fs is not None and fs.failed:
                st.warning(f"{fs.failed} frame read(s) failed and were replaced by the previous frame or a black frame.")

            turns_df = None
            if use_diar_now:
                with st.spinner("Speaker diarization (can be slow on CPU)..."):
                    turns_df = run_diarization(load_diarizer(hf_token.strip(), clustering_thr), y16)
                if "audio" in results:
                    results["audio"] = add_speaker_context(results["audio"], turns_df, overlap_min)

            st.session_state["result"] = {"name": uploaded.name, "dur": dur, "y16": y16 if need_16k else np.zeros(0, np.float32),
                                          "results": results, "turns_df": turns_df}
        except subprocess.CalledProcessError as exc:
            st.error(f"ffmpeg could not decode this file: {exc.stderr.decode(errors='ignore')[:300]}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
        finally:
            if fs is not None:
                fs.close()
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

res = st.session_state.get("result")
if res and uploaded is not None and res["name"] == uploaded.name:
    results, turns_df = res["results"], res["turns_df"]
    if not results and turns_df is None:
        st.warning("Nothing to show.")
    else:
        if results:
            rows = []
            for k, df in results.items():
                s = clip_score(df["violence_prob"])
                rows.append({"Model": MODELS[k][0], "Verdict": "VIOLENCE" if s >= threshold else "NON-VIOLENCE",
                             "Clip score (top-2 mean)": round(s, 3), "Max window prob": round(float(df["violence_prob"].max()), 3),
                             "Violent windows": f"{int((df['violence_prob'] >= threshold).sum())}/{len(df)}"})
            cols = st.columns(len(rows))
            for c, r in zip(cols, rows):
                c.metric(r["Model"], r["Verdict"], f"score {r['Clip score (top-2 mean)']:.3f}", delta_color="off")
            st.dataframe(pd.DataFrame(rows), hide_index=True)

            if "multi" in results:
                mm = results["multi"]
                if "audio_present" in mm and not mm["audio_present"].any():
                    st.warning("No audio was detected, so the multimodal model is effectively video-only here. In its "
                               "training data clips without sound were mostly non-violent, so low scores on silent clips "
                               "say little.")
                else:
                    st.caption("The multimodal model saw audio presence as a cue during training (most RLVS clips with "
                               "sound were violent). Check its branch scores before trusting a violent verdict.")
                if {"video_branch_prob", "audio_branch_prob"} <= set(mm.columns):
                    disagree = int(((mm["violence_prob"] >= threshold) & (mm["video_branch_prob"] < threshold)
                                    & (mm["audio_branch_prob"] < threshold)).sum())
                    if disagree:
                        st.warning(f"In {disagree} window(s) the fused score is above the threshold while both branch "
                                   "scores are below it. Treat those windows with caution.")

            fig = plot_timeline(res["dur"], res["y16"], results, turns_df, threshold)
            st.pyplot(fig)
            plt.close(fig)

            tabs = st.tabs([MODELS[k][0] for k in results] + (["Speaker turns"] if turns_df is not None else []))
            stem = Path(res["name"]).stem
            for tab, (k, df) in zip(tabs, results.items()):
                with tab:
                    ev = merge_events(df, threshold)
                    st.subheader("Violent events")
                    st.dataframe(ev, hide_index=True) if not ev.empty else st.info("No windows exceeded the threshold.")
                    st.subheader("Window scores")
                    st.dataframe(df.assign(is_violent=df["violence_prob"] >= threshold), hide_index=True)
                    c1, c2 = st.columns(2)
                    c1.download_button("Window scores (CSV)", df.to_csv(index=False).encode(), f"{stem}_{k}_windows.csv", "text/csv", key=f"dw_{k}")
                    c2.download_button("Events (CSV)", ev.to_csv(index=False).encode(), f"{stem}_{k}_events.csv", "text/csv", key=f"de_{k}")
            if turns_df is not None:
                with tabs[-1]:
                    st.dataframe(turns_df, hide_index=True)
        else:
            st.subheader("Speaker turns")
            st.dataframe(turns_df, hide_index=True)
elif uploaded is None:
    st.info("Upload a file to begin.")
