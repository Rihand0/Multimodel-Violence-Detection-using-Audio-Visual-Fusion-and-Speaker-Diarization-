# Multimodal Violence Detection

A research project for detecting violence in audio and video. It includes a Streamlit app for analyzing audio/video files with trained models, plus Jupyter notebooks for dataset preparation, exploratory analysis, and model development.

> **Important:** Treat model outputs as a triage aid, not a verdict. The models have dataset and evaluation limitations; see [Limitations](#limitations).

## Features

- Analyze audio, video, or both with the available models.
- View violence scores over time and threshold-based event intervals.
- Export window scores and detected events as CSV files.
- Optionally run speaker diarization and view speaker turns.

## Models

| Model | File | Input |
| --- | --- | --- |
| Audio Mel-CNN | `best_mel_violence_cnn_keras.h5` | Audio |
| Video MoBiLSTM | `MoBiLSTM_model.h5` | Video |
| Multimodal audio + video | `multimodal_audio_video_violence.h5` | Audio and video |

Keep the model files in the project folder or place them in a `models/` subfolder. In the app sidebar, set **Model folder** to the folder containing the models.

## Setup

### Requirements

- Python and the packages listed in [`requirements.txt`](requirements.txt)
- [FFmpeg](https://ffmpeg.org/) installed and available on `PATH`

### Install and run

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell prevents environment activation, you can run the install and app commands using the Python executable inside `.venv` without activating it.

## Using the app

1. Open the local Streamlit URL printed in the terminal.
2. In the sidebar, select one or more models and set the violence threshold.
3. Upload an audio file (`wav`, `mp3`, `m4a`, or `flac`) or video file (`mp4`, `mkv`, `avi`, or `mov`).
4. Select **Analyze** to view the timeline, window scores, and detected events.
5. Download window scores or event intervals as CSV files.

Video models require a video input. The app skips audio-only models when the uploaded file has no audio stream.

### Optional speaker diarization

Speaker diarization uses the `pyannote/speaker-diarization-3.1` pipeline. Enable it in the sidebar and provide a Hugging Face access token. Before use, accept the access conditions for `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0` on Hugging Face.

To provide the token through the current PowerShell session instead of entering it in the app:

```powershell
$env:HF_TOKEN = "hf_your_token_here"
streamlit run app.py
```

Do not commit your token or place it in source code.

## Notebooks

The [`Notebooks/`](Notebooks/) folder contains notebooks for dataset preparation, exploratory data analysis, audio violence detection with diarization, video MoBiLSTM detection, and multimodal audio-video detection.

Training datasets are not included. Dataset paths in the notebooks may need to be updated for your machine and the datasets you have access to.

## Limitations

- The audio model was trained on a small set of 88 clips; its cross-validation results varied between folds.
- The video model's reported score came from a random split that may include duplicate or near-duplicate clips. Performance may be lower on unrelated footage.
- The multimodal model may learn correlations between audio presence and labels in its training data instead of robust violence cues.
- The models use different window lengths and score calibrations. A single threshold is approximate, and scores can vary with recording length and source.

Do not use these predictions as the sole basis for safety, disciplinary, legal, or other high-impact decisions.
