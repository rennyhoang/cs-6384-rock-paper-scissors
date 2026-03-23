# Rock Paper Scissors

Interactive web app for playing Rock Paper Scissors against a computer using live hand gesture recognition via webcam.

Uses [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) for keypoint detection and a TFLite neural network classifier trained on hand poses.

## Setup

**Prerequisites:** Python 3.10, [pyenv](https://github.com/pyenv/pyenv) recommended.

```bash
# Clone with the model submodule
git clone --recurse-submodules <repo-url>
cd rps

# Install Python 3.10.12 (if using pyenv)
pyenv install 3.10.12

# Create and activate virtual environment
python -m venv env
source env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Run

```bash
source env/bin/activate
uvicorn server:app --host 0.0.0.0 --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## How to play

1. Allow camera access when prompted
2. Hold your hand in front of the webcam — the app detects **Rock** ✊, **Paper** ✋, or **Scissors** ✌️ in real time
3. Click **Play**, hold your gesture during the 3-second countdown
4. At "GO" your gesture is locked in against the computer's random choice

## Model

The classifier lives in `CS6384-Rock-Paper-Scissors/model/keypoint_classifier/`. It is a small dense network (~1100 parameters) trained on 21 MediaPipe hand landmarks, achieving ~96% validation accuracy.
