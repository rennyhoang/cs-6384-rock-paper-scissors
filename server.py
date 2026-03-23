#!/usr/bin/env python3
"""
Rock Paper Scissors Web App Server
Uses MediaPipe + TFLite keypoint classifier for hand gesture recognition.
"""

import sys
import base64
import json
import os

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

# Add the classifier module to path
MODEL_DIR = os.path.join(os.path.dirname(__file__), "CS6384-Rock-Paper-Scissors")
sys.path.insert(0, MODEL_DIR)
from model.keypoint_classifier.keypoint_classifier import KeyPointClassifier

# ── Model setup ────────────────────────────────────────────────────────────────
TFLITE_PATH = os.path.join(
    MODEL_DIR, "model", "keypoint_classifier", "keypoint_classifier.tflite"
)
LABELS = ["Rock", "Paper", "Scissors"]
GESTURES_EMOJI = {"Rock": "✊", "Paper": "✋", "Scissors": "✌️"}

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)
classifier = KeyPointClassifier(model_path=TFLITE_PATH)


# ── Preprocessing (mirrors app.py logic) ───────────────────────────────────────
def calc_landmark_list(image, landmarks):
    h, w = image.shape[:2]
    return [
        [min(int(lm.x * w), w - 1), min(int(lm.y * h), h - 1)]
        for lm in landmarks.landmark
    ]


def pre_process_landmark(landmark_list):
    base_x, base_y = landmark_list[0]
    flat = []
    for x, y in landmark_list:
        flat.extend([x - base_x, y - base_y])
    max_val = max(abs(v) for v in flat)
    if max_val == 0:
        return flat
    return [v / max_val for v in flat]


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI()

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@app.get("/")
async def root():
    with open(os.path.join(STATIC_DIR, "index.html"), "r") as f:
        return HTMLResponse(content=f.read())


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)

            if msg.get("type") != "frame":
                continue

            # Decode base64 JPEG frame
            img_data = base64.b64decode(msg["data"])
            nparr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_text(json.dumps({"detected": False}))
                continue

            # MediaPipe expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            if results.multi_hand_landmarks is None:
                await websocket.send_text(json.dumps({"detected": False}))
                continue

            hand_landmarks = results.multi_hand_landmarks[0]
            landmark_list = calc_landmark_list(frame, hand_landmarks)
            processed = pre_process_landmark(landmark_list)
            gesture_id = int(classifier(processed))
            gesture = LABELS[gesture_id]

            # Get softmax probabilities for confidence display
            interpreter = classifier.interpreter
            out_idx = classifier.output_details[0]["index"]
            probs = interpreter.get_tensor(out_idx)[0].tolist()
            confidence = float(probs[gesture_id])

            # Normalize landmark coords to [0,1] for client-side drawing
            h, w = frame.shape[:2]
            norm_landmarks = [[x / w, y / h] for x, y in landmark_list]

            await websocket.send_text(json.dumps({
                "detected": True,
                "gesture": gesture,
                "gesture_id": gesture_id,
                "confidence": round(confidence, 3),
                "landmarks": norm_landmarks,
            }))

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"WebSocket error: {e}")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
