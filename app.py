from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import mediapipe as mp
import uvicorn

app = FastAPI(title="Cloud Sleep Detection API 😴")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EAR_THRESHOLD = 0.25


def calculate_ear(eye_points, landmarks, w, h):
    points = []
    for idx in eye_points:
        lm = landmarks.landmark[idx]
        points.append((int(lm.x * w), int(lm.y * h)))

    p1, p2, p3, p4, p5, p6 = points

    vertical1 = np.linalg.norm(np.array(p2) - np.array(p6))
    vertical2 = np.linalg.norm(np.array(p3) - np.array(p5))
    horizontal = np.linalg.norm(np.array(p1) - np.array(p4))

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear


@app.get("/")
def home():
    return {"message": "Cloud Sleep Detection Running 🚀"}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):

    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return {"status": "No face detected"}

    h, w, _ = image.shape
    landmarks = results.multi_face_landmarks[0]

    left_ear = calculate_ear(LEFT_EYE, landmarks, w, h)
    right_ear = calculate_ear(RIGHT_EYE, landmarks, w, h)
    avg_ear = (left_ear + right_ear) / 2

    status = "Drowsy 😴" if avg_ear < EAR_THRESHOLD else "Awake 🙂"

    return {
        "average_ear": float(avg_ear),
        "status": status
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=10000)
