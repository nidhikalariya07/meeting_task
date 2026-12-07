import json
import os
import tempfile

import joblib
import whisper
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from extractor import extract_tasks

app = FastAPI(title="Meeting Task Assignment")
models = joblib.load("models.joblib")
stt_model = whisper.load_model("base")


@app.get("/")
def health():
    return {"status": "running"}


@app.post("/process-meeting")
async def process_meeting(audio: UploadFile = File(...), team_members: str = Form(...)):
    ext = os.path.splitext(audio.filename)[1].lower()
    if ext not in [".wav", ".mp3", ".m4a"]:
        raise HTTPException(400, "Upload a .wav, .mp3 or .m4a file")
    team = json.loads(team_members)

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f:
        f.write(await audio.read())
        path = f.name
    try:
        transcript = stt_model.transcribe(path)["text"]
    finally:
        os.remove(path)

    return {"transcript": transcript, "tasks": extract_tasks(transcript, team, models)}

