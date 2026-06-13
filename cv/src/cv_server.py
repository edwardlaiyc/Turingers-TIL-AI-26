"""Runs the CV server."""

# Unless you want to do something special with the server, you shouldn't need
# to change anything in this file.


import base64
import os
import time
import uuid
from typing import Any

from cv_manager import CVManager
from fastapi import FastAPI, Request

app = FastAPI()
manager = CVManager()

SAVE_DIR = "/workspace/test_images"
os.makedirs(SAVE_DIR, exist_ok=True)


@app.post("/cv")
async def cv(request: Request) -> dict[str, list[list[dict[str, Any]]]]:
    """Performs CV object detection on image frames.

    Args:
        request: The API request. Contains a list of images, encoded in
            base-64.

    Returns:
        A `dict` with a single key, `"predictions"`, mapping to a `list` of
        `dict`s containing your CV model's predictions, in the same order as
        which appears in `request`. See `cv/README.md` for the expected format.
    """

    inputs_json = await request.json()

    images = [base64.b64decode(inst["b64"]) for inst in inputs_json["instances"]]

    ts = int(time.time() * 1000)
    for i, img_bytes in enumerate(images):
        path = os.path.join(SAVE_DIR, f"{ts}_{uuid.uuid4().hex[:8]}_{i}.jpg")
        with open(path, "wb") as f:
            f.write(img_bytes)

    predictions = manager.cv_batch(images)

    return {"predictions": predictions}


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint for your model."""
    return {"message": "health ok"}
