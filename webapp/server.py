"""Oculus screening research demo with a FastAPI backend.

Run:  python -m webapp.server
Then open http://127.0.0.1:7860
"""

from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

if __package__:
    from .models import GRADE_NAMES, load_stage1, load_stage2, predict_dr, predict_grade
    from .preprocessing import IMG_SIZE, looks_preprocessed, preprocess
    from .quality import check_quality
else:
    from models import GRADE_NAMES, load_stage1, load_stage2, predict_dr, predict_grade
    from preprocessing import IMG_SIZE, looks_preprocessed, preprocess
    from quality import check_quality

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm Stage 1 so the first Analyse click isn't a cold load.
    model, info, threshold, source = load_stage1()
    if model is None:
        print(f"[oculus] Stage 1 not ready: {info}")
    else:
        print(f"[oculus] Stage 1 ready: {info} · threshold {threshold:.4f} ({source})")
    yield


app = FastAPI(title="Oculus DR Screening", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=STATIC), name="assets")


def _pil_to_data_url(img: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def _quality_score(warnings: list[str]) -> float:
    if not warnings:
        return 0.92
    return max(0.25, 0.92 - 0.18 * len(warnings))


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    _, info1, threshold, source = load_stage1()
    stage2, info2 = load_stage2()
    return {
        "stage1": info1,
        "threshold": threshold,
        "threshold_source": source,
        "stage2": info2,
        "stage2_ready": stage2 is not None,
    }


@app.post("/api/analyse")
async def analyse(
    image: UploadFile = File(...),
    already_processed: str = Form("false"),
):
    raw = await image.read()
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return JSONResponse({"error": "Could not read that image. Use JPG or PNG."}, status_code=400)

    warnings = check_quality(pil)
    q = _quality_score(warnings)
    skip_preprocess = str(already_processed).lower() in {"1", "true", "yes", "on"}

    if skip_preprocess:
        processed = pil.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
        processed_note = "Preprocessing skipped"
    else:
        detected_preprocessed = looks_preprocessed(np.asarray(pil))
        processed = preprocess(pil, already_processed=detected_preprocessed)
        processed_note = ("Image appears preprocessed" if detected_preprocessed
                          else "Ben Graham · border crop and edge mask")

    stage1, info1, threshold, _ = load_stage1()
    if stage1 is None:
        return JSONResponse(
            {
                "error": f"Stage 1 model unavailable: {info1}",
                "warnings": warnings,
                "quality": q,
                "processed_url": _pil_to_data_url(processed),
                "processed_note": processed_note,
            },
            status_code=503,
        )

    p_dr = predict_dr(stage1, processed)
    has_dr = p_dr >= threshold

    stage2, info2 = load_stage2()
    grades = None
    grade_conf = None
    best_grade = None
    best_name = None

    if stage2 is not None and has_dr:
        probs = predict_grade(stage2, processed)
        best_grade = max(probs, key=probs.get)
        best_name = GRADE_NAMES[best_grade]
        grade_conf = probs[best_grade]
        grades = [
            {
                "grade": g,
                "name": GRADE_NAMES[g],
                "prob": probs[g],
            }
            for g in (1, 2, 3, 4)
        ]

    if has_dr:
        if best_name:
            headline = f"DR flagged · {best_name}"
            detail = f"Model score {p_dr:.1%} (threshold {threshold:.1%})."
            badge = "DR-positive"
        else:
            headline = "DR flagged"
            detail = (
                f"DR score {p_dr:.1%} (threshold {threshold:.1%}). "
                "Stage 2 grading model not loaded yet."
            )
            badge = "DR-positive"
    else:
        headline = "No DR detected"
        detail = (
            f"DR score {p_dr:.1%} is below the decision threshold "
            f"({threshold:.1%})."
        )
        badge = "Below DR threshold"

    return {
        "warnings": warnings,
        "quality": q,
        "processed_url": _pil_to_data_url(processed),
        "processed_note": processed_note,
        "p_dr": p_dr,
        "threshold": threshold,
        "has_dr": has_dr,
        "headline": headline,
        "detail": detail,
        "badge": badge,
        "stage1_info": info1,
        "stage2_info": info2,
        "stage2_ready": stage2 is not None,
        "grade_conf": grade_conf,
        "grades": grades,
        "best_grade": best_grade,
        "best_name": best_name,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860, reload=False)
