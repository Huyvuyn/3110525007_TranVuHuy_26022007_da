from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "linear_regression.joblib"

templates = Jinja2Templates(directory=BASE_DIR / "templates")
router = APIRouter(tags=["DA3 - Hoi quy Tuyen tinh"])

_ARTIFACT = None


def load_artifact() -> dict:
    global _ARTIFACT
    if _ARTIFACT is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Chưa có mô hình: {MODEL_PATH}. Hãy chạy scripts/da3_train_model.py.")
        _ARTIFACT = joblib.load(MODEL_PATH)
    return _ARTIFACT


@router.get("/da3", response_class=HTMLResponse)
async def da3_page(request: Request):
    model_ready = MODEL_PATH.exists()
    metrics = load_artifact()["metrics"] if model_ready else None
    sklearn_ver = load_artifact()["sklearn_version"] if model_ready else ""
    return templates.TemplateResponse(
        request=request,
        name="da3.html",
        context={
            "active_page": "da3",
            "model_ready": model_ready,
            "metrics": metrics,
            "sklearn_version": sklearn_ver,
        },
    )


@router.get("/da3/api/predict")
async def da3_predict(
    hours_studied: float = Query(6.0, ge=0.0, le=20.0),
    attendance: float = Query(80.0, ge=50.0, le=100.0),
    assignments_completed: int = Query(7, ge=0, le=10),
    previous_score: float = Query(6.5, ge=0.0, le=10.0),
):
    try:
        art = load_artifact()
        values = {
            "hours_studied": hours_studied,
            "attendance": attendance,
            "assignments_completed": assignments_completed,
            "previous_score": previous_score,
        }
        cols = art["feature_names"]
        frame = pd.DataFrame([[values[name] for name in cols]], columns=cols)
        pred = float(np.clip(float(art["model"].predict(frame)[0]), 0.0, 10.0))
        return {"predicted_score": round(pred, 2), "metrics": art["metrics"]}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))