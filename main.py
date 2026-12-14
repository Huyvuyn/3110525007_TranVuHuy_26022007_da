from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import da1_clt
import da2_scores
import da3_regression
import da4_csv_stats

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Tổng hợp 4 Dự án Python — Trần Vũ Huy (3110525007)")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

app.include_router(da1_clt.router)
app.include_router(da2_scores.router)
app.include_router(da3_regression.router)
app.include_router(da4_csv_stats.router)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="home.html", context={"active_page": "home"})


@app.get("/health")
async def health():
    return {"status": "ok"}