from pathlib import Path
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=BASE_DIR / "templates")
router = APIRouter(tags=["DA1 - Mo phong CLT"])


@router.get("/da1", response_class=HTMLResponse)
async def da1_page(request: Request):
    video_exists = (BASE_DIR / "static" / "video" / "clt_simulation.mp4").exists()
    return templates.TemplateResponse(
        request=request,
        name="da1.html",
        context={"active_page": "da1", "video_exists": video_exists},
    )
