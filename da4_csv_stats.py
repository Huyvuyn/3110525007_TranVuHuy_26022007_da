from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from uuid import uuid4
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "data" / "sample_data.csv"

MAX_FILE_SIZE = 15 * 1024 * 1024
MAX_ROWS = 300_000
MAX_COLUMNS = 200
MAX_SESSIONS = 12

STAT_LABELS = {
    "count": "Số hợp lệ",
    "missing": "Số thiếu",
    "mean": "Trung bình",
    "std": "Độ lệch chuẩn",
    "min": "Nhỏ nhất",
    "q1": "Q1",
    "median": "Trung vị",
    "q3": "Q3",
    "max": "Lớn nhất",
    "nunique": "Giá trị khác nhau",
}

_SESSIONS: OrderedDict[str, dict] = OrderedDict()
templates = Jinja2Templates(directory=BASE_DIR / "templates")
router = APIRouter(tags=["DA4 - Thong ke CSV"])


class TableReq(BaseModel):
    session_id: str
    columns: list[str]
    table_size: int = 10
    show_index: bool = False


class StatsReq(BaseModel):
    session_id: str
    columns: list[str]
    statistics: list[str]


def _clean_val(val):
    if pd.isna(val):
        return None
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return None if (np.isnan(val) or np.isinf(val)) else round(float(val), 4)
    return str(val)


def _read_csv(content: bytes, separator: str, decimal: str) -> pd.DataFrame:
    if len(content) > MAX_FILE_SIZE:
        raise ValueError("File vượt giới hạn 15 MB.")
    for enc in ["utf-8-sig", "utf-8", "cp1258", "latin1"]:
        try:
            opts = dict(encoding=enc, decimal=decimal)
            opts.update(sep=None, engine="python") if separator == "auto" else opts.update(sep=separator)
            df = pd.read_csv(BytesIO(content), **opts)
            if df.empty:
                raise ValueError("File không chứa dữ liệu.")
            if len(df) > MAX_ROWS:
                raise ValueError(f"File vượt giới hạn {MAX_ROWS:,} dòng.")
            if df.shape[1] > MAX_COLUMNS:
                raise ValueError(f"File vượt giới hạn {MAX_COLUMNS} cột.")
            return df
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise ValueError("Không đọc được CSV; kiểm tra mã hóa và dấu phân cách.")


def _meta(sid: str, name: str, df: pd.DataFrame) -> dict:
    return {
        "session_id": sid,
        "file_name": name,
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "all_columns": [str(c) for c in df.columns],
        "numeric_columns": [str(c) for c in df.select_dtypes(include=np.number).columns],
        "summary": [
            {
                "column": str(c),
                "dtype": str(df[c].dtype),
                "valid": int(df[c].notna().sum()),
                "missing": int(df[c].isna().sum()),
                "nunique": int(df[c].nunique(dropna=True)),
            }
            for c in df.columns
        ],
    }


def _store(name: str, content: bytes, sep: str, dec: str) -> dict:
    df = _read_csv(content, sep, dec)
    sid = uuid4().hex
    _SESSIONS[sid] = {"name": name, "content": content, "df": df}
    _SESSIONS.move_to_end(sid)
    while len(_SESSIONS) > MAX_SESSIONS:
        _SESSIONS.popitem(last=False)
    return _meta(sid, name, df)


def _get_df(sid: str) -> pd.DataFrame:
    item = _SESSIONS.get(sid)
    if not item:
        raise HTTPException(status_code=404, detail="Phiên dữ liệu không tồn tại; hãy tải lại CSV.")
    _SESSIONS.move_to_end(sid)
    return item["df"]


@router.get("/da4", response_class=HTMLResponse)
async def da4_page(request: Request):
    return templates.TemplateResponse(request=request, name="da4.html", context={"active_page": "da4"})


@router.post("/da4/api/upload")
async def da4_upload(file: UploadFile = File(...), separator: str = Form("auto"), decimal: str = Form(".")):
    try:
        content = await file.read()
        return _store(file.filename or "uploaded.csv", content, separator, decimal)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/da4/api/load-sample")
async def da4_load_sample(separator: str = Form("auto"), decimal: str = Form(".")):
    try:
        return _store("sample_data.csv", SAMPLE_CSV.read_bytes(), separator, decimal)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/da4/api/reload")
async def da4_reload(session_id: str = Form(...), separator: str = Form("auto"), decimal: str = Form(".")):
    item = _SESSIONS.get(session_id)
    if not item:
        raise HTTPException(status_code=404, detail="Phiên không tồn tại; hãy upload lại file.")
    try:
        item["df"] = _read_csv(item["content"], separator, decimal)
        return _meta(session_id, item["name"], item["df"])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/da4/api/table")
async def da4_table(req: TableReq):
    df = _get_df(req.session_id)
    cols = [c for c in req.columns if c in df.columns] or list(df.columns)
    sub = df.loc[:, cols].head(max(1, min(req.table_size, 100)))
    headers = (["#"] if req.show_index else []) + [str(c) for c in sub.columns]
    rows = [([int(i)] if req.show_index else []) + [_clean_val(v) for v in r.tolist()] for i, r in sub.iterrows()]
    return {"headers": headers, "rows": rows, "count": len(rows)}


@router.post("/da4/api/stats")
async def da4_stats(req: StatsReq):
    df = _get_df(req.session_id)
    cols = [c for c in req.columns if c in df.columns] or list(df.columns)
    stats = [s for s in req.statistics if s in STAT_LABELS]
    if not stats:
        raise HTTPException(status_code=400, detail="Hãy chọn ít nhất một thống kê.")

    def calc(series: pd.Series, st: str):
        if st == "count":
            return int(series.count())
        if st == "missing":
            return int(series.isna().sum())
        if st == "nunique":
            return int(series.nunique(dropna=True))
        num = pd.to_numeric(series, errors="coerce")
        if num.notna().sum() == 0:
            return None
        mapping = {
            "mean": num.mean, "std": num.std, "min": num.min,
            "q1": lambda: num.quantile(0.25), "median": num.median,
            "q3": lambda: num.quantile(0.75), "max": num.max,
        }
        return _clean_val(mapping[st]())

    headers = ["Biến"] + [STAT_LABELS[s] for s in stats]
    rows = [[str(col)] + [calc(df[col], s) for s in stats] for col in cols]
    return {"headers": headers, "rows": rows}


@router.get("/da4/api/chart.png")
async def da4_chart(
    session_id: str = Query(...),
    chart_type: str = Query("hist"),
    x_col: str = Query(""),
    y_col: str = Query(...),
    bins: int = Query(20, ge=5, le=100),
    width: float = Query(9.0, ge=5.0, le=16.0),
    height: float = Query(5.0, ge=3.0, le=10.0),
):
    df = _get_df(session_id)
    if y_col not in df.columns:
        raise HTTPException(status_code=400, detail="Cột trục Y không hợp lệ.")
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAF9F6")
    try:
        if chart_type == "hist":
            vals = pd.to_numeric(df[y_col], errors="coerce").dropna()
            ax.hist(vals, bins=bins, color="#1E3A5F", edgecolor="#FFFFFF", alpha=0.85)
            ax.set(xlabel=y_col, ylabel="Tần số", title=f"Histogram của {y_col}")
        elif chart_type == "box":
            vals = pd.to_numeric(df[y_col], errors="coerce").dropna()
            ax.boxplot(vals)
            ax.set_xticks([1])
            ax.set_xticklabels([y_col])
            ax.set(ylabel="Giá trị", title=f"Boxplot của {y_col}")
        elif chart_type in {"scatter", "line"}:
            data = df[[x_col, y_col]].copy()
            data[y_col] = pd.to_numeric(data[y_col], errors="coerce")
            data = data.dropna()
            if chart_type == "scatter":
                ax.scatter(data[x_col], data[y_col], color="#1E3A5F", alpha=0.78)
            else:
                ax.plot(data[x_col], data[y_col], color="#1E3A5F", marker="o", markersize=4)
            ax.set(xlabel=x_col, ylabel=y_col, title=f"{y_col} theo {x_col}")
        else:
            data = df[[x_col, y_col]].copy()
            data[y_col] = pd.to_numeric(data[y_col], errors="coerce")
            grouped = data.dropna().groupby(x_col)[y_col].mean().head(30)
            grouped.plot(kind="bar", ax=ax, color="#1E3A5F")
            ax.set(xlabel=x_col, ylabel=f"Trung bình {y_col}", title=f"Trung bình {y_col} theo {x_col}")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=130)
        buf.seek(0)
        return StreamingResponse(buf, media_type="image/png", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        plt.close(fig)