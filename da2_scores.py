from io import BytesIO
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "scores.csv"
SCORE_COLUMNS = ["attendance", "assignment", "midterm", "final"]

templates = Jinja2Templates(directory=BASE_DIR / "templates")
router = APIRouter(tags=["DA2 - Dashboard Diem SV"])


def get_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df[SCORE_COLUMNS] = df[SCORE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    for col in ["student_id", "full_name", "class_name"]:
        df[col] = df[col].astype(str).str.strip()
    df = df.drop_duplicates(subset="student_id", keep="last").dropna(subset=SCORE_COLUMNS)
    valid = df[SCORE_COLUMNS].apply(lambda col: col.between(0, 10)).all(axis=1)
    df = df.loc[valid].reset_index(drop=True)
    df["total_score"] = (0.10 * df["attendance"] + 0.20 * df["assignment"] + 0.30 * df["midterm"] + 0.40 * df["final"]).round(2)
    df["classification"] = pd.cut(df["total_score"], bins=[-0.01, 4.0, 5.5, 7.0, 8.5, 10.01], labels=["Kém", "Yếu", "Trung bình", "Khá", "Giỏi"], right=False)
    df["status"] = df["total_score"].ge(4.0).map({True: "Đạt", False: "Không đạt"})
    return df


def filter_scores(df: pd.DataFrame, class_name: str | None) -> pd.DataFrame:
    return df.copy() if not class_name else df.loc[df["class_name"] == class_name].copy()


def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"student_count": 0, "mean_score": 0, "highest_score": 0, "pass_rate": 0}
    return {
        "student_count": int(len(df)),
        "mean_score": round(float(df["total_score"].mean()), 2),
        "highest_score": round(float(df["total_score"].max()), 2),
        "pass_rate": round(float(df["total_score"].ge(4.0).mean() * 100), 2),
    }


def classification_chart_html(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p>Không có dữ liệu xếp loại.</p>"
    counts = df["classification"].astype(str).value_counts().rename_axis("classification").reset_index(name="count")
    fig = px.bar(counts, x="classification", y="count", color="classification", title="Số sinh viên theo xếp loại")
    fig.update_layout(showlegend=False, height=390, margin=dict(l=30, r=20, t=45, b=35), paper_bgcolor="#FFFFFF", plot_bgcolor="#FAF9F6")
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


@router.get("/da2", response_class=HTMLResponse)
def da2_page(request: Request, class_name: str | None = None):
    all_data = get_data()
    data = filter_scores(all_data, class_name)
    classes = sorted(all_data["class_name"].unique().tolist())
    return templates.TemplateResponse(
        request=request,
        name="da2.html",
        context={
            "active_page": "da2",
            "summary": summarize(data),
            "students": data.to_dict(orient="records"),
            "classes": classes,
            "selected_class": class_name or "",
            "plotly_chart": classification_chart_html(data),
        },
    )


@router.get("/da2/api/summary")
def da2_summary(class_name: str | None = None):
    return summarize(filter_scores(get_data(), class_name))


@router.get("/da2/api/students")
def da2_students(class_name: str | None = None):
    return filter_scores(get_data(), class_name).to_dict(orient="records")


@router.get("/da2/charts/distribution.png")
def da2_distribution(class_name: str | None = None):
    data = filter_scores(get_data(), class_name)
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAF9F6")
    if data.empty:
        ax.text(0.5, 0.5, "Không có dữ liệu", ha="center", va="center")
        ax.set_axis_off()
    else:
        sns.histplot(data=data, x="total_score", bins=8, kde=len(data) > 1, color="#1E3A5F", ax=ax)
        ax.set(title="Phân phối điểm tổng kết", xlabel="Điểm tổng kết", ylabel="Số sinh viên")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png", headers={"Cache-Control": "no-store"})