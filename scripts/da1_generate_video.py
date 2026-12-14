from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import imageio_ffmpeg

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

np.random.seed(42)

N_LIST = [1, 2, 5, 10, 30, 60, 100]
M_MAX = 4000
BUILD_FRAMES = 14
HOLD_FRAMES = 10
FRAMES_PER_N = BUILD_FRAMES + HOLD_FRAMES
TOTAL_FRAMES = len(N_LIST) * FRAMES_PER_N
MU, SIGMA = 1.0, 1.0

means_by_n, z_by_n = {}, {}
for n in N_LIST:
    means = np.random.exponential(scale=1.0, size=(M_MAX, n)).mean(axis=1)
    means_by_n[n] = means
    z_by_n[n] = (means - MU) / (SIGMA / np.sqrt(n))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=130)
fig.patch.set_facecolor("#FAF9F6")
x_grid = np.linspace(0.0, 4.0, 300)
z_grid = np.linspace(-4.0, 4.0, 300)
std_pdf = (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * z_grid ** 2)


def update(frame: int) -> None:
    idx = frame // FRAMES_PER_N
    local = frame % FRAMES_PER_N
    n = N_LIST[idx]
    m = int(200 + (M_MAX - 200) * ((local + 1) / BUILD_FRAMES)) if local < BUILD_FRAMES else M_MAX

    ax1.clear()
    ax2.clear()

    ax1.set_facecolor("#FFFFFF")
    ax1.hist(means_by_n[n][:m], bins=35, range=(0.0, 4.0), density=True, color="#1E3A5F", alpha=0.82, edgecolor="#FFFFFF", linewidth=0.4)
    se = SIGMA / np.sqrt(n)
    mean_pdf = (1.0 / (se * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x_grid - MU) / se) ** 2)
    ax1.plot(x_grid, mean_pdf, color="#B91C1C", linewidth=2.0, label="N(1, 1/n)")
    ax1.set_xlim(0.0, 4.0)
    ax1.set_ylim(0.0, max(1.6, float(mean_pdf.max()) * 1.15))
    ax1.set_title(f"Trung bình mẫu (n = {n})", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Giá trị trung bình mẫu")
    ax1.set_ylabel("Mật độ")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.set_facecolor("#FFFFFF")
    ax2.hist(z_by_n[n][:m], bins=35, range=(-4.0, 4.0), density=True, color="#2C5282", alpha=0.82, edgecolor="#FFFFFF", linewidth=0.4)
    ax2.plot(z_grid, std_pdf, color="#B91C1C", linewidth=2.0, label="N(0, 1)")
    ax2.set_xlim(-4.0, 4.0)
    ax2.set_ylim(0.0, 0.55)
    ax2.set_title("Biến chuẩn hóa Zn", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Zn")
    ax2.set_ylabel("Mật độ")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(f"Định lí Giới hạn Trung tâm — Exp(1) | n = {n} | M = {m:,}", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])


def main() -> None:
    out_path = Path(__file__).resolve().parents[1] / "static" / "video" / "clt_simulation.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, update, frames=TOTAL_FRAMES, interval=67)
    writer = FFMpegWriter(fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "24"])
    anim.save(str(out_path), writer=writer)
    plt.close(fig)
    print(f"Đã tạo video: {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()