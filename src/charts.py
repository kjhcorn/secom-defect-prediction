"""results/results.json으로 차트를 만듭니다. 실행: python -m src.charts"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BLUE, GRAY, INK, SOFT = "#2F6FDB", "#C9C7C2", "#37352F", "#787774"
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "AppleSDGothicNeo" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK KR", "Apple SD Gothic Neo", "sans-serif"],
                     "axes.unicode_minus": False, "font.size": 13})
OUT = Path("charts")
R = json.loads(Path("results/results.json").read_text(encoding="utf-8"))


def title(ax, t, sub):
    ax.text(0, 1.16, t, transform=ax.transAxes, fontsize=19, fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.08, sub, transform=ax.transAxes, fontsize=13, color=SOFT, va="bottom")


def auc_bars(ax):
    gb = next(m for m in R["models"] if m["model"] == "그래디언트 부스팅")
    items = [("무작위 분할\n센서 전체", R["random_split_gb"]["roc_auc"], GRAY),
             ("무작위 분할\n생산 시각만", R["random_split_time_only"]["roc_auc"], BLUE),
             ("시간 순서\n센서 전체", gb["roc_auc"], GRAY),
             ("매주 재학습\n센서 전체", R["walk_forward_expanding"]["roc_auc"], GRAY)]
    labels, vals, colors = zip(*items)
    ax.barh(range(len(vals))[::-1], vals, color=colors, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, len(vals) - 1 - i, f"{v:.3f}", va="center", fontsize=14, fontweight="bold",
                color=BLUE if colors[i] == BLUE else INK)
    ax.set_yticks(range(len(vals))[::-1], labels, fontsize=13)
    ax.axvline(0.5, color=SOFT, lw=1, ls="--")
    ax.text(0.5, -0.75, "찍기 0.5", color=SOFT, fontsize=11, ha="center")
    ax.set_xlim(0.4, 0.85)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(SOFT)
    ax.tick_params(left=False, bottom=False, labelbottom=False, colors=INK)
    title(ax, "좋아 보인 성적은 대부분 '언제 만들었나'였습니다", "불량 판별 ROC-AUC · 평가 방식별 그래디언트 부스팅")


def monthly(ax):
    import pandas as pd
    lab = pd.read_csv("data/raw/secom_labels.data", sep=" ", header=None, names=["y", "ts"])
    lab["ts"] = pd.to_datetime(lab["ts"], format="%d/%m/%Y %H:%M:%S")
    g = lab.groupby(lab["ts"].dt.month)["y"].agg(n="size", f=lambda s: (s == 1).sum())
    rate = (g["f"] / g["n"] * 100).tolist()
    names = [f"{m}월\n{n:,}장" for m, n in zip(g.index, g["n"])]
    colors = [BLUE if i in (0, 2) else GRAY for i in range(len(rate))]
    ax.bar(range(len(rate)), rate, color=colors, width=0.55)
    for i, v in enumerate(rate):
        ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=14, fontweight="bold",
                color=BLUE if colors[i] == BLUE else INK)
    ax.axvline(2.55, color=SOFT, lw=1, ls="--")
    ax.text(2.6, max(rate) * 0.95, "9월 26일부터\n평가 구간", color=SOFT, fontsize=11, va="top")
    ax.set_xticks(range(len(rate)), names, fontsize=12)
    ax.set_ylim(0, max(rate) + 4)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(SOFT)
    ax.tick_params(left=False, labelleft=False, colors=INK)
    title(ax, "불량률이 달마다 크게 바뀝니다", "월별 불량률 · 7월은 19일부터")


def main():
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.9), gridspec_kw={"width_ratios": [1.1, 1]})
    auc_bars(axes[0])
    monthly(axes[1])
    fig.subplots_adjust(left=0.1, right=0.98, top=0.8, bottom=0.14, wspace=0.25)
    fig.savefig(OUT / "secom_pair.png", dpi=100, facecolor="white")
    plt.close(fig)
    for name, fn in [("auc_by_split.png", auc_bars), ("monthly_fail_rate.png", monthly)]:
        fig, ax = plt.subplots(figsize=(10, 6.5))
        fn(ax)
        fig.subplots_adjust(left=0.2 if "auc" in name else 0.08, right=0.95, top=0.8, bottom=0.14)
        fig.savefig(OUT / name, dpi=100, facecolor="white")
        plt.close(fig)
    print("저장:", ", ".join(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
