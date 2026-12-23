"""반도체 공정 센서로 불량을 미리 잡을 수 있는가 (UCI SECOM)

순서
  1. 센서 값부터 의심: 값이 안 변하는 센서, 절반 넘게 빈 센서, 다른 센서와 똑같은 센서 정리
  2. 시간 순서로 나눠 평가: 앞 70%로 학습, 뒤 30%로 평가 (무작위 분할은 미래 정보를 섞음)
  3. 기준 모델과 비교: 전부 '양품' 예측, 결측 개수만 쓰는 모형, 로지스틱(L1), 랜덤포레스트, 그래디언트 부스팅
  4. 검사 예산 기준 평가: "의심 상위 N%만 재검사할 때 불량을 몇 % 잡나"
  5. 비용 기준 임계값: 불량을 놓치는 비용과 멀쩡한 걸 재검사하는 비용의 비율별로

실행: python -m src.analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAW = Path("data/raw")
OUT = Path("results")
SEED = 42


def load() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    X = pd.read_csv(RAW / "secom.data", sep=" ", header=None)
    X.columns = [f"s{i:03d}" for i in range(X.shape[1])]
    lab = pd.read_csv(RAW / "secom_labels.data", sep=" ", header=None, names=["y", "ts"])
    y = (lab["y"] == 1).astype(int)  # 1 = 불량(fail)
    ts = pd.to_datetime(lab["ts"], format="%d/%m/%Y %H:%M:%S")
    order = ts.argsort(kind="stable")
    return X.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True), ts.iloc[order].reset_index(drop=True)


def sensor_audit(X_train: pd.DataFrame) -> tuple[list[str], dict]:
    """학습 구간만 보고 쓸 센서를 고릅니다(평가 구간 정보를 쓰지 않도록)."""
    report = {"total": X_train.shape[1]}
    constant = [c for c in X_train if X_train[c].nunique(dropna=True) <= 1]
    report["constant"] = len(constant)
    mostly_missing = [c for c in X_train if c not in constant and X_train[c].isna().mean() > 0.5]
    report["missing_over_50pct"] = len(mostly_missing)
    keep = [c for c in X_train if c not in constant and c not in mostly_missing]
    # 다른 센서와 값이 완전히 같은 센서(같은 신호가 두 번 기록된 경우)
    dup = X_train[keep].T.duplicated()
    duplicated = list(dup[dup].index)
    report["exact_duplicates"] = len(duplicated)
    keep = [c for c in keep if c not in duplicated]
    report["kept"] = len(keep)
    return keep, report


def recall_at_budget(y_true, score, budget: float) -> float:
    k = max(1, int(round(len(score) * budget)))
    top = np.argsort(-score)[:k]
    return float(y_true[top].sum() / max(1, y_true.sum()))


def bootstrap(y, s, fn, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].sum() == 0:
            continue
        vals.append(fn(y[b], s[b]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def models():
    return {
        "결측 개수만": None,  # 특수 처리
        "로지스틱(L1)": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     LogisticRegression(penalty="l1", solver="liblinear", C=0.05,
                                                        class_weight="balanced", max_iter=2000)),
        "랜덤포레스트": make_pipeline(SimpleImputer(strategy="median"),
                                  RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                                                         class_weight="balanced_subsample",
                                                         random_state=SEED, n_jobs=2)),
        "그래디언트 부스팅": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                                   class_weight="balanced", random_state=SEED),
    }


def cost_threshold(y, score, cost_ratio: float) -> dict:
    """놓친 불량 1건 비용 = cost_ratio, 멀쩡한 웨이퍼 재검사 1건 비용 = 1 로 두고 총비용이 가장 낮은 기준."""
    best = None
    for q in np.linspace(0, 0.5, 51):  # 상위 0~50% 재검사
        k = int(round(len(score) * q))
        flagged = np.zeros(len(score), bool)
        flagged[np.argsort(-score)[:k]] = True
        missed = int(((~flagged) & (y == 1)).sum())
        false_alarm = int((flagged & (y == 0)).sum())
        cost = missed * cost_ratio + false_alarm
        if best is None or cost < best["cost"]:
            best = {"inspect_share": round(q, 2), "missed": missed, "false_alarm": false_alarm,
                    "caught": int((flagged & (y == 1)).sum()), "cost": cost}
    no_check = int(y.sum()) * cost_ratio
    best["cost_vs_no_inspection_pct"] = round((best["cost"] / no_check - 1) * 100, 1)
    # 같은 비율을 모델 없이 무작위로 재검사했을 때의 기대 비용 (모델의 실제 기여를 보려고)
    q = best["inspect_share"]
    rand_cost = (1 - q) * y.sum() * cost_ratio + q * (len(y) - y.sum())
    best["random_inspection_cost"] = round(float(rand_cost), 1)
    best["cost_vs_random_inspection_pct"] = round((best["cost"] / rand_cost - 1) * 100, 1) if q > 0 else 0.0
    return best


def main() -> dict:
    OUT.mkdir(exist_ok=True)
    X, y, ts = load()
    res = {"wafers": len(y), "fails": int(y.sum()), "fail_rate_pct": round(y.mean() * 100, 1),
           "period": [str(ts.min()), str(ts.max())]}
    weekly = pd.DataFrame({"ts": ts, "y": y}).set_index("ts")["y"].resample("W").agg(["mean", "count"])
    res["weekly_fail_rate_pct"] = [round(v * 100, 1) for v in weekly["mean"]]

    cut = int(len(y) * 0.7)
    X_tr, X_te, y_tr, y_te = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut].to_numpy(), y.iloc[cut:].to_numpy()
    res["split"] = {"train_until": str(ts.iloc[cut - 1]), "train_fails": int(y_tr.sum()), "train_n": len(y_tr),
                    "test_fails": int(y_te.sum()), "test_n": len(y_te),
                    "train_fail_rate_pct": round(y_tr.mean() * 100, 1), "test_fail_rate_pct": round(y_te.mean() * 100, 1)}

    keep, audit = sensor_audit(X_tr)
    res["sensor_audit"] = audit
    Xtr, Xte = X_tr[keep], X_te[keep]

    rows, scores = [], {}
    for name, model in models().items():
        if model is None:
            s_te = Xte.isna().sum(axis=1).to_numpy().astype(float)
        else:
            model.fit(Xtr, y_tr)
            s_te = model.predict_proba(Xte)[:, 1]
        scores[name] = s_te
        pr = average_precision_score(y_te, s_te)
        lo, hi = bootstrap(y_te, s_te, average_precision_score)
        rows.append({"model": name, "pr_auc": round(pr, 3), "pr_auc_ci": [round(lo, 3), round(hi, 3)],
                     "roc_auc": round(roc_auc_score(y_te, s_te), 3),
                     "recall_top10pct": round(recall_at_budget(y_te, s_te, 0.10), 3),
                     "recall_top20pct": round(recall_at_budget(y_te, s_te, 0.20), 3)})
    res["baseline_random_pr_auc"] = round(y_te.mean(), 3)  # 아무렇게나 찍으면 PR-AUC ≈ 불량률
    res["models"] = rows

    # 무작위 분할로 했다면 성적이 어떻게 달라 보였을지 (비교용)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(y))
    r_tr, r_te = perm[:cut], perm[cut:]
    keep_r, _ = sensor_audit(X.iloc[r_tr])
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced",
                                        random_state=SEED).fit(X.iloc[r_tr][keep_r], y.iloc[r_tr])
    s_r = gb.predict_proba(X.iloc[r_te][keep_r])[:, 1]
    res["random_split_gb"] = {"pr_auc": round(average_precision_score(y.iloc[r_te], s_r), 3),
                              "roc_auc": round(roc_auc_score(y.iloc[r_te], s_r), 3),
                              "test_fail_rate_pct": round(y.iloc[r_te].mean() * 100, 1)}

    # 왜 무작위 분할에서 좋아 보이나: '시각' 하나만 써도 맞히는지 (불량이 특정 기간에 몰려 있으면 그렇다)
    t_num = (ts - ts.min()).dt.total_seconds().to_frame("t")
    gb_t = HistGradientBoostingClassifier(max_depth=3, random_state=SEED).fit(t_num.iloc[r_tr], y.iloc[r_tr])
    s_t = gb_t.predict_proba(t_num.iloc[r_te])[:, 1]
    res["random_split_time_only"] = {"roc_auc": round(roc_auc_score(y.iloc[r_te], s_t), 3),
                                     "pr_auc": round(average_precision_score(y.iloc[r_te], s_t), 3)}

    # 실제 운영처럼: 매주 그 전까지의 데이터로 다시 학습해 다음 주를 예측 (전체 누적 vs 최근 4주만)
    week = ((ts - ts.min()).dt.days // 7).to_numpy()
    for label, window in (("expanding", None), ("last4weeks", 4)):
        preds, trues = [], []
        for w in range(6, week.max() + 1):  # 처음 6주는 학습용
            tr = (week < w) if window is None else ((week < w) & (week >= w - window))
            te = week == w
            if y[tr].sum() < 3 or te.sum() == 0:
                continue
            k, _ = sensor_audit(X[tr])
            m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                               class_weight="balanced", random_state=SEED).fit(X[tr][k], y[tr])
            preds.append(m.predict_proba(X[te][k])[:, 1])
            trues.append(y[te].to_numpy())
        p, t = np.concatenate(preds), np.concatenate(trues)
        res[f"walk_forward_{label}"] = {"n": len(t), "fails": int(t.sum()),
                                        "roc_auc": round(roc_auc_score(t, p), 3),
                                        "pr_auc": round(average_precision_score(t, p), 3),
                                        "random_pr_auc": round(t.mean(), 3)}

    best = max(rows[1:], key=lambda r: r["pr_auc"])["model"]
    res["best_model"] = best
    res["cost_thresholds"] = {str(r): cost_threshold(y_te, scores[best], r) for r in (5, 10, 20, 50)}

    # 로지스틱이 고른 센서(계수 0이 아닌 것) 상위
    lr = models()["로지스틱(L1)"].fit(Xtr, y_tr)
    coef = pd.Series(lr[-1].coef_[0], index=keep)
    nz = coef[coef != 0].abs().sort_values(ascending=False)
    res["l1_selected_sensors"] = len(nz)
    res["l1_top_sensors"] = {k: round(float(coef[k]), 3) for k in nz.index[:10]}

    pd.DataFrame({"y": y_te, **{k: v for k, v in scores.items()}}).to_csv(OUT / "test_scores.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1))
