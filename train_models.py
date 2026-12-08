# 3차시: 기준선 2개 + 모델 4개를 같은 Valid 로 채점해서 scoreboard.csv 에 남긴다.
# - 모든 모델은 Train 으로만 학습하고 Valid 로만 채점한다 (Test 는 읽지 않는다)
# - 정밀도·재현율·F1 은 기본 기준(확률 0.5 이상이면 서렌 추천)으로 잰다
# - 1순위 지표: 정밀도 ≥ 0.90 을 지키는 기준(임계값) 중에서 재현율이 가장 높은 값
#   그 기준에서 서렌을 추천하는 판 수 = K

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from preprocess import load_split, make_pipeline

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
os.makedirs("figures", exist_ok=True)

MIN_PRECISION = 0.90   # CLAUDE.md 에서 정한 정밀도 기준
RULE_GOLD = -3000      # 사람 규칙: 10분 골드 차이가 -3000 이하면 서렌 추천

X_train, y_train = load_split("train")
X_valid, y_valid = load_split("valid")


def primary_metric(y_true, score):
    """점수(질 확률)를 높은 것부터 잘라 가며, 정밀도 ≥ 0.90 인 기준 중 재현율이 가장 높은 곳을 찾는다.
    돌려주는 값: (재현율, 그때의 임계값, 그때 서렌을 추천하는 판 수 K)
    정밀도 0.90 을 한 번도 못 넘으면 (0, None, 0)."""
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    # precision/recall 은 thresholds 보다 1개 길다 (맨 끝은 '아무것도 추천 안 함'). 맨 끝은 뺀다.
    ok = precision[:-1] >= MIN_PRECISION
    if not ok.any():
        return 0.0, None, 0
    best = np.argmax(np.where(ok, recall[:-1], -1))
    th = thresholds[best]
    k = int((score >= th).sum())
    return float(recall[best]), float(th), k


rows = []


def record(name, y_pred, score):
    """한 모델의 점수를 계산해서 rows 에 한 줄 추가한다."""
    if len(np.unique(score)) > 1:
        auc = roc_auc_score(y_valid, score)
    else:
        auc = 0.5  # 모든 판에 같은 점수를 주면 순서를 못 매기므로 동전 던지기와 같다
    rec1, th, k = primary_metric(y_valid, score)
    rows.append({
        "모델": name,
        "정밀도": precision_score(y_valid, y_pred, zero_division=0),
        "재현율": recall_score(y_valid, y_pred),
        "F1": f1_score(y_valid, y_pred, zero_division=0),
        "AUC": auc,
        "1순위지표": rec1,
        "임계값": th,
        "K": k,
    })


# ------------------------------------------------------------
# 기준선 1: 아무것도 안 함 (서렌을 한 번도 추천하지 않는다)
# ------------------------------------------------------------
zeros = np.zeros(len(y_valid))
record("아무것도 안 함", zeros, zeros)

# ------------------------------------------------------------
# 기준선 2: 사람 규칙 (골드 차이 ≤ -3000 이면 서렌 추천)
#   규칙은 '추천 / 안 함' 두 가지뿐이라 점수도 0 또는 1 로 둔다.
#   그래서 1순위 지표는 이 규칙 그대로의 정밀도가 0.90 이상이면 그 재현율, 아니면 0 이 된다.
# ------------------------------------------------------------
rule = (X_valid["blueGoldDiff"] <= RULE_GOLD).astype(int).values
record(f"사람 규칙 (골드 차이 <= {RULE_GOLD})", rule, rule)

# ------------------------------------------------------------
# 모델 4개: 모두 기본 설정 + random_state=42, 표준화 Pipeline 으로 묶는다
# ------------------------------------------------------------
models = {
    "로지스틱 회귀": LogisticRegression(max_iter=1000, random_state=42),
    "결정트리": DecisionTreeClassifier(random_state=42),
    "랜덤포레스트": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42),
}
for name, model in models.items():
    pipe = make_pipeline(model)
    pipe.fit(X_train, y_train)                    # 학습은 Train 으로만
    score = pipe.predict_proba(X_valid)[:, 1]     # 판마다 '블루가 질 확률'
    y_pred = (score >= 0.5).astype(int)
    record(name, y_pred, score)

# ------------------------------------------------------------
# 순위표 저장 (1순위 지표가 높은 순, 같으면 AUC 높은 순)
# ------------------------------------------------------------
board = pd.DataFrame(rows).sort_values(["1순위지표", "AUC"], ascending=False).reset_index(drop=True)
board.insert(0, "순위", range(1, len(board) + 1))
board.to_csv("scoreboard.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

pd.set_option("display.width", 200)
print(board.round(4).to_string(index=False))

# ------------------------------------------------------------
# 순위표 막대그래프 (보고서 필수 그림)
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
plot = board.iloc[::-1]  # 1등이 맨 위에 오도록 뒤집기
bars = ax.barh(plot["모델"], plot["1순위지표"], color="#3b6fb6")
for bar, v, k in zip(bars, plot["1순위지표"], plot["K"]):
    ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.3f} (K={k})", va="center")
ax.set_xlabel(f"1순위 지표: 정밀도 >= {MIN_PRECISION} 에서의 재현율 (Valid)")
ax.set_xlim(0, max(0.1, board["1순위지표"].max() * 1.3))
ax.set_title(f"모델 순위표 (Valid {len(y_valid)}판, 블루 패배 {int(y_valid.sum())}판)")
fig.tight_layout()
fig.savefig("figures/scoreboard_bar.png", dpi=150)
print("\n저장: scoreboard.csv, figures/scoreboard_bar.png")
