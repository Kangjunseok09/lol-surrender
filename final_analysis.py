# 4차시: 최종 후보(로지스틱 회귀)를 Valid 로 자세히 본다. (Test 는 읽지 않는다)
# 1) 임계값을 옮기면 정밀도·재현율이 어떻게 바뀌는지 그래프
# 2) 최종 임계값(정밀도 ≥ 0.90 을 지키면서 재현율이 가장 높은 값)에서의 혼동행렬
# 3) 예산 K 안의 성적: 상위 K판 중 실제로 진 판 수, 무작위로 K판 고를 때보다 몇 배인가
# 4) 로지스틱 회귀 계수: 모델이 어떤 열을 보고 판단했나

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score

from metrics import MIN_PRECISION, primary_metric
from preprocess import FEATURES, load_split, make_pipeline

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
os.makedirs("figures", exist_ok=True)

X_train, y_train = load_split("train")
X_valid, y_valid = load_split("valid")

# 3차시와 똑같은 설정으로 다시 학습 (Train 으로만)
pipe = make_pipeline(LogisticRegression(max_iter=1000, random_state=42))
pipe.fit(X_train, y_train)
score = pipe.predict_proba(X_valid)[:, 1]   # 판마다 '블루가 질 확률'

# 과적합 확인: Train 과 Valid 의 AUC 차이가 작으면 Train 만 외운 게 아니다
train_auc = roc_auc_score(y_train, pipe.predict_proba(X_train)[:, 1])
valid_auc = roc_auc_score(y_valid, score)
print(f"Train AUC {train_auc:.4f} / Valid AUC {valid_auc:.4f} (차이 {train_auc - valid_auc:.4f})")

rec1, th, k = primary_metric(y_valid, score)
print(f"최종 임계값: {th:.4f}  (질 확률이 이 값 이상이면 서렌 추천)")
print(f"1순위 지표(재현율): {rec1:.4f},  K = {k}판\n")

# ------------------------------------------------------------
# 1) 임계값에 따른 정밀도·재현율 그래프
# ------------------------------------------------------------
precision, recall, thresholds = precision_recall_curve(y_valid, score)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(thresholds, precision[:-1], label="정밀도", color="#d1495b")
ax.plot(thresholds, recall[:-1], label="재현율", color="#3b6fb6")
ax.axhline(MIN_PRECISION, color="#d1495b", linestyle=":", linewidth=1)
ax.text(0.02, MIN_PRECISION + 0.015, f"정밀도 기준 {MIN_PRECISION}", color="#d1495b")
ax.axvline(th, color="gray", linestyle="--", linewidth=1)
ax.text(th + 0.01, 0.05, f"최종 임계값 {th:.3f}\n재현율 {rec1:.3f}, K={k}", color="gray")
ax.axvline(0.5, color="lightgray", linestyle="--", linewidth=1)
ax.text(0.51, 0.25, "기본 0.5", color="gray")
ax.set_xlabel("임계값 (질 확률이 이 값 이상이면 서렌 추천)")
ax.set_ylabel("점수")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)
ax.set_title("임계값에 따른 정밀도와 재현율 (로지스틱 회귀, Valid)")
ax.legend(loc="center left")
fig.tight_layout()
fig.savefig("figures/threshold_curve.png", dpi=150)

# 임계값 몇 개를 표로 (보고서에서 '왜 이 임계값인가' 설명용)
print("## 임계값별 정밀도·재현율·K (Valid)")
print("| 임계값 | 정밀도 | 재현율 | K |")
print("| --- | --- | --- | --- |")
for t in [0.5, 0.6, 0.7, 0.75, 0.8, th, 0.85, 0.9]:
    pred = score >= t
    n = int(pred.sum())
    tp = int((pred & (y_valid == 1)).sum())
    p = tp / n if n else 0
    print(f"| {t:.4g} | {p:.3f} | {tp / int(y_valid.sum()):.3f} | {n} |")
print()

# ------------------------------------------------------------
# 2) 최종 임계값에서의 혼동행렬
# ------------------------------------------------------------
y_pred = (score >= th).astype(int)
cm = confusion_matrix(y_valid, y_pred)   # [[TN, FP], [FN, TP]]
tn, fp, fn, tp = cm.ravel()
print("## 혼동행렬 (최종 임계값, Valid)")
print(f"서렌 추천했는데 실제로 짐 (TP, 맞은 서렌): {tp}")
print(f"서렌 추천했는데 실제로 이김 (FP, 헛서렌): {fp}")
print(f"추천 안 했는데 실제로 짐 (FN, 놓친 판): {fn}")
print(f"추천 안 했고 실제로 이김 (TN): {tn}\n")

fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.imshow(cm, cmap="Blues")
names = [["이김 / 추천 안 함\n(TN)", "이김 / 서렌 추천\n(FP, 헛서렌)"],
         ["짐 / 추천 안 함\n(FN, 놓침)", "짐 / 서렌 추천\n(TP)"]]
for i in range(2):
    for j in range(2):
        color = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(j, i, f"{cm[i, j]}\n{names[i][j]}", ha="center", va="center", color=color)
ax.set_xticks([0, 1], ["추천 안 함", "서렌 추천"])
ax.set_yticks([0, 1], ["블루 이김 (0)", "블루 짐 (1)"])
ax.set_xlabel("모델의 판단")
ax.set_ylabel("실제 결과")
ax.set_title(f"혼동행렬 (로지스틱 회귀, 임계값 {th:.3f}, Valid)")
fig.tight_layout()
fig.savefig("figures/confusion_matrix.png", dpi=150)

# ------------------------------------------------------------
# 3) 예산 K 안의 성적
# ------------------------------------------------------------
base_rate = y_valid.mean()
expected_random = k * base_rate
print("## 예산 K 안의 성적 (Valid)")
print(f"상위 K={k}판 중 실제로 진 판: {tp}판 (정밀도 {tp / k:.3f})")
print(f"무작위로 {k}판을 고르면 기대값: {expected_random:.1f}판 (Valid 블루 패배 비율 {base_rate:.3f})")
print(f"무작위 대비: {tp / expected_random:.2f}배\n")

# ------------------------------------------------------------
# 4) 로지스틱 회귀 계수 (표준화한 뒤의 계수라서 열끼리 크기를 비교할 수 있다)
#    양수: 값이 클수록 블루가 질 확률 ↑ / 음수: 값이 클수록 블루가 이길 확률 ↑
# ------------------------------------------------------------
coef = pd.Series(pipe.named_steps["model"].coef_[0], index=FEATURES).sort_values()
coef.to_csv("logistic_coef.csv", header=["계수"], encoding="utf-8-sig", float_format="%.4f")
print("## 로지스틱 회귀 계수 (절댓값 큰 순서 8개)")
for col in coef.abs().sort_values(ascending=False).head(8).index:
    print(f"- {col}: {coef[col]:+.4f}")

fig, ax = plt.subplots(figsize=(8, 8))
colors = ["#d1495b" if v > 0 else "#3b6fb6" for v in coef]
ax.barh(coef.index, coef.values, color=colors)
ax.axvline(0, color="gray", linewidth=1)
ax.set_xlabel("로지스틱 회귀 계수 (표준화 후)")
ax.set_title("모델이 본 열 (빨강: 클수록 블루 패배 쪽)")
fig.tight_layout()
fig.savefig("figures/logistic_coef.png", dpi=150)

print("\n저장: figures/threshold_curve.png, figures/confusion_matrix.png, "
      "figures/logistic_coef.png, logistic_coef.csv")

# ------------------------------------------------------------
# 5) 틀린 사례 2건 (보고서 5장용, Valid)
#    사례 1: 모델이 가장 확신하고 서렌을 추천했는데 블루가 이긴 판 (헛서렌)
#    사례 2: 모델이 가장 확신하고 이긴다고 봤는데 블루가 진 판 (역전패)
# ------------------------------------------------------------
valid_df = pd.read_csv("data/valid.csv")
valid_df["질확률"] = score
show = ["gameId", "질확률", "blueGoldDiff", "blueExperienceDiff", "blueKills", "blueDeaths",
        "blueDragons", "redDragons", "blueHeralds", "redHeralds", "blueTowersDestroyed", "redTowersDestroyed"]
fp_case = valid_df[(valid_df["y"] == 0) & (valid_df["질확률"] >= th)].sort_values("질확률", ascending=False).head(1)
fn_case = valid_df[valid_df["y"] == 1].sort_values("질확률").head(1)
print("\n## 틀린 사례 1: 서렌 추천했는데 블루가 이김 (질 확률이 가장 높았던 헛서렌)")
print(fp_case[show].round(3).astype(object).T.to_string(header=False))
print("\n## 틀린 사례 2: 이긴다고 봤는데 블루가 짐 (질 확률이 가장 낮았던 패배)")
print(fn_case[show].round(3).astype(object).T.to_string(header=False))
