# 4차시 과적합 실험: 결정트리의 깊이(max_depth)만 1~20 으로 바꿔 가며
# Train AUC 와 Valid AUC 를 나란히 그린다. (나머지 설정은 그대로, random_state=42)
# - 깊이가 얕으면: 질문을 몇 번만 해서 단순하게 나눈다
# - 깊이가 깊으면: Train 판 하나하나에 맞출 때까지 계속 나눈다 (외워 버릴 위험)

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from preprocess import load_split, make_pipeline
from metrics import primary_metric

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
os.makedirs("figures", exist_ok=True)

X_train, y_train = load_split("train")
X_valid, y_valid = load_split("valid")

rows = []
for depth in range(1, 21):
    pipe = make_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42))
    pipe.fit(X_train, y_train)
    p_train = pipe.predict_proba(X_train)[:, 1]
    p_valid = pipe.predict_proba(X_valid)[:, 1]
    rec1, th, k = primary_metric(y_valid, p_valid)
    rows.append({
        "깊이": depth,
        "Train AUC": roc_auc_score(y_train, p_train),
        "Valid AUC": roc_auc_score(y_valid, p_valid),
        "Valid 1순위지표": rec1,
        "K": k,
    })

result = pd.DataFrame(rows)
result.to_csv("overfit_tree_depth.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
print(result.round(4).to_string(index=False))

best = result.loc[result["Valid AUC"].idxmax()]
print(f"\nValid AUC 가 가장 높은 깊이: {int(best['깊이'])} (Valid AUC {best['Valid AUC']:.4f})")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(result["깊이"], result["Train AUC"], marker="o", label="Train AUC", color="#d1495b")
ax.plot(result["깊이"], result["Valid AUC"], marker="o", label="Valid AUC", color="#3b6fb6")
ax.axvline(best["깊이"], color="gray", linestyle="--", linewidth=1)
ax.text(best["깊이"] + 0.3, 0.52, f"Valid 최고: 깊이 {int(best['깊이'])}", color="gray")
ax.set_xlabel("결정트리 깊이 (max_depth)")
ax.set_ylabel("AUC")
ax.set_xticks(range(1, 21))
ax.set_ylim(0.5, 1.02)
ax.set_title("과적합 실험: 결정트리 깊이에 따른 Train / Valid AUC")
ax.legend()
fig.tight_layout()
fig.savefig("figures/overfit_tree_depth.png", dpi=150)
print("저장: overfit_tree_depth.csv, figures/overfit_tree_depth.png")
