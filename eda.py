# 탐색 그래프 2개 + 이상치 점검 (Train 만 본다. Valid·Test 는 보지 않는다)
# 그림 1: 10분 골드 차이(blueGoldDiff) 분포를 블루 승리 / 패배로 나눠 겹쳐 그리기
# 그림 2: 25개 특성 각각과 정답(y) 사이의 상관계수 막대그래프
# 이상치: 특성마다 최솟값·1%·99%·최댓값을 표로 출력

import os

import matplotlib
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt

from preprocess import FEATURES, load_split

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False  # 마이너스 기호가 깨지지 않게
os.makedirs("figures", exist_ok=True)

X, y = load_split("train")

# ------------------------------------------------------------
# 그림 1: 골드 차이 분포
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
bins = range(-12000, 12001, 500)
ax.hist(X.loc[y == 0, "blueGoldDiff"], bins=bins, alpha=0.6, label="블루 승리 (y=0)", color="#3b6fb6")
ax.hist(X.loc[y == 1, "blueGoldDiff"], bins=bins, alpha=0.6, label="블루 패배 (y=1, 서렌 대상)", color="#d1495b")
ax.axvline(0, color="gray", linewidth=1, linestyle="--")
ax.set_xlabel("10분 골드 차이 (블루 - 레드)")
ax.set_ylabel("판 수")
ax.set_title(f"10분 골드 차이와 승패 (Train {len(X)}판)")
ax.legend()
fig.tight_layout()
fig.savefig("figures/eda1_gold_diff.png", dpi=150)

# 골드 차이 구간별 블루 패배 비율 (그래프 해석용 숫자)
print("## 골드 차이 구간별 블루 패배 비율 (Train)")
print("| 골드 차이 구간 | 판 수 | 블루 패배 비율 |")
print("| --- | --- | --- |")
edges = [-100000, -5000, -3000, -1000, 0, 1000, 3000, 5000, 100000]
labels = ["−5000 미만", "−5000~−3000", "−3000~−1000", "−1000~0", "0~1000", "1000~3000", "3000~5000", "5000 이상"]
for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
    m = (X["blueGoldDiff"] >= lo) & (X["blueGoldDiff"] < hi)
    print(f"| {lab} | {m.sum()} | {y[m].mean():.1%} |")
print()

# ------------------------------------------------------------
# 그림 2: 특성별 상관계수 (양수 = 클수록 블루가 질 가능성 ↑)
# ------------------------------------------------------------
corr = X.corrwith(y).sort_values()
fig, ax = plt.subplots(figsize=(8, 8))
colors = ["#d1495b" if v > 0 else "#3b6fb6" for v in corr]
ax.barh(corr.index, corr.values, color=colors)
ax.axvline(0, color="gray", linewidth=1)
ax.set_xlabel("정답(블루 패배)과의 상관계수")
ax.set_title("특성별 상관계수 (Train)  빨강: 클수록 블루 패배 쪽")
fig.tight_layout()
fig.savefig("figures/eda2_corr.png", dpi=150)

print("## 상관계수 절댓값 상위 5개 (Train)")
top = corr.abs().sort_values(ascending=False).head(5)
for col in top.index:
    print(f"- {col}: {corr[col]:+.3f}")
print()

# ------------------------------------------------------------
# 이상치 점검: 값의 범위를 보고 말이 안 되는 값이 있는지 확인
# ------------------------------------------------------------
print("## 이상치 점검 (Train)")
print("| 특성 | 최솟값 | 1% | 99% | 최댓값 |")
print("| --- | --- | --- | --- | --- |")
for col in FEATURES:
    s = X[col]
    print(f"| {col} | {s.min():g} | {s.quantile(0.01):g} | {s.quantile(0.99):g} | {s.max():g} |")

print("\n그림 저장: figures/eda1_gold_diff.png, figures/eda2_corr.png")
