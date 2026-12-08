# 5차시 최종 판정: Test 를 딱 한 번 쓴다.
# - 모델과 임계값은 4차시에 Valid 로 정한 그대로 쓴다 (model_choice.md)
# - 이 파일은 프로젝트에서 data/test.csv 를 읽는 유일한 곳이다
# - Test 결과를 보고 모델이나 임계값을 바꾸지 않는다

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from metrics import MIN_PRECISION, primary_metric
from preprocess import FEATURES, TARGET, load_split, make_pipeline

X_train, y_train = load_split("train")
X_valid, y_valid = load_split("valid")

# 4차시와 똑같이: Train 으로 학습, 임계값은 Valid 에서 정한다
pipe = make_pipeline(LogisticRegression(max_iter=1000, random_state=42))
pipe.fit(X_train, y_train)
_, th, k_valid = primary_metric(y_valid, pipe.predict_proba(X_valid)[:, 1])
print(f"Valid 에서 정한 임계값: {th:.4f} (Valid K = {k_valid})")

# ---- 여기서 Test 를 처음이자 마지막으로 읽는다 ----
test = pd.read_csv("data/test.csv")
X_test, y_test = test[FEATURES], test[TARGET]

score = pipe.predict_proba(X_test)[:, 1]
y_pred = (score >= th).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
k = int(y_pred.sum())
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred)
expected_random = k * y_test.mean()

result = {
    "모델": "로지스틱 회귀",
    "임계값": th,
    "정밀도": precision,
    "재현율": recall,
    "F1": f1_score(y_test, y_pred, zero_division=0),
    "AUC": roc_auc_score(y_test, score),
    "1순위지표": recall if precision >= MIN_PRECISION else 0.0,
    "K": k,
    "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    "무작위대비배수": tp / expected_random,
}
pd.DataFrame([result]).to_csv("test_result.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

print(f"\n## Test 결과 ({len(y_test)}판, 블루 패배 {int(y_test.sum())}판)")
print(f"정밀도 {precision:.4f}  (기준 {MIN_PRECISION} {'넘음' if precision >= MIN_PRECISION else '못 넘음'})")
print(f"재현율 {recall:.4f}")
print(f"F1 {result['F1']:.4f},  AUC {result['AUC']:.4f}")
print(f"1순위 지표 {result['1순위지표']:.4f}")
print(f"서렌 추천 K = {k}판: 맞은 서렌(TP) {tp}, 헛서렌(FP) {fp}")
print(f"놓친 판(FN) {fn}, 맞게 안 함(TN) {tn}")
print(f"무작위로 {k}판 고를 때 기대값 {expected_random:.1f}판 → {result['무작위대비배수']:.2f}배")
print("\n저장: test_result.csv")
