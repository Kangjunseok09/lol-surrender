# 1순위 지표 계산 함수 (train_models.py, overfit.py 등 여러 파일에서 같이 쓴다)
# 1순위 지표: 정밀도 ≥ 0.90 을 지키는 기준(임계값) 중에서 재현율이 가장 높은 값
# 그 기준에서 서렌을 추천하는 판 수 = K

import numpy as np
from sklearn.metrics import precision_recall_curve

MIN_PRECISION = 0.90   # CLAUDE.md 에서 정한 정밀도 기준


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
