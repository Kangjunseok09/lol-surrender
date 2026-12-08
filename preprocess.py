# 전처리 규칙을 한 곳에 모아 둔 파일
# - 어떤 열을 특성으로 쓰는지(FEATURES), 어떤 열을 뺐는지(DROP_COLS)
# - Train / Valid 를 불러오는 함수 (Test 는 여기서 절대 불러오지 않는다)
# - 모델 앞에 붙일 전처리 Pipeline (표준화 기준값은 fit 할 때 Train 에서만 구해진다)

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "y"        # 정답: 1 = 블루팀 패배 (y = 1 - blueWins)
ID_COL = "gameId"   # 판 번호. 틀린 사례를 찾아볼 때만 쓰고, 특성에는 넣지 않는다.

# 다른 열만 보면 값을 바로 알 수 있어서 뺀 13개 열 (이유는 data_card.md)
DROP_COLS = [
    "redFirstBlood",      # = 1 - blueFirstBlood
    "redGoldDiff",        # = -blueGoldDiff
    "redExperienceDiff",  # = -blueExperienceDiff
    "redKills",           # = blueDeaths (이 데이터에서 모든 행이 같음)
    "redDeaths",          # = blueKills  (이 데이터에서 모든 행이 같음)
    "blueCSPerMin", "redCSPerMin",          # = TotalMinionsKilled / 10
    "blueGoldPerMin", "redGoldPerMin",      # = TotalGold / 10
    "blueEliteMonsters", "redEliteMonsters",  # = Dragons + Heralds
    "redTotalGold",        # = blueTotalGold - blueGoldDiff
    "redTotalExperience",  # = blueTotalExperience - blueExperienceDiff
]

# 모델이 실제로 보는 25개 특성 (모든 모델이 똑같이 쓴다)
FEATURES = [
    "blueWardsPlaced", "blueWardsDestroyed", "blueFirstBlood",
    "blueKills", "blueDeaths", "blueAssists",
    "blueDragons", "blueHeralds", "blueTowersDestroyed",
    "blueTotalGold", "blueAvgLevel", "blueTotalExperience",
    "blueTotalMinionsKilled", "blueTotalJungleMinionsKilled",
    "blueGoldDiff", "blueExperienceDiff",
    "redWardsPlaced", "redWardsDestroyed", "redAssists",
    "redDragons", "redHeralds", "redTowersDestroyed",
    "redAvgLevel", "redTotalMinionsKilled", "redTotalJungleMinionsKilled",
]
assert len(FEATURES) == 25


def load_split(name):
    """'train' 또는 'valid' 를 불러와 (X, y) 로 돌려준다.
    'test' 는 일부러 막아 둔다. Test 는 5차시 최종 판정 때 한 번만 따로 읽는다."""
    if name not in ("train", "valid"):
        raise ValueError("load_split 은 'train' 또는 'valid' 만 불러올 수 있다 (Test 는 금지)")
    df = pd.read_csv(f"data/{name}.csv")
    return df[FEATURES], df[TARGET]


def make_pipeline(model):
    """전처리(표준화) + 모델을 하나로 묶는다.
    pipeline.fit(X_train, y_train) 을 하면 평균·표준편차가 Train 에서만 계산되고,
    Valid 에는 그 값을 그대로 적용만 한다 (= 누수 방지).
    결측값은 원본에 0개라서 채우는 단계는 넣지 않았다."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", model),
    ])
