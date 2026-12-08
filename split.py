# 원본 CSV 를 Train / Valid / Test = 60 / 20 / 20 으로 나눠 저장한다.
# - 정답 y = 1 - blueWins (1 = 블루팀 패배)
# - stratify=y : 세 세트의 블루 패배 비율이 원본과 같아지도록 나눈다
# - random_state=42 : 누가 실행해도 똑같이 나뉜다
# - 저장만 하고, 저장한 test.csv 는 다시 읽지 않는다

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocess import DROP_COLS, FEATURES, ID_COL, TARGET

RAW_PATH = "data/raw/high_diamond_ranked_10min.csv"

df = pd.read_csv(RAW_PATH)
df[TARGET] = 1 - df["blueWins"]
df = df[[ID_COL] + FEATURES + [TARGET]]  # blueWins 와 DROP_COLS 13개는 여기서 빠진다
assert not set(DROP_COLS) & set(df.columns)

# 1단계: 전체의 20% 를 Test 로 떼어 둔다
train_valid, test = train_test_split(
    df, test_size=0.20, stratify=df[TARGET], random_state=42
)
# 2단계: 남은 80% 중 25% 를 Valid 로 (0.8 × 0.25 = 전체의 20%)
train, valid = train_test_split(
    train_valid, test_size=0.25, stratify=train_valid[TARGET], random_state=42
)

# 같은 판이 두 세트에 들어가지 않았는지 확인
assert not set(train[ID_COL]) & set(valid[ID_COL])
assert not set(train[ID_COL]) & set(test[ID_COL])
assert not set(valid[ID_COL]) & set(test[ID_COL])

train.to_csv("data/train.csv", index=False)
valid.to_csv("data/valid.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("| 세트 | 판 수 | 비율 | 블루 패배(y=1) | 블루 패배 비율 |")
print("| --- | --- | --- | --- | --- |")
for name, part in [("Train", train), ("Valid", valid), ("Test", test), ("전체", df)]:
    print(f"| {name} | {len(part)} | {len(part) / len(df):.1%} | "
          f"{part[TARGET].sum()} | {part[TARGET].mean():.2%} |")
print(f"\n특성 수: {len(FEATURES)}개")
