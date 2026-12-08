# 데이터 기본 점검 스크립트
# 원본 CSV를 읽어서 크기, 자료형, 결측값, 정답 비율, 중복되는 red 열을 확인한다.
# (data/test.csv 는 절대 읽지 않는다. 여기서는 원본 파일만 본다.)

import numpy as np
import pandas as pd

DATA_PATH = "data/raw/high_diamond_ranked_10min.csv"

df = pd.read_csv(DATA_PATH)

# ------------------------------------------------------------
# 1) 행 수와 열 수
# ------------------------------------------------------------
print("## 1. 데이터 크기")
print(f"행 수(판 수): {df.shape[0]}")
print(f"열 수: {df.shape[1]}")
print()

# ------------------------------------------------------------
# 2) 열 이름, 자료형, 결측값 개수 (한 표로 묶어서 보여 준다)
# ------------------------------------------------------------
print("## 2. 열 이름 / 자료형 / 결측값 개수")
print("| 번호 | 열 이름 | 자료형 | 결측값 |")
print("| --- | --- | --- | --- |")
for i, col in enumerate(df.columns, start=1):
    print(f"| {i} | {col} | {df[col].dtype} | {df[col].isna().sum()} |")
print()
print(f"결측값 총합: {df.isna().sum().sum()}")
print()

# ------------------------------------------------------------
# 3) gameId 중복 확인
#    같은 판이 두 번 들어 있으면 나중에 Train/Valid 에 섞여 누수가 생길 수 있다.
# ------------------------------------------------------------
dup_count = df["gameId"].duplicated().sum()
print("## 3. gameId 중복")
print(f"중복된 gameId 개수: {dup_count}")
print()

# ------------------------------------------------------------
# 4) 정답 비율
#    blueWins: 1 = 블루 승리, 0 = 블루 패배
#    우리의 양성 클래스(1)는 '블루팀 패배' 이므로 y = 1 - blueWins 로 뒤집는다.
# ------------------------------------------------------------
y = 1 - df["blueWins"]
n = len(df)
print("## 4. 정답 비율")
print("| 값 | 뜻 | 개수 | 비율 |")
print("| --- | --- | --- | --- |")
for v in [0, 1]:
    cnt = (df["blueWins"] == v).sum()
    meaning = "블루 승리" if v == 1 else "블루 패배"
    print(f"| blueWins={v} | {meaning} | {cnt} | {cnt / n:.2%} |")
print()
print(f"→ 우리 정답 y = 1 - blueWins (양성 1 = 블루팀 패배)")
print(f"   y=1(블루 패배, 서렌 대상): {y.sum()}판 ({y.mean():.2%})")
print(f"   y=0(블루 승리):            {(y == 0).sum()}판 ({1 - y.mean():.2%})")
print()

# ------------------------------------------------------------
# 5) blue 열과 겹치는 red 열 찾기
#    방법: 모든 (blue 열, red 열) 짝을 하나씩 더해 본다.
#      - 모든 행에서 blue + red = 0 이면 → 부호만 반대 (예: 골드 차이)
#      - 모든 행에서 blue + red = 1 이면 → 서로 반대 (예: 퍼스트 블러드, 둘 중 한 팀만 1)
#    이런 red 열은 blue 열만 보면 바로 계산되므로 새 정보가 없다 = 중복.
#    소수점 열도 있어서 '정확히 같다' 대신 np.isclose(아주 가까우면 같다고 봄)를 쓴다.
#    단, 두 열이 모두 0 뿐인 경우처럼 '항상 같은 값'인 열은 우연히 맞을 수 있어서 따로 표시한다.
# ------------------------------------------------------------
blue_cols = [c for c in df.columns if c.startswith("blue") and c != "blueWins"]
red_cols = [c for c in df.columns if c.startswith("red")]

pairs = []
for b in blue_cols:
    for r in red_cols:
        s = df[b] + df[r]
        if np.isclose(s, 0).all():
            pairs.append((b, r, "합이 항상 0 (부호만 반대)"))
        elif np.isclose(s, 1).all():
            pairs.append((b, r, "합이 항상 1 (서로 반대)"))

print("## 5. blue 열과 겹치는 red 열")
print(f"검사한 조합 수: blue {len(blue_cols)}개 × red {len(red_cols)}개 = {len(blue_cols) * len(red_cols)}개")
print("| blue 열 | red 열 | 관계 | 상수 열 여부 |")
print("| --- | --- | --- | --- |")
for b, r, rel in pairs:
    const = "주의: 값이 하나뿐" if df[b].nunique() == 1 or df[r].nunique() == 1 else "-"
    print(f"| {b} | {r} | {rel} | {const} |")
print()
print(f"→ 빼야 할 red 열 후보: {[r for _, r, _ in pairs]}")
