# 데이터 카드

## 기본 정보
| 항목 | 값 |
| --- | --- |
| 출처 | Kaggle, League of Legends Diamond Ranked Games (10 min) — `data/raw/high_diamond_ranked_10min.csv` |
| 한 줄의 뜻 | 다이아 랭크 한 판의 시작 10분 기록 (블루팀 시점) |
| 행 수 / 열 수 | 9,879행 / 40열 |
| 결측값 / gameId 중복 | 0개 / 0개 |
| 정답 | y = 1 - blueWins (1 = 블루팀 패배 = 서렌 추천 대상) |
| 양성 비율 | 4,949판 (50.10%) |
| 분할 | Train / Valid / Test = 60 / 20 / 20, stratify=y, random_state=42 (`split.py`) |

## 분할 결과
| 세트 | 판 수 | 블루 패배(y=1) | 블루 패배 비율 |
| --- | --- | --- | --- |
| Train | 5,927 | 2,969 | 50.09% |
| Valid | 1,976 | 990 | 50.10% |
| Test | 1,976 | 990 | 50.10% |
- 세 세트에 같은 gameId 가 겹치지 않음을 코드(assert)로 확인했다.
- 파일: data/train.csv, data/valid.csv, data/test.csv (gameId + 특성 25개 + y). git 에는 올리지 않고 `split.py` 로 다시 만든다.

## 뺀 열 (gameId 포함 14개, 특성 38개 중 13개 제거) — 다른 열만 보면 값을 바로 알 수 있어서 새 정보가 없는 열
| 뺀 열 | 이유 (확인 방법: 모든 행에서 성립하는지 코드로 검사) |
| --- | --- |
| gameId | 판 번호일 뿐, 승패와 관계없음 (식별용) |
| redFirstBlood | blueFirstBlood + redFirstBlood = 1 (둘 중 한 팀만 1) |
| redGoldDiff | = −blueGoldDiff |
| redExperienceDiff | = −blueExperienceDiff |
| redKills | = blueDeaths (이 데이터의 모든 행에서 같음. 실제 게임에서는 포탑·미니언 처형 때문에 다를 수 있지만, 이 데이터에는 그 차이가 기록되어 있지 않음) |
| redDeaths | = blueKills (위와 같은 이유) |
| blueCSPerMin, redCSPerMin | = TotalMinionsKilled ÷ 10 (10분 기록이라 10으로 나눈 값) |
| blueGoldPerMin, redGoldPerMin | = TotalGold ÷ 10 |
| blueEliteMonsters, redEliteMonsters | = Dragons + Heralds |
| redTotalGold | = blueTotalGold − blueGoldDiff |
| redTotalExperience | = blueTotalExperience − blueExperienceDiff |

## 남긴 특성 (25개)
- 블루 (16): blueWardsPlaced, blueWardsDestroyed, blueFirstBlood, blueKills, blueDeaths, blueAssists, blueDragons, blueHeralds, blueTowersDestroyed, blueTotalGold, blueAvgLevel, blueTotalExperience, blueTotalMinionsKilled, blueTotalJungleMinionsKilled, blueGoldDiff, blueExperienceDiff
- 레드 (9): redWardsPlaced, redWardsDestroyed, redAssists, redDragons, redHeralds, redTowersDestroyed, redAvgLevel, redTotalMinionsKilled, redTotalJungleMinionsKilled

## 결측·이상치 처리
- 결측값: 0개라서 채우지 않는다.
- 이상치: Train 에서 특성마다 최솟값·1%·99%·최댓값을 확인했다 (`eda.py`).
  - 눈에 띄는 것은 와드 설치 수뿐이다. blueWardsPlaced 는 99%가 103개인데 최댓값이 221개, redWardsPlaced 는 99%가 107개인데 최댓값이 276개다.
  - 10분 동안 와드를 200개 넘게 박는 것은 비정상적이지만, 기록 오류인지 실제 플레이인지 알 수 없다. 그래서 행을 지우지 않고 그대로 둔다.
    - Valid·Test 에서 행을 지우면 채점 대상이 바뀌어 공정한 비교가 안 된다.
    - 와드 설치 수는 승패와의 상관이 거의 0(+0.01~0.02)이라 모델에 주는 영향이 작다.
  - 나머지 열은 범위가 게임상 말이 되는 값이다 (예: 평균 레벨 4.8~8, 드래곤 0~1).

## 탐색 그래프 (Train 만 사용)
- `figures/eda1_gold_diff.png`: 10분 골드 차이 분포를 승패로 나눠 그렸다.
  - 해석: 골드 차이가 −5000 미만이면 블루 패배가 98.4%, +5000 이상이면 2.1%다. 그런데 −1000~+1000 구간에서는 패배 비율이 43~56%로 동전 던지기에 가깝다. 극단적인 판은 쉽게 고를 수 있지만, 대부분의 판은 골드 차이 하나로 가르기 어렵다.
- `figures/eda2_corr.png`: 25개 특성 각각과 정답(블루 패배) 사이의 상관계수다.
  - 해석: 가장 강한 열은 blueGoldDiff(−0.51)와 blueExperienceDiff(−0.49)로, 둘 다 "차이" 열이다. 와드 관련 열은 거의 0이라 승패와 관계가 약하다.

## 누수 점검
- 모든 열이 '10분 시점'에 이미 알 수 있는 값인지: 25개 모두 10분까지의 누적 기록이다. 경기 결과(blueWins)는 정답 y 로만 쓰고 특성에서 뺐다. → (직접 확인: ☑ grep·head 로 확인)
- 전처리 기준값이 Train 에서만 나왔는지: 표준화는 `preprocess.make_pipeline` 안에 있어서 `fit(X_train)` 할 때만 평균·표준편차가 계산된다. 탐색 그래프와 이상치 점검도 Train 만 사용했다. → (직접 확인: ☑ grep·head 로 확인)
- Test 를 읽는 곳: `split.py` 에서 저장만 한다. `load_split("test")` 는 오류가 나도록 막아 두었다. → (직접 확인: ☑ grep·head 로 확인)
