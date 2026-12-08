# 프로젝트 규칙 — 롤 서렌 추천 봇

## 목표
- 질문: 10분 기록만 보고, 15분 서렌 투표를 띄워도 되는(블루팀이 질) 판을 고를 수 있을까?
- 양성 클래스(1): 블루팀 패배 → y = 1 - blueWins
- 1순위 지표: 정밀도 ≥ 0.90 을 지키는 임계값에서의 재현율
- 그 임계값에서 서렌을 제안하는 판 수 = 예산 K

## 데이터
- 원본: data/raw/high_diamond_ranked_10min.csv (Kaggle, League of Legends Diamond Ranked Games 10min)
- 블루팀 시점 한 줄 = 한 판. 레드팀 시점으로 뒤집어 행을 늘리지 않는다(같은 판이 Train·Valid에 섞이는 누수).
- gameId 는 식별용이라 특성에서 뺀다.
- red 열 중 blue 열과 부호만 반대이거나 서로 반대인 열(예: redGoldDiff, redFirstBlood)은 중복이므로 뺀다. 뺀 열 목록을 data_card.md 에 남긴다.
- 다른 열과 값이 같거나 다른 열에서 계산되는 열(예: redKills=blueDeaths, GoldPerMin=TotalGold/10)도 뺀다. 최종 특성 25개, 목록은 data_card.md 를 따른다.
- 모든 모델은 같은 25개 특성을 쓴다.

## 절대 규칙
- data/test.csv 는 내가 '최종 판정'이라고 말하기 전까지 절대 읽지 않는다.
- Train / Valid / Test 분할은 60 / 20 / 20, stratify=y, random_state=42 로 고정한다.
- 전처리는 Pipeline 으로 묶고 기준값(평균·표준편차 등)은 Train 에서만 구한다.
- random_state=42 를 난수를 쓰는 모든 곳에 넣는다.
- 모델 결과는 scoreboard.csv 에 한 줄씩 남긴다(모델 이름, 정밀도, 재현율, F1, AUC, 1순위 지표).
- 로지스틱 회귀는 반드시 포함한다.

## 작업 방식
- 코드를 실행하기 전에 무엇을 할지 3줄로 먼저 설명한다.
- 내가 실행 전 예상을 ai_log.md 에 적었는지 확인하고, 안 적었으면 먼저 적으라고 말한다.
- 주석과 설명은 한국어로, 고등학생이 이해할 수 있게 쓴다.
- 내가 요청하지 않은 모델이나 라이브러리를 추가하지 않는다.
- 라이브러리 버전은 수업 환경과 같게 유지한다:
  numpy==2.4.4 pandas==3.0.2 scikit-learn==1.8.0 xgboost==3.2.0 lightgbm==4.7.0 shap==0.52.0 matplotlib==3.11.2
- 그림의 한글 글꼴은 AppleGothic 을 쓴다.
