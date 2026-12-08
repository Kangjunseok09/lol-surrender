# AI 활용 기록

| 시각 | 요청 요약 | 내 예상 (실행 전에 적기) | 결과 | 내가 확인·수정한 것 |
| --- | --- | --- | --- | --- |
| 1차시 | 데이터 크기·열·정답 비율 확인 | 행 수: 약 10,000 / 블루 패배 비율: 약 50% | 9,879행 × 40열, 결측 0, gameId 중복 0, 블루 패배 4,949판(50.10%). 중복 red 열 후보: redFirstBlood, redGoldDiff, redExperienceDiff | 예상과 거의 일치 |
| 2차시 | check_data.py 가 못 잡는 중복 열 추가 확인 | - | 값이 같은 열: blueKills=redDeaths, blueDeaths=redKills / 계산되는 열: CSPerMin=TotalMinionsKilled/10, GoldPerMin=TotalGold/10, EliteMonsters=Dragons+Heralds(블루·레드 모두), GoldDiff·ExperienceDiff=블루−레드 | 원본 CSV 앞부분을 cut 으로 뽑아 봄. 7,11,11,7 처럼 blueKills=redDeaths, blueDeaths=redKills 맞았음 |
| 2차시 | 중복 열을 어디까지 뺄지 AI 추천받음 | - | 13개 제거해서 특성 25개 (목록·이유는 data_card.md). CLAUDE.md 규칙에 추가 | 처형(포탑·미니언에게 죽음)이 있으면 blueDeaths≠redKills 일 수 있다고 지적. 데이터에선 모든 행이 같음을 확인, 빼는 결정은 유지. data_card 의 이유 문장을 '게임 규칙'이 아니라 '이 데이터에서 같음'으로 고치게 함 |
| 2차시 | CLAUDE.md 질문·정밀도 기준을 AI에게 추천받음 (분할 비율은 60/20/20으로 내가 선택) | - | 질문은 예시 문장, 정밀도 ≥ 0.90 추천 | 추천 근거를 읽고 받아들임 (근거를 내 말로 설명할 수 있어야 함) |
| 2차시 | Train/Valid/Test 60/20/20 분할 | 세 세트의 블루 패배 비율이 1~2%p 정도 차이 날 것 | Train 5,927판 50.09% / Valid 1,976판 50.10% / Test 1,976판 50.10%, 차이 0.01%p. 예상보다 훨씬 작음 (stratify 가 비율을 맞춰 줌) | wc -l 로 세 봄. 5928 / 1977 / 1977 줄이라 헤더 빼면 숫자 맞음 |
| 2차시 | 탐색 그래프: 골드 차이별 승패 분포 | blueGoldDiff 로 승패가 뚜렷하게 갈릴 것 | 절반만 맞음. ±5000 넘는 판은 98%/2%로 뚜렷하지만, −1000~+1000 구간은 패배 비율 43~56%로 섞여 있음. 상관계수 −0.51 로 25개 중 가장 강함 | 그래프 직접 봄. 골드 차이가 5000 넘게 나면 거의 한 색이라 확실히 갈리는데, 5000 안쪽은 많이 겹쳐서 골드 차이만으로는 구분이 어렵다 |
| 2차시 | 이상치 점검 (Train) | - | 와드 설치 최댓값 221·276개(99%는 약 105개). 행을 지우지 않고 유지하기로 함 (이유는 data_card.md) | train.csv 를 와드 수로 정렬해서 봄. 최댓값 221 맞았음 (gameId 4506573625) |
| 2차시 | 그래프 경고 수정 | - | AppleGothic 에 '−' 기호가 없어서 경고가 나서 일반 '-' 로 바꿈. 골드 차이 범위가 ±11000 을 넘어 그래프 범위를 ±12000 으로 넓힘 | - |
| 2차시 | 누수 검사 3가지 (내가 직접 실행) | - | grep: StandardScaler 가 Pipeline 안에 있음, eda.py 는 load_split("train") 만 씀 / head: train.csv 열 27개, blueWins 없음 / grep: test.csv 는 split.py 에서 저장만 하고 읽는 곳 없음 | 셋 다 문제 없었음 |
