# 롤 서렌 추천 봇

롤 다이아 랭크 10분 기록만 보고, 15분 서렌 투표를 띄워도 되는(블루팀이 질) 판을 고르는 분류 모델.

- 정답(양성 1): 블루팀 패배 (y = 1 - blueWins)
- 1순위 지표: 정밀도 0.90 이상을 지키는 임계값에서의 재현율
- 최종 모델: 로지스틱 회귀, 임계값 0.822

## 결과 요약
| | 정밀도 | 재현율 | AUC | 서렌 추천 판 수(K) | 무작위 대비 |
| --- | --- | --- | --- | --- | --- |
| Valid (1,976판) | 0.901 | 0.258 | 0.798 | 283 | 1.80배 |
| Test (1,976판, 한 번만 사용) | 0.899 | 0.295 | 0.826 | 325 | 1.79배 |

## 실행 방법

### 1. 환경 만들기 (Python 3.12)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
라이브러리 버전은 requirements.txt 에 고정되어 있다. 버전이 다르면 숫자가 조금 달라질 수 있다.

### 2. 데이터 넣기
Kaggle 의 League of Legends Diamond Ranked Games (10 min) 데이터에서 `high_diamond_ranked_10min.csv` 를 받아 아래 위치에 넣는다. 데이터는 저장소에 올리지 않았다.
```
data/raw/high_diamond_ranked_10min.csv
```
https://www.kaggle.com/datasets/bobbyscience/league-of-legends-diamond-ranked-games-10-min

### 3. 순서대로 실행
프로젝트 폴더 맨 위에서 실행한다.
```bash
python check_data.py      # 1차시: 데이터 크기, 결측, 정답 비율, 중복 열 점검
python split.py           # 2차시: Train/Valid/Test 60/20/20 분할 → data/*.csv
python eda.py             # 2차시: 탐색 그래프 2개, 이상치 점검 (Train 만)
python train_models.py    # 3차시: 기준선 2개 + 모델 4개 → scoreboard.csv
python overfit.py         # 4차시: 결정트리 깊이 1~20 과적합 실험
python final_analysis.py  # 4차시: 임계값, 혼동행렬, 로지스틱 계수 (Valid)
python final_test.py      # 5차시: Test 한 번 채점 → test_result.csv
```
모든 난수는 random_state=42 로 고정했다. 순서대로 실행하면 아래 파일의 숫자가 보고서와 같게 나와야 한다.

| 확인할 파일 | 확인할 숫자 |
| --- | --- |
| split.py 출력 | Train 5,927 / Valid 1,976 / Test 1,976판 |
| scoreboard.csv | 1등 로지스틱 회귀, 1순위 지표 0.2576, K 283 |
| overfit_tree_depth.csv | Valid AUC 최고 깊이 4 (0.7912) |
| test_result.csv | 정밀도 0.8985, 재현율 0.2949, K 325 |

## 파일 구성
| 파일 | 내용 |
| --- | --- |
| preprocess.py | 특성 25개 목록, 뺀 열 13개, 표준화 Pipeline, Train/Valid 불러오기 |
| metrics.py | 1순위 지표 계산 함수 |
| data_card.md | 데이터 출처, 뺀 열과 이유, 분할 결과, 이상치, 누수 점검 |
| model_choice.md | 최종 모델 선택 이유 3줄과 임계값 |
| ai_log.md | AI 활용 기록 (요청, 내 예상, 결과, 내가 확인한 것) |
| CLAUDE.md | AI(Claude Code)에게 준 프로젝트 규칙 |
| figures/ | 보고서 그림 (탐색 2개, 순위표, 과적합, 혼동행렬, 임계값, 계수) |

## 지킨 규칙
- data/test.csv 는 final_test.py 에서 한 번만 읽는다.
- 표준화 기준값(평균, 표준편차)은 Pipeline 으로 묶어서 Train 에서만 구한다.
- 모든 모델은 같은 Valid 로 채점했다.
