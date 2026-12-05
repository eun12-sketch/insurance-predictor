# 내 보험료 도우미 - 의료보험료 예측 서비스

공개된 미국 의료보험 데이터(1,338명)로 연간 의료보험료를 예측하는 회귀 모델을 만들고,
이를 활용해 3가지 기능을 제공하는 파이썬 CLI 프로그램입니다.
(데이터과학과인공지능 과제: 데이터 기반 예측 모델 및 서비스 개발하기)

## 기능
| 메뉴 | 기능 | 설명 |
|---|---|---|
| 1 | 보험료 예측 | 나이·성별·키·몸무게·자녀 수·흡연 여부·지역으로 연간/월 보험료와 10년 뒤 보험료 예측 |
| 2 | 절감 시뮬레이션 | 금연하거나 정상 BMI까지 감량했을 때 줄어드는 보험료와 10년 누적 절감액 |
| 3 | 가입자 유형 분석 | KMeans 군집으로 나와 비슷한 가입자 그룹을 찾고, 그룹 평균·전체 순위와 비교 |

## 폴더 구조
```
├─ dataset/   insurance.csv, insurance.db (sqlite3)
├─ figures/   EDA·모델 평가 그래프
├─ models/    insurance_model.joblib (보험료 예측), insurance_cluster.joblib (군집)
└─ src/
   ├─ collect_data.py     데이터 다운로드 및 DB 저장 (5장)
   ├─ eda.py              데이터 랭글링·시각화 (3·4장)
   ├─ insurance_model.py  모델 비교·튜닝·저장 (6·7·8·9장)
   └─ insurance_app.py    응용 SW (CLI)
```

## 실행 방법
```bash
pip install -r requirements.txt
python src/collect_data.py      # 1. 데이터 수집 → dataset/
python src/eda.py               # 2. 탐색적 분석 → figures/
python src/insurance_model.py   # 3. 모델 학습·저장 → models/
python src/insurance_app.py     # 4. 프로그램 실행
```

## 모델 성능
- 후보 10개 모델(선형·다항·Ridge·Lasso·결정트리·KNN·SVR·랜덤포레스트·그레이디언트부스팅·히스토그램GB)을 5-겹 교차검증으로 비교
- 그레이디언트 부스팅을 GridSearchCV(81개 조합)로 튜닝
- 평가 데이터: **R² 0.903**, RMSE 4,224 USD, MAE 2,470 USD

## 데이터 출처
- Brett Lantz, *Machine Learning with R* 예제 데이터 `insurance.csv`
  https://github.com/stedy/Machine-Learning-with-R-datasets

## 참고 코드
- 강의 예제: https://github.com/cgsong0730/ds_and_ai (assignment/ex_auto_logistic_model.py, ex_auto_logistic_app.py)
- 개발 과정에서 GitHub Copilot을 활용함
