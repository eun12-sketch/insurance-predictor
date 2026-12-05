"""3단계: 모델 생성 (6장 지도학습 기초, 7장 지도학습 심화, 8장 앙상블, 9장 비지도 학습)

- 여러 회귀 알고리즘을 같은 전처리 파이프라인 위에서 5-겹 교차검증으로 비교한다.
- 성능이 가장 좋은 앙상블 모델을 GridSearchCV로 하이퍼파라미터 튜닝한다.
- 평가 데이터로 R², RMSE, MAE를 확인하고 joblib으로 모델을 저장한다.
- KMeans로 가입자 유형을 군집화한 모델도 함께 저장한다(응용 SW의 기능 C에서 사용).

참고: 모델 파일 저장 구조는 강의 예제
https://github.com/cgsong0730/ds_and_ai/blob/master/assignment/ex_auto_logistic_model.py 를 참고함.
"""
import sqlite3
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "dataset" / "insurance.db"
MODEL_PATH = BASE_DIR / "models" / "insurance_model.joblib"
CLUSTER_PATH = BASE_DIR / "models" / "insurance_cluster.joblib"
FIG_DIR = BASE_DIR / "figures"

plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "charges"
CLUSTER_FEATURES = ["age", "bmi", "children", "smoker_yes"]


# ---------------------------------------------------------------- 데이터
def load_data():
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT * FROM insurance", conn)
    df = df.drop_duplicates().dropna().reset_index(drop=True)  # 3장: 중복·결측 제거
    return df


def make_preprocessor():
    """수치형은 표준화, 범주형은 원-핫 인코딩 (7장 스케일링, 8장 ColumnTransformer)"""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
    ])


# ---------------------------------------------------------------- 후보 모델
def candidate_models():
    pre = make_preprocessor
    return {
        # 6장: 선형회귀와 다항회귀
        "선형회귀": Pipeline([("pre", pre()), ("model", LinearRegression())]),
        "다항회귀(2차)": Pipeline([("pre", pre()),
                                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                                ("model", LinearRegression())]),
        # 7장: 규제 회귀, 결정트리, KNN, SVM
        "Ridge": Pipeline([("pre", pre()), ("model", Ridge(alpha=1.0))]),
        "Lasso": Pipeline([("pre", pre()), ("model", Lasso(alpha=10.0, max_iter=10000))]),
        "결정트리": Pipeline([("pre", pre()),
                           ("model", DecisionTreeRegressor(max_depth=4, random_state=42))]),
        "KNN": Pipeline([("pre", pre()), ("model", KNeighborsRegressor(n_neighbors=5))]),
        "SVR": Pipeline([("pre", pre()), ("model", SVR(C=10000, epsilon=1000))]),
        # 8장: 앙상블
        "랜덤포레스트": Pipeline([("pre", pre()),
                              ("model", RandomForestRegressor(n_estimators=200, random_state=42))]),
        "그레이디언트부스팅": Pipeline([("pre", pre()),
                                   ("model", GradientBoostingRegressor(random_state=42))]),
        "히스토그램GB": Pipeline([("pre", pre()),
                              ("model", HistGradientBoostingRegressor(random_state=42))]),
    }


def compare_models(X_train, y_train):
    """5-겹 교차검증 R²로 후보 모델 비교 (7장 cross_val_score)"""
    rows = []
    for name, model in candidate_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        rows.append({"모델": name, "CV R2 평균": scores.mean(), "CV R2 표준편차": scores.std()})
    result = pd.DataFrame(rows).sort_values("CV R2 평균", ascending=False)
    print("\n[후보 모델 5-겹 교차검증 결과]")
    print(result.round(3).to_string(index=False))
    return result


def tune_best(X_train, y_train):
    """그레이디언트 부스팅 하이퍼파라미터 튜닝 (7장·8장 GridSearchCV)"""
    pipe = Pipeline([("pre", make_preprocessor()),
                     ("model", GradientBoostingRegressor(random_state=42))])
    param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
        "model__min_samples_leaf": [5, 10, 20],
    }
    grid = GridSearchCV(pipe, param_grid, cv=5, scoring="r2", n_jobs=-1)
    grid.fit(X_train, y_train)
    print("\n[GridSearchCV 결과]")
    print("조합 수:", len(grid.cv_results_["params"]))
    print("최적 하이퍼파라미터:", grid.best_params_)
    print("최적 CV R2:", round(grid.best_score_, 3))
    return grid.best_estimator_


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    mae = mean_absolute_error(y_test, pred)
    print("\n[평가 데이터 성능]")
    print(f"R2  : {r2:.3f}  (정확도 기준 80% 이상 → {'달성' if r2 >= 0.8 else '미달'})")
    print(f"RMSE: {rmse:,.0f} USD")
    print(f"MAE : {mae:,.0f} USD")
    return pred, r2


def show_importance(model):
    """특성 중요도 (8장 feature_importances_)"""
    names = model.named_steps["pre"].get_feature_names_out()
    importance = pd.Series(model.named_steps["model"].feature_importances_, index=names)
    importance = importance.sort_values(ascending=False)
    print("\n[특성 중요도]")
    print(importance.round(3).to_string())
    return importance


# ---------------------------------------------------------------- 군집 (9장)
def build_cluster(df):
    """가입자 특성으로 KMeans 군집화. 엘보 방법으로 K를 확인한다."""
    X = df[["age", "bmi", "children"]].copy()
    X["smoker_yes"] = (df["smoker"] == "yes").astype(int)

    inertias = []
    for k in range(1, 9):
        km = make_pipeline(StandardScaler(), KMeans(n_clusters=k, n_init=10, random_state=42))
        km.fit(X)
        inertias.append(km.named_steps["kmeans"].inertia_)

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, 9), inertias, marker="o")
    plt.title("KMeans 엘보 방법")
    plt.xlabel("군집 수 K")
    plt.ylabel("관성(inertia)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_kmeans_elbow.png", dpi=150)
    plt.close()

    cluster = make_pipeline(StandardScaler(), KMeans(n_clusters=4, n_init=10, random_state=42))
    df = df.assign(cluster=cluster.fit_predict(X))
    summary = df.groupby("cluster").agg(
        인원=("charges", "size"), 평균나이=("age", "mean"), 평균BMI=("bmi", "mean"),
        흡연비율=("smoker", lambda s: (s == "yes").mean()), 평균보험료=("charges", "mean"),
    )
    print("\n[KMeans 군집(K=4) 요약]")
    print(summary.round(2))
    return cluster, summary


# ---------------------------------------------------------------- 그래프
def draw_results(result, y_test, pred, importance):
    FIG_DIR.mkdir(exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.barh(result["모델"][::-1], result["CV R2 평균"][::-1])
    plt.axvline(0.8, color="red", linestyle="--", label="기준 0.8")
    plt.xlim(0, 1)
    plt.title("후보 모델별 5-겹 교차검증 R²")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_model_compare.png", dpi=150)
    plt.close()

    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, pred, alpha=0.6)
    lim = [0, max(y_test.max(), pred.max())]
    plt.plot(lim, lim, color="red", linestyle="--")
    plt.title("실제 보험료 vs 예측 보험료")
    plt.xlabel("실제 (USD)")
    plt.ylabel("예측 (USD)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_actual_vs_pred.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    importance.sort_values().plot.barh()
    plt.title("특성 중요도 (그레이디언트 부스팅)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_feature_importance.png", dpi=150)
    plt.close()


def main():
    df = load_data()
    print(f"데이터: {df.shape[0]}행 (중복 제거 후)")
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    result = compare_models(X_train, y_train)
    best = tune_best(X_train, y_train)
    pred, r2 = evaluate(best, X_test, y_test)
    importance = show_importance(best)
    draw_results(result, y_test, pred, importance)

    cluster, _ = build_cluster(df)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    joblib.dump(cluster, CLUSTER_PATH)
    print(f"\n모델 저장 완료: {MODEL_PATH}")
    print(f"군집 모델 저장 완료: {CLUSTER_PATH}")


if __name__ == "__main__":
    main()
