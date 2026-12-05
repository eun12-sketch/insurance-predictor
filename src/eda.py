"""2단계: 데이터 랭글링(3장)과 탐색적 분석·시각화(4장)

DB에서 데이터를 불러와 결측치·중복을 점검하고, 기술통계와 그래프로
보험료(charges)에 영향을 주는 요인을 살펴본다. 그래프는 figures/ 에 저장된다.
"""
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "dataset" / "insurance.db"
FIG_DIR = BASE_DIR / "figures"

# 한글 폰트 설정 (Windows: Malgun Gothic, macOS: AppleGothic)
plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_data():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql("SELECT * FROM insurance", conn)


def wrangle(df):
    """결측치·중복 처리와 파생 변수 생성 (3장)"""
    print("결측치 개수:\n", df.isna().sum(), sep="")
    print("중복 행 개수:", df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # 파생 변수: BMI 구간 (WHO 기준)
    df["bmi_group"] = pd.cut(
        df["bmi"], bins=[0, 18.5, 25, 30, 100],
        labels=["저체중", "정상", "과체중", "비만"], right=False,
    )
    # 파생 변수: 연령대
    df["age_group"] = (df["age"] // 10 * 10).astype(str) + "대"
    return df


def describe(df):
    print("\n[기술통계]")
    print(df.describe().round(2))
    print("\n[흡연 여부별 평균 보험료]")
    print(df.groupby("smoker")["charges"].mean().round(0))
    print("\n[BMI 구간 x 흡연 여부 평균 보험료]")
    print(df.pivot_table(index="bmi_group", columns="smoker",
                         values="charges", aggfunc="mean", observed=True).round(0))
    print("\n[수치형 변수와 보험료의 상관계수]")
    print(df[["age", "bmi", "children", "charges"]].corr()["charges"].round(3))


def draw(df):
    FIG_DIR.mkdir(exist_ok=True)

    # ① 보험료 분포
    plt.figure(figsize=(6, 4))
    sns.histplot(df["charges"], bins=40, kde=True)
    plt.title("보험료 분포")
    plt.xlabel("연간 보험료 (USD)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_charges_hist.png", dpi=150)
    plt.close()

    # ② 흡연 여부별 보험료
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="smoker", y="charges")
    plt.title("흡연 여부별 보험료")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_smoker_box.png", dpi=150)
    plt.close()

    # ③ 나이 vs 보험료 (흡연 여부로 색 구분)
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x="age", y="charges", hue="smoker", alpha=0.6)
    plt.title("나이와 보험료")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_age_scatter.png", dpi=150)
    plt.close()

    # ④ BMI vs 보험료 (흡연 여부로 색 구분)
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker", alpha=0.6)
    plt.axvline(30, color="gray", linestyle="--")
    plt.title("BMI와 보험료 (점선: BMI 30)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_bmi_scatter.png", dpi=150)
    plt.close()

    # ⑤ 상관관계 히트맵 (원-핫 인코딩 후)
    encoded = pd.get_dummies(df[["age", "sex", "bmi", "children", "smoker", "region", "charges"]],
                             drop_first=True, dtype=int)
    plt.figure(figsize=(7, 6))
    sns.heatmap(encoded.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("변수 간 상관관계")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_corr_heatmap.png", dpi=150)
    plt.close()
    print(f"\n그래프 저장 완료: {FIG_DIR}")


def main():
    df = wrangle(load_data())
    describe(df)
    draw(df)


if __name__ == "__main__":
    main()
