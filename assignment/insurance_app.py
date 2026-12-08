"""4단계: 응용 SW - 내 보험료 도우미 (CLI)

insurance_model.py 가 저장한 모델 파일을 joblib으로 불러와 다음 3가지 기능을 제공한다.
  기능 A. 보험료 예측       : 내 정보로 연간·월 예상 의료보험료 계산
  기능 B. 절감 시뮬레이션   : 금연·체중 감량 시 보험료가 얼마나 줄어드는지 계산
  기능 C. 가입자 유형 분석  : KMeans 군집으로 나와 비슷한 그룹을 찾고 위치 비교

참고: 입력 검증 함수 구조는 강의 예제
https://github.com/cgsong0730/ds_and_ai/blob/master/assignment/ex_auto_logistic_app.py 를 참고함.
"""
import math
import sqlite3
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "insurance_model.joblib"
CLUSTER_PATH = BASE_DIR / "models" / "insurance_cluster.joblib"
DB_PATH = BASE_DIR / "dataset" / "insurance.db"

USD_TO_KRW = 1400  # 원화 환산용 환율(원/달러). 필요하면 수정
NORMAL_BMI = 24.9  # WHO 정상 체중 BMI 상한
REGIONS = {"1": "northeast", "2": "northwest", "3": "southeast", "4": "southwest"}


# ---------------------------------------------------------------- 입력 도우미
def read_number(prompt, minimum, maximum, integer=False):
    while True:
        try:
            value = float(input(prompt))
        except ValueError:
            print("  숫자를 입력해 주세요.")
            continue
        if not math.isfinite(value) or not minimum <= value <= maximum:
            print(f"  {minimum}부터 {maximum}까지의 숫자를 입력해 주세요.")
        elif integer and not value.is_integer():
            print("  정수로 입력해 주세요.")
        else:
            return int(value) if integer else value


def read_choice(prompt, choices):
    while True:
        value = input(prompt).strip().lower()
        if value in choices:
            return choices[value]
        print(f"  다음 중 하나를 입력해 주세요: {', '.join(choices)}")


def read_profile():
    print("\n[내 정보 입력] 학습 데이터 범위(나이 18~64세) 안에서 입력해 주세요.")
    age = read_number("나이 (세, 18~64): ", 18, 64, integer=True)
    sex = read_choice("성별 (m=남성, f=여성): ", {"m": "male", "f": "female"})
    height = read_number("키 (cm, 130~210): ", 130, 210)
    weight = read_number("몸무게 (kg, 30~200): ", 30, 200)
    children = read_number("부양 자녀 수 (명, 0~5): ", 0, 5, integer=True)
    smoker = read_choice("흡연 여부 (y=흡연, n=비흡연): ", {"y": "yes", "n": "no"})
    region = read_choice("거주 지역 - 미국 기준 (1=북동, 2=북서, 3=남동, 4=남서): ", REGIONS)
    bmi = weight / (height / 100) ** 2
    print(f"  → 계산된 BMI: {bmi:.1f}")
    if not 15 <= bmi <= 54:
        print("  ※ BMI가 학습 데이터 범위(약 16~53)를 벗어나 예측이 부정확할 수 있습니다.")
    return {"age": age, "sex": sex, "bmi": round(bmi, 2), "children": children,
            "smoker": smoker, "region": region, "height": height, "weight": weight}


def predict(model, profile, **changes):
    """profile의 일부 값을 바꿔서(changes) 연간 보험료를 예측한다."""
    row = {k: profile[k] for k in ["age", "sex", "bmi", "children", "smoker", "region"]}
    row.update(changes)
    return max(float(model.predict(pd.DataFrame([row]))[0]), 0.0)


def money(usd):
    man = usd * USD_TO_KRW / 10000  # 만 원 단위
    krw = f"{man / 10000:,.1f}억 원" if man >= 10000 else f"{man:,.0f}만 원"
    return f"{usd:,.0f} USD (약 {krw})"


# ---------------------------------------------------------------- 기능 A
def feature_a_predict(model, profile):
    """기능 A. 보험료 예측: 연간 보험료와 월 납입액을 계산한다."""
    annual = predict(model, profile)
    print("\n===== 기능 A. 예상 보험료 =====")
    print(f"연간 예상 보험료 : {money(annual)}")
    print(f"월 예상 납입액   : {money(annual / 12)}")
    # 10년 뒤 같은 조건일 때 보험료 (나이만 변경)
    if profile["age"] + 10 <= 64:
        later = predict(model, profile, age=profile["age"] + 10)
        print(f"10년 뒤 예상     : {money(later)} ({(later - annual) / annual * 100:+.1f}%)")


# ---------------------------------------------------------------- 기능 B
def feature_b_simulate(model, profile):
    """기능 B. 생활습관 개선 시 보험료 절감액을 시뮬레이션한다."""
    now = predict(model, profile)
    print("\n===== 기능 B. 보험료 절감 시뮬레이션 =====")
    print(f"현재 예상 보험료: {money(now)}")
    scenarios = []

    if profile["smoker"] == "yes":
        scenarios.append(("금연할 경우", predict(model, profile, smoker="no")))

    if profile["bmi"] > NORMAL_BMI:
        target_weight = NORMAL_BMI * (profile["height"] / 100) ** 2
        loss = profile["weight"] - target_weight
        scenarios.append((f"정상 BMI({NORMAL_BMI})까지 {loss:.1f}kg 감량할 경우",
                          predict(model, profile, bmi=NORMAL_BMI)))

    if not scenarios:
        print("비흡연이고 BMI도 정상 범위라서 이미 보험료가 낮은 생활습관입니다!")
        return

    effective = []
    for title, value in scenarios:
        saving = now - value
        print(f"- {title}: {money(value)}")
        if saving < now * 0.01:  # 1% 미만 변화는 모델 오차 수준으로 보고 효과 없음 처리
            print("    → 보험료 변화가 거의 없습니다 (데이터상 BMI 30 이상일 때 영향이 큼)")
        else:
            print(f"    → 연간 {money(saving)} 절감 ({saving / now * 100:.1f}%)")
            effective.append((title, saving))
    if effective:
        best_title, best_saving = max(effective, key=lambda s: s[1])
        print(f"가장 효과가 큰 방법: {best_title} (10년 누적 절감 약 {money(best_saving * 10)})")


# ---------------------------------------------------------------- 기능 C
def describe_cluster(row):
    if row["흡연비율"] >= 0.5:
        return "흡연자 그룹"
    if row["평균나이"] < 33:
        age = "청년층"
    elif row["평균나이"] < 47:
        age = "중년층"
    else:
        age = "중장년층"
    return f"{age} 비흡연 그룹"


def feature_c_cluster(model, cluster, data, profile):
    """기능 C. KMeans 군집으로 나와 비슷한 가입자 그룹을 찾고 비교한다."""
    mine = predict(model, profile)
    x = pd.DataFrame([{"age": profile["age"], "bmi": profile["bmi"],
                       "children": profile["children"],
                       "smoker_yes": int(profile["smoker"] == "yes")}])
    my_group = int(cluster.predict(x)[0])

    summary = data.groupby("cluster").agg(
        인원=("charges", "size"), 평균나이=("age", "mean"), 평균BMI=("bmi", "mean"),
        흡연비율=("smoker", lambda s: (s == "yes").mean()), 평균보험료=("charges", "mean"))
    group = summary.loc[my_group]
    group_charges = data.loc[data["cluster"] == my_group, "charges"]
    # 상위 X% = 나보다 보험료가 같거나 높은 사람의 비율
    rank_all = max((data["charges"] >= mine).mean() * 100, 1)
    rank_group = max((group_charges >= mine).mean() * 100, 1)

    print("\n===== 기능 C. 가입자 유형 분석 =====")
    print(f"나의 유형 : {my_group}번 군집 - {describe_cluster(group)}")
    print(f"  (그룹 인원 {int(group['인원'])}명, 평균 나이 {group['평균나이']:.0f}세, "
          f"평균 BMI {group['평균BMI']:.1f}, 흡연 비율 {group['흡연비율'] * 100:.0f}%)")
    print(f"그룹 평균 보험료 : {money(group['평균보험료'])}")
    print(f"나의 예상 보험료 : {money(mine)}")
    diff = mine - group["평균보험료"]
    print(f"  → 그룹 평균보다 {abs(diff):,.0f} USD {'높음' if diff > 0 else '낮음'}")
    print(f"보험료 순위 : 전체 가입자 중 상위 {rank_all:.0f}%, 같은 그룹 안에서 상위 {rank_group:.0f}%")

    print("\n[전체 군집 비교]")
    for idx, row in summary.iterrows():
        mark = "◀ 나" if idx == my_group else ""
        print(f"  {idx}번 {describe_cluster(row):<16} 평균 {row['평균보험료']:>9,.0f} USD  {mark}")


# ---------------------------------------------------------------- 메인
def load_resources():
    for path, script in [(MODEL_PATH, "insurance_model.py"), (CLUSTER_PATH, "insurance_model.py"),
                         (DB_PATH, "insurance_model.py")]:
        if not path.is_file():
            raise SystemExit(f"파일이 없습니다: {path}\n먼저 {script}를 실행해 주세요.")
    model = joblib.load(MODEL_PATH)
    cluster = joblib.load(CLUSTER_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        data = pd.read_sql("SELECT * FROM insurance", conn).drop_duplicates()
    x = data[["age", "bmi", "children"]].assign(smoker_yes=(data["smoker"] == "yes").astype(int))
    data["cluster"] = cluster.predict(x)
    return model, cluster, data


def main():
    model, cluster, data = load_resources()
    print("=" * 46)
    print("   내 보험료 도우미 - 의료보험료 예측 서비스")
    print("=" * 46)
    print("※ 미국 의료보험 데이터(1,338명)로 학습한 모델이며, 실제 보험료와 다를 수 있습니다.")
    profile = read_profile()

    menu = {"1": "보험료 예측", "2": "절감 시뮬레이션", "3": "가입자 유형 분석",
            "4": "내 정보 다시 입력", "0": "종료"}
    while True:
        print("\n" + "  ".join(f"[{k}] {v}" for k, v in menu.items()))
        choice = read_choice("메뉴 선택: ", {k: k for k in menu})
        if choice == "1":
            feature_a_predict(model, profile)
        elif choice == "2":
            feature_b_simulate(model, profile)
        elif choice == "3":
            feature_c_cluster(model, cluster, data, profile)
        elif choice == "4":
            profile = read_profile()
        else:
            print("이용해 주셔서 감사합니다.")
            break


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
