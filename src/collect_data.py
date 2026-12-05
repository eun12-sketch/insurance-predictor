"""1단계: 데이터 수집 및 관리 (5장)

공개된 의료보험료 데이터셋(CSV)을 requests로 내려받아 파일로 저장하고,
sqlite3 데이터베이스에 테이블로 적재한다.

데이터 출처: Brett Lantz, "Machine Learning with R" 예제 데이터 (insurance.csv)
https://github.com/stedy/Machine-Learning-with-R-datasets
"""
import io
import sqlite3
from pathlib import Path

import pandas as pd
import requests

DATA_URL = (
    "https://raw.githubusercontent.com/stedy/"
    "Machine-Learning-with-R-datasets/master/insurance.csv"
)
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "dataset" / "insurance.csv"
DB_PATH = BASE_DIR / "dataset" / "insurance.db"


def download_csv(url):
    """URL에서 CSV를 내려받아 DataFrame으로 반환한다."""
    response = requests.get(url, timeout=10)
    response.raise_for_status()  # 200 OK가 아니면 예외 발생
    return pd.read_csv(io.StringIO(response.text))


def save_to_db(df, db_path, table="insurance"):
    """DataFrame을 sqlite3 DB의 테이블로 저장한다."""
    with sqlite3.connect(db_path) as conn:
        df.to_sql(table, conn, if_exists="replace", index=False)
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return count


def main():
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = download_csv(DATA_URL)
    df.to_csv(CSV_PATH, index=False)
    print(f"CSV 저장 완료: {CSV_PATH} ({df.shape[0]}행 x {df.shape[1]}열)")

    count = save_to_db(df, DB_PATH)
    print(f"DB 저장 완료: {DB_PATH} (insurance 테이블 {count}행)")

    # DB에서 SQL로 다시 조회해 확인
    with sqlite3.connect(DB_PATH) as conn:
        query = """
            SELECT smoker, COUNT(*) AS n, ROUND(AVG(charges), 0) AS avg_charges
            FROM insurance GROUP BY smoker
        """
        print(pd.read_sql(query, conn))


if __name__ == "__main__":
    main()
