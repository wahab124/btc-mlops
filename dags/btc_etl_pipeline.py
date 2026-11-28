import os
from datetime import datetime, timedelta

import pandas as pd
import requests
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

PROJECT = "/opt/airflow/project"
DATA_DIR = os.getenv("DATA_DIR", "/opt/airflow/data")
API_URL = os.getenv("API_URL", "http://api:5000")


def preprocess():
    df = pd.read_csv(f"{DATA_DIR}/btc_raw.csv", parse_dates=["Date"])
    df = df.drop_duplicates("Date").sort_values("Date").dropna()
    df["ma7"] = df["Close"].rolling(7).mean()
    df["ma30"] = df["Close"].rolling(30).mean()
    df["volatility7"] = df["Close"].pct_change().rolling(7).std()
    df["target_next_close"] = df["Close"].shift(-1)
    df.to_csv(f"{DATA_DIR}/btc_features.csv", index=False)
    print(f"Wrote {len(df)} rows with indicators")


def reload_api():
    r = requests.post(f"{API_URL}/reload", timeout=30)
    r.raise_for_status()
    print(r.json())


with DAG(
    dag_id="btc_etl_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["btc", "mlops"],
) as dag:
    fetch = BashOperator(
        task_id="fetch_data",
        bash_command=f"python {PROJECT}/src/etl_fetch.py",
    )
    features = PythonOperator(task_id="preprocess_features", python_callable=preprocess)
    train = BashOperator(
        task_id="train_and_evaluate",
        bash_command=f"python {PROJECT}/src/train_forecast.py",
    )
    reload_model = PythonOperator(
        task_id="reload_api_model", python_callable=reload_api
    )

    fetch >> features >> train >> reload_model
