from kfp import compiler, dsl

IMAGE = "wahab124/btc-forecast:latest"

FEATURE_CODE = """
import os
import sys

import pandas as pd

raw_dir, out_dir = sys.argv[1], sys.argv[2]
df = pd.read_csv(os.path.join(raw_dir, "btc_raw.csv"), parse_dates=["Date"])
df = df.drop_duplicates("Date").sort_values("Date").dropna()
df["ma7"] = df["Close"].rolling(7).mean()
df["ma30"] = df["Close"].rolling(30).mean()
df["volatility7"] = df["Close"].pct_change().rolling(7).std()
df["target_next_close"] = df["Close"].shift(-1)
os.makedirs(out_dir, exist_ok=True)
df.to_csv(os.path.join(out_dir, "btc_features.csv"), index=False)
print(f"Wrote {len(df)} rows")
"""


@dsl.container_component
def ingest_data(raw_data: dsl.Output[dsl.Dataset]):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["sh", "-c"],
        args=['DATA_DIR="$0" python /app/src/etl_fetch.py', raw_data.path],
    )


@dsl.container_component
def generate_features(
    raw_data: dsl.Input[dsl.Dataset],
    features: dsl.Output[dsl.Dataset],
):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-c"],
        args=[FEATURE_CODE, raw_data.path, features.path],
    )


@dsl.container_component
def train_model(
    raw_data: dsl.Input[dsl.Dataset],
    features: dsl.Input[dsl.Dataset],
    model: dsl.Output[dsl.Model],
):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["sh", "-c"],
        args=[
            'DATA_DIR="$0" MODEL_DIR="$1" python /app/src/train_forecast.py',
            raw_data.path,
            model.path,
        ],
    )


@dsl.pipeline(
    name="btc-forecast-pipeline",
    description="Daily BTC-USD ingestion, feature generation and 7-day forecast training",
)
def btc_pipeline():
    ingest = ingest_data()
    feats = generate_features(raw_data=ingest.outputs["raw_data"])
    train_model(
        raw_data=ingest.outputs["raw_data"],
        features=feats.outputs["features"],
    )


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=btc_pipeline,
        package_path="kubeflow/btc_kfp_pipeline.yaml",
    )
    print("Compiled to kubeflow/btc_kfp_pipeline.yaml")
