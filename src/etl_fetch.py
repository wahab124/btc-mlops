import os
import time

import pandas as pd
import requests
import yfinance as yf

DATA_DIR = os.getenv("DATA_DIR", "data")
RAW_PATH = os.path.join(DATA_DIR, "btc_raw.csv")
COLS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def fetch_yfinance(period="5y", retries=2):
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                "BTC-USD",
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                return df.reset_index()[COLS]
        except Exception as e:
            print(f"yfinance error: {e}")
        print(f"yfinance attempt {attempt} failed")
        time.sleep(3)
    raise RuntimeError("yfinance failed")


def fetch_binance(days=1800):
    url = "https://api.binance.com/api/v3/klines"
    rows, end, remaining = [], None, days
    while remaining > 0:
        params = {"symbol": "BTCUSDT", "interval": "1d", "limit": min(1000, remaining)}
        if end:
            params["endTime"] = end
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows = batch + rows
        end = batch[0][0] - 1
        remaining -= len(batch)
    df = pd.DataFrame(rows).iloc[:, :6]
    df.columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
    df["Date"] = pd.to_datetime(df["Date"], unit="ms").dt.normalize()
    for c in COLS[1:]:
        df[c] = df[c].astype(float)
    return df.drop_duplicates("Date").sort_values("Date")


def fetch_btc():
    try:
        df = fetch_yfinance()
        print("Source: yfinance")
    except Exception:
        print("Falling back to Binance API...")
        df = fetch_binance()
        print("Source: Binance")
    return df


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    df = fetch_btc()
    df.to_csv(RAW_PATH, index=False)
    print(f"Saved {len(df)} rows to {RAW_PATH} (last date: {df['Date'].iloc[-1]})")


if __name__ == "__main__":
    main()
