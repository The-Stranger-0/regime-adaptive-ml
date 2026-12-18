"""Data download and alignment.

Timing rule (the single most important one in this project):
  * A row dated t holds information that was KNOWN AT THE NSE CLOSE (15:30 IST) on day t.
  * NIFTY and India VIX are both computed by NSE during the same session -> usable on day t.
  * USD/INR, S&P 500 and US 10y yield close AFTER the Indian session ends
    (US closes ~02:00 IST next day; Yahoo's USD/INR daily bar covers the 24h day).
    So their day-t value is NOT known at the NSE close on day t. We shift them by one day.
"""
from pathlib import Path
import pandas as pd
import yfinance as yf

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
TICKERS = {"nifty": "^NSEI", "vix": "^INDIAVIX", "usdinr": "INR=X",
           "spx": "^GSPC", "us10y": "^TNX"}
# series that are NOT known at the NSE close on the same calendar day
LATE_SERIES = ["usdinr", "spx", "us10y"]


def download(start="2007-09-01", refresh=False) -> pd.DataFrame:
    """Download daily close prices (and NIFTY volume) and cache to CSV."""
    RAW.mkdir(parents=True, exist_ok=True)
    cache = RAW / "prices.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    cols = {}
    for name, tk in TICKERS.items():
        d = yf.download(tk, start=start, progress=False, auto_adjust=False)
        d.columns = d.columns.get_level_values(0)
        cols[name] = d["Close"]
        if name == "nifty":
            cols["nifty_high"], cols["nifty_low"] = d["High"], d["Low"]
    df = pd.DataFrame(cols)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    df.to_csv(cache)
    return df


def load_aligned(start="2007-09-01", refresh=False) -> pd.DataFrame:
    """Return data on the NIFTY trading calendar, with late series shifted 1 day.

    Forward-filling is only ever done from the PAST (holidays), never backwards.
    """
    raw = download(start, refresh)
    df = raw.dropna(subset=["nifty"]).copy()
    for c in LATE_SERIES:
        s = raw[c].ffill()                      # fill foreign holidays from the past
        s = s.shift(1)                          # known only the next morning
        df[c] = s.reindex(df.index, method="ffill")  # carry over onto NIFTY days
    df["vix"] = df["vix"].ffill()               # VIX starts 2008-03; early rows stay NaN
    return df
