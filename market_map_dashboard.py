#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Market Map Dashboard (GUI/Browser, auto-refresh)
- Size = Market Cap
- Color = Return (1d / 1w / 1m selectable)
- Data source for polling: yfinance (minute-level; true seconds-level streaming requires a WebSocket provider)
How to run:
    pip install dash plotly pandas numpy yfinance
    python market_map_dashboard.py tickers_from_uploaded.csv
"""

import sys
import threading
import pandas as pd
import numpy as np
import yfinance as yf

from dash import Dash, dcc, html, Input, Output, State, no_update
import plotly.express as px

# -------- Core data manager --------
class DataManager:
    def __init__(self, tickers_csv: str):
        df = pd.read_csv(tickers_csv)
        if "Symbol" not in df.columns:
            raise SystemExit("CSV must include a 'Symbol' column.")

        # Clean symbols: remove leading $ and whitespace, keep only valid chars
        symbols = (
            df["Symbol"].astype(str)
            .str.upper()
            .str.strip()
            .str.replace(r"^\$", "", regex=True)
            .str.replace(r"[^A-Z0-9.\-]", "", regex=True)
        )
        self.base = pd.DataFrame({"Symbol": symbols})
        self.base.drop_duplicates(inplace=True)

        # Sector column (string dtype to avoid pandas warnings)
        if "Sector" in df.columns:
            self.base["Sector"] = df["Sector"].astype("string")
        else:
            self.base["Sector"] = pd.Series(pd.NA, index=self.base.index, dtype="string")

        self._lock = threading.Lock()
        self._initialized = False

    # ---------- helpers ----------
    def _extract_close(self, hist: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame of closes with columns = tickers, rows = chronological bars.
        Accept both single- and multi-index column formats, using Close or Adj Close.
        """
        if hist is None or len(hist) == 0:
            return pd.DataFrame()

        if isinstance(hist.columns, pd.MultiIndex):
            lvl0 = list(hist.columns.get_level_values(0).unique())
            lvl1 = list(hist.columns.get_level_values(1).unique())

            if "Close" in lvl0:
                closes = hist["Close"]
            elif "Close" in lvl1:
                closes = hist.xs("Close", axis=1, level=1)
            elif "Adj Close" in lvl0:
                closes = hist["Adj Close"]
            elif "Adj Close" in lvl1:
                closes = hist.xs("Adj Close", axis=1, level=1)
            else:
                # fallback: the first level name that endswith 'close' (case-insensitive)
                matches0 = [x for x in lvl0 if str(x).lower().endswith("close")]
                matches1 = [x for x in lvl1 if str(x).lower().endswith("close")]
                if matches0:
                    closes = hist[matches0[0]]
                elif matches1:
                    closes = hist.xs(matches1[0], axis=1, level=1)
                else:
                    return pd.DataFrame()
            if isinstance(closes, pd.Series):
                closes = closes.to_frame()
            return closes

        # Simple columns
        cols = hist.columns.astype(str).tolist()
        if "Close" in cols:
            closes = hist[["Close"]]
        elif "Adj Close" in cols:
            closes = hist[["Adj Close"]].rename(columns={"Adj Close": "Close"})
        else:
            cand = [c for c in cols if c.lower().endswith("close")]
            if cand:
                closes = hist[[cand[0]]].rename(columns={cand[0]: "Close"})
            else:
                return pd.DataFrame()
        return closes

    def _row_days_ago(self, df: pd.DataFrame, days: int):
        """Return a Series of the row 'days' ago (best effort)."""
        if df is None or df.empty:
            return pd.Series(dtype=float)
        if len(df) >= days + 1:
            return df.iloc[-(days + 1)]
        return df.iloc[0]

    # ---------- public ----------
    def init_static(self):
        """Fetch market caps, sectors (if missing), and baseline closes for 1d/1w/1m."""
        with self._lock:
            tickers = self.base["Symbol"].tolist()

            # Market cap
            caps = self._fetch_market_caps(tickers)
            self.base["MarketCap"] = self.base["Symbol"].map(caps)

            # Sector fill if needed
            missing = self.base["Sector"].isna() | (self.base["Sector"].astype(str).str.strip() == "" )
            if missing.any():
                secs = self._fetch_sectors(self.base.loc[missing, "Symbol"].tolist())
                self.base["Sector"] = self.base["Sector"].astype("string")
                self.base.loc[missing, "Sector"] = (
                    self.base.loc[missing, "Symbol"].map(secs).astype("string").fillna("Unknown")
                )

            # Baseline closes (previous sessions)
            hist = yf.download(
                tickers,
                period="3mo",
                interval="1d",
                group_by="column",  # consistent structure
                threads=True,
                progress=False,
                auto_adjust=False,
            )
            closes = self._extract_close(hist).dropna(how="all")
            self.baseline = {}
            self.baseline["1d"] = self._row_days_ago(closes, 1)
            self.baseline["1w"] = self._row_days_ago(closes, 5)
            self.baseline["1m"] = self._row_days_ago(closes, 21)

            # Current prices cache
            self.last_prices = {}
            self._initialized = True

    def _fetch_market_caps(self, tickers):
        caps = {}
        batch = yf.Tickers(" ".join(tickers))
        for tkr, tk in batch.tickers.items():
            cap = None
            try:
                cap = getattr(tk, "fast_info", None)
                cap = getattr(cap, "market_cap", None) if cap is not None else None
            except Exception:
                cap = None
            if cap is None:
                try:
                    info = tk.info or {}
                    cap = info.get("marketCap")
                except Exception:
                    cap = None
            caps[tkr] = np.nan if cap is None else float(cap)
        s = pd.Series(caps, dtype="float64")
        if s.isna().any():
            med = s.median(skipna=True)
            s.fillna(med if not np.isnan(med) else 1.0, inplace=True)
        return s

    def _fetch_sectors(self, tickers):
        batch = yf.Tickers(" ".join(tickers))
        sectors = {}
        for tkr, tk in batch.tickers.items():
            sec = None
            try:
                info = tk.info or {}
                sec = info.get("sector")
            except Exception:
                sec = None
            sectors[tkr] = sec or "Unknown"
        return pd.Series(sectors, dtype="string")

    def poll_prices(self):
        """Update current prices via 1m data (yfinance)."""
        if not self._initialized:
            return
        tickers = self.base["Symbol"].tolist()
        hist = yf.download(
            tickers,
            period="1d",
            interval="1m",
            group_by="column",
            threads=True,
            progress=False,
            auto_adjust=False,
        )
        closes = self._extract_close(hist)
        if closes is None or closes.empty:
            return
        last = closes.tail(1)
        with self._lock:
            if isinstance(last, pd.DataFrame):
                for col, price in zip(last.columns, last.values.flatten().tolist()):
                    if price is not None and not (pd.isna(price)):
                        self.last_prices[str(col)] = float(price)

    def get_snapshot(self):
        """Return dataframe for plotting with chosen timeframe."""
        with self._lock:
            df = self.base.copy()
            df["Last"] = df["Symbol"].map(self.last_prices)

            # compute returns vs baselines
            out = {}
            for tf in ["1d","1w","1m"]:
                base_series = self.baseline.get(tf, pd.Series(dtype=float))
                vals = df["Symbol"].map(base_series.to_dict())
                out[tf] = (df["Last"] - vals) / vals * 100.0
            for tf, ser in out.items():
                df[f"Ret_{tf}"] = ser

            return df

# -------- Build app --------
def build_app(dm: DataManager):
    app = Dash(__name__)
    app.title = "Market Map Dashboard"

    app.layout = html.Div([
        html.H2("Market Map — size: MarketCap, color: return"),
        html.Div([
            html.Label("Timeframe:"),
            dcc.RadioItems(
                id="tf",
                options=[{"label": "1d", "value": "1d"},
                         {"label": "1w", "value": "1w"},
                         {"label": "1m", "value": "1m"}],
                value="1d",
                inline=True
            ),
            html.Span("  Refresh (seconds): "),
            dcc.Input(id="refresh_sec", type="number", min=30, step=5, value=60, style={"width":"80px"}),
            html.Button("Apply", id="apply_btn", n_clicks=0, style={"marginLeft":"8px"}),
        ], style={"marginBottom":"8px"}),
        dcc.Graph(id="treemap", figure={}, style={"height":"82vh"}),
        dcc.Interval(id="interval", interval=60*1000, n_intervals=0)
    ])

    @app.callback(
        Output("interval", "interval"),
        Input("apply_btn", "n_clicks"),
        State("refresh_sec", "value"),
        prevent_initial_call=True
    )
    def _apply_interval(n, sec):
        try:
            sec = max(30, int(sec))
        except Exception:
            sec = 60
        return sec * 1000

    @app.callback(
        Output("treemap", "figure"),
        Input("interval", "n_intervals"),
        Input("tf", "value")
    )
    def _update(n, tf):
        dm.poll_prices()
        snap = dm.get_snapshot()

        value_col = "MarketCap"
        color_col = f"Ret_{tf}"

        if snap[value_col].isna().all():
            return no_update

        # clip colors to +-10% for visual stability
        snap["_color"] = snap[color_col].clip(-10, 10)

        fig = px.treemap(
            snap,
            path=["Sector", "Symbol"],
            values=value_col,
            color="_color",
            color_continuous_scale=px.colors.diverging.RdYlGn,
            color_continuous_midpoint=0,
            hover_data={
                "Symbol": True,
                "Sector": True,
                "Last": ":.2f",
                color_col: ":.2f",
                value_col: ":,.0f"
            },
        )
        fig.update_layout(margin=dict(t=40, l=6, r=6, b=6))
        fig.update_traces(textinfo="label")
        return fig

    return app

def main():
    if len(sys.argv) < 2:
        print("Usage: python market_map_dashboard.py tickers.csv")
        sys.exit(1)
    csv_path = sys.argv[1]
    dm = DataManager(csv_path)
    print("[*] Initializing static data (market caps, sectors, baselines)...")
    dm.init_static()
    app = build_app(dm)
    app.run(debug=False, host="127.0.0.1", port=8050)

if __name__ == "__main__":
    main()
