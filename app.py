from datetime import datetime, timedelta
from itertools import combinations
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from scipy.optimize import minimize
import streamlit as st
import yfinance as yf

# 頁面設定
st.set_page_config(page_title="ETF 投資組合複製器 (MoneyDJ 整合版)", layout="wide")
st.title("📈 股票籃子 / 基金 vs. ETF 最佳複製組合（打敗籃子版）")
st.markdown("""
可手動輸入一籃子股票，或直接從 **MoneyDJ 匯入基金前十大持股**。系統將從指定的 ETF 池中，找出過去指定期間內**「累積報酬率打敗股票籃子」**且**「走勢相關係數最高 / 追蹤誤差最小」**的 **1、2 或 3 檔 ETF 組合**與配置權重。
""")

# 固定 ETF 候選池
ETF_POOL = ["IVV", "QQQ", "SMH", "ACWI", "AAXJ", "EEM", "EWT", "DIA"]


# --- 1. 透過 Yahoo Finance Search API 將公司名稱反查為股票代碼 ---
@st.cache_data(ttl=86400)
def search_yahoo_ticker(company_name):
  """將 '微軟' 或 'CLOUDFLARE INC' 等名稱轉成 Yahoo Finance Ticker"""
  url = "https://query2.finance.yahoo.com/v1/finance/search"
  headers = {"User-Agent": "Mozilla/5.0"}
  params = {"q": company_name, "quotesCount": 3, "newsCount": 0}
  try:
    r = requests.get(url, headers=headers, params=params, timeout=5)
    data = r.json()
    quotes = data.get("quotes", [])
    if not quotes:
      return None
    for q in quotes:
      if q.get("quoteType") == "EQUITY":
        return q.get("symbol")
    return quotes[0].get("symbol")
  except Exception:
    return None


# --- 2. 爬取 MoneyDJ 基金前十大持股 ---
@st.cache_data(ttl=3600)
def fetch_moneydj_holdings(fund_url_or_code):
  """
    支援輸入完整 MoneyDJ 持股網址，或是基金代碼 (如 ACUI25-UB0031)
    自動抓取前 10 大持股名稱與比例
    """
  input_str = fund_url_or_code.strip()
  if input_str.startswith("http"):
    url = input_str
  else:
    url = f"https://tcbbank.moneydj.com/w/wr/wr04.djhtm?a={input_str}"

  headers = {
      "User-Agent": (
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
      )
  }
  try:
    r = requests.get(url, headers=headers, timeout=10)
    r.encoding = "big5"
    tables = pd.read_html(r.text)
  except Exception:
    return []

  holdings = []
  for df in tables:
    cols_str = " ".join([str(c) for c in df.columns])
    if (
        "股票名稱" in cols_str
        or "持股" in cols_str
        or df.astype(str).apply(lambda x: x.str.contains("比例")).any().any()
    ):
      for _, row in df.iterrows():
        vals = [str(v).strip() for v in row.values if pd.notna(v)]
        if len(vals) >= 2:
          name = vals[0]
          if any(
              k in name for k in ["股票名稱", "合計", "小計", "其他", "現金"]
          ):
            continue
          weight_val = None
          for v in vals[1:]:
            m = re.search(r"(\d+\.\d+)", v.replace("%", "").replace(",", ""))
            if m:
              num = float(m.group(1))
              if 0 < num < 30:
                weight_val = num
                break
          if name and weight_val:
            holdings.append((name, weight_val))
      if holdings:
        break

  return holdings[:10]


# --- 3. 資料抓取函數 (加入快取提升速度) ---
@st.cache_data(ttl=3600)
def load_price_data(tickers, start_date, end_date):
  data = yf.download(
      tickers,
      start=start_date,
      end=end_date,
      auto_adjust=True,
      progress=False,
  )
  if isinstance(data.columns, pd.MultiIndex):
    prices = data["Close"]
  else:
    prices = data
  return prices


# --- 4. 最佳化核心函數 ---
def optimize_etf_combo(
    target_ret,
    target_cum,
    etf_ret_df,
    etf_cum_df,
    sort_mode,
    must_beat,
    min_alpha,
):
  k = etf_ret_df.shape[1]
  target_final = target_cum.iloc[-1]
  required_final = target_final + (min_alpha / 100.0)

  etf_ret_vals = etf_ret_df.values
  t_ret_vals = target_ret.values

  if k == 1:
    w = np.array([1.0])
    port_ret = etf_ret_vals[:, 0]
    port_cum = np.cumprod(1 + port_ret)
    beat_status = port_cum[-1] >= required_final
  else:

    def objective(weights):
      p_ret = etf_ret_
