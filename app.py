from datetime import datetime, timedelta
from itertools import combinations
import re
from bs4 import BeautifulSoup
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


# --- 2. 強化版 MoneyDJ 爬蟲（多站台輪詢 + 顯示具體錯誤原因） ---
@st.cache_data(ttl=3600)
def fetch_moneydj_holdings(fund_url_or_code):
  """
    回傳 (fund_name, holdings_list, debug_msg)
    """
  input_str = fund_url_or_code.strip()
  if input_str.startswith("http"):
    urls_to_try = [input_str]
  else:
    urls_to_try = [
        f"https://www.moneydj.com/funddj/ya/yp013000.djhtm?a={input_str}",
        f"https://tcbbank.moneydj.com/w/wr/wr04.djhtm?a={input_str}",
        f"https://fubon-ebrokerdj.fbs.com.tw/w/wr/wr04.djhtm?a={input_str}",
        f"https://cathaysec.moneydj.com/w/wr/wr04.djhtm?a={input_str}",
    ]

  headers = {
      "User-Agent": (
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML,"
          " like Gecko) Chrome/120.0.0.0 Safari/537.36"
      ),
      "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
  }

  last_error = ""
  for url in urls_to_try:
    try:
      r = requests.get(url, headers=headers, timeout=10)
      if r.status_code != 200:
        last_error = f"HTTP 狀態碼錯誤：{r.status_code} ({url})"
        continue

      r.encoding = "cp950"
      html_text = r.text

      # 解析基金名稱
      fund_name = "未識別基金名稱"
      soup = BeautifulSoup(html_text, "lxml")
      title_tag = soup.find("td", class_="t10") or soup.find("title")
      if title_tag:
        raw_title = title_tag.get_text(strip=True)
        clean_title = re.split(
            r"[-－_|｜]\s*(?:持股|基本資料|FundDJ|基智網|投資組合)", raw_title
        )[0].strip()
        if clean_title:
          fund_name = clean_title

      # 解析表格
      tables = pd.read_html(html_text)
      holdings = []
      for df in tables:
        cols_str = " ".join([str(c) for c in df.columns])
        body_str = df.to_string()
        if (
            "股票名稱" in cols_str
            or "持股" in cols_str
            or "投資標的" in body_str
            or "比例" in body_str
        ):
          for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values if pd.notna(v)]
            if len(vals) >= 2:
              name = vals[0]
              if any(
                  k in name
                  for k in [
                      "股票名稱",
                      "投資標的",
                      "合計",
                      "小計",
                      "其他",
                      "現金",
                      "資料日期",
                  ]
              ):
                continue
              weight_val = None
              for v in vals[1:]:
                m = re.search(
                    r"(\d+\.\d+)", v.replace("%", "").replace(",", "")
                )
                if m:
                  num = float(m.group(1))
                  if 0 < num < 30:
                    weight_val = num
                    break
              if name and weight_val:
                holdings.append((name, weight_val))
          if holdings:
            return fund_name, holdings[:10], "成功"

      last_error = f"網頁已開啟，但找不到符合的持股表格 ({url})"
    except Exception as e:
      last_error = f"發生錯誤：{str(e)} ({url})"

  return None, [], last_error


# --- 3. 資料抓取函數 ---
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
      p_ret = etf_ret_vals @ weights
      if "相關係數" in sort_mode:
        corr = np.corrcoef(p_ret, t_ret_vals)[0, 1]
        return -corr if not np.isnan(corr) else 0.0
      else:
        return np.sum((p_ret - t_ret_vals) ** 2)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    if must_beat:

      def beat_constraint(w):
        p_ret = etf_ret_vals @ w
        p_final = np.prod(1 + p_ret)
        return p_final - required_final

      constraints.append({"type": "ineq", "fun": beat_constraint})

    init_w = np.ones(k) / k
    bounds = [(0.0, 1.0)] * k

    res = minimize(
        objective,
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    w = res.x
    w = np.clip(w, 0, 1)
    w = w / np.sum(w)

    port_ret = etf_ret_vals @ w
    port_cum = np.cumprod(1 + port_ret)
    beat_status = port_cum[-1] >= (required_final - 1e-4)

  diff_ret = port_ret - t_ret_vals
  tracking_error = np.std(diff_ret) * np.sqrt(252)
  corr = np.corrcoef(port_ret, t_ret_vals)[0, 1]
  alpha = port_cum[-1] - target_final

  return w, beat_status, alpha, tracking_error, corr, port_ret, port_cum


# --- 初始化 session_state ---
if "auto_tickers" not in st.session_state:
  st.session_state["auto_tickers"] = (
      "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSM, AVGO, LLY, JPM"
  )
if "auto_weights" not in st.session_state:
  st.session_state["auto_weights"] = {}
if "imported_fund_name" not in st.session_state:
  st.session_state["imported_fund_name"] = ""
if "imported_holdings_df" not in st.session_state:
  st.session_state["imported_holdings_df"] = None

# --- 側邊欄參數設定 ---
with st.sidebar:
  with st.expander("🔍 從 MoneyDJ 自動匯入基金前十大持股", expanded=True):
    st.caption(
        "請貼上 MoneyDJ 基金代碼（例如 `ACFH22`、`ACUI25-UB0031`）或完整持股網址"
    )
    dj_input = st.text_input("MoneyDJ 基金代碼或網址", value="")
    if st.button("抓取並自動轉換代碼", use_container_width=True):
      if dj_input:
        with st.spinner("正在爬取 MoneyDJ 並反查 Yahoo Finance 代碼..."):
          fund_name, raw_holdings, debug_msg = fetch_moneydj_holdings(dj_input)
          if not raw_holdings:
            st.error(f"抓取失敗！原因：{debug_msg}")
          else:
            found_tickers = []
            found_weights = {}
            preview_rows = []
            unmatched = []

            for name, w in raw_holdings:
              ticker = search_yahoo_ticker(name)
              if ticker:
                found_tickers.append(ticker)
                found_weights[ticker] = w
                st.session_state[f"w_{ticker}"] = float(w)
                preview_rows.append({
                    "原始持股名稱": name,
                    "轉換代碼": ticker,
                    "權重 (%)": w,
                })
              else:
                unmatched.append(name)
                preview_rows.append({
                    "原始持股名稱": name,
                    "轉換代碼": "❌ 未找到",
                    "權重 (%)": w,
                })

            st.session_state["imported_fund_name"] = fund_name
            st.session_state["imported_holdings_df"] = pd.DataFrame(
                preview_rows
            )
            st.session_state["auto_tickers"] = ", ".join(found_tickers)
            st.session_state["auto_weights"] = found_weights
            st.session_state["weight_mode_radio"] = "自訂權重"

            st.success(f"已抓取：**{fund_name}**（成功轉換 {len(found_tickers)} 檔）")
            if unmatched:
              st.warning(f"無法自動辨識代碼：{', '.join(unmatched)}")
      else:
        st.warning("請先輸入基金代碼或網址。")

  st.header("1. 輸入股票籃子 (建議 7~15 檔)")
  tickers_input = st.text_area(
      "請輸入股票代號（以逗號或換行分隔，台股請加 .TW）",
      value=st.session_state["auto_tickers"],
      height=110,
  )

  raw_tickers = [
      t.strip().upper()
      for t in tickers_input.replace("\n", ",").split(",")
      if t.strip()
  ]
  stock_tickers = list(dict.fromkeys(raw_tickers))

  if len(stock_tickers) < 1:
    st.error("請至少輸入 1 檔股票。")
    st.stop()
  elif len(stock_tickers) < 7 or len(stock_tickers) > 15:
    st.warning(
        f"目前輸入了 {len(stock_tickers)} 檔股票（建議範圍為 7~15"
        " 檔，程式仍可正常執行）。"
    )
  else:
    st.success(f"已讀取 {len(stock_tickers)} 檔股票。")

  st.header("2. 股票籃子權重設定")
  weight_mode = st.radio(
      "權重模式", ["等權重 (Equal Weight)", "自訂權重"], key="weight_mode_radio"
  )
  stock_weights = np.ones(len(stock_tickers)) / len(stock_tickers)

  if weight_mode == "自訂權重":
    st.caption("已自動帶入匯入權重（系統運算時會自動正規化為總和 100%）")
    custom_w = []
    for t in stock_tickers:
      default_w = float(st.session_state["auto_weights"].get(t, 1.0))
      w = st.number_input(
          f"{t} 權重 (%)",
          min_value=0.0,
          value=default_w,
          step=0.1,
          key=f"w_{t}",
      )
      custom_w.append(w)
    total_w = sum(custom_w)
    if total_w > 0:
      stock_weights = np.array(custom_w) / total_w
    else:
      st.error("總權重必須大於 0")
      st.stop()

  st.header("3. 回測與篩選條件")
  years = st.slider("回測期間（年）", min_value=1, max_value=10, value=3, step=1)
  n_etfs = st.selectbox("選擇要由幾檔 ETF 組成", options=[1, 2, 3], index=1)

  require_beat = st.checkbox("強制要求 ETF 組合報酬率打敗股票籃子", value=True)
  min_alpha_pct = st.number_input(
      "至少要贏過多少？(超額累積報酬 %)",
      min_value=0.0,
      value=0.0,
      step=1.0,
  )

  sort_metric = st.radio(
      "符合條件後的最佳化排序依據",
      [
          "日報酬相關係數最高 (Correlation Max)",
          "年化追蹤誤差最小 (Tracking Error Min)",
      ],
  )

  run_btn = st.button("🚀 開始分析", type="primary", use_container_width=True)

# --- 主畫面：若已匯入基金，先顯示確認卡片與持股明細 ---
if st.session_state["imported_fund_name"]:
  with st.container(border=True):
    st.markdown(f"### 🏦 目前已匯入基金：{st.session_state['imported_fund_name']}")
    if st.session_state["imported_holdings_df"] is not None:
      with st.expander("展開核對 MoneyDJ 原始持股與轉換代碼", expanded=True):
        st.dataframe(
            st.session_state["imported_holdings_df"],
            use_container_width=True,
            hide_index=True,
        )

# --- 主程式執行邏輯 ---
if run_btn:
  end_date = datetime.today()
  start_date = end_date - timedelta(days=int(years * 365.25))
  all_tickers = list(dict.fromkeys(stock_tickers + ETF_POOL))

  with st.spinner("正在下載歷史股價並進行最佳化篩選..."):
    prices = load_price_data(
        all_tickers,
        start_date.strftime("%Y-%m-%d"),
        end_date.strftime("%Y-%m-%d"),
    )

    missing_tickers = [
        t
        for t in all_tickers
        if t not in prices.columns or prices[t].isna().all()
    ]
    if missing_tickers:
      st.error(
          "以下代號無法取得資料，請檢查拼寫（台股請加"
          f" .TW）：{', '.join(missing_tickers)}"
      )
      st.stop()

    first_valid_dates = prices.apply(lambda col: col.first_valid_index())
    latest_start_ticker = first_valid_dates.idxmax()
    latest_start_date = first_valid_dates.max()

    if (latest_start_date - pd.to_datetime(start_date)).days > 30:
      st.warning(
          f"⚠️ 您設定回測 **{years} 年**（從 {start_date.strftime('%Y-%m-%d')}"
          f" 起），但因 **{latest_start_ticker}** 最早資料從"
          f" **{latest_start_date.strftime('%Y-%m-%d')}**"
          " 才開始，系統已自動對齊至該日期。若想看更長歷史，請移除該檔股票。"
      )

    prices = prices.dropna()
    if len(prices) < 60:
      st.error("共同交易日資料過少，請移除近期上市的股票或縮短回測年數。")
      st.stop()

    returns = prices.pct_change().dropna()
    basket_returns = returns[stock_tickers].dot(stock_weights)
    basket_cum = (1 + basket_returns).cumprod()

    etf_returns = returns[ETF_POOL]
    etf_cum = (1 + etf_returns).cumprod()

    results = []
    for combo in combinations(ETF_POOL, n_etfs):
      combo_list = list(combo)
      w, beat, alpha, te, corr, p_ret, p_cum = optimize_etf_combo(
          basket_returns,
          basket_cum,
          etf_returns[combo_list],
          etf_cum[combo_list],
          sort_metric,
          require_beat,
          min_alpha_pct,
      )
      results.append({
          "combo": combo_list,
          "weights": w,
          "beat": beat,
          "alpha": alpha,
          "tracking_error": te,
          "corr": corr,
          "port_ret": p_ret,
          "port_cum": pd.Series(p_cum, index=basket_cum.index),
      })

    if require_beat:
      qualified = [r for r in results if r["beat"]]
      if not qualified:
        st.warning(
            f"⚠️ 在實際回測區間內，沒有任何 {n_etfs} 檔 ETF"
            f" 組合能打敗股票籃子（超額報酬 ≥"
            f" {min_alpha_pct}%）。以下改為顯示**表現最強/差距最小**的組合供參考："
        )
        display_pool = results
        display_pool.sort(key=lambda x: x["alpha"], reverse=True)
      else:
        st.success(f"✅ 共有 **{len(qualified)}** 個 ETF 組合成功打敗股票籃子！")
        display_pool = qualified
        if "相關係數" in sort_metric:
          display_pool.sort(key=lambda x: x["corr"], reverse=True)
        else:
          display_pool.sort(key=lambda x: x["tracking_error"])
    else:
      display_pool = results
      if "相關係數" in sort_metric:
        display_pool.sort(key=lambda x: x["corr"], reverse=True)
      else:
        display_pool.sort(key=lambda x: x["tracking_error"])

    best = display_pool[0]

  # --- 顯示最佳結果 ---
  st.subheader(f"🏆 最佳 ETF 組合（{n_etfs} 檔）")

  col1, col2, col3, col4 = st.columns(4)
  col1.metric("日報酬相關係數", f"{best['corr']:.4f}")
  col2.metric("年化追蹤誤差", f"{best['tracking_error']*100:.2f}%")
  col3.metric("籃子累積報酬率", f"{(basket_cum.iloc[-1]-1)*100:.2f}%")
  col4.metric(
      "ETF 組合累積報酬率",
      f"{(best['port_cum'].iloc[-1]-1)*100:.2f}%",
      delta=f"{best['alpha']*100:+.2f}% (超額報酬)",
  )

  weight_str = " + ".join([
      f"**{etf}** ({w*100:.1f}%)"
      for etf, w in zip(best["combo"], best["weights"])
      if w > 0.005
  ])
  st.info(f"最佳配置比例： {weight_str}")

  # 繪製對比圖
  st.subheader("📊 累積報酬率走勢對比")
  fig = go.Figure()
  fig.add_trace(
      go.Scatter(
          x=basket_cum.index,
          y=(basket_cum - 1) * 100,
          mode="lines",
          name=(
              st.session_state["imported_fund_name"]
              if st.session_state["imported_fund_name"]
              else "你的股票籃子"
          ),
          line=dict(color="#1f77b4", width=2.5),
      )
  )
  fig.add_trace(
      go.Scatter(
          x=best["port_cum"].index,
          y=(best["port_cum"] - 1) * 100,
          mode="lines",
          name="最佳 ETF 組合",
          line=dict(
              color="#2ca02c" if best["beat"] else "#ff7f0e",
              width=2.5,
              dash="dash",
          ),
      )
  )
  fig.update_layout(
      xaxis_title="日期",
      yaxis_title="累積報酬率 (%)",
      hovermode="x unified",
      legend=dict(
          orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
      ),
      height=450,
  )
  st.plotly_chart(fig, use_container_width=True)

  # 排行榜表格
  st.subheader(f"📋 前 5 名符合條件的 {n_etfs} 檔 ETF 組合")
  top_rows = []
  for i, r in enumerate(display_pool[:5], start=1):
    combo_desc = " / ".join([
        f"{e} ({w*100:.1f}%)"
        for e, w in zip(r["combo"], r["weights"])
        if w > 0.005
    ])
    top_rows.append({
        "排名": i,
        "ETF 組合與權重": combo_desc,
        "是否打敗籃子": "✅ 是" if r["beat"] else "❌ 否",
        "超額報酬 (%)": round(r["alpha"] * 100, 2),
        "相關係數": round(r["corr"], 4),
        "年化追蹤誤差 (%)": round(r["tracking_error"] * 100, 2),
        "組合累積報酬 (%)": round((r["port_cum"].iloc[-1] - 1) * 100, 2),
    })
  st.dataframe(pd.DataFrame(top_rows), use_container_width=True, hide_index=True)

  with st.expander("查看各標的資料起始日與股票籃子權重"):
    info_rows = []
    for t in all_tickers:
      d_str = (
          first_valid_dates[t].strftime("%Y-%m-%d")
          if pd.notna(first_valid_dates[t])
          else "無資料"
      )
      is_basket = t in stock_tickers
      w_pct = (
          round(stock_weights[stock_tickers.index(t)] * 100, 2)
          if is_basket
          else "-"
      )
      info_rows.append({
          "代號": t,
          "類別": "股票籃子" if is_basket else "ETF 候選池",
          "籃子權重 (%)": w_pct,
          "最早有效資料日": d_str,
      })
    st.dataframe(
        pd.DataFrame(info_rows), use_container_width=True, hide_index=True
    )

  st.caption(
      f"實際對齊資料期間：{prices.index[0].strftime('%Y-%m-%d')} 至"
      f" {prices.index[-1].strftime('%Y-%m-%d')}（共 {len(prices)}"
      " 個共同交易日，採用還原股價計算）。"
  )

else:
  st.info(
      "👈 請在左側匯入 MoneyDJ 基金或手動輸入股票籃子，然後點擊「**"
      "🚀 開始分析**」。"
  )
