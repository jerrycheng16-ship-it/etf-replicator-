import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from itertools import combinations
from datetime import datetime, timedelta
import plotly.graph_objects as go

# 頁面設定
st.set_page_config(page_title="ETF 投資組合複製器", layout="wide")
st.title("📈 股票籃子 vs. ETF 最佳複製組合分析器")
st.markdown("""
輸入一籃子股票，系統將從指定的 ETF 池中，利用最佳化演算法找出過去指定期間內**報酬率走勢最接近**的 **1、2 或 3 檔 ETF 組合**與配置權重。
""")

# 固定 ETF 候選池
ETF_POOL = ["IVV", "QQQ", "SMH", "ACWI", "AAXJ", "EEM", "EWT", "DIA"]

# --- 側邊欄參數設定 ---
with st.sidebar:
    st.header("1. 輸入股票籃子 (建議 7~15 檔)")
    default_tickers = "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSM, AVGO, LLY, JPM"
    tickers_input = st.text_area(
        "請輸入股票代號（以逗號或換行分隔，台股請加 .TW）",
        value=default_tickers,
        height=120
    )
    
    # 解析股票代號
    raw_tickers = [t.strip().upper() for t in tickers_input.replace("\n", ",").split(",") if t.strip()]
    # 去除重複並維持順序
    stock_tickers = list(dict.fromkeys(raw_tickers))
    
    if len(stock_tickers) < 1:
        st.error("請至少輸入 1 檔股票。")
        st.stop()
    elif len(stock_tickers) < 7 or len(stock_tickers) > 15:
        st.warning(f"目前輸入了 {len(stock_tickers)} 檔股票（建議範圍為 7~15 檔，程式仍可正常執行）。")
    else:
        st.success(f"已讀取 {len(stock_tickers)} 檔股票。")

    st.header("2. 股票籃子權重設定")
    weight_mode = st.radio("權重模式", ["等權重 (Equal Weight)", "自訂權重"])
    stock_weights = np.ones(len(stock_tickers)) / len(stock_tickers)
    
    if weight_mode == "自訂權重":
        st.caption("請輸入各股票比例（系統會自動正規化為總和 100%）")
        custom_w = []
        for t in stock_tickers:
            w = st.number_input(f"{t} 權重", min_value=0.0, value=1.0, step=0.5, key=f"w_{t}")
            custom_w.append(w)
        total_w = sum(custom_w)
        if total_w > 0:
            stock_weights = np.array(custom_w) / total_w
        else:
            st.error("總權重必須大於 0")
            st.stop()

    st.header("3. 回測與 ETF 組合設定")
    years = st.slider("回測期間（年）", min_value=1, max_value=10, value=3, step=1)
    n_etfs = st.selectbox("選擇要由幾檔 ETF 組成", options=[1, 2, 3], index=1)
    metric_choice = st.radio(
        "最佳化目標（走勢接近的定義）",
        [
            "最小化追蹤誤差 (每日報酬率差值標準差)",
            "最小化累積走勢誤差 (淨值曲線 RMSE)"
        ]
    )
    
    run_btn = st.button("🚀 開始分析", type="primary", use_container_width=True)

# --- 資料抓取函數 (加入快取以提升效能) ---
@st.cache_data(ttl=3600)
def load_price_data(tickers, start_date, end_date):
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data
    return prices

# --- 最佳化核心函數 ---
def optimize_etf_combo(target_ret, target_cum, etf_ret_df, etf_cum_df, mode):
    k = etf_ret_df.shape[1]
    if k == 1:
        w = np.array([1.0])
        port_ret = etf_ret_df.iloc[:, 0].values
        port_cum = etf_cum_df.iloc[:, 0].values
    else:
        def objective(weights):
            p_ret = etf_ret_df.values @ weights
            if "追蹤誤差" in mode:
                return np.sum((p_ret - target_ret.values) ** 2)
            else:
                p_cum = np.cumprod(1 + p_ret)
                return np.sum((p_cum - target_cum.values) ** 2)

        init_w = np.ones(k) / k
        bounds = [(0.0, 1.0)] * k
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        
        res = minimize(objective, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
        w = res.x
        # 處理極小數值
        w[w < 1e-4] = 0
        w = w / np.sum(w)
        port_ret = etf_ret_df.values @ w
        port_cum = np.cumprod(1 + port_ret)

    # 計算各項評估指標
    diff_ret = port_ret - target_ret.values
    tracking_error = np.std(diff_ret) * np.sqrt(252) # 年化追蹤誤差
    rmse_cum = np.sqrt(np.mean((port_cum - target_cum.values) ** 2))
    corr = np.corrcoef(port_ret, target_ret.values)[0, 1]
    
    # 排序用 loss
    loss = tracking_error if "追蹤誤差" in mode else rmse_cum
    return w, loss, tracking_error, rmse_cum, corr, port_ret, port_cum

# --- 主程式執行邏輯 ---
if run_btn:
    end_date = datetime.today()
    start_date = end_date - timedelta(days=int(years * 365.25))
    
    all_tickers = list(dict.fromkeys(stock_tickers + ETF_POOL))
    
    with st.spinner("正在從 Yahoo Finance 下載歷史股價並進行最佳化運算..."):
        prices = load_price_data(all_tickers, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
        
        # 檢查是否有抓不到的股票
        missing_tickers = [t for t in all_tickers if t not in prices.columns or prices[t].isna().all()]
        if missing_tickers:
            st.error(f"以下代號無法取得資料，請檢查是否拼寫正確（台股請加上 .TW）：{', '.join(missing_tickers)}")
            st.stop()
            
        # 對齊日期並去除空值
        prices = prices.dropna()
        if len(prices) < 60:
            st.error("共同交易日資料過少，可能是其中某檔股票剛上市不久，請調整股票或縮短回測年數。")
            st.stop()

        # 計算每日報酬率
        returns = prices.pct_change().dropna()
        
        # 計算目標股票籃子報酬率與累積淨值 (以 1 為基準)
        basket_returns = returns[stock_tickers].dot(stock_weights)
        basket_cum = (1 + basket_returns).cumprod()
        
        etf_returns = returns[ETF_POOL]
        etf_cum = (1 + etf_returns).cumprod()
        
        # 窮舉所有 n_etfs 的組合
        results = []
        for combo in combinations(ETF_POOL, n_etfs):
            combo_list = list(combo)
            w, loss, te, rmse, corr, p_ret, p_cum = optimize_etf_combo(
                basket_returns, basket_cum, etf_returns[combo_list], etf_cum[combo_list], metric_choice
            )
            results.append({
                "combo": combo_list,
                "weights": w,
                "loss": loss,
                "tracking_error": te,
                "rmse_cum": rmse,
                "corr": corr,
                "port_ret": p_ret,
                "port_cum": pd.Series(p_cum, index=basket_cum.index)
            })
            
        # 依照誤差由小到大排序
        results.sort(key=lambda x: x["loss"])
        best = results[0]

    # --- 顯示結果 ---
    st.subheader(f"🏆 最佳複製 ETF 組合（{n_etfs} 檔）")
    
    # KPI 指標卡
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("年化追蹤誤差 (Tracking Error)", f"{best['tracking_error']*100:.2f}%", help="越低代表每日波動與報酬越貼近")
    col2.metric("日報酬相關係數 (Correlation)", f"{best['corr']:.4f}", help="越接近 1 代表漲跌方向越一致")
    col3.metric("籃子累積報酬率", f"{(basket_cum.iloc[-1]-1)*100:.2f}%")
    col4.metric("ETF 組合累積報酬率", f"{(best['port_cum'].iloc[-1]-1)*100:.2f}%")

    # 最佳權重展示
    weight_str = " + ".join([f"**{etf}** ({w*100:.1f}%)" for etf, w in zip(best["combo"], best["weights"]) if w > 0])
    st.info(f"最佳配置比例： {weight_str}")

    # 繪製累積報酬率走勢圖
    st.subheader("📊 累積報酬率走勢對比")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=basket_cum.index, y=(basket_cum - 1) * 100,
        mode="lines", name="你的股票籃子", line=dict(color="#1f77b4", width=2.5)
    ))
    fig.add_trace(go.Scatter(
        x=best["port_cum"].index, y=(best["port_cum"] - 1) * 100,
        mode="lines", name="最佳 ETF 組合", line=dict(color="#ff7f0e", width=2.5, dash="dash")
    ))
    fig.update_layout(
        xaxis_title="日期",
        yaxis_title="累積報酬率 (%)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=450
    )
    st.plotly_chart(fig, use_container_width=True)

    # 顯示前 5 名組合排行榜
    st.subheader(f"📋 前 5 名最接近的 {n_etfs} 檔 ETF 組合")
    top_rows = []
    for i, r in enumerate(results[:5], start=1):
        combo_desc = " / ".join([f"{e} ({w*100:.1f}%)" for e, w in zip(r["combo"], r["weights"])])
        top_rows.append({
            "排名": i,
            "ETF 組合與權重": combo_desc,
            "年化追蹤誤差 (%)": round(r["tracking_error"] * 100, 2),
            "累積淨值 RMSE": round(r["rmse_cum"], 4),
            "相關係數": round(r["corr"], 4),
            "組合累積報酬 (%)": round((r["port_cum"].iloc[-1] - 1) * 100, 2)
        })
    st.dataframe(pd.DataFrame(top_rows), use_container_width=True, hide_index=True)

    # 顯示籃子內的實際權重表
    with st.expander("查看本次分析使用的股票籃子權重"):
        basket_df = pd.DataFrame({
            "股票代號": stock_tickers,
            "權重 (%)": [round(w * 100, 2) for w in stock_weights]
        })
        st.dataframe(basket_df, use_container_width=True, hide_index=True)

    st.caption(f"資料期間：{prices.index[0].strftime('%Y-%m-%d')} 至 {prices.index[-1].strftime('%Y-%m-%d')}（共 {len(prices)} 個共同交易日，採用還原股價計算）。")

else:
    st.info("👈 請在左側設定你的股票籃子與參數，然後點擊「**🚀 開始分析**」。")
