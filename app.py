import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from itertools import combinations
from datetime import datetime, timedelta
import plotly.graph_objects as go

# 頁面設定
st.set_page_config(page_title="ETF 投資組合複製器 (超額報酬版)", layout="wide")
st.title("📈 股票籃子 vs. ETF 最佳複製組合（打敗大盤/籃子版）")
st.markdown("""
輸入一籃子股票，系統將從指定的 ETF 池中，找出過去指定期間內**「累積報酬率打敗股票籃子」**且**「走勢相關係數最高 / 追蹤誤差最小」**的 **1、2 或 3 檔 ETF 組合**與配置權重。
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
    
    raw_tickers = [t.strip().upper() for t in tickers_input.replace("\n", ",").split(",") if t.strip()]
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

    st.header("3. 回測與篩選條件")
    years = st.slider("回測期間（年）", min_value=1, max_value=10, value=3, step=1)
    n_etfs = st.selectbox("選擇要由幾檔 ETF 組成", options=[1, 2, 3], index=1)
    
    require_beat = st.checkbox("強制要求 ETF 組合報酬率打敗股票籃子", value=True)
    min_alpha_pct = st.number_input(
        "至少要贏過多少？(超額累積報酬 %)", 
        min_value=0.0, value=0.0, step=1.0, 
        help="例如輸入 5.0，代表 ETF 總報酬至少要比股票籃子高出 5 個百分點。"
    )
    
    sort_metric = st.radio(
        "符合條件後的最佳化排序依據",
        [
            "日報酬相關係數最高 (Correlation Max)",
            "年化追蹤誤差最小 (Tracking Error Min)"
        ]
    )
    
    run_btn = st.button("🚀 開始分析", type="primary", use_container_width=True)

# --- 資料抓取函數 ---
@st.cache_data(ttl=3600)
def load_price_data(tickers, start_date, end_date):
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data
    return prices

# --- 最佳化核心函數 ---
def optimize_etf_combo(target_ret, target_cum, etf_ret_df, etf_cum_df, sort_mode, must_beat, min_alpha):
    k = etf_ret_df.shape[1]
    target_final = target_cum.iloc[-1]
    required_final = target_final + (min_alpha / 100.0) # 累積報酬差值門檻

    etf_ret_vals = etf_ret_df.values
    t_ret_vals = target_ret.values

    # 計算權重
    if k == 1:
        w = np.array([1.0])
        port_ret = etf_ret_vals[:, 0]
        port_cum = np.cumprod(1 + port_ret)
        beat_status = port_cum[-1] >= required_final
    else:
        # 目標函數：最小化追蹤誤差 or 最大化相關係數 (負的相關係數最小化)
        def objective(weights):
            p_ret = etf_ret_vals @ weights
            if "相關係數" in sort_mode:
                corr = np.corrcoef(p_ret, t_ret_vals)[0, 1]
                return -corr if not np.isnan(corr) else 0.0
            else:
                return np.sum((p_ret - t_ret_vals) ** 2)

        # 基礎限制：權重總和為 1
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        
        # 如果開啟「強制打敗」限制，加入不等式：最終淨值 - 目標淨值 >= 0
        if must_beat:
            def beat_constraint(w):
                p_ret = etf_ret_vals @ w
                p_final = np.prod(1 + p_ret)
                return p_final - required_final
            constraints.append({"type": "ineq", "fun": beat_constraint})

        init_w = np.ones(k) / k
        bounds = [(0.0, 1.0)] * k
        
        res = minimize(objective, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
        w = res.x
        w = np.clip(w, 0, 1)
        w = w / np.sum(w)
        
        port_ret = etf_ret_vals @ w
        port_cum = np.cumprod(1 + port_ret)
        
        # 容忍極小浮點數誤差 (1e-4)
        beat_status = port_cum[-1] >= (required_final - 1e-4)

    # 計算評估指標
    diff_ret = port_ret - t_ret_vals
    tracking_error = np.std(diff_ret) * np.sqrt(252)
    corr = np.corrcoef(port_ret, t_ret_vals)[0, 1]
    alpha = port_cum[-1] - target_final # 累積報酬率差值 (正數代表打敗籃子)
    
    return w, beat_status, alpha, tracking_error, corr, port_ret, port_cum

# --- 主程式執行邏輯 ---
if run_btn:
    end_date = datetime.today()
    start_date = end_date - timedelta(days=int(years * 365.25))
    all_tickers = list(dict.fromkeys(stock_tickers + ETF_POOL))
    
    with st.spinner("正在下載歷史股價並進行最佳化篩選..."):
        prices = load_price_data(all_tickers, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
        
        missing_tickers = [t for t in all_tickers if t not in prices.columns or prices[t].isna().all()]
        if missing_tickers:
            st.error(f"以下代號無法取得資料，請檢查拼寫（台股請加 .TW）：{', '.join(missing_tickers)}")
            st.stop()
            
        prices = prices.dropna()
        if len(prices) < 60:
            st.error("共同交易日資料過少，請調整股票或縮短回測年數。")
            st.stop()

        returns = prices.pct_change().dropna()
        basket_returns = returns[stock_tickers].dot(stock_weights)
        basket_cum = (1 + basket_returns).cumprod()
        
        etf_returns = returns[ETF_POOL]
        etf_cum = (1 + etf_returns).cumprod()
        
        # 窮舉所有組合
        results = []
        for combo in combinations(ETF_POOL, n_etfs):
            combo_list = list(combo)
            w, beat, alpha, te, corr, p_ret, p_cum = optimize_etf_combo(
                basket_returns, basket_cum, etf_returns[combo_list], etf_cum[combo_list],
                sort_metric, require_beat, min_alpha_pct
            )
            results.append({
                "combo": combo_list,
                "weights": w,
                "beat": beat,
                "alpha": alpha,
                "tracking_error": te,
                "corr": corr,
                "port_ret": p_ret,
                "port_cum": pd.Series(p_cum, index=basket_cum.index)
            })
            
        # 排序邏輯：成功打敗的排前面，接著依照相關係數(高到低)或追蹤誤差(低到高)排序
        if require_beat:
            qualified = [r for r in results if r["beat"]]
            if not qualified:
                st.warning(f"⚠️ 在過去 {years} 年中，沒有任何 {n_etfs} 檔 ETF 組合能打敗股票籃子（超額報酬 ≥ {min_alpha_pct}%）。以下改為顯示**表現最接近/最強**的組合供參考：")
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
        delta=f"{best['alpha']*100:+.2f}% (超額報酬)"
    )

    weight_str = " + ".join([f"**{etf}** ({w*100:.1f}%)" for etf, w in zip(best["combo"], best["weights"]) if w > 0.005])
    st.info(f"最佳配置比例： {weight_str}")

    # 繪製對比圖
    st.subheader("📊 累積報酬率走勢對比")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=basket_cum.index, y=(basket_cum - 1) * 100,
        mode="lines", name="你的股票籃子", line=dict(color="#1f77b4", width=2.5)
    ))
    fig.add_trace(go.Scatter(
        x=best["port_cum"].index, y=(best["port_cum"] - 1) * 100,
        mode="lines", name="最佳 ETF 組合", line=dict(color="#2ca02c" if best["beat"] else "#ff7f0e", width=2.5, dash="dash")
    ))
    fig.update_layout(
        xaxis_title="日期",
        yaxis_title="累積報酬率 (%)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=450
    )
    st.plotly_chart(fig, use_container_width=True)

    # 排行榜表格
    st.subheader(f"📋 前 5 名符合條件的 {n_etfs} 檔 ETF 組合")
    top_rows = []
    for i, r in enumerate(display_pool[:5], start=1):
        combo_desc = " / ".join([f"{e} ({w*100:.1f}%)" for e, w in zip(r["combo"], r["weights"]) if w > 0.005])
        top_rows.append({
            "排名": i,
            "ETF 組合與權重": combo_desc,
            "是否打敗籃子": "✅ 是" if r["beat"] else "❌ 否",
            "超額報酬 (%)": round(r["alpha"] * 100, 2),
            "相關係數": round(r["corr"], 4),
            "年化追蹤誤差 (%)": round(r["tracking_error"] * 100, 2),
            "組合累積報酬 (%)": round((r["port_cum"].iloc[-1] - 1) * 100, 2)
        })
    st.dataframe(pd.DataFrame(top_rows), use_container_width=True, hide_index=True)

    st.caption(f"資料期間：{prices.index[0].strftime('%Y-%m-%d')} 至 {prices.index[-1].strftime('%Y-%m-%d')}（共 {len(prices)} 個共同交易日）。")

else:
    st.info("👈 請在左側設定股票籃子與條件，然後點擊「**🚀 開始分析**」。")
