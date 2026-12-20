"""
小資族每月存股 AI Agent － Streamlit 網頁
執行方式：streamlit run app.py

頁面：
  1. 今日建議：Top 5 卡片、AI 下跌原因分類、本月零股買法、與前一日的變化
  2. 個股分析：K 線 / RSI / 法人 / 融資、AI Agent 調查過程（工具呼叫紀錄）、Prompt v1 vs v2
  3. 我的資金：輸入現金與持股，算出本月可買股數
  4. 績效追蹤：回測（本系統 vs 定期定額 0050 vs 隨機）、歷史建議 5/20/60 日表現、情境測試、穩健性分析、門檻調整實驗
"""
import html
import os
import re
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import agent_core as ac

st.set_page_config(page_title="小資存股 AI Agent", page_icon="📈", layout="wide")

# Streamlit Cloud 的 Secrets → 環境變數（沒設定也能跑，只是 AI 改用規則式備援）
for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_MODEL", "CLAUDE_MODEL"):
    try:
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = str(st.secrets[k])
    except Exception:  # noqa: BLE001
        pass

# ============================================================ 外觀（CSS）
GOLD, UP, DOWN, BLUE, GREY = "#E3B65B", "#F0616D", "#2FBF8F", "#6EA8FE", "#8A94A6"
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700;900&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input { font-family: 'Noto Sans TC', sans-serif !important; }
.block-container { padding-top: 3.2rem; max-width: 1350px; }
h1, h2, h3 { letter-spacing: .02em; }
.hero { padding: 26px 30px; border-radius: 20px; margin-bottom: 18px;
  background: radial-gradient(1200px 200px at 0% 0%, rgba(227,182,91,.22), transparent 60%),
              linear-gradient(135deg, #141C2B 0%, #0E1420 100%);
  border: 1px solid rgba(227,182,91,.25); }
.hero h1 { margin: 0; font-size: 2.0rem; font-weight: 900;
  background: linear-gradient(90deg, #F6E3B4, #E3B65B 60%, #C9973A); -webkit-background-clip: text; color: transparent; }
.hero p { margin: 6px 0 0; color: #AEB7C6; }
.kpi { background: linear-gradient(180deg, #151D2C, #111827); border: 1px solid #222C3D; border-radius: 16px;
  padding: 16px 18px; height: 100%; }
.kpi .l { color: #8A94A6; font-size: .82rem; letter-spacing: .06em; }
.kpi .v { font-size: 1.65rem; font-weight: 800; margin-top: 4px; color: #F3F5F9; }
.kpi .s { color: #8A94A6; font-size: .8rem; margin-top: 2px; }
.card { background: linear-gradient(180deg, #151D2C 0%, #0F1623 100%); border: 1px solid #222C3D;
  border-radius: 18px; padding: 18px 18px 14px; height: 100%; position: relative; transition: .2s; }
.card:hover { border-color: rgba(227,182,91,.55); transform: translateY(-2px); }
.card .rank { position: absolute; top: 14px; right: 16px; font-weight: 900; font-size: 1.6rem; color: rgba(227,182,91,.35); }
.card .code { color: #8A94A6; font-size: .8rem; }
.card .name { font-size: 1.25rem; font-weight: 800; color: #F3F5F9; margin-bottom: 6px; }
.card .px { font-size: 1.05rem; color: #E8ECF3; }
.bar { height: 7px; border-radius: 6px; background: #222C3D; overflow: hidden; margin: 10px 0 4px; }
.bar > div { height: 100%; background: linear-gradient(90deg, #C9973A, #F6E3B4); }
.chip { display: inline-block; padding: 2px 9px; margin: 3px 4px 0 0; border-radius: 999px; font-size: .74rem;
  background: rgba(110,168,254,.12); color: #A9C8FF; border: 1px solid rgba(110,168,254,.25); }
.chip.ok { background: rgba(47,191,143,.12); color: #7EE0BC; border-color: rgba(47,191,143,.3); }
.chip.warn { background: rgba(240,97,109,.12); color: #FF9AA3; border-color: rgba(240,97,109,.3); }
.chip.gold { background: rgba(227,182,91,.12); color: #F2D28E; border-color: rgba(227,182,91,.35); }
.small { color: #8A94A6; font-size: .78rem; line-height: 1.45; margin-top: 8px; }
.section { font-size: 1.15rem; font-weight: 800; margin: 22px 0 8px; color: #F3F5F9; border-left: 4px solid #E3B65B; padding-left: 10px; }
.trace { font-family: ui-monospace, monospace; font-size: .8rem; color: #C9D3E3; background: #0F1623;
  border: 1px solid #222C3D; border-radius: 10px; padding: 10px 12px; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background: #131A26; border-radius: 12px 12px 0 0; padding: 10px 18px; }
.stTabs [aria-selected="true"] { background: linear-gradient(180deg, rgba(227,182,91,.18), #131A26) !important; }
footer { visibility: hidden; }
</style>""", unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def section(t):
    st.markdown(f'<div class="section">{t}</div>', unsafe_allow_html=True)


def style_fig(fig, h=420):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Noto Sans TC", color="#C9D3E3"), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified")
    fig.update_xaxes(gridcolor="#1E2738")
    fig.update_yaxes(gridcolor="#1E2738")
    return fig


PCT_COLS = {"年化報酬 IRR", "最大回撤", "個股勝率(20日)", "本系統 IRR", "0050 IRR", "隨機 IRR（中位數）",
            "本系統 最大回撤", "0050 最大回撤"}
INT_COLS = {"總投入", "期末淨值(扣費稅)", "個股筆數"}


def pretty(df):
    """表格顯示用：百分比欄位轉成 12.3%、金額加千分位、缺值顯示「—」。"""
    out = df.copy().astype(object)
    for c in out.columns:
        if c in PCT_COLS:
            out[c] = [pct(v) for v in df[c]]
        elif c in INT_COLS:
            out[c] = ["—" if pd.isna(v) else f"{v:,.0f}" for v in df[c]]
    return out


def pct(x, d=1):
    return "—" if x is None or pd.isna(x) else f"{x:.{d}%}"


# ============================================================ 資料（有快取）
@st.cache_resource
def _con_for(mtime):
    """依資料庫檔案的修改時間建立連線：GitHub Actions 推上新的 DB 後，mtime 改變就會自動換新連線。"""
    return ac.connect()


def get_con():
    try:
        mtime = os.path.getmtime(ac.DEFAULT_DB)
    except OSError:
        mtime = 0
    return _con_for(mtime)


def db_version():
    return get_con().execute("SELECT COUNT(*), MAX(date) FROM prices").fetchone()


@st.cache_data(show_spinner="讀取資料中…")
def load(ver, universe):
    return ac.load_market(get_con(), universe)


@st.cache_data(show_spinner="計算指標中…")
def signals(ver, universe, pkey):
    return ac.compute_signals(load(ver, universe), ac.Params(**dict(pkey)))


@st.cache_data(show_spinner="回測中（本系統 vs 定期定額 0050 vs 隨機）…")
def backtest(ver, universe, pkey, monthly):
    return ac.compare(load(ver, universe), signals(ver, universe, pkey), ac.Params(**dict(pkey)), monthly, n_random=10)


@st.cache_data(show_spinner="門檻調整實驗中…")
def sweep(ver, universe, pkey, monthly):
    return ac.sweep(load(ver, universe), ac.Params(**dict(pkey)), monthly)


@st.cache_data(show_spinner="穩健性分析中（隨機組合 60 次、樣本外檢查）…")
def robust(ver, universe, pkey, monthly):
    return ac.robustness(load(ver, universe), signals(ver, universe, pkey), ac.Params(**dict(pkey)), monthly)


@st.cache_data(ttl=3600, show_spinner="查詢處置股與月營收…")
def risk_lists():
    return ac.fetch_risk_lists()


# ============================================================ 側邊欄
with st.sidebar:
    st.markdown("### ⚙️ 我的設定")
    monthly = st.number_input("每月投入金額（元）", 1000, 50000, 5000, step=500)
    with st.expander("選股門檻（可自行調整）"):
        dd_min = st.slider("距 60 日高點回撤 ≥", 10, 40, 25, 5, format="%d%%") / 100
        thr = st.slider("買進分數門檻", 30, 90, 60, 5)
        picks_n = st.radio("每月買幾檔", [1, 2], index=1, horizontal=True)
        max_w = st.slider("單一持股上限（占總資產）", 10, 50, 30, 5, format="%d%%") / 100
        discount = st.slider("手續費折扣", 0.2, 1.0, 1.0, 0.1)
        use_stop = st.toggle("回測執行失效條件（停損）", value=False,
                             help="收盤跌破買進時的近 20 日低點 → 隔天開盤賣出，資金轉買 0050")
        mkt_filter = st.toggle("大盤濾網（實驗）", value=False,
                               help="0050 收盤低於 60 日均線（大盤偏空）時，本月不買個股、全部改買 0050")
        universe = st.select_slider("股票池（流動性前 N 大）", [50, 100, 150, 200, 300], 150)
    P = ac.Params(dd_min=dd_min, score_threshold=thr, picks_per_month=picks_n, max_weight=max_w,
                  fee_discount=discount, universe_size=universe, use_stop=use_stop,
                  market_filter=mkt_filter)
    pkey = tuple(sorted(P.__dict__.items()))
    st.divider()
    if st.button("🔄 從證交所更新最新資料", width="stretch"):
        con = get_con()
        last = con.execute("SELECT MAX(date) FROM prices").fetchone()[0]
        start = date.fromisoformat(last) - timedelta(days=7) if last else ac.tw_now().date() - timedelta(days=120)
        box = st.empty()
        try:
            ac.update_db(con, start, ac.tw_now().date(), sleep=2.0, log=lambda s: box.caption(s))
            st.cache_data.clear()
            st.success("更新完成")
        except Exception as e:  # noqa: BLE001
            st.warning(f"證交所連線失敗，改用快取資料：{e}")
    st.caption(f"🤖 AI 模型：{ac.llm_model_name()}")
    st.caption("研究輔助工具，不自動下單，非投資建議。")

ver = db_version()
if not ver[0]:
    st.error("資料庫沒有資料，請先按左側「從證交所更新最新資料」，或執行 daily_update.py。")
    st.stop()
m = load(ver, universe)
sig = signals(ver, universe, pkey)
today, prev = m.dates[-1], m.dates[-2]
risk = risk_lists()
excluded = risk["punish"] | risk["revenue_decline"]
picks = ac.top_picks(m, sig, today, 5, exclude=excluded)
ac.save_recommendations(get_con(), today, picks)
bench_px = float(m.close.at[today, ac.BENCH])
crash_now = ac.is_crash(m, today, P)
weak_now = ac.market_weak(m, today, P)  # 0050 是否低於 60 日均線

st.markdown(f"""<div class="hero"><h1>小資族每月存股 AI Agent</h1>
<p>每月 3,000～5,000 元｜篩選「跌夠深、快止跌、基本面沒惡化」的上市股票｜資料日期 {today:%Y/%m/%d}｜
股票池 {len(m.close.columns) - 1} 檔 + 0050</p></div>""", unsafe_allow_html=True)

stale = (pd.Timestamp(ac.tw_now().date()) - today).days
if stale > 4:
    st.warning(f"資料日期是 {today:%Y/%m/%d}，已經 {stale} 天沒更新。可以按左側「從證交所更新最新資料」。")

with st.expander("📖 第一次使用？三步驟看懂這個網頁"):
    st.markdown("""
1. **左側輸入每月投入金額**（預設 5,000 元），想調整選股門檻可以展開「選股門檻」。
2. **「今日建議」**：看 Top 5 候選股與本月零股買法。分數 ≥ 門檻才顯示「✅ 可買」，否則建議改買 0050。
3. **「個股分析與 AI Agent」**：挑一檔看 K 線與指標，按「執行 Agent」讓 AI 查公告與新聞、判斷下跌原因。

想知道這個方法過去表現如何，看 **「績效追蹤」**（和每月定期定額 0050 比較）。本網頁是研究輔助，不會自動下單。""")

tabs = st.tabs(["🏆 今日建議", "🔍 個股分析與 AI Agent", "💰 我的資金", "📊 績效追蹤"])

# ============================================================ 1 今日建議
with tabs[0]:
    n_dd = int(sig.eligible.loc[today].sum())
    n_ok = int((picks["分數"] >= P.score_threshold).sum()) if len(picks) else 0
    b5 = m.close[ac.BENCH].iloc[-1] / m.close[ac.BENCH].iloc[-6] - 1
    c = st.columns(4)
    kpi(c[0], "跌夠深的股票", f"{n_dd} 檔", f"回撤 ≥ {P.dd_min:.0%}、流動性足夠")
    kpi(c[1], "達買進門檻", f"{n_ok} 檔", f"分數 ≥ {P.score_threshold}")
    kpi(c[2], "已排除風險股", f"{len(risk['punish']) + len(risk['revenue_decline'])} 檔",
        f"處置股 {len(risk['punish'])}、月營收衰退 {len(risk['revenue_decline'])}")
    kpi(c[3], "0050 近 5 日", pct(b5), "⚠️ 大盤重挫，分批進場" if crash_now else
        ("低於 60 日均線（偏空）" if weak_now else "大盤正常"))

    section("今日 Top 5 候選股")
    if risk["errors"]:
        st.warning("部分風險清單抓取失敗：" + "；".join(risk["errors"]))
    # AI 審查結果（有快取就直接顯示）
    con = get_con()
    con.execute(ac.LLM_SCHEMA)
    cached = pd.read_sql("SELECT code, category, result, model FROM llm_cache WHERE date=? AND version='v2'",
                         con, params=(str(today.date()),)).set_index("code")
    if picks.empty:
        st.info("今天沒有符合「跌夠深」條件的股票 → 本月建議保留現金或改買 0050。")
    else:
        cols = st.columns(len(picks))
        for col, (_, r) in zip(cols, picks.iterrows()):
            code = r["代號"]
            chips = [f'<span class="chip">回撤 {r["回撤"]:.0%}</span>', f'<span class="chip">RSI {r["RSI"]:.0f}</span>']
            if sig.c_rsi.at[today, code]:
                chips.append('<span class="chip ok">RSI 回升</span>')
            if sig.c_low.at[today, code]:
                chips.append('<span class="chip ok">3 日未破底</span>')
            if sig.c_foreign.at[today, code]:
                chips.append('<span class="chip ok">外資轉好</span>')
            if sig.c_margin.at[today, code]:
                chips.append('<span class="chip ok">融資減少</span>')
            ai = ""
            if code in cached.index and cached.at[code, "category"]:
                cat = cached.at[code, "category"]
                cls = {"暫時性": "ok", "基本面惡化": "warn"}.get(cat, "gold")
                ai = f'<span class="chip {cls}">AI：{cat}</span>'
            ok = r["分數"] >= P.score_threshold
            px_txt = f"{r['收盤價']:,.0f}" if r["收盤價"] >= 1000 else f"{r['收盤價']:,.2f}"  # 千元以上股價不顯示小數，避免卡片換行
            badge = '<span class="chip gold">✅ 可買</span>' if ok else '<span class="chip">👀 觀察</span>'
            col.markdown(f"""<div class="card"><div class="rank">#{r['排名']}</div>
<div class="code">{code}</div><div class="name">{html.escape(r['名稱'])}</div>
<div class="px">{px_txt} 元 &nbsp; {badge}</div>
<div class="bar"><div style="width:{min(r['分數'], 100):.0f}%"></div></div>
<div class="small">分數 <b style="color:#F2D28E">{r['分數']:.0f}</b> / 100</div>
<div>{''.join(chips)} {ai}</div>
<div class="small">❌ 失效：{html.escape(r['失效條件'])}</div></div>""", unsafe_allow_html=True)

        with st.expander("🤖 讓 AI Agent 檢查 Top 5 的下跌原因（暫時性 +5 分／基本面惡化 −30 分）",
                         expanded=bool(len(cached))):
            st.caption("Agent 會自己決定呼叫哪些工具（程式指標、公開資訊觀測站重大訊息、新聞搜尋），"
                       "再輸出有引用來源的 JSON。結果存入 SQLite，下次打開直接顯示。")
            if st.button("執行 AI 檢查", type="primary"):
                with st.spinner("Agent 調查中（每檔約 5～15 秒）…"):
                    st.session_state["review"] = ac.ai_review_picks(picks, m, sig, con, today)
                st.rerun()
            review = st.session_state.get("review")
            if review is None and len(cached):
                review = ac.ai_review_picks(picks[picks["代號"].isin(cached.index)], m, sig, con, today)
            if review is not None and len(review):
                st.dataframe(review, hide_index=True, width="stretch")
                adj = picks.set_index("代號")["分數"].add(review.set_index("代號")["分數調整"], fill_value=0)
                picks = picks.assign(分數=picks["代號"].map(adj)).sort_values("分數", ascending=False)

    if len(picks):
        csv = picks.drop(columns=["資料來源"]).to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ 下載今日建議（CSV，可用 Excel 開）", csv, file_name=f"今日建議_{today:%Y%m%d}.csv",
                           mime="text/csv")

    section(f"本月 {monthly:,} 元怎麼買（零股）")
    alloc = ac.allocate(picks, monthly, 0, {}, bench_px, P, crash_now, weak_now)
    if crash_now:
        st.warning("0050 近 5 日跌幅超過 5%，大盤重挫 → 本月先投入一半，其餘下月再進場。")
    if weak_now and P.market_filter:
        st.warning("大盤濾網：0050 低於 60 日均線（大盤偏空）→ 本月不買個股，全部改買 0050。")
    if alloc.empty:
        st.info("本月金額不足以買進任何 1 股，建議先保留現金。")
    else:
        st.dataframe(alloc, hide_index=True, width="stretch")
    st.caption(f"剩餘現金：{alloc.attrs.get('remaining_cash', 0):,.0f} 元。到「我的資金」輸入現金與持股可得到更精準的建議。")

    section(f"與前一交易日（{prev:%m/%d}）比較")
    ch = ac.daily_change(picks, ac.top_picks(m, sig, prev, 5, exclude=excluded))
    if not ch.empty:
        ch.insert(1, "名稱", ch["代號"].map(m.names))
        for c, f in (("今日分數", "{:.0f}"), ("前日分數", "{:.0f}"), ("分數變化", "{:+.0f}")):
            ch[c] = ["—" if pd.isna(v) else f.format(v) for v in ch[c]]  # 新增／移除的股票沒有另一天的分數
        st.dataframe(ch, hide_index=True, width="stretch")
    with st.expander("📐 計分方式"):
        st.markdown("""
| 項目 | 條件 | 分數 |
|---|---|---|
| 跌夠深 | 距 60 日高點回撤 ≥ 門檻（越深越高，回撤 50% 封頂） | 10～30 |
| 快止跌① | RSI 近 10 日曾 < 30，今天回到 30 以上（只回升 5 點給 15 分） | 30 |
| 快止跌② | 最近 3 日沒有跌破先前 60 日低點 | 20 |
| 籌碼① | 外資近 5 日買賣超優於前 5 日（賣超縮小） | 10 |
| 籌碼② | 融資餘額比 5 日前減少 | 10 |
| AI 調整 | LLM 判斷下跌原因：暫時性 +5／基本面惡化 −30 | ±  |

**排除**：處置股、月營收當月與累計都較去年衰退、20 日均成交額 < 2,000 萬。""")
    with st.expander("🗂️ 歷史建議紀錄（SQLite）"):
        st.dataframe(pd.read_sql("SELECT * FROM recommendations ORDER BY date DESC, rank", con),
                     hide_index=True, width="stretch")

# ============================================================ 2 個股分析
with tabs[1]:
    codes = [c for c in m.close.columns if c != ac.BENCH]
    default = picks["代號"].iloc[0] if len(picks) else codes[0]
    code = st.selectbox("選擇股票", codes, index=codes.index(default),
                        format_func=lambda c: f"{c}  {m.names.get(c, '')}")
    sc = sig.score.at[today, code]
    c = st.columns(5)
    kpi(c[0], "收盤價", f"{m.close.at[today, code]:,.2f}", f"{today:%Y/%m/%d}")
    kpi(c[1], "距 60 日高點", f"-{sig.drawdown.at[today, code]:.1%}", f"高點 {sig.high60.at[today, code]:,.2f}")
    kpi(c[2], "RSI(14)", f"{sig.rsi.at[today, code]:.1f}", "從超賣回升 ✅" if sig.c_rsi.at[today, code] else "")
    kpi(c[3], "今日分數", "—" if np.isnan(sc) else f"{sc:.0f}", "未達回撤條件" if np.isnan(sc) else "")
    flags = (["處置股"] if code in risk["punish"] else []) + (["月營收衰退"] if code in risk["revenue_decline"] else [])
    kpi(c[4], "風險標記", "⚠️ " + "、".join(flags) if flags else "無", "")

    n = 160
    d = m.dates[-n:]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.56, 0.18, 0.26], vertical_spacing=0.05,
                        subplot_titles=("K 線與 60 日高點", "RSI(14)", "外資買賣超（張）／融資餘額（張）"),
                        specs=[[{}], [{}], [{"secondary_y": True}]])
    fig.add_candlestick(x=d, open=m.open[code][d], high=m.high[code][d], low=m.low[code][d], close=m.close[code][d],
                        name="K線", increasing_line_color=UP, decreasing_line_color=DOWN,
                        increasing_fillcolor=UP, decreasing_fillcolor=DOWN, row=1, col=1)
    fig.add_scatter(x=d, y=sig.high60[code][d], name="60日高點", line=dict(dash="dot", color=GREY), row=1, col=1)
    fig.add_scatter(x=d, y=sig.high60[code][d] * (1 - P.dd_min), name=f"回撤{P.dd_min:.0%}線",
                    line=dict(dash="dash", color=GOLD), row=1, col=1)
    fig.add_scatter(x=d, y=sig.rsi[code][d], name="RSI", line=dict(color="#B28DFF"), row=2, col=1)
    fig.add_hrect(y0=0, y1=30, fillcolor=UP, opacity=0.08, line_width=0, row=2, col=1)
    fig.add_bar(x=d, y=m.foreign[code][d] / 1000, name="外資買賣超",
                marker_color=np.where(m.foreign[code][d] >= 0, UP, DOWN), row=3, col=1)
    fig.add_scatter(x=d, y=m.margin[code][d], name="融資餘額", line=dict(color=BLUE), row=3, col=1, secondary_y=True)
    style_fig(fig, 760).update_layout(xaxis_rangeslider_visible=False)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    st.plotly_chart(fig, width="stretch")

    section("🤖 AI Agent：為什麼跌？")
    st.caption("流程：LLM 讀任務 → 自己決定呼叫 get_indicators／get_announcements／search_news → 讀取工具結果 → "
               "輸出 JSON（原因分類、下跌原因[引用]、白話買進理由、失效條件）。數字一律由程式計算，LLM 只能引用。")
    cA, cB = st.columns([1, 1])
    run_v2 = cA.button("🔎 執行 Agent（Prompt v2）", type="primary", width="stretch")
    run_cmp = cB.button("🆚 比較 Prompt v1 與 v2", width="stretch")
    con = get_con()
    if run_v2 or run_cmp:
        with st.spinner("Agent 調查中…"):
            st.session_state["agent"] = {"code": code,
                                         "v2": ac.explain_drop(code, m.names.get(code, ""), m, sig, "v2", con, today),
                                         "v1": ac.explain_drop(code, m.names.get(code, ""), m, sig, "v1", con, today)
                                         if run_cmp else None}
    res = st.session_state.get("agent")
    if res and res["code"] == code:
        out = res["v2"]
        if out.get("note"):
            st.info(out["note"])
        r = out["result"] or {}
        cat = r.get("原因分類", "—")
        color = {"暫時性": DOWN, "基本面惡化": UP}.get(cat, GOLD)
        st.markdown(f"""<div class="card"><div class="code">模型：{html.escape(out['model'])}</div>
<div class="name" style="color:{color}">原因分類：{html.escape(cat)}（分數 {ac.CATEGORY_ADJ.get(cat, 0):+d}）</div>
<div class="px">📉 {html.escape(str(r.get('下跌原因', '')))}</div>
<div class="small">💡 白話買進理由：{html.escape(str(r.get('白話買進理由', '')))}<br>
❌ 失效條件：{html.escape(str(r.get('失效條件', '')))}</div></div>""", unsafe_allow_html=True)
        if out.get("check"):
            (st.success if out["check"].startswith("✅") else st.warning)(out["check"])
        if out.get("trace"):
            st.markdown("**Agent 工具呼叫紀錄**")
            st.markdown('<div class="trace">' + "<br>".join(
                f"Step {i}. {t['工具']}({html.escape(str(t['參數']))}) → {t['回傳筆數']} 筆"
                for i, t in enumerate(out["trace"], 1)) + "</div>", unsafe_allow_html=True)
        st.markdown("**引用來源**")
        for i, doc in enumerate(out["docs"], 1):
            link = str(doc.get("來源", ""))
            st.markdown(f"[{i}] {doc.get('日期', '')} {doc.get('標題', '')} " +
                        (f"— [連結]({link})" if link.startswith("http") else f"— {link}"))
        with st.expander("Prompt 與 LLM 原始輸出"):
            st.code(out["prompt"], language="text")
            if out.get("raw"):
                st.code(out["raw"], language="json")
        if res.get("v1"):
            v1 = res["v1"]
            c1, c2 = st.columns(2)
            c1.markdown("**Prompt v1（直接問，無工具、無格式）**")
            c1.caption(ac.PROMPTS["v1"]["說明"])
            with c1.container(height=520, border=True):  # v1 回答很長又沒格式，放進可捲動的框
                # 把 v1 回答裡的大標題（# 標題）改成粗體，避免字太大
                st.markdown(re.sub(r"^#{1,6}\s*(.+)$", r"**\1**",
                                   v1["raw"] or v1["note"] or "（需要 API key 才能產生 v1 結果）", flags=re.M))
            c2.markdown("**Prompt v2（工具＋引用＋JSON）**")
            c2.caption(ac.PROMPTS["v2"]["說明"])
            with c2.container(height=520, border=True):
                st.json(out["result"] or {})

    # ---------------- 問 AI：這檔為什麼被選？ ----------------
    section("💬 問 AI：這檔為什麼被選？")
    st.caption("AI 只能根據程式算好的分數明細、指標、系統規則，以及 Agent 查到的新聞回答，每句都要標 [編號]；"
               "沒有 API key 時改用規則式回答。")
    chat_key = f"chat_{code}"
    history = st.session_state.setdefault(chat_key, [])
    for h_ in history:
        with st.chat_message("user" if h_["role"] == "user" else "assistant"):
            st.markdown(h_["text"])
            if h_.get("meta"):
                st.caption(h_["meta"])
    quick = st.columns(3)
    asked = None
    for qc, q_ in zip(quick, ["這檔為什麼被選？", "分數是怎麼算出來的？", "什麼情況代表判斷錯了？"]):
        if qc.button(q_, key=f"q_{code}_{q_}", width="stretch"):
            asked = q_
    typed = st.chat_input("想問什麼？例如：為什麼外資那項有加分？", key=f"ci_{code}")
    question = typed or asked
    if question:
        docs_ = ac.ask_context(code, m.names.get(code, ""), m, sig, P, today, con)
        with st.spinner("AI 思考中…"):
            ans = ac.ask_about_stock(question, docs_, [h_ for h_ in history])
        meta = f"模型：{ans['model']}｜{ans['check']}" + (f"｜{ans['note']}" if ans["note"] else "")
        history += [{"role": "user", "text": question},
                    {"role": "assistant", "text": ans["answer"], "meta": meta, "docs": docs_}]
        st.rerun()
    if history and history[-1].get("docs"):
        with st.expander("這次回答用到的資料（編號對照）"):
            for i, d_ in enumerate(history[-1]["docs"], 1):
                st.markdown(f"[{i}] **{d_['標題']}**：{html.escape(d_['內容'][:160])}")
        if st.button("清除對話", key=f"clr_{code}"):
            st.session_state[chat_key] = []
            st.rerun()

# ============================================================ 3 我的資金
with tabs[2]:
    con = get_con()
    c1, c2 = st.columns([1, 2])
    with c1:
        section("輸入")
        if "cash_after_buy" in st.session_state:  # 上一次按了「已照建議買進」→ 現金改成買完剩下的
            st.session_state["cash"] = int(st.session_state.pop("cash_after_buy"))
        cash = st.number_input("目前現金餘額（元）", 0, 10_000_000, step=500, key="cash")
        st.caption(f"每月投入：{monthly:,} 元（左側設定）")
    with c2:
        section("目前持股（可直接編輯、新增列）")
        h = pd.read_sql("SELECT code AS 代號, shares AS 股數, cost AS 平均成本 FROM holdings", con)
        if h.empty:
            h = pd.DataFrame({"代號": ["0050"], "股數": [0.0], "平均成本": [0.0]})
        h = st.data_editor(h, num_rows="dynamic", hide_index=True, width="stretch",
                           column_config={"代號": st.column_config.TextColumn(),
                                          "股數": st.column_config.NumberColumn(min_value=0)})
        if st.button("💾 儲存持股"):
            con.execute("DELETE FROM holdings")
            for _, r in h.dropna(subset=["代號"]).iterrows():
                con.execute("INSERT OR REPLACE INTO holdings VALUES(?,?,?)",
                            (str(r["代號"]).strip(), float(pd.to_numeric(r["股數"], errors="coerce") or 0),
                             float(pd.to_numeric(r["平均成本"], errors="coerce") or 0)))
            con.commit()
            st.success("已儲存到 SQLite")
    last_close = m.close.iloc[-1]
    hv, rows = {}, []
    h = h.dropna(subset=["代號"]).copy()
    h["股數"] = pd.to_numeric(h["股數"], errors="coerce").fillna(0).clip(lower=0)
    h["平均成本"] = pd.to_numeric(h["平均成本"], errors="coerce").fillna(0).clip(lower=0)
    unknown = []
    for _, r in h.iterrows():
        cd = str(r["代號"]).strip()
        if not cd:
            continue
        px = float(last_close.get(cd, np.nan))
        if np.isnan(px):
            unknown.append(cd)
        sh = float(r["股數"])
        val = sh * (0 if np.isnan(px) else px)
        hv[cd] = hv.get(cd, 0) + val
        rows.append(dict(代號=cd, 名稱=m.names.get(cd, ""), 股數=sh, 現價=px, 市值=round(val),
                         損益=round(val - sh * float(r["平均成本"]))))
    if unknown:
        st.warning(f"找不到這些代號的股價（不在股票池或代號錯誤），市值以 0 計算：{'、'.join(unknown)}")
    total = sum(hv.values()) + cash + monthly
    k = st.columns(3)
    kpi(k[0], "持股市值", f"{sum(hv.values()):,.0f} 元")
    kpi(k[1], "可用資金", f"{cash + monthly:,.0f} 元", "現金 + 本月投入")
    kpi(k[2], "總資產", f"{total:,.0f} 元", f"單一持股上限 {P.max_weight:.0%} = {total * P.max_weight:,.0f} 元")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    section("本月可以買多少？")
    alloc2 = ac.allocate(picks, monthly, cash, hv, bench_px, P, crash_now, weak_now)
    if alloc2.empty:
        st.info(f"可用資金不足以買進 1 股 0050（約 {bench_px:,.0f} 元），建議先存著，下個月一起投入。")
    else:
        st.dataframe(alloc2, hide_index=True, width="stretch")
    st.caption(f"買完剩餘現金：約 {alloc2.attrs.get('remaining_cash', 0):,.0f} 元。")
    if len(alloc2):
        if st.button("✅ 我已照建議買進（加入目前持股）", type="primary"):
            st.session_state["bought"] = ac.merge_holdings(h, alloc2)
            st.session_state["cash_after_buy"] = alloc2.attrs.get("remaining_cash", 0)
            con.execute("DELETE FROM holdings")
            con.executemany("INSERT OR REPLACE INTO holdings VALUES(?,?,?)", st.session_state["bought"])
            con.commit()
            st.rerun()
        st.caption("這不是下單：請先在券商 App 買進，再按這個按鈕記帳。股數與成本用建議值填入，可在上方表格改成實際成交價。")
    if st.session_state.pop("bought", None):
        st.success("已加入目前持股，現金也改成買完剩下的金額。")
    if len(alloc2):
        pie = go.Figure(go.Pie(labels=alloc2["代號"] + " " + alloc2["名稱"], values=alloc2["預估金額"], hole=.6,
                               marker=dict(colors=[GOLD, BLUE, DOWN, UP, GREY])))
        st.plotly_chart(style_fig(pie, 300), width="stretch")

# ============================================================ 4 績效追蹤
with tabs[3]:
    table, curves, strat = backtest(ver, universe, pkey, monthly)
    names = list(table.columns)
    s, b = table[names[0]], table[names[1]]
    c = st.columns(4)
    kpi(c[0], "本系統 年化報酬 IRR", pct(s["年化報酬 IRR"]), f"0050 定期定額：{pct(b['年化報酬 IRR'])}")
    kpi(c[1], "本系統 最大回撤", pct(s["最大回撤"]), f"0050 定期定額：{pct(b['最大回撤'])}")
    kpi(c[2], "期末淨值（扣費稅）", f"{s['期末淨值(扣費稅)']:,.0f}", f"0050：{b['期末淨值(扣費稅)']:,.0f}／投入 {s['總投入']:,.0f}")
    kpi(c[3], "個股勝率（20 日）", pct(s["個股勝率(20日)"]), f"共 {int(s['個股筆數'])} 筆個股建議")

    section("資產曲線：本系統 vs 定期定額 0050 vs 隨機買跌深股")
    fig = go.Figure()
    palette = {"本系統": GOLD, "定期定額0050": BLUE, "隨機買跌深股": GREY, "累計投入": "#4B5567"}
    for col in curves.columns:
        fig.add_scatter(x=curves.index, y=curves[col], name=col, line=dict(color=palette.get(col),
                        width=3 if col == "本系統" else 2, dash="dot" if col == "累計投入" else "solid"))
    st.plotly_chart(style_fig(fig, 430).update_layout(yaxis_title="資產價值（元）"), width="stretch")
    fmt = table.copy().astype(object)
    for idx in fmt.index:
        for col in fmt.columns:
            v = table.at[idx, col]
            fmt.at[idx, col] = "—" if pd.isna(v) else (pct(v) if idx in ("年化報酬 IRR", "最大回撤", "個股勝率(20日)")
                                                        else f"{v:,.0f}")
    st.dataframe(fmt, width="stretch")
    st.caption("規則：每月第一個交易日收盤後產生訊號、隔日開盤以零股買進（不偷看未來資料）；計手續費，期末扣賣出手續費與證交稅。"
               "未計股利；股票池為目前流動性前 N 大，有存活者偏誤；AI 原因分類只用於即時建議，回測未納入（沒有歷史新聞）。")

    section("歷史建議的 5／20／60 日表現")
    ps = strat["pick_stats"]
    if len(ps):
        v = ps.copy()
        v["訊號日"] = pd.to_datetime(v["訊號日"]).dt.date
        v["買進日"] = pd.to_datetime(v["買進日"]).dt.date
        v["成功"] = v["成功"].map({True: "✅", False: "❌"}).fillna("…")
        for k_ in ["5日報酬", "20日報酬", "60日報酬", "20日最大回撤"]:
            v[k_] = [pct(x) if not pd.isna(x) else "…" for x in v[k_]]  # 還沒滿 N 天的顯示「…」
        v["分數"] = ["—" if pd.isna(x) else f"{x:.0f}" for x in v["分數"]]  # 0050 沒有分數
        v["買進價"] = [f"{x:,.2f}" for x in v["買進價"]]
        st.dataframe(v, hide_index=True, width="stretch")
        st.caption("成功定義：建議後 20 日報酬 > 0 且期間最大回撤 < 8%。0050 那幾列代表當月沒有合格標的而改買 0050。")

    section("🧪 情境測試")
    for sc_ in ac.scenario_tests(m, sig, P, excluded):
        with st.expander(f"{sc_['情境']}　｜　{sc_['設定']}"):
            if "picks" in sc_ and len(sc_["picks"]):
                st.caption("當天的 Top 5：")
                st.dataframe(sc_["picks"][["排名", "代號", "名稱", "分數", "收盤價", "買進理由"]], hide_index=True,
                             width="stretch")
            res_ = sc_["結果"]
            st.dataframe(res_, hide_index=True, width="stretch")
            st.caption(f"大盤重挫：{'是 → 只投入一部分' if res_.attrs.get('crash') else '否'}；"
                       f"剩餘現金 {res_.attrs.get('remaining_cash', 0):,.0f} 元")

    section("🛡️ 穩健性分析：贏過 0050 是實力還是運氣？")
    rb = robust(ver, universe, pkey, monthly)
    dist = rb["dist"]
    c = st.columns(3)
    kpi(c[0], "本系統贏過的隨機組合", pct(dist["本系統贏過幾 % 的隨機組合"], 0), "隨機買跌深股 60 次")
    kpi(c[1], "隨機組合也贏 0050 的比例", pct(dist["隨機組合贏 0050 的比例"], 0), "越高 → 越是市場環境造成")
    top_ = rb["top"]
    ex_row = rb["variants"].set_index("版本").loc[[i for i in rb["variants"]["版本"] if i.startswith("排除")][0]] if top_ else None
    kpi(c[2], f"排除最大貢獻股 {top_ or ''} 後 IRR", pct(ex_row["年化報酬 IRR"]) if top_ else "—",
        f"原本 {pct(s['年化報酬 IRR'])}／0050 {pct(b['年化報酬 IRR'])}")
    cl, cr = st.columns([3, 2])
    with cl:
        hist = go.Figure(go.Histogram(x=rb["rnd_final"], nbinsx=25, marker_color=GREY, opacity=.75, name="隨機組合"))
        hist.add_vline(x=dist["本系統期末淨值"], line_color=GOLD, line_width=3,
                       annotation_text="本系統", annotation_font_color=GOLD)
        hist.add_vline(x=dist["0050 期末淨值"], line_color=BLUE, line_width=3, line_dash="dash",
                       annotation_text="0050", annotation_font_color=BLUE)
        st.plotly_chart(style_fig(hist, 320).update_layout(title="隨機買跌深股 60 次的期末淨值分布",
                                                            xaxis_title="期末淨值（元）", yaxis_title="次數",
                                                            hovermode="closest"), width="stretch")
    with cr:
        cb = rb["contribution"].head(8)
        bar = go.Figure(go.Bar(x=cb.values, y=[f"{k} {m.names.get(k, '')}" for k in cb.index], orientation="h",
                               marker_color=[GOLD if v >= 0 else UP for v in cb.values]))
        st.plotly_chart(style_fig(bar, 320).update_layout(title="各股損益貢獻（元）", yaxis=dict(autorange="reversed"),
                                                           hovermode="closest"), width="stretch")
    st.markdown("**策略變化比較**")
    st.dataframe(pretty(rb["variants"]), hide_index=True, width="stretch")
    st.markdown("**樣本外檢查：前半段 vs 後半段**")
    st.dataframe(pretty(rb["halves"]), hide_index=True, width="stretch")
    # 解讀文字依當下數字自動產生（每天資料更新後結論可能不同）
    v = rb["variants"].set_index("版本")
    msgs = []
    beat = dist["隨機組合贏 0050 的比例"]
    msgs.append(f"隨機買跌深股有 {beat:.0%} 的機率贏過 0050" +
                ("，代表這段期間的超額報酬主要來自市場環境（跌深股大反彈），不完全是選股能力。" if beat > 0.7 else "。"))
    msgs.append(f"本系統贏過 {dist['本系統贏過幾 % 的隨機組合']:.0%} 的隨機組合" +
                ("，選股有一些幫助。" if dist["本系統贏過幾 % 的隨機組合"] >= 0.6 else "，和隨機差不多。"))
    if top_ and ex_row is not None:
        share = rb["contribution"].get(top_, 0) / max(1, rb["contribution"].drop(labels=[ac.BENCH], errors="ignore").clip(lower=0).sum())
        msgs.append(f"最大貢獻股 {top_} 占個股獲利約 {share:.0%}，排除後年化報酬變成 {pct(ex_row['年化報酬 IRR'])}"
                    + ("，仍贏 0050。" if ex_row["年化報酬 IRR"] > b["年化報酬 IRR"] else "，就輸給 0050 了。"))
    stop_row = v.loc[[i for i in v.index if i.startswith("加上停損")][0]]
    msgs.append(f"加上停損後年化報酬 {pct(stop_row['年化報酬 IRR'])}" +
                ("，反而變差（高波動行情常在跌破後又反彈）。" if stop_row["年化報酬 IRR"] < s["年化報酬 IRR"] else "，有改善。"))
    hv_ = rb["halves"]
    if "＋大盤濾網 IRR" in hv_.columns:
        f_row = v.loc[[i for i in v.index if i.startswith("加上大盤濾網")][0]]
        both = bool((hv_["＋大盤濾網 IRR"] >= hv_["本系統 IRR"] - 1e-9).all())
        msgs.append(f"加上大盤濾網後年化報酬 {pct(f_row['年化報酬 IRR'])}、最大回撤 {pct(f_row['最大回撤'])}；"
                    + ("前後半段都沒有變差，" if both else "前後半段結果不一致，")
                    + "但只影響少數月份，樣本太少，所以做成側欄選項、預設不開。")
    msgs.append("結論：本系統適合當「每月研究清單」，不能保證打敗大盤。")
    st.info("解讀（依目前資料自動產生）：" + "".join(msgs))

    section("🔧 門檻調整實驗（年化報酬，扣掉 0050 後的差距）")
    sw = sweep(ver, universe, pkey, monthly)
    heat = sw.pivot(index="回撤門檻", columns="分數門檻", values="年化報酬 IRR") - b["年化報酬 IRR"]
    xs, ys = [str(x) for x in heat.columns], [str(y) for y in heat.index]  # 回撤門檻已是 "25%" 字串
    hm = go.Figure(go.Heatmap(z=heat.values, x=xs, y=ys, hoverongaps=False,
                              colorscale=[[0, "#3B1F2B"], [0.5, "#1E2738"], [1, GOLD]], zmid=0,
                              colorbar=dict(tickformat=".0%"),
                              hovertemplate="回撤 %{y}、分數 %{x}：比 0050 %{z:+.0%}<extra></extra>"))
    zmax = np.nanmax(np.abs(heat.values)) or 1
    for yi, y in enumerate(heat.index):  # 每格寫上數字：亮色格用深色字、暗色格用淺色字，才看得清楚
        for xi, x in enumerate(heat.columns):
            v = heat.values[yi, xi]
            mine = y == f"{P.dd_min:.0%}" and x == P.score_threshold
            hm.add_annotation(x=xi, y=yi, showarrow=False,  # 類別軸上用位置編號定位
                              text=("★ " if mine else "") + pct(v, 0),
                              font=dict(size=14, color="#14110A" if v > 0.45 * zmax else "#E8ECF3"))
    hm.update_xaxes(type="category").update_yaxes(type="category")  # "40"、"25%" 當成類別，不要被當數字
    st.plotly_chart(style_fig(hm, 300).update_layout(xaxis_title="分數門檻", yaxis_title="回撤門檻",
                                                     hovermode="closest"), width="stretch")
    st.caption("★ = 目前側欄的設定。")
    with st.expander("完整表格"):
        st.dataframe(pretty(sw), hide_index=True, width="stretch")
    st.caption("注意：用同一段資料挑出「最好」的門檻會過度擬合，所以預設值維持提案中的 25% / 60 分，不追最佳值。")
