"""
每日收盤後執行的完整流程（GitHub Actions 或 Windows 工作排程器都跑這支）：
  1. 從證交所補抓最新的行情、三大法人、融資融券 → SQLite
  2. 計算指標與分數 → 今日 Top 5（排除處置股、月營收衰退）
  3. 有設定 LLM API key 時，AI Agent 逐檔查公告/新聞並分類下跌原因 → 存入 SQLite 快取
  4. 把今日建議存進 recommendations 表（每日變化、績效追蹤都從這裡讀）
"""
from datetime import date, timedelta

import agent_core as ac

con = ac.connect()
last = con.execute("SELECT MAX(date) FROM prices").fetchone()[0]
# 往回多抓 7 天：法人/融資資料比較晚公布，之前沒抓到的這次補上（已抓過的會自動跳過）
start = date.fromisoformat(last) - timedelta(days=7) if last else ac.tw_now().date() - timedelta(days=400)
ac.update_db(con, start, ac.tw_now().date())

m = ac.load_market(con, ac.Params().universe_size)
P = ac.Params()
sig = ac.compute_signals(m, P)
risk = ac.fetch_risk_lists()
today = m.dates[-1]
picks = ac.top_picks(m, sig, today, 5, exclude=risk["punish"] | risk["revenue_decline"])
ac.save_recommendations(con, today, picks)
print(f"{today:%Y-%m-%d} Top 5：")
print(picks[["排名", "代號", "名稱", "分數", "收盤價", "買進理由"]].to_string(index=False))

if ac.llm_available() and len(picks):
    review = ac.ai_review_picks(picks, m, sig, con, today)
    print(review[["代號", "名稱", "AI 原因分類", "調整後分數", "工具呼叫"]].to_string(index=False))
