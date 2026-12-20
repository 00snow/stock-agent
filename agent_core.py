"""
小資族每月存股 AI Agent － 核心程式
=====================================
資料：證交所（TWSE）每日行情、三大法人、融資融券；公開資訊觀測站（月營收、重大訊息、處置股）
原則：所有數字由程式計算；LLM 只負責「根據有來源的公告/新聞」說明下跌原因。

Colab 與 Streamlit 共用這一支檔案。
"""
from __future__ import annotations

import json
import os
import random
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.environ.get("STOCK_DB", os.path.join(HERE, "data", "stock_agent.db"))
BENCH = "0050"
UA = {"User-Agent": "Mozilla/5.0 (student project; stock research)"}


# ===========================================================================
# ★ 參數設定區：所有門檻都集中在這裡，想調整只要改這一段 ★
#   （網頁左側的滑桿也會覆蓋其中幾個值；回測頁的「門檻調整實驗」會自動掃描）
# ===========================================================================
@dataclass
class Params:
    # --- 股票池 ---
    """所有可調整的門檻與交易成本。改這裡就能改整個系統的行為（網頁側邊欄會覆蓋其中幾個）。"""
    universe_size: int = 150      # 只看近 60 日成交金額前 150 大的上市股票（流動性好、資料穩）
    min_value_20d: float = 2e7    # 20 日平均成交金額 ≥ 2,000 萬元，太冷門的不買
    # --- 跌夠深 ---
    dd_min: float = 0.25          # 距 60 日最高收盤價回撤 ≥ 25%
    lookback_high: int = 60       # 「60 日高點」的天數
    # --- 快止跌 ---
    rsi_len: int = 14             # RSI 天數
    rsi_low: float = 30.0         # RSI 近 10 日曾低於 30，現在回到 30 以上 = 從超賣回升
    no_new_low_days: int = 3      # 最近 3 天都沒有跌破先前的最低點
    # --- 買進規則 ---
    score_threshold: float = 60   # 分數 ≥ 60 才買；沒有達標的就改買 0050
    picks_per_month: int = 2      # 每月最多買 2 檔
    max_weight: float = 0.30      # 單一個股最多占總資產 30%
    crash_drop: float = -0.05     # 0050 近 5 日跌 ≥ 5% 視為大盤重挫
    crash_invest_ratio: float = 0.5  # 大盤重挫時本月先投入 50%，剩下留到下個月（分批進場）
    # --- 交易成本（零股）---
    fee_rate: float = 0.001425    # 手續費率 0.1425%
    fee_discount: float = 1.0     # 券商折扣，例如 0.6 = 六折
    fee_min: float = 1.0          # 零股最低手續費（多數券商 1 元）
    tax_stock: float = 0.003      # 賣出股票證交稅 0.3%
    tax_etf: float = 0.001        # 賣出 ETF 證交稅 0.1%
    # --- 出場 ---
    use_stop: bool = False        # True = 收盤跌破「失效價」（買進時近 20 日低點）就隔日賣出、轉買 0050
    # --- 大盤濾網（實驗）---
    market_filter: bool = False   # True = 0050 收盤低於 60 日均線（大盤偏空）時，本月不買個股、全部改買 0050
    market_ma: int = 60           # 大盤濾網用的均線天數


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _num(x):
    """把證交所的文字數字（例如 "1,234.5"、"--"）轉成 float；無法轉換時回傳 NaN。"""
    if x is None:
        return np.nan
    s = str(x).replace(",", "").replace("X", "").strip()
    if s in ("", "--", "---", "N/A", "除權息", "除息", "除權"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _tables(js: dict):
    """把證交所各種 JSON 格式（tables / fields+data / fieldsN+dataN）統一成 [(fields, data)]。"""
    out = []
    for t in js.get("tables", []) or []:
        if t.get("fields") and t.get("data"):
            out.append((t["fields"], t["data"]))
    if js.get("fields") and js.get("data"):
        out.append((js["fields"], js["data"]))
    for k in js:
        if k.startswith("fields") and k != "fields":
            n = k[len("fields"):]
            if js.get("data" + n):
                out.append((js[k], js["data" + n]))
    return out


def _find_table(js, must_have):
    """在證交所回傳的多個表格中，找出「欄位名稱包含 must_have 全部關鍵字」的那一個。"""
    for f, d in _tables(js):
        if all(any(m in col for col in f) for m in must_have):
            return f, d
    return None, None


def _col(fields, name, occurrence=0):
    """找出欄位名稱包含 name 的欄位位置；occurrence=1 代表第二個同名欄位（例如融券的今日餘額）。"""
    idx = [i for i, c in enumerate(fields) if name in c]
    return idx[occurrence] if len(idx) > occurrence else None


def _get(url, params=None, timeout=20, retries=3):
    """GET 一個 JSON 網址；失敗會等 3、6、9 秒後重試，三次都失敗才丟出錯誤。"""
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"下載失敗 {url}: {last}")


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS prices(date TEXT, code TEXT, name TEXT, open REAL, high REAL, low REAL,
    close REAL, volume REAL, value REAL, PRIMARY KEY(date, code)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS chips(date TEXT, code TEXT, foreign_net REAL, trust_net REAL, inst_net REAL,
    PRIMARY KEY(date, code)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS margin(date TEXT, code TEXT, margin_bal REAL, PRIMARY KEY(date, code)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS fetched(date TEXT, kind TEXT, status TEXT, PRIMARY KEY(date, kind));
CREATE TABLE IF NOT EXISTS recommendations(date TEXT, rank INTEGER, code TEXT, name TEXT, score REAL,
    close REAL, drawdown REAL, rsi REAL, reason TEXT, PRIMARY KEY(date, rank));
CREATE TABLE IF NOT EXISTS holdings(code TEXT PRIMARY KEY, shares REAL, cost REAL);
"""


def connect(db_path=DEFAULT_DB):
    """打開（或建立）SQLite 資料庫，並確保所有資料表都存在。"""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    con = sqlite3.connect(db_path, check_same_thread=False)
    con.executescript(SCHEMA)
    return con


# ---------------------------------------------------------------------------
# 證交所下載（每天一個請求，內含全部上市股票）
# ---------------------------------------------------------------------------
def fetch_prices_day(d: date) -> pd.DataFrame | None:
    """下載某一天「全部上市股票」的開高低收、成交量與成交金額（證交所 MI_INDEX）。非交易日回傳 None。"""
    js = _get("https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX",
              {"date": d.strftime("%Y%m%d"), "type": "ALLBUT0999", "response": "json"})
    if js.get("stat") != "OK":
        return None
    f, data = _find_table(js, ["證券代號", "收盤價"])
    if f is None:
        return None
    ix = {k: _col(f, k) for k in ["證券代號", "證券名稱", "成交股數", "成交金額", "開盤價", "最高價", "最低價", "收盤價"]}
    rows = []
    for r in data:
        code = str(r[ix["證券代號"]]).strip()
        rows.append((d.isoformat(), code, str(r[ix["證券名稱"]]).strip(), _num(r[ix["開盤價"]]),
                     _num(r[ix["最高價"]]), _num(r[ix["最低價"]]), _num(r[ix["收盤價"]]),
                     _num(r[ix["成交股數"]]), _num(r[ix["成交金額"]])))
    return pd.DataFrame(rows, columns=["date", "code", "name", "open", "high", "low", "close", "volume", "value"])


def fetch_chips_day(d: date) -> pd.DataFrame | None:
    """下載某一天三大法人買賣超（證交所 T86），只取外資、投信與合計。"""
    js = _get("https://www.twse.com.tw/rwd/zh/fund/T86",
              {"date": d.strftime("%Y%m%d"), "selectType": "ALLBUT0999", "response": "json"})
    if js.get("stat") != "OK":
        return None
    f, data = _find_table(js, ["證券代號", "三大法人買賣超"])
    if f is None:
        return None
    i_code = _col(f, "證券代號")
    i_for = _col(f, "外陸資買賣超股數(不含外資自營商)") or _col(f, "外資買賣超")
    i_trust = _col(f, "投信買賣超")
    i_all = _col(f, "三大法人買賣超")
    rows = [(d.isoformat(), str(r[i_code]).strip(), _num(r[i_for]), _num(r[i_trust]), _num(r[i_all])) for r in data]
    return pd.DataFrame(rows, columns=["date", "code", "foreign_net", "trust_net", "inst_net"])


def fetch_margin_day(d: date) -> pd.DataFrame | None:
    """下載某一天融資融券餘額（證交所 MI_MARGN），只取融資今日餘額。"""
    js = _get("https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN",
              {"date": d.strftime("%Y%m%d"), "selectType": "ALL", "response": "json"})
    if js.get("stat") != "OK":
        return None
    f, data = _find_table(js, ["代號", "今日餘額"])
    if f is None:
        return None
    i_code = _col(f, "代號")
    i_bal = _col(f, "今日餘額", 0)  # 第一個「今日餘額」是融資
    rows = [(d.isoformat(), str(r[i_code]).strip(), _num(r[i_bal])) for r in data]
    return pd.DataFrame(rows, columns=["date", "code", "margin_bal"])


FETCHERS = {"prices": fetch_prices_day, "chips": fetch_chips_day, "margin": fetch_margin_day}


def tw_now() -> datetime:
    """台北時間（雲端主機多半是 UTC，要換算）。"""
    return datetime.now(ZoneInfo("Asia/Taipei"))


def update_db(con, start: date, end: date | None = None, kinds=("prices", "chips", "margin"),
              sleep=2.5, log=print):
    """逐日下載並存入 SQLite；已下載過的日期會跳過（可中斷後續跑）。"""
    today = tw_now().date()
    end = min(end or today, today)
    done = set(con.execute("SELECT date||kind FROM fetched").fetchall())
    done = {x[0] for x in done}
    d = start
    while d <= end:
        if d.weekday() < 5:
            for k in kinds:
                key = d.isoformat() + k
                if key in done:
                    continue
                if d == today and tw_now().hour < 15:
                    continue  # 今天還沒收盤／資料還沒公布
                try:
                    df = FETCHERS[k](d)
                except Exception as e:  # noqa: BLE001
                    log(f"{d} {k} 失敗：{e}")
                    time.sleep(sleep * 4)
                    continue
                if df is None or df.empty:
                    status = "holiday"
                    if k != "prices":
                        # 非交易日：其餘兩種資料就不必再抓
                        pass
                else:
                    # 只存普通股（4 位數代號）與 0050，資料庫比較小
                    df = df[df["code"].str.fullmatch(r"[1-9]\d{3}") | (df["code"] == BENCH)]
                    df.to_sql(k, con, if_exists="append", index=False, method=_upsert(k))
                    status = "ok"
                # 今天的資料可能還沒公布，不記錄為完成
                if not (d >= today - timedelta(days=1) and status == "holiday"):
                    con.execute("INSERT OR REPLACE INTO fetched VALUES(?,?,?)", (d.isoformat(), k, status))
                con.commit()
                log(f"{d} {k}: {status} {0 if df is None else len(df)} 筆")
                time.sleep(sleep)
                if k == "prices" and status == "holiday":
                    break
        d += timedelta(days=1)


def _upsert(table):
    """讓 pandas.to_sql 用 INSERT OR REPLACE 寫入，同一天重抓不會重複。"""
    def method(pd_table, conn, keys, data_iter):
        cols = ",".join(keys)
        qs = ",".join("?" * len(keys))
        conn.executemany(f"INSERT OR REPLACE INTO {table}({cols}) VALUES({qs})", list(data_iter))
    return method


# ---------------------------------------------------------------------------
# 讀取資料 → 寬表（日期 × 股票代號）
# ---------------------------------------------------------------------------
@dataclass
class Market:
    """整理好的市場資料：每個欄位都是「日期 × 股票代號」的表格，方便一次算所有股票的指標。"""
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    value: pd.DataFrame
    foreign: pd.DataFrame
    margin: pd.DataFrame
    names: dict = field(default_factory=dict)

    @property
    def dates(self):
        return self.close.index


def load_market(con, universe_size: int | None = 150) -> Market:
    """只保留普通股（4 位數代號、非 00 開頭）＋ 0050；依近 60 日平均成交金額取前 N 大流動性股票。"""
    p = pd.read_sql("SELECT * FROM prices", con)
    p = p[(p.code.str.fullmatch(r"[1-9]\d{3}")) | (p.code == BENCH)]
    p["date"] = pd.to_datetime(p["date"])
    names = p.drop_duplicates("code", keep="last").set_index("code")["name"].to_dict()
    piv = {c: p.pivot(index="date", columns="code", values=c).sort_index() for c in
           ["open", "high", "low", "close", "value"]}
    if universe_size:
        recent = piv["value"].tail(60).mean().sort_values(ascending=False)
        keep = [c for c in recent.index if c != BENCH][:universe_size] + [BENCH]
        piv = {k: v.reindex(columns=keep) for k, v in piv.items()}
    cols = piv["close"].columns
    idx = piv["close"].index

    def wide(table, col):
        df = pd.read_sql(f"SELECT date, code, {col} FROM {table}", con)
        if df.empty:
            return pd.DataFrame(index=idx, columns=cols, dtype=float)
        df["date"] = pd.to_datetime(df["date"])
        return df.pivot(index="date", columns="code", values=col).reindex(index=idx, columns=cols)

    # 開盤價缺（無成交）時以收盤價補
    piv["close"] = piv["close"].ffill()
    piv["open"] = piv["open"].fillna(piv["close"])
    piv["high"] = piv["high"].fillna(piv["close"])
    piv["low"] = piv["low"].fillna(piv["close"])
    return Market(piv["open"], piv["high"], piv["low"], piv["close"], piv["value"].fillna(0),
                  wide("chips", "foreign_net"), wide("margin", "margin_bal"), names)


# ---------------------------------------------------------------------------
# 指標與計分（全部向量化，回測與每日建議共用 → 保證邏輯一致）
# ---------------------------------------------------------------------------
def rsi(close: pd.DataFrame, n=14) -> pd.DataFrame:
    """Wilder RSI：近 n 日平均漲幅 ÷（平均漲幅＋平均跌幅）× 100。低於 30 代表超賣。"""
    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


@dataclass
class Signals:
    """compute_signals 的結果：每天每檔股票的分數、回撤、RSI 與各項條件是否成立。"""
    score: pd.DataFrame
    drawdown: pd.DataFrame
    rsi: pd.DataFrame
    eligible: pd.DataFrame
    c_rsi: pd.DataFrame
    c_low: pd.DataFrame
    c_foreign: pd.DataFrame
    c_margin: pd.DataFrame
    low20: pd.DataFrame
    high60: pd.DataFrame


def compute_signals(m: Market, P: Params) -> Signals:
    """計算所有股票、所有日期的選股指標與分數（向量化，回測與每日建議用同一套邏輯）。
    分數 = 跌夠深(10~30) + RSI 回升(30) + 未破底(20) + 外資轉好(10) + 融資減少(10)。
    只用到「當天以前」的資料（rolling / shift 都只往過去看），所以不會偷看未來。"""
    c = m.close
    high60 = c.rolling(P.lookback_high, min_periods=P.lookback_high).max()
    dd = 1 - c / high60
    r = rsi(c, P.rsi_len)
    rsi_min10 = r.rolling(10, min_periods=1).min()
    # 快止跌 1：RSI 近 10 日曾 < 30，今天回到 30 以上
    c_rsi = (rsi_min10 < P.rsi_low) & (r >= P.rsi_low)
    c_rsi_partial = (rsi_min10 < P.rsi_low) & (r >= rsi_min10 + 5) & ~c_rsi
    # 快止跌 2：最近 3 日最低價都沒有跌破之前 60 日的最低點
    n = P.no_new_low_days
    prior_low = m.low.shift(n).rolling(P.lookback_high - n, min_periods=20).min()
    c_low = m.low.rolling(n).min() >= prior_low
    # 籌碼：外資近 5 日買賣超優於前 5 日（賣超縮小）；融資餘額比 5 日前減少
    f5 = m.foreign.rolling(5, min_periods=3).sum()
    c_foreign = (f5 > f5.shift(5)).fillna(False)
    c_margin = (m.margin < m.margin.shift(5)).fillna(False)
    liquid = m.value.rolling(20, min_periods=10).mean() >= P.min_value_20d
    # 價格異常：單日漲跌超過 ±11%（台股漲跌幅上限 10%）通常是減資、分割、除權或新上市，
    # 這時「回撤」是假的，60 日內不列入候選
    jump = (c / c.shift(1) - 1).abs() > 0.11
    recent_jump = jump.astype(float).rolling(P.lookback_high, min_periods=1).max().fillna(0).astype(bool)
    eligible = (dd >= P.dd_min) & liquid & ~recent_jump
    eligible[BENCH] = False
    # 計分 0～100
    s_dd = 10 + 20 * ((dd - P.dd_min) / 0.25).clip(0, 1)
    score = (s_dd + 30 * c_rsi + 15 * c_rsi_partial + 20 * c_low + 10 * c_foreign + 10 * c_margin)
    score = score.where(eligible)
    return Signals(score, dd, r, eligible, c_rsi, c_low, c_foreign, c_margin,
                   m.low.rolling(20, min_periods=5).min(), high60)


def reason_text(sig: Signals, d, code) -> str:
    """把某天某檔股票成立的條件，組成一句給人看的買進理由。"""
    parts = [f"距60日高點回撤 {sig.drawdown.at[d, code]:.0%}"]
    parts.append(f"RSI {sig.rsi.at[d, code]:.0f}" + ("（已從30以下回升）" if sig.c_rsi.at[d, code] else ""))
    if sig.c_low.at[d, code]:
        parts.append("連續3日未破新低")
    if sig.c_foreign.at[d, code]:
        parts.append("外資賣超縮小/轉買")
    if sig.c_margin.at[d, code]:
        parts.append("融資減少")
    return "、".join(parts)


PICK_COLS = ["排名", "代號", "名稱", "分數", "收盤價", "回撤", "RSI", "買進理由", "失效條件", "資料來源"]


def top_picks(m: Market, sig: Signals, d=None, n=5, exclude=()) -> pd.DataFrame:
    """取出某一天分數最高的前 n 檔（可排除處置股等），附上理由與失效條件。"""
    d = d if d is not None else m.dates[-1]
    s = sig.score.loc[d].dropna().drop(labels=[x for x in exclude if x in sig.score.columns], errors="ignore")
    s = s.sort_values(ascending=False).head(n)
    rows = []
    for rank, (code, sc) in enumerate(s.items(), 1):
        rows.append(dict(
            排名=rank, 代號=code, 名稱=m.names.get(code, ""), 分數=round(float(sc), 1),
            收盤價=float(m.close.at[d, code]), 回撤=float(sig.drawdown.at[d, code]),
            RSI=float(sig.rsi.at[d, code]),
            買進理由=reason_text(sig, d, code),
            失效條件=f"收盤跌破近20日低點 {sig.low20.at[d, code]:.2f} 元，或 RSI 再跌回 30 以下",
            資料來源="證交所 MI_INDEX / T86 / MI_MARGN"))
    return pd.DataFrame(rows, columns=PICK_COLS)


def daily_change(today: pd.DataFrame, prev: pd.DataFrame) -> pd.DataFrame:
    """比較今天與前一天的 Top 5：新增、移除、分數變化。"""
    t = today.set_index("代號")["分數"] if len(today) else pd.Series(dtype=float)
    p = prev.set_index("代號")["分數"] if len(prev) else pd.Series(dtype=float)
    rows = []
    for c in t.index.union(p.index):
        if c in t.index and c not in p.index:
            st = "🆕 新增"
        elif c not in t.index:
            st = "❌ 移除"
        else:
            st = "↔ 保留"
        rows.append(dict(代號=c, 狀態=st, 今日分數=t.get(c, np.nan), 前日分數=p.get(c, np.nan),
                         分數變化=t.get(c, np.nan) - p.get(c, np.nan)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 風險排除（即時資料：處置股、注意股、月營收衰退）—— 只用於「今日建議」
# ---------------------------------------------------------------------------
def fetch_risk_lists() -> dict:
    """從證交所 OpenAPI 取得處置股清單與上市公司月營收，找出要排除的高風險股票。"""
    out = {"punish": set(), "revenue_decline": set(), "errors": []}
    try:
        js = _get("https://openapi.twse.com.tw/v1/announcement/punish")
        for r in js:
            code = str(r.get("Code") or r.get("證券代號") or "").strip()
            if code:
                out["punish"].add(code)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"處置股清單：{e}")
    try:
        js = _get("https://openapi.twse.com.tw/v1/opendata/t187ap05_L")
        for r in js:
            code = str(r.get("公司代號", "")).strip()
            yoy = _num(r.get("營業收入-去年同月增減(%)"))
            cum = _num(r.get("累計營業收入-前期比較增減(%)"))
            if yoy < 0 and cum < 0:  # 當月與累計都衰退 → 視為月營收持續衰退
                out["revenue_decline"].add(code)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"月營收：{e}")
    return out


# ---------------------------------------------------------------------------
# 資金配置（零股）
# ---------------------------------------------------------------------------
def buy_fee(amount, P: Params):
    """買進手續費：金額 × 0.1425% × 折扣，最低 fee_min 元。"""
    return max(P.fee_min, amount * P.fee_rate * P.fee_discount) if amount > 0 else 0.0


def odd_lot_shares(budget, price, P: Params) -> int:
    """給定預算與股價，算出最多可以買幾股零股（含手續費，保證不超過預算）。"""
    if not price or price <= 0 or budget <= 0:
        return 0
    sh = int(budget // (price * (1 + P.fee_rate * P.fee_discount)))
    while sh > 0 and sh * price + buy_fee(sh * price, P) > budget:
        sh -= 1
    return sh


def merge_holdings(holdings: pd.DataFrame, alloc: pd.DataFrame) -> list:
    """
    使用者按「我已照建議買進」時，把建議股數加進目前持股。
    holdings：欄位 代號／股數／平均成本；alloc：allocate() 的結果（代號／參考價／建議股數）。
    同一檔股票合併成一列，平均成本用「加權平均」重新計算；股數為 0 的列會被拿掉。
    回傳 [(代號, 股數, 平均成本), ...]，可直接寫進 SQLite 的 holdings 表。
    """
    pos = {}
    for _, r in holdings.iterrows():
        code = str(r["代號"]).strip()
        sh = float(pd.to_numeric(r["股數"], errors="coerce") or 0)
        cost = float(pd.to_numeric(r["平均成本"], errors="coerce") or 0)
        if code and code.lower() != "none":
            s0, c0 = pos.get(code, (0.0, 0.0))
            pos[code] = (s0 + sh, c0 + sh * cost)
    for _, r in alloc.iterrows():
        code, sh, px = str(r["代號"]), float(r["建議股數"]), float(r["參考價"])
        s0, c0 = pos.get(code, (0.0, 0.0))
        pos[code] = (s0 + sh, c0 + sh * px)
    return [(c, s_, round(t / s_, 2)) for c, (s_, t) in pos.items() if s_ > 0]


def allocate(picks: pd.DataFrame, monthly: float, cash: float, holdings_value: dict,
             bench_price: float, P: Params, crash=False, weak=False) -> pd.DataFrame:
    """
    picks：top_picks 的結果；只取分數 ≥ 門檻的前 1～2 檔。
    沒有合格標的 → 改買 0050；大盤重挫 → 本月只投入一部分（分批）。
    weak：大盤濾網開啟且大盤偏空（0050 低於 60 日均線）→ 本月不買個股，全部改買 0050。
    """
    available = monthly + cash
    invest = available * (P.crash_invest_ratio if crash else 1.0)
    total_assets = sum(holdings_value.values()) + available
    ok = picks[picks["分數"] >= P.score_threshold].head(P.picks_per_month) if len(picks) else picks
    if weak and P.market_filter:
        ok = ok.head(0)
    rows, left = [], invest
    if len(ok):
        each = invest / len(ok)
        for _, r in ok.iterrows():
            # 單一持股上限：持股市值不可超過總資產的 max_weight；剛開始存股（資產很少）時至少可以買到本月平分的金額
            held = holdings_value.get(r["代號"], 0.0)
            cap = max(0.0, max(P.max_weight * total_assets, each) - held)
            amt = min(each, cap)
            sh = odd_lot_shares(amt, r["收盤價"], P)
            cost = sh * r["收盤價"] + buy_fee(sh * r["收盤價"], P)
            left -= cost
            why = f"分數 {r['分數']:.0f}" + ("；已達單一持股上限，不加碼" if cap <= 0 else
                                            "；股價高於可用金額，買不到 1 股，改買 0050" if sh == 0 else
                                            "；受單一持股上限限制，部分改買 0050" if cap < each else "")
            rows.append(dict(代號=r["代號"], 名稱=r["名稱"], 參考價=r["收盤價"], 建議股數=sh,
                             預估金額=round(cost), 說明=why))
    if left > 0 and bench_price and bench_price > 0:
        sh = odd_lot_shares(left, bench_price, P)
        if sh > 0:
            cost = sh * bench_price + buy_fee(sh * bench_price, P)
            left -= cost
            why = ("大盤偏空（0050 低於 60 日均線），本月不買個股，改買 0050" if weak and P.market_filter else
                   "沒有達門檻的標的，改買 0050" if not len(ok) else "剩餘資金（或超過單一上限的部分）買 0050")
            rows.append(dict(代號=BENCH, 名稱="元大台灣50", 參考價=bench_price, 建議股數=sh,
                             預估金額=round(cost), 說明=why))
    df = pd.DataFrame(rows)
    df.attrs["remaining_cash"] = float(round(available - (invest - left), 0))
    df.attrs["crash"] = bool(crash)
    return df


def market_weak(m: Market, d, P: Params) -> bool:
    """大盤濾網：0050 收盤價低於 market_ma 日均線，視為大盤偏空。"""
    c = m.close[BENCH].loc[:d].dropna()
    return len(c) >= P.market_ma and c.iloc[-1] < c.iloc[-P.market_ma:].mean()


def is_crash(m: Market, d, P: Params) -> bool:
    """0050 近 5 日跌幅超過 crash_drop（預設 −5%）就視為大盤重挫，改成分批進場。"""
    c = m.close[BENCH]
    i = c.index.get_loc(d)
    return i >= 5 and c.iloc[i] / c.iloc[i - 5] - 1 <= P.crash_drop


# ---------------------------------------------------------------------------
# 回測（訊號用 d 日收盤後資料，d+1 日開盤買進 → 不偷看未來）
# ---------------------------------------------------------------------------
def xirr(flows):
    """flows: [(datetime, amount)]，投入為負、期末價值為正。"""
    if not flows:
        return np.nan
    t0 = flows[0][0]
    ts = [((d - t0).days / 365.0, a) for d, a in flows]

    def npv(r):
        return sum(a / (1 + r) ** t for t, a in ts)
    lo, hi = -0.99, 10.0
    if npv(lo) * npv(hi) > 0:
        return np.nan
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def _sell_cost(code, value, P):
    """賣出成本：手續費＋證交稅（股票 0.3%、ETF 0.1%）。"""
    tax = P.tax_etf if code.startswith("00") else P.tax_stock
    return value * tax + (buy_fee(value, P) if value > 0 else 0)


def run_backtest(m: Market, sig: Signals, P: Params, monthly=5000, mode="strategy", seed=0,
                 start=None, end=None, stop_loss=None, ban=()):
    """
    逐日模擬的回測。
    mode：strategy（本系統）/ dca（每月定期定額 0050）/ random（從跌深股隨機挑）
    不偷看未來：每月第一個交易日「收盤後」產生訊號 → 下一個交易日「開盤」成交。
    stop_loss：True 時執行失效條件——收盤跌破買進時的「近20日低點」→ 隔日開盤賣出，資金轉買 0050。
    ban：不允許買的股票（穩健性分析用，例如排除貢獻最大的那一檔）。
    """
    stop_loss = P.use_stop if stop_loss is None else stop_loss
    rng = random.Random(seed)
    dates = m.dates
    first_valid = sig.high60.dropna(how="all").index[0]
    start = max(pd.Timestamp(start), first_valid) if start is not None else first_valid
    end = pd.Timestamp(end) if end is not None else dates[-1]
    span = dates[(dates >= start) & (dates <= end)]
    month_key = span.year * 100 + span.month
    sig_days = set(span[np.r_[True, month_key[1:] != month_key[:-1]]])
    O, C = m.open.ffill(), m.close.ffill()
    hold, stops, cash = {}, {}, 0.0
    pending_buy, pending_sell = None, []
    flows, buys, sells, values, contrib = [], [], [], {}, {}
    span_list = list(span)

    def buy(code, amount, px, d, sd):
        nonlocal cash
        sh = odd_lot_shares(amount, px, P)
        if sh <= 0:
            return 0.0
        cost = sh * px + buy_fee(sh * px, P)
        hold[code] = hold.get(code, 0) + sh
        cash -= cost
        sc = sig.score.at[sd, code] if code != BENCH else np.nan
        buys.append(dict(訊號日=sd, 買進日=d, 代號=code, 名稱=m.names.get(code, ""), 股數=sh, 買進價=px,
                         分數=float(sc) if not pd.isna(sc) else np.nan))
        if code != BENCH and stop_loss:
            stops[code] = float(sig.low20.at[sd, code])
        return cost

    for i, d in enumerate(span_list):
        # ---- 開盤：先處理昨天決定的賣出（停損），再處理每月買進 ----
        for code in pending_sell:
            if hold.get(code, 0) > 0:
                px = O.at[d, code]
                gross = hold[code] * px
                cash += gross - _sell_cost(code, gross, P)
                sells.append(dict(賣出日=d, 代號=code, 名稱=m.names.get(code, ""), 股數=hold[code], 賣出價=px,
                                  原因="跌破失效價（停損）"))
                proceeds = gross - _sell_cost(code, gross, P)
                del hold[code]
                stops.pop(code, None)
                buy(BENCH, proceeds, O.at[d, BENCH], d, d)  # 停損後資金轉 0050
        pending_sell = []
        if pending_buy is not None:
            sd, orders = pending_buy
            cash += monthly
            contrib[d] = monthly
            flows.append((d.to_pydatetime(), -monthly))
            for code, amt in orders:
                buy(code, min(amt, cash), O.at[d, code], d, sd)
            pending_buy = None
        # ---- 收盤：估值、檢查停損、每月訊號 ----
        values[d] = cash + sum(sh * C.at[d, c] for c, sh in hold.items())
        if stop_loss:
            pending_sell = [c for c, sp in stops.items() if hold.get(c, 0) > 0 and C.at[d, c] < sp]
        if d in sig_days and i + 1 < len(span_list):
            avail = monthly + cash
            crash = is_crash(m, d, P) if mode == "strategy" else False
            invest = avail * (P.crash_invest_ratio if crash else 1.0)
            if mode == "dca":
                codes = []
            elif mode == "strategy" and P.market_filter and market_weak(m, d, P):
                codes = []  # 大盤濾網：大盤偏空時不買個股，全部改買 0050
            elif mode == "strategy":
                s = sig.score.loc[d].dropna().drop(labels=list(ban), errors="ignore")
                codes = list(s[s >= P.score_threshold].sort_values(ascending=False).head(P.picks_per_month).index)
            else:
                pool = [c for c in sig.eligible.columns[sig.eligible.loc[d].values] if c not in ban]
                codes = rng.sample(pool, min(P.picks_per_month, len(pool))) if pool else []
            orders = []
            if codes:
                tot = values[d] + monthly
                each = invest / len(codes)
                for c in codes:
                    cap = max(0.0, max(P.max_weight * tot, each) - hold.get(c, 0) * C.at[d, c])
                    amt = min(each, cap)
                    # 股價高於可用金額買不到 1 股時，整筆改買 0050
                    if amt < C.at[d, c]:
                        amt = 0.0
                    orders.append((c, amt))
            used = sum(a for _, a in orders)
            orders = [(c, a) for c, a in orders if a > 0]
            if invest - used > 1:
                orders.append((BENCH, invest - used))
            pending_buy = (d, orders)
    value = pd.Series(values)
    invested = pd.Series(contrib).reindex(value.index).fillna(0).cumsum()
    first_ex = min(contrib) if contrib else value.index[0]
    value, invested = value[value.index >= first_ex], invested[invested.index >= first_ex]
    flow = pd.Series(contrib).reindex(value.index).fillna(0)
    ret = (value - flow) / value.shift(1) - 1
    nav = (1 + ret.fillna(0)).cumprod()
    mdd = float((nav / nav.cummax() - 1).min()) if len(nav) else np.nan
    last_d = value.index[-1]
    final_net = float(value.iloc[-1]) - sum(_sell_cost(c, sh * C.at[last_d, c], P) for c, sh in hold.items())
    flows.append((last_d.to_pydatetime(), final_net))
    buys_df = pd.DataFrame(buys)
    # 每檔股票的損益貢獻（已實現 + 未實現）
    contrib_by = {}
    for b in buys:
        contrib_by[b["代號"]] = contrib_by.get(b["代號"], 0) - b["股數"] * b["買進價"]
    for s_ in sells:
        contrib_by[s_["代號"]] = contrib_by.get(s_["代號"], 0) + s_["股數"] * s_["賣出價"]
    for c, sh in hold.items():
        contrib_by[c] = contrib_by.get(c, 0) + sh * C.at[last_d, c]
    return dict(mode=mode, value=value, invested=invested, nav=nav, mdd=mdd, irr=xirr(flows),
                final=final_net, total_in=float(invested.iloc[-1]) if len(invested) else 0.0,
                buys=buys_df, sells=pd.DataFrame(sells), holdings=dict(hold),
                contribution=pd.Series(contrib_by).sort_values(ascending=False),
                pick_stats=pick_performance(m, buys_df))


def pick_performance(m: Market, buys: pd.DataFrame, horizons=(5, 20, 60)) -> pd.DataFrame:
    """每筆建議買進後 5/20/60 日報酬，以及 20 日內最大回撤；成功 = 20 日報酬 > 0 且回撤 < 8%。"""
    if buys is None or buys.empty:
        return pd.DataFrame()
    rows = []
    dates = m.dates
    for _, b in buys.iterrows():
        i = dates.get_loc(b["買進日"])
        r = dict(b)
        for h in horizons:
            r[f"{h}日報酬"] = (m.close.iloc[i + h][b["代號"]] / b["買進價"] - 1) if i + h < len(dates) else np.nan
        if i + 20 < len(dates):
            path = m.close.iloc[i:i + 21][b["代號"]]
            r["20日最大回撤"] = float((path / path.cummax().clip(lower=b["買進價"]) - 1).min())
            r["成功"] = bool(r["20日報酬"] > 0 and r["20日最大回撤"] > -0.08)
        else:
            r["20日最大回撤"], r["成功"] = np.nan, np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(res: dict) -> dict:
    """把一次回測結果整理成比較表的一欄（IRR、最大回撤、淨值、勝率）。"""
    ps = res["pick_stats"]
    stocks = ps[ps["代號"] != BENCH] if len(ps) else ps
    done = stocks.dropna(subset=["成功"]) if len(stocks) else stocks
    return {"年化報酬 IRR": res["irr"], "最大回撤": res["mdd"], "總投入": res["total_in"],
            "期末淨值(扣費稅)": res["final"],
            "個股勝率(20日)": float(done["成功"].mean()) if len(done) else np.nan,
            "個股筆數": int(len(stocks))}


def compare(m: Market, sig: Signals, P: Params, monthly=5000, n_random=20, start=None):
    """同一段期間跑三種策略：本系統、定期定額 0050、隨機買跌深股（多次平均），方便比較。"""
    s = run_backtest(m, sig, P, monthly, "strategy", start=start)
    d = run_backtest(m, sig, P, monthly, "dca", start=start)
    rs = [run_backtest(m, sig, P, monthly, "random", seed=k, start=start) for k in range(n_random)]
    rnd_sum = pd.DataFrame([summarize(r) for r in rs]).mean(numeric_only=True).to_dict()
    rnd_val = pd.concat([r["value"] for r in rs], axis=1).mean(axis=1)
    table = pd.DataFrame({"本系統": summarize(s), "定期定額0050": summarize(d),
                          f"隨機買跌深股(平均{n_random}次)": rnd_sum})
    curves = pd.DataFrame({"本系統": s["value"], "定期定額0050": d["value"],
                           "隨機買跌深股": rnd_val, "累計投入": s["invested"]})
    return table, curves, s


def robustness(m: Market, sig: Signals, P: Params, monthly=5000, n_random=60) -> dict:
    """
    穩健性分析：檢查「贏過 0050」是不是運氣。
      1. 隨機分布：隨機買跌深股跑 n_random 次，看本系統排在第幾百分位
      2. 排除貢獻最大的一檔再跑一次
      3. 樣本外：前半段 / 後半段分開看
      4. 策略變化：有無停損、每月 1 檔 vs 2 檔
    """
    base = run_backtest(m, sig, P, monthly, "strategy")
    dca = run_backtest(m, sig, P, monthly, "dca")
    rnd = [run_backtest(m, sig, P, monthly, "random", seed=k) for k in range(n_random)]
    rnd_final = np.array([r["final"] for r in rnd])
    rnd_irr = np.array([r["irr"] for r in rnd])
    pct_rank = float((rnd_final < base["final"]).mean())
    dist = {"本系統期末淨值": base["final"], "0050 期末淨值": dca["final"],
            "隨機 中位數": float(np.median(rnd_final)), "隨機 5% 分位": float(np.percentile(rnd_final, 5)),
            "隨機 95% 分位": float(np.percentile(rnd_final, 95)), "本系統贏過幾 % 的隨機組合": pct_rank,
            "隨機組合贏 0050 的比例": float((rnd_final > dca["final"]).mean())}
    # 2. 排除貢獻最大的股票
    contrib = base["contribution"].drop(labels=[BENCH], errors="ignore")
    top = contrib.index[0] if len(contrib) else None
    rows = [{"版本": "本系統（預設）", **summarize(base)}]
    if top:
        ex = run_backtest(m, sig, P, monthly, "strategy", ban=(top,))
        rows.append({"版本": f"排除貢獻最大的 {top} {m.names.get(top, '')}", **summarize(ex)})
    rows.append({"版本": "加上停損（跌破失效價就賣、轉 0050）",
                 **summarize(run_backtest(m, sig, P, monthly, "strategy", stop_loss=True))})
    if not P.market_filter:
        Pf = Params(**{**P.__dict__, "market_filter": True})
        rows.append({"版本": "加上大盤濾網（0050 跌破 60 日均線就只買 0050）",
                     **summarize(run_backtest(m, sig, Pf, monthly, "strategy"))})
    P1 = Params(**{**P.__dict__, "picks_per_month": 1})
    rows.append({"版本": "每月只買 1 檔", **summarize(run_backtest(m, sig, P1, monthly, "strategy"))})
    rows.append({"版本": "定期定額 0050", **summarize(dca)})
    variants = pd.DataFrame(rows)
    # 3. 樣本外：前後半段
    first = sig.high60.dropna(how="all").index[0]
    span = m.dates[m.dates >= first]
    mid = span[len(span) // 2]
    halves = []
    for name, s, e in (("前半段", first, mid), ("後半段", mid, None)):
        st_ = run_backtest(m, sig, P, monthly, "strategy", start=s, end=e)
        dc_ = run_backtest(m, sig, P, monthly, "dca", start=s, end=e)
        rr_ = [run_backtest(m, sig, P, monthly, "random", seed=k, start=s, end=e)["irr"] for k in range(15)]
        row = {"期間": f"{name} {pd.Timestamp(s):%Y/%m}～{(pd.Timestamp(e) if e is not None else m.dates[-1]):%Y/%m}",
               "本系統 IRR": st_["irr"], "0050 IRR": dc_["irr"], "隨機 IRR（中位數）": float(np.median(rr_)),
               "本系統 最大回撤": st_["mdd"], "0050 最大回撤": dc_["mdd"]}
        if not P.market_filter:  # 大盤濾網也分前後半段檢查：兩段都有幫助才比較可信
            fl_ = run_backtest(m, sig, Params(**{**P.__dict__, "market_filter": True}), monthly, "strategy", start=s, end=e)
            row.update({"＋大盤濾網 IRR": fl_["irr"], "＋大盤濾網 最大回撤": fl_["mdd"]})
        halves.append(row)
    return {"dist": dist, "rnd_final": rnd_final, "rnd_irr": rnd_irr, "variants": variants,
            "halves": pd.DataFrame(halves), "contribution": base["contribution"], "top": top}


def sweep(m: Market, base: Params, monthly=5000, thresholds=(40, 50, 60, 70), dds=(0.2, 0.25, 0.3)):
    """門檻調整實驗：不同分數門檻 × 回撤門檻的回測結果。"""
    rows = []
    for dd in dds:
        P = Params(**{**base.__dict__, "dd_min": dd})
        sig = compute_signals(m, P)
        for th in thresholds:
            P.score_threshold = th
            r = summarize(run_backtest(m, sig, P, monthly, "strategy"))
            rows.append({"回撤門檻": f"{dd:.0%}", "分數門檻": th, **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 情境測試：驗證系統在不同輸入下都能正常運作（簡報「完整度」可截圖）
# ---------------------------------------------------------------------------
def scenario_tests(m: Market, sig: Signals, P: Params, exclude=()) -> list[dict]:
    """情境測試：不同預算、已有持股超過上限、沒有合格標的、大盤重挫日，確認資金配置都合理。"""
    today = m.dates[-1]
    bench = float(m.close.at[today, BENCH])
    picks = top_picks(m, sig, today, 5, exclude=exclude)
    out = []
    # 情境 1、2：每月 3000 vs 5000 元、沒有持股
    for amt in (3000, 5000):
        a = allocate(picks, amt, 0, {}, bench, P, is_crash(m, today, P))
        out.append({"情境": f"每月 {amt:,} 元、沒有持股", "設定": f"門檻 {P.score_threshold}", "結果": a})
    # 情境 3：已經重壓第一名（超過單一持股上限）→ 應該減碼或改買 0050
    if len(picks):
        # 為了測試上限規則，門檻暫時降到第一名的分數，讓它一定會被選到
        top = picks.iloc[0]
        P3 = Params(**{**P.__dict__, "score_threshold": min(P.score_threshold, float(top["分數"]))})
        for held in (0.0, 20000.0):
            a = allocate(picks, 5000, 0, {top["代號"]: held} if held else {}, bench, P3, False)
            out.append({"情境": f"已持有 {top['代號']} {top['名稱']} 市值 {held:,.0f} 元",
                        "設定": f"單一上限 {P.max_weight:.0%}（門檻暫設 {P3.score_threshold:.0f}，確保第一名入選）",
                        "結果": a})
    # 情境 4：門檻調很高 → 沒有合格標的 → 全部改買 0050
    P2 = Params(**{**P.__dict__, "score_threshold": 101})
    out.append({"情境": "沒有任何股票達門檻", "設定": "門檻 101（不可能達成）",
                "結果": allocate(picks, 5000, 0, {}, bench, P2, False)})
    # 情境 5：回到資料中 0050 五日跌幅最大的那天（大盤重挫）
    r5 = m.close[BENCH] / m.close[BENCH].shift(5) - 1
    r5 = r5[r5.index >= sig.high60.dropna(how="all").index[0]]
    worst = r5.idxmin()
    p_w = top_picks(m, sig, worst, 5)
    a = allocate(p_w, 5000, 0, {}, float(m.close.at[worst, BENCH]), P, is_crash(m, worst, P))
    out.append({"情境": f"大盤重挫日 {worst:%Y-%m-%d}（0050 五日 {r5.min():.1%}）",
                "設定": f"重挫門檻 {P.crash_drop:.0%}，先投入 {P.crash_invest_ratio:.0%}", "結果": a, "picks": p_w})
    return out


# ---------------------------------------------------------------------------
# AI Agent：查公告/新聞（工具）→ LLM 依來源說明下跌原因
# ---------------------------------------------------------------------------
def tool_announcements(code: str, limit=8) -> list[dict]:
    """工具 1：公開資訊觀測站－上市公司每日重大訊息（證交所 OpenAPI）。"""
    try:
        js = _get("https://openapi.twse.com.tw/v1/opendata/t187ap04_L")
    except Exception:  # noqa: BLE001
        return []
    out = []
    for r in js:
        if str(r.get("公司代號", "")).strip() == code:
            out.append({"日期": r.get("出表日期") or r.get("發言日期", ""),
                        "標題": r.get("主旨 ") or r.get("主旨", ""),
                        "內容": (r.get("說明") or "")[:400],
                        "來源": "公開資訊觀測站 重大訊息 https://mops.twse.com.tw/"})
    return out[:limit]


# ---- Prompt 版本（保留 v1 → v2 的調整過程，簡報可以比較） ----
PROMPTS = {
    "v1": {
        "說明": "第一版：直接問，沒有限制來源與格式",
        "system": "你是股票分析師。",
        "user_tail": "請問這檔股票為什麼下跌？值得買嗎？",
    },
    "v2": {
        "說明": "改良版：只能引用提供的資料、標註[編號]、不准改數字、輸出固定 JSON、要分類原因；實測後再加：判斷必須引用公告或新聞、舊聞不算",
        "system": """你是台股研究助理，服務每月只投入 3000～5000 元的小資族。
規則：
1. 只能根據我提供的「資料」判斷這檔股票為什麼下跌，每個理由都要用 [編號] 標註來源。
2. 資料裡沒有的事情不可以編造；資料不足時，原因分類填「查無明確原因」。
3. 不要自己計算或改寫任何數字，程式提供的指標照抄即可。
4. 原因分類只能是以下三選一：
   - 「暫時性」：大盤/產業連動、除權息、短期賣壓、法人調節、一次性事件
   - 「基本面惡化」：營收或獲利明顯衰退、虧損擴大、財務或經營問題、重大負面事件
   - 「查無明確原因」
5. 判斷「暫時性」或「基本面惡化」時，至少要引用一則公告或新聞；只有程式指標（例如回撤、RSI）不能當成下跌原因。
6. 注意每則資料的日期：和指標日期相差超過 30 天的舊聞，不能當成這次下跌的原因。
7. 只輸出 JSON，不要有其他文字，格式：
{"原因分類": "...", "下跌原因": "80字內，含[編號]", "白話買進理由": "給小資族看的一句話", "失效條件": "一句話", "引用": [1, 2]}""",
        "user_tail": "請依規則輸出 JSON。",
    },
}
SYSTEM_PROMPT = PROMPTS["v2"]["system"]
CATEGORY_ADJ = {"暫時性": 5, "查無明確原因": 0, "基本面惡化": -30}


def build_prompt(code, name, metrics: str, docs: list[dict], version="v2") -> str:
    """（v1 對照用）把股票、程式算好的指標和查到的資料組成一段 Prompt。"""
    lines = [f"股票：{code} {name}", f"程式計算的指標：{metrics}", "資料："]
    for i, d in enumerate(docs, 1):
        lines.append(f"[{i}] {d.get('日期', '')} {d.get('標題', '')} {d.get('內容', '')} (來源: {d.get('來源', '')})")
    if not docs:
        lines.append("（沒有找到相關公告或新聞）")
    lines.append(PROMPTS[version]["user_tail"])
    return "\n".join(lines)


def llm_available() -> str | None:
    """檢查有沒有設定 LLM 的 API key；回傳 "gemini"、"claude" 或 None。"""
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    return None


def llm_model_name() -> str:
    """目前使用的模型名稱（可用環境變數 GEMINI_MODEL / CLAUDE_MODEL 指定）。"""
    p = llm_available()
    if p == "gemini":
        return os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
    if p == "claude":
        return os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
    return "規則式備援（未設定 API key）"


class LLMBusy(RuntimeError):
    """LLM 服務忙碌（429／5xx／逾時），可以換備用模型再試。"""


def _post_llm(url, tries=3, timeout=90, **kw):
    """呼叫 LLM API：遇到 429（額度）、5xx（伺服器忙）或逾時，自動等待後重試。"""
    last = None
    for i in range(tries):
        try:
            r = requests.post(url, timeout=timeout, **kw)
        except requests.Timeout:
            last = f"逾時 {timeout} 秒"
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            last = f"HTTP {r.status_code}"
            if i + 1 < tries:
                time.sleep(4 * (i + 1))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}：{r.text[:200]}")
        return r
    raise LLMBusy(f"LLM 服務暫時無法使用（{last}），請稍後再試")


GEMINI_FALLBACK = "gemini-flash-lite-latest"  # 主要模型忙碌時改用的輕量模型


def _gemini_generate(body: dict, state: dict) -> dict:
    """
    呼叫 Gemini generateContent。主要模型忙碌（免費版常見 503）時自動改用 GEMINI_FALLBACK。
    state["model"] 記住這次對話實際用的模型：Agent 多輪對話中途不換模型（思考簽章只對同一個模型有效）。
    """
    if state.get("model"):
        models = [state["model"]]
    else:
        models = list(dict.fromkeys([llm_model_name(), GEMINI_FALLBACK]))
        if time.time() < _BUSY_UNTIL.get(models[0], 0) and len(models) > 1:
            models = models[1:]  # 主要模型剛剛才忙碌過，5 分鐘內直接用備用模型，不要每檔都白等
    err = None
    for k, model in enumerate(models):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        last_choice = k + 1 == len(models)
        try:
            r = _post_llm(url, tries=3 if last_choice else 1, timeout=60 if last_choice else 30,
                          headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, json=body)
        except LLMBusy as e:
            err = e
            _BUSY_UNTIL[model] = time.time() + 300
            continue
        state["model"] = model
        return r.json()
    raise err


_BUSY_UNTIL: dict = {}  # 模型名稱 → 忙碌到什麼時候（time.time()）


def call_llm(prompt: str, system=SYSTEM_PROMPT, state: dict | None = None) -> str:
    """單次呼叫 LLM（不帶工具），Prompt v1 的對照實驗用。"""
    prov = llm_available()
    model = llm_model_name()
    if prov == "gemini":
        js = _gemini_generate({"systemInstruction": {"parts": [{"text": system}]},
                               "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                               "generationConfig": {"temperature": 0.2}}, state if state is not None else {})
        return "".join(p.get("text", "") for p in js["candidates"][0]["content"]["parts"])
    if prov == "claude":
        r = _post_llm("https://api.anthropic.com/v1/messages", headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
            "content-type": "application/json"},
            json={"model": model, "max_tokens": 800, "system": system,
                  "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])
    raise RuntimeError("未設定 GEMINI_API_KEY 或 ANTHROPIC_API_KEY")


def _parse_json(text: str) -> dict | None:
    """從 LLM 的回答中取出 JSON（就算它前後多寫了文字或 ```json 包起來也可以）。"""
    if not text:
        return None
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        return json.loads(text[s:e + 1])
    except json.JSONDecodeError:
        return None


NEG_WORDS = ["虧損", "衰退", "下修", "減資", "違約", "掏空", "下市", "重編", "停工", "裁員", "訴訟", "跳票", "財務危機", "減損"]
TEMP_WORDS = ["除息", "除權", "大盤", "賣壓", "調節", "回檔", "連動", "利空出盡", "地緣", "關稅", "法說"]


def rule_classify(docs: list[dict]) -> dict:
    """沒有 API key 時的備援：關鍵字規則（會清楚標示不是 LLM 產生）。"""
    text = " ".join(f"{d.get('標題', '')} {d.get('內容', '')}" for d in docs)
    neg = [w for w in NEG_WORDS if w in text]
    tmp = [w for w in TEMP_WORDS if w in text]
    if neg:
        cat = "基本面惡化"
    elif tmp:
        cat = "暫時性"
    else:
        cat = "查無明確原因"
    return {"原因分類": cat, "下跌原因": f"關鍵字比對：負面 {neg or '無'}／暫時性 {tmp or '無'}",
            "白話買進理由": "", "失效條件": "", "引用": []}


LLM_SCHEMA = """CREATE TABLE IF NOT EXISTS llm_cache(date TEXT, code TEXT, version TEXT, model TEXT,
    category TEXT, result TEXT, raw TEXT, prompt TEXT, docs TEXT, PRIMARY KEY(date, code, version));"""

# ---------------------------------------------------------------------------
# 真正的工具呼叫 Agent：由 LLM 自己決定要呼叫哪些工具、呼叫幾次，最後下判斷
# ---------------------------------------------------------------------------
# 工具定義（給 LLM 看的說明書）
TOOL_SPECS = [
    {"name": "get_indicators",
     "description": "查詢這檔股票由程式計算好的技術與籌碼指標（回撤、RSI、是否止跌、外資、融資、近20日漲跌）。數字以此為準。",
     "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "股票代號，例如 2330"}},
                    "required": ["code"]}},
    {"name": "get_announcements",
     "description": "查詢公開資訊觀測站上這家公司最近的重大訊息（含日期、主旨、說明）。",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "search_news",
     "description": "用關鍵字搜尋最近的中文財經新聞標題與連結。",
     "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "例如 '2330 台積電 下跌'"}},
                    "required": ["query"]}},
]


def indicator_snapshot(m: "Market", sig: "Signals", code: str, d=None) -> dict:
    """工具 get_indicators 的實作：所有數字都由程式算，LLM 只能引用。"""
    d = d if d is not None else m.dates[-1]
    if code not in m.close.columns:
        return {"error": f"股票池中沒有 {code}"}
    i = m.dates.get_loc(d)
    c = m.close[code]
    return {"代號": code, "名稱": m.names.get(code, ""), "日期": str(pd.Timestamp(d).date()),
            "收盤價": round(float(c.iloc[i]), 2),
            "距60日高點回撤": f"{sig.drawdown.at[d, code]:.1%}",
            "RSI14": round(float(sig.rsi.at[d, code]), 1),
            "RSI從30以下回升": bool(sig.c_rsi.at[d, code]),
            "連續3日未破新低": bool(sig.c_low.at[d, code]),
            "外資賣超縮小": bool(sig.c_foreign.at[d, code]),
            "融資減少": bool(sig.c_margin.at[d, code]),
            "近20日漲跌": f"{c.iloc[i] / c.iloc[max(0, i - 20)] - 1:.1%}",
            "0050近20日漲跌": f"{m.close[BENCH].iloc[i] / m.close[BENCH].iloc[max(0, i - 20)] - 1:.1%}",
            "程式分數": None if np.isnan(sig.score.at[d, code]) else round(float(sig.score.at[d, code]), 1),
            "來源": "證交所每日行情/三大法人/融資融券，程式計算"}


class ToolBox:
    """把工具實際執行起來，並記錄每一次呼叫（給畫面顯示「Agent 做了什麼」）。"""

    def __init__(self, m=None, sig=None, d=None):
        self.m, self.sig, self.d = m, sig, d
        self.docs: list[dict] = []   # 所有查到、可引用的資料（編號 = 引用編號）
        self.trace: list[dict] = []  # 呼叫紀錄

    def run(self, name: str, args: dict) -> dict:
        if name == "get_indicators" and self.m is not None:
            res = indicator_snapshot(self.m, self.sig, str(args.get("code", "")), self.d)
            items = [res]
        elif name == "get_announcements":
            items = tool_announcements(str(args.get("code", "")))
            res = None
        elif name == "search_news":
            q = str(args.get("query", ""))
            items = tool_news_query(q)
            res = None
        else:
            items, res = [], {"error": f"未知工具 {name}"}
        if res is None:
            # 幫每筆資料編號，LLM 回答時用 [編號] 引用
            out = []
            for it in items:
                self.docs.append(it)
                out.append({"編號": len(self.docs), **{k: v for k, v in it.items() if k != "內容" or v}})
            res = {"結果": out} if out else {"結果": [], "說明": "查無資料"}
        else:
            self.docs.append({"日期": res.get("日期", ""), "標題": "程式計算指標", "內容": "", "來源": res.get("來源", "")})
            res = {"編號": len(self.docs), **res}
        self.trace.append({"工具": name, "參數": args, "回傳筆數": len(items)})
        return res


def tool_news_query(query: str, limit=6) -> list[dict]:
    """工具：用 Google News RSS 搜尋新聞標題與連結（不需要 API key）。
    先找近 30 天的新聞（when:30d），找不到才放寬；結果依日期由新到舊排序，避免拿舊聞當原因。"""
    def search(q):
        url = f"https://news.google.com/rss/search?q={quote(q)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
        try:
            root = ET.fromstring(requests.get(url, headers=UA, timeout=15).content)
        except Exception:  # noqa: BLE001
            return []
        items = []
        for it in root.iter("item"):
            pub = pd.to_datetime(it.findtext("pubDate", ""), errors="coerce", utc=True)
            items.append((pub, {"日期": pub.strftime("%Y-%m-%d") if not pd.isna(pub) else "",
                                "標題": it.findtext("title", ""), "來源": it.findtext("link", "")}))
        items.sort(key=lambda x: x[0] if not pd.isna(x[0]) else pd.Timestamp(0, tz="UTC"), reverse=True)
        return [d for _, d in items[:limit]]
    return search(query + " when:30d") or search(query)


AGENT_TASK = ("請調查 {code} {name} 最近為什麼下跌。你可以自己決定要呼叫哪些工具（建議先查指標，再查公告與新聞，"
              "必要時換關鍵字再搜一次）。查完後依系統規則輸出 JSON。")


def _agent_gemini(system, task, box: ToolBox, max_steps=6, state: dict | None = None):
    """Gemini 版的 Agent 迴圈：送出任務與工具說明 → 模型回 functionCall 就執行工具並把結果送回 → 直到模型給出最終答案（最多 max_steps 輪）。"""
    state = state if state is not None else {}
    tools = [{"functionDeclarations": TOOL_SPECS}]
    contents = [{"role": "user", "parts": [{"text": task}]}]
    for _ in range(max_steps):
        js = _gemini_generate({"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                               "tools": tools, "generationConfig": {"temperature": 0.2}}, state)
        content = js["candidates"][0]["content"]
        contents.append(content)  # 原樣保留（含 thought signature）
        calls = [p["functionCall"] for p in content.get("parts", []) if "functionCall" in p]
        if not calls:
            return "".join(p.get("text", "") for p in content.get("parts", []))
        contents.append({"role": "user", "parts": [
            {"functionResponse": {"name": c["name"], "response": box.run(c["name"], c.get("args", {})),
                                  **({"id": c["id"]} if c.get("id") else {})}}  # 有 id 時要對應回去
            for c in calls]})
    return ""


def _agent_claude(system, task, box: ToolBox, max_steps=6):
    """Claude 版的 Agent 迴圈：邏輯同 _agent_gemini，只是 API 格式不同（tool_use / tool_result）。"""
    tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in TOOL_SPECS]
    msgs = [{"role": "user", "content": task}]
    for _ in range(max_steps):
        r = _post_llm("https://api.anthropic.com/v1/messages", headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
            "content-type": "application/json"},
            json={"model": llm_model_name(), "max_tokens": 1200, "system": system, "tools": tools, "messages": msgs})
        r.raise_for_status()
        js = r.json()
        msgs.append({"role": "assistant", "content": js["content"]})
        uses = [b for b in js["content"] if b.get("type") == "tool_use"]
        if not uses:
            return "".join(b.get("text", "") for b in js["content"] if b.get("type") == "text")
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": u["id"],
             "content": json.dumps(box.run(u["name"], u["input"]), ensure_ascii=False)} for u in uses]})
    return ""


def _cites(text: str) -> list[int]:
    """找出文字裡的引用編號，支援 [2]、[1, 2]、[1,3,5] 這幾種寫法。"""
    return [int(n) for grp in re.findall(r"\[(\d+(?:\s*[,，、]\s*\d+)*)\]", str(text)) for n in re.findall(r"\d+", grp)]


def validate_result(res: dict | None, n_docs: int, evidence: set | None = None):
    """
    檢查 LLM 的輸出（防幻覺）：
      - 原因分類必須是三選一，否則改成「查無明確原因」
      - 引用的 [編號] 必須真的存在於工具回傳的資料裡；引用不存在 → 標記並降級為「查無明確原因」
      - 判斷「暫時性／基本面惡化」至少要引用一則公告或新聞（evidence），只引用程式指標不算
    """
    if not isinstance(res, dict):
        return None, ""
    notes = []
    if res.get("原因分類") not in CATEGORY_ADJ:
        notes.append(f"分類「{res.get('原因分類')}」不在允許範圍")
        res["原因分類"] = "查無明確原因"
    cites = res.get("引用") or []
    cites = [c for c in cites if isinstance(c, int)] if isinstance(cites, list) else []
    text_cites = _cites(res.get("下跌原因", ""))
    bad = sorted({c for c in cites + text_cites if c < 1 or c > n_docs})
    if bad:
        notes.append(f"引用了不存在的來源 {bad}")
        res["原因分類"] = "查無明確原因"
    if res["原因分類"] != "查無明確原因" and not (cites or text_cites):
        notes.append("有下判斷但沒有引用來源")
        res["原因分類"] = "查無明確原因"
    elif (res["原因分類"] != "查無明確原因" and evidence is not None
          and not set(cites + text_cites) & evidence):
        # 只引用了程式指標（回撤、RSI），沒有任何公告或新聞支持 → 不算找到原因
        notes.append("只引用了程式指標，沒有公告或新聞佐證")
        res["原因分類"] = "查無明確原因"
    return res, ("⚠️ " + "；".join(notes) + " → 已降級為「查無明確原因」") if notes else "✅ 引用檢查通過"


def explain_drop(code, name, m=None, sig=None, version="v2", con=None, day=None, use_cache=True) -> dict:
    """
    AI Agent 主流程：
      1. LLM 讀任務後「自己決定」呼叫工具：get_indicators / get_announcements / search_news
      2. 程式執行工具、把結果（含編號與來源）回傳給 LLM，可來回多輪
      3. LLM 輸出 JSON：原因分類、下跌原因[引用]、白話買進理由、失效條件
      4. 原因分類回饋到分數（基本面惡化 −30、暫時性 +5）
    結果存入 SQLite（llm_cache），之後沒有 API key 也能顯示；完全沒有時改用規則式備援。
    """
    day = str(pd.Timestamp(day).date()) if day is not None else str(tw_now().date())
    if con is not None:
        con.execute(LLM_SCHEMA)
        if use_cache:
            row = con.execute("SELECT model, result, raw, prompt, docs FROM llm_cache WHERE date=? AND code=? AND version=?",
                              (day, code, version)).fetchone()
            if row:
                d = json.loads(row[4])
                return {"model": row[0] + "（快取）", "result": json.loads(row[1]) if row[1] else None, "raw": row[2],
                        "prompt": row[3], "docs": d.get("docs", []), "trace": d.get("trace", []),
                        "check": d.get("check", ""),
                        "note": "顯示先前 LLM 產生並存在 SQLite 的結果"}
    box = ToolBox(m, sig, day if m is None else (pd.Timestamp(day) if pd.Timestamp(day) in m.dates else m.dates[-1]))
    system = PROMPTS[version]["system"]
    task = AGENT_TASK.format(code=code, name=name) if version != "v1" else f"{code} {name} " + PROMPTS["v1"]["user_tail"]
    out = {"model": llm_model_name(), "raw": None, "result": None, "note": "", "check": "",
           "prompt": system + "\n\n" + task}
    prov = llm_available()
    if prov:
        try:
            state = {}  # 記錄實際用到的模型（主要模型忙碌時會自動改用備用模型）
            if version == "v1":  # 第一版：不給工具，直接問（用來對照幻覺問題）
                out["raw"] = call_llm(task, system, state)
            elif prov == "gemini":
                out["raw"] = _agent_gemini(system, task, box, state=state)
            else:
                out["raw"] = _agent_claude(system, task, box)
            if state.get("model"):
                out["model"] = state["model"]
            if version != "v1":
                evidence = {i for i, d in enumerate(box.docs, 1) if d.get("標題") != "程式計算指標"}
                out["result"], out["check"] = validate_result(_parse_json(out["raw"]), len(box.docs), evidence)
                if out["result"] is None:
                    out["note"] = "LLM 沒有輸出合法 JSON，改用關鍵字規則分類"
                    out["result"] = rule_classify(box.docs)
        except Exception as e:  # noqa: BLE001
            out["note"] = f"LLM 呼叫失敗：{e}"
    if out["raw"] is None and version != "v1":
        # 備援：沒有 LLM 時，程式依固定順序呼叫全部工具，再用關鍵字規則分類
        box = ToolBox(box.m, box.sig, box.d)  # LLM 中途失敗時清掉它查到一半的資料，避免重複
        box.run("get_indicators", {"code": code})
        box.run("get_announcements", {"code": code})
        box.run("search_news", {"query": f"{code} {name} 股價"})
        out["result"] = rule_classify(box.docs)
        out["model"] = "規則式備援（非 LLM）"
        out["note"] = out["note"] or "未設定 LLM API key：改由程式依序呼叫工具＋關鍵字規則分類。"
    out["docs"], out["trace"] = box.docs, box.trace
    if con is not None and out["raw"]:
        con.execute("INSERT OR REPLACE INTO llm_cache VALUES(?,?,?,?,?,?,?,?,?)",
                    (day, code, version, out["model"], (out["result"] or {}).get("原因分類"),
                     json.dumps(out["result"], ensure_ascii=False) if out["result"] else None,
                     out["raw"], out["prompt"], json.dumps({"docs": box.docs, "trace": box.trace, "check": out["check"]}, ensure_ascii=False)))
        con.commit()
    return out


def ai_review_picks(picks: pd.DataFrame, m=None, sig=None, con=None, day=None, version="v2") -> pd.DataFrame:
    """對 Top 5 逐檔執行 Agent，把 LLM 的原因分類回饋成分數調整。"""
    rows = []
    for _, r in picks.iterrows():
        out = explain_drop(r["代號"], r["名稱"], m, sig, version, con, day)
        res = out["result"] or {}
        cat = res.get("原因分類", "查無明確原因")
        adj = CATEGORY_ADJ.get(cat, 0)
        rows.append({"代號": r["代號"], "名稱": r["名稱"], "程式分數": r["分數"], "AI 原因分類": cat,
                     "分數調整": adj, "調整後分數": r["分數"] + adj,
                     "AI 下跌原因": res.get("下跌原因", ""), "白話買進理由": res.get("白話買進理由", ""),
                     "AI 失效條件": res.get("失效條件", ""), "模型": out["model"], "引用檢查": out.get("check", ""),
                     "工具呼叫": " → ".join(t["工具"] for t in out.get("trace", [])),
                     "來源": "；".join(f"[{i}] {d['標題'][:30]} {d['來源']}" for i, d in enumerate(out["docs"], 1))})
    return pd.DataFrame(rows)


def save_recommendations(con, d, picks: pd.DataFrame):
    """把當天的 Top 5 存進 SQLite 的 recommendations 表（每日變化與歷史紀錄用）。"""
    ds = pd.Timestamp(d).date().isoformat()
    con.execute("DELETE FROM recommendations WHERE date=?", (ds,))
    for _, r in picks.iterrows():
        con.execute("INSERT INTO recommendations VALUES(?,?,?,?,?,?,?,?,?)",
                    (ds, int(r["排名"]), r["代號"], r["名稱"], r["分數"], r["收盤價"], r["回撤"], r["RSI"], r["買進理由"]))
    con.commit()


# ---------------------------------------------------------------------------
# 問 AI：「這檔為什麼被選？」（對話式問答，只能根據程式算好的分數明細與查到的資料回答）
# ---------------------------------------------------------------------------
def score_breakdown(sig: Signals, P: Params, d, code) -> dict:
    """把某天某檔的分數拆成各項得分（跌夠深、RSI、未破底、外資、融資），讓人看得懂分數怎麼來。"""
    dd = float(sig.drawdown.at[d, code])
    total = sig.score.at[d, code]
    s_dd = 10 + 20 * min(max((dd - P.dd_min) / 0.25, 0), 1) if dd >= P.dd_min else 0.0
    parts = {"跌夠深": round(s_dd, 1),
             "RSI 從 30 以下回升": 30.0 if sig.c_rsi.at[d, code] else 0.0,
             "連續 3 日未破新低": 20.0 if sig.c_low.at[d, code] else 0.0,
             "外資賣超縮小": 10.0 if sig.c_foreign.at[d, code] else 0.0,
             "融資減少": 10.0 if sig.c_margin.at[d, code] else 0.0}
    if not pd.isna(total):
        rest = round(float(total) - sum(parts.values()), 1)
        if rest > 0:
            parts["RSI 部分回升"] = rest  # RSI 還沒回到 30，但已從低點回升 5 以上 → 15 分
    return {"總分": None if pd.isna(total) else round(float(total), 1), "門檻": P.score_threshold,
            "各項得分": parts, "回撤": f"{dd:.1%}", "RSI14": round(float(sig.rsi.at[d, code]), 1)}


ASK_SYSTEM = """你是台股研究助理，正在回答小資族對「某一檔股票為什麼被系統選中」的問題。
規則：
1. 只能根據下面「資料」回答，每句話後面用 [編號] 標註來源；資料沒有的事情就說「資料裡沒有」。
2. 數字照抄資料，不要自己計算新的數字。
3. 不要說「一定會漲」、「建議買進」這類保證或買賣建議；可以說明系統的規則與風險。
4. 用繁體中文、口語、150 字以內。"""


def ask_context(code, name, m, sig, P, d=None, con=None) -> list[dict]:
    """組合問答用的資料：[1] 分數明細、[2] 指標快照、[3] 規則與失效條件，再加上 Agent 先前查到的新聞／公告（若有快取）。"""
    d = d if d is not None else m.dates[-1]
    docs = [{"標題": "系統分數明細", "內容": json.dumps(score_breakdown(sig, P, d, code), ensure_ascii=False),
             "來源": "程式計算（compute_signals）"},
            {"標題": "程式計算指標", "內容": json.dumps(indicator_snapshot(m, sig, code, d), ensure_ascii=False),
             "來源": "證交所每日行情/三大法人/融資融券"},
            {"標題": "系統規則",
             "內容": (f"分數 ≥ {P.score_threshold} 才建議買進，每月最多 {P.picks_per_month} 檔，單一持股上限 {P.max_weight:.0%}；"
                    f"失效條件：收盤跌破近20日低點 {sig.low20.at[d, code]:.2f} 元，或 RSI 再跌回 30 以下；"
                    "沒有合格標的就買 0050。本系統是研究輔助，不是投資建議。"),
             "來源": "本系統設定（Params）"}]
    if con is not None:
        try:
            row = con.execute("SELECT result, docs FROM llm_cache WHERE code=? AND version='v2' ORDER BY date DESC LIMIT 1",
                              (code,)).fetchone()
        except sqlite3.Error:
            row = None
        if row:
            res = json.loads(row[0]) if row[0] else {}
            if res:
                docs.append({"標題": "AI Agent 先前的下跌原因判斷",
                             "內容": f"{res.get('原因分類', '')}：" + re.sub(r"\s*\[[\d,，、\s]+\]", "", str(res.get("下跌原因", ""))),
                             "來源": "llm_cache"})  # 拿掉原本的 [編號]，避免和這裡的編號混淆
            for x in json.loads(row[1]).get("docs", []):
                if x.get("標題") != "程式計算指標":
                    docs.append({"標題": x.get("標題", ""), "內容": f"{x.get('日期', '')} {x.get('內容', '')}".strip(),
                                 "來源": x.get("來源", "")})
    return docs[:12]


def rule_answer(docs: list[dict]) -> str:
    """沒有 API key 時的備援回答：直接把分數明細翻成白話（清楚標示不是 LLM）。"""
    b = json.loads(docs[0]["內容"])
    if b["總分"] is None:
        return f"這檔目前不在候選名單（回撤 {b['回撤']} 未達門檻或流動性不足）[1]。（規則式回答，非 LLM）"
    got = [f"{k} +{v:g}" for k, v in b["各項得分"].items() if v > 0]
    miss = [k for k, v in b["各項得分"].items() if v == 0]
    s = (f"總分 {b['總分']:g} 分（門檻 {b['門檻']:g}）[1]，得分來自：{'、'.join(got)}[1]。"
         + (f"沒拿到分數的項目：{'、'.join(miss)}[1]。" if miss else "")
         + "如果收盤跌破失效價或 RSI 再跌回 30 以下，就代表判斷失效[3]。")
    if len(docs) > 3 and docs[3]["標題"].startswith("AI Agent"):
        s += f"AI Agent 先前對下跌原因的判斷是「{docs[3]['內容']}」[4]。"
    return s + "（規則式回答，非 LLM）"


def ask_about_stock(question: str, docs: list[dict], history: list[dict] | None = None) -> dict:
    """
    問答主流程：把資料編號後連同問題送給 LLM；檢查回答裡的 [編號] 是否存在。
    history：先前的對話 [{"role": "user"/"assistant", "text": ...}]，讓使用者可以追問。
    沒有 API key 或呼叫失敗 → 改用 rule_answer。
    """
    ctx = "\n".join(f"[{i}] {d['標題']}：{d['內容']}（來源：{d['來源']}）" for i, d in enumerate(docs, 1))
    prov = llm_available()
    out = {"answer": "", "model": "規則式備援（非 LLM）", "check": "", "note": ""}
    if prov:
        try:
            first = f"資料：\n{ctx}\n\n問題：{question}" if not history else question
            if prov == "gemini":
                contents = []
                if history:
                    contents.append({"role": "user", "parts": [{"text": f"資料：\n{ctx}"}]})
                    contents.append({"role": "model", "parts": [{"text": "好的，我只會根據這些資料回答。"}]})
                    contents += [{"role": "user" if h["role"] == "user" else "model", "parts": [{"text": h["text"]}]}
                                 for h in history]
                contents.append({"role": "user", "parts": [{"text": first}]})
                state: dict = {}
                js = _gemini_generate({"systemInstruction": {"parts": [{"text": ASK_SYSTEM}]}, "contents": contents,
                                       "generationConfig": {"temperature": 0.2}}, state)
                out["answer"] = "".join(p.get("text", "") for p in js["candidates"][0]["content"]["parts"])
                out["model"] = state.get("model", llm_model_name())
            else:
                msgs = ([{"role": "user", "content": f"資料：\n{ctx}"},
                         {"role": "assistant", "content": "好的，我只會根據這些資料回答。"}] if history else [])
                msgs += [{"role": h["role"], "content": h["text"]} for h in (history or [])]
                msgs.append({"role": "user", "content": first})
                r = _post_llm("https://api.anthropic.com/v1/messages", headers={
                    "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                    "content-type": "application/json"},
                    json={"model": llm_model_name(), "max_tokens": 600, "system": ASK_SYSTEM, "messages": msgs})
                out["answer"] = "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text")
                out["model"] = llm_model_name()
        except Exception as e:  # noqa: BLE001
            out["note"] = f"LLM 呼叫失敗：{e}"
            out["answer"] = ""
    if not out["answer"]:
        out["answer"], out["model"] = rule_answer(docs), "規則式備援（非 LLM）"
    cites = set(_cites(out["answer"]))
    bad = sorted(c for c in cites if c < 1 or c > len(docs))
    out["check"] = (f"⚠️ 引用了不存在的資料 {bad}，這部分不可信" if bad else
                    "✅ 引用檢查通過" if cites else "⚠️ 回答沒有標註來源")
    return out
