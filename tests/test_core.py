"""
自動化測試（不需要網路）：python -m pytest -q
用人工造的股價資料檢查：解析、指標、選股、零股配置、回測不偷看未來、AI 備援。
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent_core as ac  # noqa: E402


# ---------------------------------------------------------------- 假資料
def make_market(n=200, seed=1, crash_code="1111", jump_code="3333"):
    """0050 + 4 檔股票：一檔平穩上漲、一檔先漲後跌 35% 再止跌、一檔有減資跳空、一檔隨機。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n)
    close = pd.DataFrame(index=idx)
    close["0050"] = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, n))
    close["2222"] = np.linspace(50, 80, n)
    path = np.r_[np.linspace(100, 140, 100), np.linspace(140, 88, 60), np.linspace(88, 92, n - 160)]
    close[crash_code] = path
    j = np.linspace(30, 33, n)
    j[150:] *= 0.4  # 減資造成的假跌
    close[jump_code] = j
    close["4444"] = 60 * np.cumprod(1 + rng.normal(0, 0.02, n))
    high, low, opn = close * 1.01, close * 0.99, close.shift(1).fillna(close)
    value = pd.DataFrame(1e8, index=idx, columns=close.columns)
    foreign = pd.DataFrame(rng.normal(0, 1000, close.shape), index=idx, columns=close.columns)
    margin = pd.DataFrame(1000.0, index=idx, columns=close.columns)
    names = {c: f"股{c}" for c in close.columns}
    return ac.Market(opn, high, low, close, value, foreign, margin, names)


@pytest.fixture
def mkt():
    return make_market()


P = ac.Params()


# ---------------------------------------------------------------- 證交所 JSON 解析
def test_parse_new_and_old_twse_formats():
    new = {"stat": "OK", "tables": [{"fields": ["指數", "收盤"], "data": [["x", "1"]]},
                                    {"fields": ["證券代號", "證券名稱", "收盤價"], "data": [["2330", "台積電", "1,000.5"]]}]}
    old = {"stat": "OK", "fields9": ["證券代號", "證券名稱", "收盤價"], "data9": [["2330", "台積電", "--"]]}
    f, d = ac._find_table(new, ["證券代號", "收盤價"])
    assert ac._num(d[0][ac._col(f, "收盤價")]) == 1000.5
    f, d = ac._find_table(old, ["證券代號", "收盤價"])
    assert np.isnan(ac._num(d[0][ac._col(f, "收盤價")]))


def test_margin_first_balance_column_is_margin():
    fields = ["代號", "名稱", "買進", "賣出", "現金償還", "前日餘額", "今日餘額", "限額", "買進", "賣出", "現券償還", "前日餘額", "今日餘額"]
    assert ac._col(fields, "今日餘額", 0) == 6
    assert ac._col(fields, "今日餘額", 1) == 12


# ---------------------------------------------------------------- 指標
def test_rsi_bounds():
    up = pd.DataFrame({"a": np.arange(1, 60, dtype=float)})
    assert ac.rsi(up)["a"].iloc[-1] == pytest.approx(100, abs=1e-6) or np.isnan(ac.rsi(up)["a"].iloc[-1])
    rnd = pd.DataFrame({"a": 50 + np.random.default_rng(0).normal(0, 1, 200).cumsum()})
    r = ac.rsi(rnd)["a"].dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_drawdown_and_eligibility(mkt):
    sig = ac.compute_signals(mkt, P)
    d = mkt.dates[170]
    assert sig.drawdown.at[d, "1111"] >= 0.25           # 140 → 88 跌超過 25%
    assert bool(sig.eligible.at[d, "1111"])
    assert not bool(sig.eligible.at[d, "2222"])          # 一路上漲不會入選
    assert not sig.eligible["0050"].any()                # 0050 不是候選股


def test_jump_filter_excludes_capital_reduction(mkt):
    sig = ac.compute_signals(mkt, P)
    # 減資後回撤看起來有 60%，但 60 日內不列入候選
    assert sig.drawdown.at[mkt.dates[155], "3333"] > 0.5
    assert not sig.eligible.loc[mkt.dates[150]:mkt.dates[195], "3333"].any()


def test_top_picks_columns_even_when_empty(mkt):
    sig = ac.compute_signals(mkt, P)
    empty = ac.top_picks(mkt, sig, mkt.dates[30], 5)  # 前 60 天沒有 60 日高點 → 空的
    assert list(empty.columns) == ac.PICK_COLS and empty.empty


# ---------------------------------------------------------------- 零股與資金配置
def test_odd_lot_never_exceeds_budget():
    for budget in (100, 999, 3000, 5000):
        for px in (12.3, 88.8, 1050):
            sh = ac.odd_lot_shares(budget, px, P)
            assert sh * px + ac.buy_fee(sh * px, P) <= budget
            assert (sh + 1) * px + ac.buy_fee((sh + 1) * px, P) > budget


def _picks(score=80, px=50.0, code="1111"):
    return pd.DataFrame([dict(排名=1, 代號=code, 名稱="測試", 分數=score, 收盤價=px, 回撤=.3, RSI=35,
                              買進理由="", 失效條件="", 資料來源="")])


def test_allocate_no_picks_goes_to_0050():
    a = ac.allocate(pd.DataFrame(columns=ac.PICK_COLS), 5000, 0, {}, 100.0, P)
    assert list(a["代號"]) == ["0050"] and a["預估金額"].sum() <= 5000


def test_allocate_below_threshold_goes_to_0050():
    a = ac.allocate(_picks(score=10), 5000, 0, {}, 100.0, P)
    assert list(a["代號"]) == ["0050"]


def test_allocate_cap_blocks_overweight_stock():
    a = ac.allocate(_picks(), 5000, 0, {"1111": 50000.0}, 100.0, P)
    assert a.set_index("代號").at["1111", "建議股數"] == 0
    assert "上限" in a.set_index("代號").at["1111", "說明"]


def test_allocate_crash_invests_half():
    a = ac.allocate(_picks(), 5000, 0, {}, 100.0, P, crash=True)
    assert a["預估金額"].sum() <= 2500 + 1
    assert a.attrs["remaining_cash"] >= 2499


def test_allocate_price_above_budget():
    a = ac.allocate(_picks(px=9000.0), 3000, 0, {}, 100.0, P)
    row = a.set_index("代號").loc["1111"]
    assert row["建議股數"] == 0 and "買不到" in row["說明"]
    assert "0050" in set(a["代號"])


# ---------------------------------------------------------------- 回測
def test_xirr_simple():
    from datetime import datetime
    assert ac.xirr([(datetime(2025, 1, 1), -100), (datetime(2026, 1, 1), 110)]) == pytest.approx(0.10, abs=1e-3)


def test_dca_invests_every_month(mkt):
    sig = ac.compute_signals(mkt, P)
    r = ac.run_backtest(mkt, sig, P, 5000, "dca")
    months = len(r["buys"])
    assert r["total_in"] == 5000 * months
    assert set(r["buys"]["代號"]) == {"0050"}


def test_no_lookahead(mkt):
    """把 T 日之後的股價改得很誇張，T 日之前的買進決策不能改變。"""
    P0 = ac.Params(score_threshold=0)  # 門檻 0 → 一定會買到個股
    sig = ac.compute_signals(mkt, P0)
    r1 = ac.run_backtest(mkt, sig, P0, 5000, "strategy")
    T = mkt.dates[190]
    assert (r1["buys"]["代號"] != "0050").any()
    m2 = make_market()
    for df in (m2.close, m2.open, m2.high, m2.low):
        df.loc[T:, :] *= 3
    sig2 = ac.compute_signals(m2, P0)
    r2 = ac.run_backtest(m2, sig2, P0, 5000, "strategy")
    b1 = r1["buys"][r1["buys"]["買進日"] <= T].reset_index(drop=True)
    b2 = r2["buys"][r2["buys"]["買進日"] <= T].reset_index(drop=True)
    pd.testing.assert_frame_equal(b1[["買進日", "代號", "股數"]], b2[["買進日", "代號", "股數"]])


def test_stop_loss_sells_and_moves_to_0050(mkt):
    sig = ac.compute_signals(mkt, P)
    r = ac.run_backtest(mkt, sig, ac.Params(score_threshold=0), 5000, "strategy", stop_loss=True)
    if len(r["sells"]):
        assert (r["sells"]["原因"] == "跌破失效價（停損）").all()
    assert r["final"] > 0


def test_robustness_runs(mkt):
    sig = ac.compute_signals(mkt, P)
    rb = ac.robustness(mkt, sig, ac.Params(score_threshold=0), 5000, n_random=5)
    assert 0 <= rb["dist"]["本系統贏過幾 % 的隨機組合"] <= 1
    assert len(rb["halves"]) == 2


# ---------------------------------------------------------------- AI Agent 備援
def test_parse_json_from_fenced_text():
    assert ac._parse_json('好的：\n```json\n{"原因分類": "暫時性"}\n```')["原因分類"] == "暫時性"
    assert ac._parse_json("沒有 JSON") is None


def test_rule_classify():
    assert ac.rule_classify([{"標題": "公司公告減資並認列減損"}])["原因分類"] == "基本面惡化"
    assert ac.rule_classify([{"標題": "除息交易日"}])["原因分類"] == "暫時性"
    assert ac.rule_classify([])["原因分類"] == "查無明確原因"


def test_agent_fallback_without_key(mkt, monkeypatch):
    for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ac, "tool_announcements", lambda code, limit=8: [{"日期": "1", "標題": "營收衰退", "內容": "", "來源": "MOPS"}])
    monkeypatch.setattr(ac, "tool_news_query", lambda q, limit=6: [])
    sig = ac.compute_signals(mkt, P)
    out = ac.explain_drop("1111", "測試", mkt, sig, "v2", None, mkt.dates[-1])
    assert out["model"].startswith("規則式備援")
    assert out["result"]["原因分類"] == "基本面惡化"
    assert [t["工具"] for t in out["trace"]] == ["get_indicators", "get_announcements", "search_news"]


def test_agent_llm_error_falls_back(mkt, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(ac, "tool_announcements", lambda code, limit=8: [])
    monkeypatch.setattr(ac, "tool_news_query", lambda q, limit=6: [])

    def boom(*a, **k):
        raise ConnectionError("network down")
    monkeypatch.setattr(ac.requests, "post", boom)
    sig = ac.compute_signals(mkt, P)
    out = ac.explain_drop("1111", "測試", mkt, sig, "v2", None, mkt.dates[-1])
    assert "失敗" in out["note"] and out["result"]["原因分類"] == "查無明確原因"


def test_validate_rejects_fake_citations():
    res, chk = ac.validate_result({"原因分類": "基本面惡化", "下跌原因": "營收大減 [5]", "引用": [5]}, n_docs=3)
    assert res["原因分類"] == "查無明確原因" and "不存在" in chk
    res, chk = ac.validate_result({"原因分類": "暫時性", "下跌原因": "大盤回檔 [2]", "引用": [2]}, n_docs=3)
    assert res["原因分類"] == "暫時性" and chk.startswith("✅")
    res, chk = ac.validate_result({"原因分類": "大利多", "下跌原因": "x", "引用": []}, n_docs=3)
    assert res["原因分類"] == "查無明確原因"


def test_agent_gemini_tool_loop(mkt, monkeypatch):
    """模擬 Gemini：第 1 輪要求呼叫工具 → 第 2 輪輸出 JSON；檢查工具真的被執行、引用編號正確、id 有對應回去。"""
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(ac, "tool_announcements",
                        lambda code, limit=8: [{"日期": "1", "標題": "除息交易日", "內容": "", "來源": "MOPS"}])
    monkeypatch.setattr(ac, "tool_news_query", lambda q, limit=6: [])
    sent = []

    class R:
        status_code = 200

        def __init__(self, js):
            self._js = js

        def json(self):
            return self._js

        def raise_for_status(self):
            pass

    def fake_post(url, timeout=None, headers=None, json=None):
        sent.append(json)
        if len(sent) == 1:
            parts = [{"functionCall": {"id": "c1", "name": "get_indicators", "args": {"code": "1111"}}},
                     {"functionCall": {"id": "c2", "name": "get_announcements", "args": {"code": "1111"}}}]
        else:
            parts = [{"text": '{"原因分類":"暫時性","下跌原因":"除息造成股價調整 [2]","白話買進理由":"x","失效條件":"y","引用":[2]}'}]
        return R({"candidates": [{"content": {"role": "model", "parts": parts}}]})
    monkeypatch.setattr(ac.requests, "post", fake_post)
    sig = ac.compute_signals(mkt, P)
    out = ac.explain_drop("1111", "測試", mkt, sig, "v2", None, mkt.dates[-1])
    assert out["result"]["原因分類"] == "暫時性" and out["check"].startswith("✅")
    assert [t["工具"] for t in out["trace"]] == ["get_indicators", "get_announcements"]
    responses = sent[1]["contents"][2]["parts"]  # 第 3 則訊息 = 回傳給模型的工具結果
    assert [p["functionResponse"]["id"] for p in responses] == ["c1", "c2"]


def test_validate_requires_news_evidence():
    """只引用程式指標 [1]、沒有任何新聞或公告佐證 → 降級為查無明確原因。"""
    res, chk = ac.validate_result({"原因分類": "暫時性", "下跌原因": "回撤 27% [1]", "引用": [1]}, n_docs=3, evidence={2, 3})
    assert res["原因分類"] == "查無明確原因" and "佐證" in chk
    res, chk = ac.validate_result({"原因分類": "暫時性", "下跌原因": "除息 [2]", "引用": [1, 2]}, n_docs=3, evidence={2, 3})
    assert res["原因分類"] == "暫時性"


def test_market_filter_sends_all_to_0050():
    """大盤濾網開啟且大盤偏空：不買個股，全部改買 0050；濾網關閉時照常買個股。"""
    picks = pd.DataFrame([{"排名": 1, "代號": "1111", "名稱": "甲", "分數": 80.0, "收盤價": 50.0}])
    Pf = ac.Params(market_filter=True)
    a = ac.allocate(picks, 5000, 0, {}, 100.0, Pf, crash=False, weak=True)
    assert list(a["代號"]) == ["0050"] and "大盤偏空" in a["說明"].iloc[0]
    a = ac.allocate(picks, 5000, 0, {}, 100.0, ac.Params(), crash=False, weak=True)
    assert "1111" in list(a["代號"])


def test_ask_rule_answer_and_citations(mkt, monkeypatch):
    """問 AI：沒有 key 時用分數明細回答（標示非 LLM）；[1, 2] 這種多編號引用也要能檢查。"""
    for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    sig = ac.compute_signals(mkt, P)
    d = mkt.dates[-1]
    code = sig.score.loc[d].dropna().index[0] if sig.score.loc[d].notna().any() else "1111"
    docs = ac.ask_context(code, "測試", mkt, sig, P, d)
    out = ac.ask_about_stock("為什麼被選？", docs)
    assert "非 LLM" in out["answer"] and out["check"].startswith("✅")
    assert ac._cites("原因 [1, 2]，另見 [3]") == [1, 2, 3]
