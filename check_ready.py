"""
部署前自我檢查：在專案資料夾執行  python check_ready.py
（加上 --llm 會真的呼叫一次 LLM 確認 API key 可用；加上 --net 會測試證交所連線）

會檢查：Python 與套件版本、必要檔案、資料庫資料日期、.gitignore、程式裡有沒有不小心貼了 API key、
自動化測試。全部 ✅ 就可以上傳 GitHub 部署。
"""
import importlib
import os
import re
import sqlite3
import subprocess
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
OK, WARN, BAD = "✅", "⚠️ ", "❌"
problems = 0


def say(mark, msg):
    """印出一行檢查結果；❌ 會累計成「需要處理」的數量。"""
    global problems
    if mark == BAD:
        problems += 1
    print(f"{mark} {msg}")


def main():
    print("=== 小資族存股 AI Agent：部署前檢查 ===\n")

    # 1. Python 與套件
    v = sys.version_info
    say(OK if (3, 10) <= v[:2] <= (3, 13) else WARN, f"Python {v.major}.{v.minor}（Streamlit Cloud 建議選 3.12）")
    for pkg in ("streamlit", "pandas", "numpy", "plotly", "requests"):
        try:
            mod = importlib.import_module(pkg)
            say(OK, f"{pkg} {getattr(mod, '__version__', '')}")
        except ImportError:
            say(BAD, f"沒有安裝 {pkg} → 執行 pip install -r requirements.txt")

    # 2. 必要檔案（點開頭的資料夾最容易在網頁上傳時漏掉）
    need = ["app.py", "agent_core.py", "daily_update.py", "requirements.txt", "data/stock_agent.db",
            ".streamlit/config.toml", ".github/workflows/daily.yml", "tests/test_core.py"]
    for f in need:
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            say(OK, f"{f}")
        else:
            say(BAD, f"缺少 {f}" + ("（用網頁上傳時點開頭的資料夾常被漏掉，見部署教學第二節）" if f.startswith(".") else ""))

    # 3. 資料庫
    db = os.path.join(HERE, "data", "stock_agent.db")
    if os.path.exists(db):
        size = os.path.getsize(db) / 1e6
        say(OK if size < 25 else BAD, f"資料庫 {size:.1f} MB" + ("" if size < 25 else "（GitHub 網頁上傳上限 25 MB）"))
        con = sqlite3.connect(db)
        last, n = con.execute("SELECT MAX(date), COUNT(DISTINCT date) FROM prices").fetchone()
        lag = (date.today() - date.fromisoformat(last)).days if last else 999
        say(OK if lag <= 4 else WARN, f"資料到 {last}（共 {n} 個交易日，距今 {lag} 天）"
            + ("" if lag <= 4 else " → 部署後 GitHub Actions 會自動補抓，或在網頁側欄按更新"))
        try:
            k = con.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
            say(OK, f"資料庫裡有 {k} 筆 AI 結果快取（沒設 key 也能展示）")
        except sqlite3.Error:
            say(WARN, "資料庫裡沒有 AI 結果快取")
        con.close()

    # 4. .gitignore：secrets 不能上傳，但資料庫一定要上傳
    gi = open(os.path.join(HERE, ".gitignore"), encoding="utf-8").read() if os.path.exists(
        os.path.join(HERE, ".gitignore")) else ""
    say(OK if "secrets.toml" in gi else BAD, ".gitignore 有排除 .streamlit/secrets.toml")
    say(OK if "stock_agent.db" not in gi else BAD, ".gitignore 沒有排除資料庫（網頁要讀它）")

    # 5. 有沒有把 API key 寫進檔案（key 只能放 Streamlit Secrets / Colab 密鑰 / GitHub Secrets）
    pat = re.compile(r"(AIza[0-9A-Za-z_\-]{30,}|AQ\.[0-9A-Za-z_\-]{30,}|sk-ant-[0-9A-Za-z_\-]{20,})")
    leaked = []
    for root, dirs, files in os.walk(HERE):
        dirs[:] = [d for d in dirs if d not in (".git", "venv", "__pycache__", "data")]
        for f in files:
            if f.endswith((".py", ".md", ".ipynb", ".toml", ".yml", ".txt", ".bat")) and f != "secrets.toml":
                txt = open(os.path.join(root, f), encoding="utf-8", errors="ignore").read()
                if pat.search(txt):
                    leaked.append(os.path.relpath(os.path.join(root, f), HERE))
    say(BAD if leaked else OK, f"檔案裡發現疑似 API key：{leaked} → 刪掉後再上傳" if leaked else "檔案裡沒有 API key")

    # 6. API key（本機測試用；雲端請設在 Streamlit Secrets）
    sec = os.path.join(HERE, ".streamlit", "secrets.toml")
    has_env = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))
    if has_env or os.path.exists(sec):
        say(OK, "找到 API key 設定（環境變數或 .streamlit/secrets.toml）")
    else:
        say(WARN, "本機沒有 API key：網頁會用規則式備援。部署時記得在 Streamlit Secrets 填 GEMINI_API_KEY")

    if "--llm" in sys.argv and has_env:
        sys.path.insert(0, HERE)
        import agent_core as ac
        try:
            st = {}
            out = ac.call_llm("用一句話說：連線成功", "你是助理。", st)
            say(OK, f"LLM 呼叫成功（{st.get('model', ac.llm_model_name())}）：{out.strip()[:40]}")
        except Exception as e:  # noqa: BLE001
            say(BAD, f"LLM 呼叫失敗：{e}")

    if "--net" in sys.argv:
        import requests
        try:
            r = requests.get("https://openapi.twse.com.tw/v1/announcement/punish", timeout=15)
            say(OK if r.ok else WARN, f"證交所 OpenAPI 連線 HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001
            say(WARN, f"證交所連線失敗：{e}（網頁仍可用資料庫快取）")

    # 7. 自動化測試
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                           cwd=HERE, capture_output=True, text=True, timeout=300)
        last_line = (r.stdout.strip().splitlines() or ["(沒有輸出)"])[-1]
        say(OK if r.returncode == 0 else BAD, f"自動化測試：{last_line}")
    except FileNotFoundError:
        say(WARN, "沒有安裝 pytest：pip install pytest")

    print("\n" + ("全部通過，可以部署 🎉" if problems == 0 else f"有 {problems} 個 ❌ 需要處理"))
    return problems


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
