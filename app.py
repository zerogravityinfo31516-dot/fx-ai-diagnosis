import io
import json
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from bs4 import BeautifulSoup

# OpenAIライブラリの読み込み（未インストール・未設定でも動作するよう保護）
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

# ==========================================
# ページ基本設定
# ==========================================
st.set_page_config(
    page_title="FXトレード「負け癖」特定AI診断",
    page_icon="📉",
    layout="wide",
)

# ==========================================
# Secrets / 環境変数の取得
# ==========================================
def get_secret(key: str, default: str = "") -> str:
    try:
        return st.secrets.get(key, os.environ.get(key, default))
    except Exception:
        return os.environ.get(key, default)


OPENAI_API_KEY = get_secret("OPENAI_API_KEY", "")
VALID_ACCESS_CODE = get_secret("ACCESS_CODE", "FX2026")

# ==========================================
# デモデータ生成（1クリック体験用）
# ==========================================
def generate_demo_data() -> pd.DataFrame:
    """22時〜23時のUSDJPYリベンジトレードで資金を溶かす典型的な負けパターンを生成"""
    rng = np.random.default_rng(42)
    records = []
    base_time = datetime(2026, 10, 1, 9, 0)
    pairs = ["USDJPY", "EURUSD", "GBPJPY", "XAUUSD"]

    for i in range(110):
        day_offset = int(rng.integers(0, 45))
        hour = int(rng.choice([8, 9, 10, 14, 15, 16, 20, 21, 22, 23], p=[0.06, 0.08, 0.06, 0.08, 0.08, 0.08, 0.12, 0.14, 0.20, 0.10]))
        minute = int(rng.integers(0, 59))
        close_dt = base_time + timedelta(days=day_offset, hours=hour - 9, minutes=minute)
        if close_dt.weekday() >= 5:
            close_dt -= timedelta(days=2)

        symbol = str(rng.choice(pairs, p=[0.45, 0.20, 0.20, 0.15]))
        side = str(rng.choice(["buy", "sell"]))
        lots = float(rng.choice([0.1, 0.2, 0.3]))

        if hour in [22, 23] and symbol == "USDJPY":
            win = rng.random() < 0.32
            profit = rng.uniform(2500, 6000) if win else -rng.uniform(8000, 18000)
        else:
            win = rng.random() < 0.56
            profit = rng.uniform(3000, 9500) if win else -rng.uniform(3500, 8500)

        records.append({
            "close_time": close_dt,
            "symbol": symbol,
            "side": side,
            "lots": lots,
            "profit": round(profit, 0),
        })

        if profit < -7000 and rng.random() < 0.55:
            revenge_dt = close_dt + timedelta(minutes=int(rng.integers(3, 14)))
            revenge_lots = round(lots * float(rng.choice([1.5, 2.0])), 2)
            revenge_profit = -round(float(rng.uniform(9000, 24000)), 0) if rng.random() < 0.78 else round(float(rng.uniform(4000, 8000)), 0)
            records.append({
                "close_time": revenge_dt,
                "symbol": symbol,
                "side": "sell" if side == "buy" else "buy",
                "lots": revenge_lots,
                "profit": revenge_profit,
            })

    df = pd.DataFrame(records).sort_values("close_time").reset_index(drop=True)
    return df


# ==========================================
# MT4 / MT5 / CSV ファイルパーサー
# ==========================================
def decode_bytes(raw_bytes: bytes) -> str:
    for enc in ["utf-8", "cp932", "utf-16", "latin1"]:
        try:
            return raw_bytes.decode(enc)
        except Exception:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def clean_numeric(val) -> float:
    if pd.isna(val):
        return 0.0
    s = re.sub(r"[^\d.\-+]", "", str(val).replace(" ", ""))
    try:
        return float(s)
    except ValueError:
        return 0.0


def parse_mt4_html(raw_bytes: bytes) -> pd.DataFrame:
    html_text = decode_bytes(raw_bytes)
    soup = BeautifulSoup(html_text, "lxml")
    rows = []

    for tr in soup.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        if len(cells) < 10:
            continue
        side = cells[2].lower() if len(cells) > 2 else ""
        if side not in ["buy", "sell"]:
            continue

        try:
            lots = clean_numeric(cells[3])
            symbol = re.sub(r"[^A-Za-z0-9#._-]", "", cells[4]).upper()
            close_time = pd.to_datetime(cells[8], errors="coerce")
            profit = clean_numeric(cells[-1])
            if len(cells) >= 14:
                commission = clean_numeric(cells[-4])
                swap = clean_numeric(cells[-2])
                profit = profit + commission + swap

            if pd.notna(close_time) and symbol:
                rows.append({
                    "close_time": close_time,
                    "symbol": symbol,
                    "side": side,
                    "lots": lots,
                    "profit": profit,
                })
        except Exception:
            continue

    return pd.DataFrame(rows)


def parse_mt5_excel(raw_bytes: bytes) -> pd.DataFrame:
    df_raw = pd.read_excel(io.BytesIO(raw_bytes), header=None)
    rows = []

    for _, row in df_raw.iterrows():
        vals = [str(v).strip() if pd.notna(v) else "" for v in row.tolist()]
        lower_vals = [v.lower() for v in vals]
        if "buy" not in lower_vals and "sell" not in lower_vals:
            continue

        side_idx = next((i for i, v in enumerate(lower_vals) if v in ["buy", "sell"]), None)
        if side_idx is None:
            continue

        side = lower_vals[side_idx]
        dt_candidates = [pd.to_datetime(v, errors="coerce") for v in vals if re.match(r"^\d{4}[./-]\d{2}[./-]\d{2}", v)]
        valid_dts = [d for d in dt_candidates if pd.notna(d)]
        if not valid_dts:
            continue
        close_time = valid_dts[-1]

        symbol = ""
        for v in vals[: side_idx + 2]:
            if re.match(r"^[A-Za-z]{6,10}[A-Za-z0-9._-]*$", v) and v.lower() not in ["buy", "sell"]:
                symbol = v.upper()
                break

        nums = [clean_numeric(v) for v in vals[side_idx + 1 :] if re.match(r"^[\-+]?\d[\d\s,.]*$", v)]
        if len(nums) >= 2 and symbol:
            lots = abs(nums[0])
            profit = nums[-1]
            rows.append({
                "close_time": close_time,
                "symbol": symbol,
                "side": side,
                "lots": lots,
                "profit": profit,
            })

    return pd.DataFrame(rows)


def parse_csv(raw_bytes: bytes) -> pd.DataFrame:
    text = decode_bytes(raw_bytes)
    sep = "\t" if "\t" in text.splitlines()[0] else ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    col_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if any(k in cl for k in ["close", "決済", "time", "日時"]):
            if "open" not in cl and "新規" not in cl:
                col_map["close_time"] = c
        elif any(k in cl for k in ["symbol", "item", "通貨", "銘柄"]):
            col_map["symbol"] = c
        elif any(k in cl for k in ["type", "side", "売買"]):
            col_map["side"] = c
        elif any(k in cl for k in ["size", "lot", "volume", "数量", "ロット"]):
            col_map["lots"] = c
        elif any(k in cl for k in ["profit", "損益", "pnl"]):
            col_map["profit"] = c

    if not {"close_time", "symbol", "profit"}.issubset(col_map.keys()):
        return pd.DataFrame()

    out = pd.DataFrame()
    out["close_time"] = pd.to_datetime(df[col_map["close_time"]], errors="coerce")
    out["symbol"] = df[col_map["symbol"]].astype(str).str.upper().str.strip()
    out["side"] = df[col_map["side"]].astype(str).str.lower().str.strip() if "side" in col_map else "buy"
    out["lots"] = df[col_map["lots"]].apply(clean_numeric) if "lots" in col_map else 0.1
    out["profit"] = df[col_map["profit"]].apply(clean_numeric)
    out = out[out["side"].isin(["buy", "sell"])].dropna(subset=["close_time"])
    return out


def load_trade_file(uploaded_file) -> pd.DataFrame:
    raw = uploaded_file.getvalue()
    name = uploaded_file.name.lower()
    if name.endswith((".htm", ".html")):
        df = parse_mt4_html(raw)
    elif name.endswith(".xlsx"):
        df = parse_mt5_excel(raw)
    else:
        df = parse_csv(raw)

    if df.empty:
        return df

    df = df.sort_values("close_time").reset_index(drop=True)
    return df


# ==========================================
# Python統計集計＆負けパターン検知エンジン
# ==========================================
def analyze_trades(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["hour"] = df["close_time"].dt.hour
    weekday_names = ["月", "火", "水", "木", "金", "土", "日"]
    df["weekday_num"] = df["close_time"].dt.weekday
    df["weekday"] = df["weekday_num"].map(lambda x: weekday_names[x])
    df["is_win"] = df["profit"] > 0
    df["cum_profit"] = df["profit"].cumsum()

    total_trades = len(df)
    wins = df[df["profit"] > 0]
    losses = df[df["profit"] < 0]

    win_rate = round(len(wins) / total_trades * 100, 1) if total_trades > 0 else 0.0
    gross_profit = float(wins["profit"].sum())
    gross_loss = abs(float(losses["profit"].sum()))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else 99.9
    net_profit = float(df["profit"].sum())

    avg_win = float(wins["profit"].mean()) if len(wins) > 0 else 0.0
    avg_loss = abs(float(losses["profit"].mean())) if len(losses) > 0 else 0.0
    rr_ratio = round(avg_win / avg_loss, 2) if avg_loss > 0 else 0.0

    pair_hour = (
        df.groupby(["hour", "symbol"], as_index=False)
        .agg(trades=("profit", "count"), net_pnl=("profit", "sum"), win_rate=("is_win", "mean"))
        .sort_values("net_pnl")
    )
    worst_slot = pair_hour.iloc[0].to_dict() if not pair_hour.empty else None
    worst_loss_share = 0.0
    if worst_slot and worst_slot["net_pnl"] < 0 and gross_loss > 0:
        worst_loss_share = round(abs(worst_slot["net_pnl"]) / gross_loss * 100, 1)

    revenge_list = []
    for i in range(1, len(df)):
        prev = df.iloc[i - 1]
        curr = df.iloc[i]
        diff_min = (curr["close_time"] - prev["close_time"]).total_seconds() / 60.0
        if prev["profit"] < 0 and 0 <= diff_min <= 15 and curr["lots"] >= prev["lots"] * 1.3:
            revenge_list.append({
                "決済時刻": curr["close_time"].strftime("%Y-%m-%d %H:%M"),
                "通貨ペア": curr["symbol"],
                "前回損失": int(prev["profit"]),
                "ロット変化": f"{prev['lots']} → {curr['lots']}",
                "結果損益": int(curr["profit"]),
            })

    revenge_df = pd.DataFrame(revenge_list)
    revenge_total_pnl = int(revenge_df["結果損益"].sum()) if not revenge_df.empty else 0

    by_symbol = (
        df.groupby("symbol", as_index=False)
        .agg(取引数=("profit", "count"), 勝率=("is_win", lambda s: round(s.mean() * 100, 1)), 純損益=("profit", "sum"))
        .sort_values("純損益")
    )

    ai_summary_payload = {
        "total_trades": total_trades,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "net_profit": round(net_profit, 0),
        "avg_win": round(avg_win, 0),
        "avg_loss": round(avg_loss, 0),
        "risk_reward_ratio": rr_ratio,
        "worst_hour_symbol": {
            "hour": int(worst_slot["hour"]) if worst_slot else None,
            "symbol": worst_slot["symbol"] if worst_slot else None,
            "net_pnl": round(worst_slot["net_pnl"], 0) if worst_slot else 0,
            "loss_share_pct": worst_loss_share,
        },
        "revenge_trades": {
            "count": len(revenge_list),
            "total_pnl": revenge_total_pnl,
        },
        "symbol_breakdown": by_symbol.to_dict(orient="records"),
    }

    return {
        "df": df,
        "total_trades": total_trades,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "net_profit": net_profit,
        "rr_ratio": rr_ratio,
        "worst_slot": worst_slot,
        "worst_loss_share": worst_loss_share,
        "revenge_df": revenge_df,
        "revenge_total_pnl": revenge_total_pnl,
        "by_symbol": by_symbol,
        "ai_payload": ai_summary_payload,
    }


# ==========================================
# AIコーチングレポート生成
# ==========================================
def generate_ai_coaching(ai_payload: dict) -> str:
    prompt = f"""
あなたはプロのFXトレードリスク管理コーチです。
以下の正確な統計JSONデータに基づき、このトレーダーの「資金を溶かしている致命的な悪癖」を辛口かつ論理的に指摘し、明日から即実行できる改善プランを作成してください。

【統計データ】
{json.dumps(ai_payload, ensure_ascii=False, indent=2)}

【出力フォーマット（Markdown）】
### 1. 最も致命的な負け癖の特定
（数値と時間帯・通貨ペア・リベンジトレード回数を引用して具体的に指摘）

### 2. 明日から絶対に守るべき「禁止ルール3選」
- **ルール1：** ...
- **ルール2：** ...
- **ルール3：** ...

### 3. ルール遵守時の理論上の損益改善インパクト
（ワースト時間帯とリベンジトレードを止めた場合、純損益がいくら改善するかを概算して提示）
"""

    if OPENAI_API_KEY and OPENAI_API_KEY.startswith("sk-") and OpenAI is not None:
        try:
            client = OpenAI(api_key=OPENAI_API_KEY)
            res = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "あなたは数値根拠に基づいて指導する厳格なFXリスク管理コーチです。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
            )
            return res.choices[0].message.content
        except Exception as e:
            st.warning(f"AI API接続時にエラーが発生したため、ルールベース診断を表示します: {e}")

    ws = ai_payload["worst_hour_symbol"]
    rev = ai_payload["revenge_trades"]
    improved_pnl = ai_payload["net_profit"] - min(0, ws["net_pnl"]) - min(0, rev["total_pnl"])

    return f"""### 1. 最も致命的な負け癖の特定
あなたの履歴データ（全{ai_payload['total_trades']}回）を分析した結果、最大の資金流出源は**「{ws['hour']}時台の {ws['symbol']}」**です。この時間帯だけで **{ws['net_pnl']:,.0f}** の損失を出しており、総損失の **{ws['loss_share_pct']}%** を占めています。
さらに、損切り直後15分以内にロットを1.3倍以上に引き上げる**リベンジトレードが {rev['count']}回** 検知されており、感情的な追撃によって **{rev['total_pnl']:,.0f}** を失っています。

### 2. 明日から絶対に守るべき「禁止ルール3選」
- **ルール1（時間帯制限）：** {ws['hour']}時台は {ws['symbol']} の新規エントリーを完全禁止にする（PC・スマホのチャートを閉じる）。
- **ルール2（クールダウン義務）：** 損切りが確定したら、最低30分間はチャートから離れ、次のエントリーを禁止する。
- **ルール3（ロット固定化）：** 連敗中であってもロット数を引き上げず、1トレードの許容損失額を資金の2%以内に固定する。

### 3. ルール遵守時の理論上の損益改善インパクト
仮に「{ws['hour']}時台の {ws['symbol']} の損失」と「リベンジトレードによる損失」をゼロに抑えていた場合、現在の純損益 **{ai_payload['net_profit']:,.0f}** は、理論上 **{improved_pnl:,.0f}** まで改善していた計算になります。新しい手法を探す前に、まずはこの2つの悪癖を止めるだけで収支構造は劇的に変わります。"""


# ==========================================
# メインUI構築
# ==========================================
if "trade_df" not in st.session_state:
    st.session_state.trade_df = None
if "unlocked" not in st.session_state:
    st.session_state.unlocked = False
if "ai_report" not in st.session_state:
    st.session_state.ai_report = None

st.title("📉 トレードの「負け癖」を10秒で暴くAI診断")
st.caption("🔒 アップロードされた履歴はメモリ上で一時計算されるのみで、サーバーやDBには一切保存されません。")

col_up, col_demo = st.columns([2, 1])
with col_up:
    uploaded = st.file_uploader(
        "MT4 (HTMLレポート) / MT5 (Excel履歴) / CSV をドラッグ＆ドロップ",
        type=["htm", "html", "xlsx", "csv"],
    )
with col_demo:
    st.write("")
    st.write("")
    if st.button("⚡ まずはデモデータで試す（1クリック）", use_container_width=True):
        st.session_state.trade_df = generate_demo_data()
        st.session_state.ai_report = None

if uploaded is not None:
    parsed_df = load_trade_file(uploaded)
    if parsed_df.empty:
        st.error("取引データ（buy / sell 行）を抽出できませんでした。MT4のHTMLレポートまたはMT5のExcel履歴をご確認ください。")
    else:
        if st.session_state.get("last_file_name") != uploaded.name:
            st.session_state.trade_df = parsed_df
            st.session_state.ai_report = None
            st.session_state.last_file_name = uploaded.name

if st.session_state.trade_df is not None and not st.session_state.trade_df.empty:
    stats = analyze_trades(st.session_state.trade_df)
    df = stats["df"]

    st.divider()
    st.subheader("1. 無料プレビュー診断（基本パフォーマンス）")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("総取引回数", f"{stats['total_trades']} 回")
    k2.metric("勝率", f"{stats['win_rate']} %")
    k3.metric("プロフィットファクター", f"{stats['profit_factor']}")
    k4.metric("純損益", f"{stats['net_profit']:,.0f}")

    if stats["worst_slot"] and stats["worst_slot"]["net_pnl"] < 0:
        ws = stats["worst_slot"]
        st.error(
            f"⚠️ **最大の資金流出ポイント検知：** **{int(ws['hour'])}時台の「{ws['symbol']}」** で "
            f"**{ws['net_pnl']:,.0f}**（総損失の **{stats['worst_loss_share']}%**）を失っています。"
        )

    fig_cum = px.area(
        df,
        x="close_time",
        y="cum_profit",
        title="累積損益推移",
        labels={"close_time": "決済日時", "cum_profit": "累積損益"},
    )
    fig_cum.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_cum, use_container_width=True)

    st.divider()

    if not st.session_state.unlocked:
        st.subheader("🔒 有料フル診断エリア（負け癖の完全特定＆AI改善プラン）")
        st.info(
            "以下の詳細分析はアクセスコードでロック解除されます：\n"
            "- **時間帯 × 曜日別の「勝率・損益ヒートマップ」**\n"
            "- **メンタル崩壊（リベンジトレード・ロット暴走）自動検知リスト**\n"
            "- **AI専属コーチによる「明日から禁止すべきルール3選」＆改善インパクト試算**"
        )

        c_code, c_btn, c_link = st.columns([2, 1, 2])
        with c_code:
            input_code = st.text_input("アクセスコードを入力", type="password", placeholder="例: note購入後に表示されるコードを入力")
        with c_btn:
            st.write("")
            st.write("")
            if st.button("🔓 ロック解除", type="primary", use_container_width=True):
                if input_code.strip() == VALID_ACCESS_CODE:
                    st.session_state.unlocked = True
                    st.rerun()
                else:
                    st.error("アクセスコードが正しくありません。")
        with c_link:
            st.write("")
            st.write("")
            st.link_button("💳 1,980円でアクセスコードを入手する", "https://note.com/brisk_hare7077/n/naab5cefc30c6", use_container_width=True)
    if st.session_state.unlocked:
        st.success("✅ フル診断モード解除済み")
        st.subheader("2. 時間帯 × 曜日別「純損益ヒートマップ」")

        weekday_order = ["月", "火", "水", "木", "金"]
        pivot_pnl = (
            df[df["weekday"].isin(weekday_order)]
            .pivot_table(index="weekday", columns="hour", values="profit", aggfunc="sum", fill_value=0)
            .reindex(weekday_order)
        )
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=pivot_pnl.values,
                x=[f"{h}時" for h in pivot_pnl.columns],
                y=pivot_pnl.index,
                colorscale="RdYlGn",
                zmid=0,
                text=np.round(pivot_pnl.values, 0),
                texttemplate="%{text}",
            )
        )
        fig_heat.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_heat, use_container_width=True)

        st.subheader("3. メンタル崩壊（リベンジトレード）自動検知リスト")
        st.caption("判定基準：損切り決済から15分以内に再エントリーし、かつ前回よりロットを1.3倍以上に増やした取引")
        if stats["revenge_df"].empty:
            st.write("🎉 リベンジトレードは検知されませんでした。規律ある資金管理ができています。")
        else:
            st.warning(
                f"合計 **{len(stats['revenge_df'])}回** のリベンジトレードを検知しました（合計損益：**{stats['revenge_total_pnl']:,.0f}**）"
            )
            st.dataframe(stats["revenge_df"], use_container_width=True, hide_index=True)

        st.subheader("4. AI専属コーチによる改善アクションプラン")
        if st.session_state.ai_report is None:
            with st.spinner("AIコーチが統計データを分析中..."):
                st.session_state.ai_report = generate_ai_coaching(stats["ai_payload"])

        st.markdown(st.session_state.ai_report)

        full_md = f"""# FXトレード「負け癖」AI診断レポート
- 診断日時: {datetime.now().strftime('%Y-%m-%d %H:%M')}
- 総取引数: {stats['total_trades']}回 / 勝率: {stats['win_rate']}% / PF: {stats['profit_factor']} / 純損益: {stats['net_profit']:,.0f}

{st.session_state.ai_report}
"""
        st.download_button(
            label="📥 診断レポートをMarkdownで保存する",
            data=full_md.encode("utf-8"),
            file_name=f"fx_diagnosis_{datetime.now().strftime('%Y%m%d')}.md",
            mime="text/markdown",
        )
