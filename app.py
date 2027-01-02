import base64
import io
import json
import os
import zipfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

st.set_page_config(
    page_title="WHISK MOTORSPORT | サーキット走行ログ分析",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 画面幅いっぱいを使うための余白調整CSS＋ボタン・HUD・ラップ一覧テーブル超コンパクト化＋モバイル最適化
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.6rem;
        padding-bottom: 1.0rem;
        padding-left: 0.5rem;
        padding-right: 0.5rem;
        max-width: 100%;
    }
    /* ボタンのフォントサイズを小さくし、「リファレンス」「ターゲット」が完全に見えるよう調整 */
    div[data-testid="stButton"] button {
        font-size: 0.58rem;
        padding: 0.0rem 0.15rem;
        min-height: 1.25rem;
        height: 1.25rem;
        line-height: 1.0;
        white-space: nowrap;
        overflow: visible;
    }
    div[data-testid="stButton"] button p {
        font-size: 0.58rem !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    /* コーナーボタン用：タブレットやスマホでもタップしやすい高さ・文字サイズ・2行対応 */
    .corner-jump-wrap div[data-testid="stButton"] button {
        font-size: 0.72rem !important;
        min-height: 2.3rem !important;
        height: auto !important;
        padding: 0.35rem 0.3rem !important;
        line-height: 1.2 !important;
        white-space: pre-line !important;
    }
    .corner-jump-wrap div[data-testid="stButton"] button p {
        font-size: 0.72rem !important;
        line-height: 1.2 !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    .corner-jump-title {
        font-size: 0.78rem;
        color: #9aa4b2;
        line-height: 1.45;
        padding: 6px 0 4px 2px;
        margin: 0;
        white-space: pre-line;
    }
    /* ラップ一覧テーブルの行間・要素間ギャップを圧縮 */
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stVerticalBlock"],
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stHorizontalBlock"],
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="column"] > div {
        gap: 0.0rem !important;
        row-gap: 0.0rem !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stElementContainer"],
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"],
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stButton"] {
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.05 !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] p {
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.05 !important;
    }
    .lap-table-row {
        font-size: 0.64rem;
        line-height: 1.20;
        padding: 0;
        margin: 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .lap-divider {
        margin: 0 !important;
        padding: 0 !important;
        border: none;
        border-top: 1px solid rgba(255, 255, 255, 0.16);
    }
    /* コースマップ・グラフの偏りを防ぎ、全幅表示する */
    div[data-testid="stPlotlyChart"] {
        display: block;
        margin-top: -0.25rem;
        margin-bottom: -0.25rem;
        width: 100%;
    }
    div[data-testid="stPlotlyChart"] > div {
        width: 100% !important;
    }
    /* マップ直前のリファレンス／ターゲット識別バー */
    .map-lap-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 6px 14px;
        justify-content: space-between;
        background: #111318;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 6px 10px;
        margin-bottom: 4px;
        font-size: clamp(0.68rem, 1.8vw, 0.78rem);
        color: #e6edf3;
    }
    /* st.metric の文字が見切れないようにフォントサイズを適正化 */
    div[data-testid="stMetricValue"] {
        font-size: clamp(0.95rem, 2.2vw, 1.30rem);
    }
    div[data-testid="stMetricLabel"] {
        font-size: clamp(0.66rem, 1.4vw, 0.76rem);
    }
    div[data-testid="stMetricDelta"] {
        font-size: clamp(0.66rem, 1.4vw, 0.76rem);
    }
    /* グラフ凡例バー（実線＝リファレンス / 点線＝ターゲット） */
    .telemetry-line-legend {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 14px;
        background-color: #161920;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 6px 12px;
        margin-bottom: 8px;
        font-size: clamp(0.70rem, 1.8vw, 0.80rem);
        color: #e6edf3;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        white-space: nowrap;
    }
    .legend-solid {
        display: inline-block;
        width: 22px;
        height: 0;
        border-top: 2.5px solid #4fc3f7;
    }
    .legend-dotted {
        display: inline-block;
        width: 22px;
        height: 0;
        border-top: 2.5px dotted #ff5c5c;
    }
    /* iPhoneなどのモバイル画面向け自動サイズ調整 */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 2.4rem;
            padding-left: 0.35rem;
            padding-right: 0.35rem;
        }
        .lap-table-row {
            font-size: 0.58rem;
        }
        .corner-jump-wrap div[data-testid="stButton"] button {
            font-size: 0.66rem !important;
            min-height: 2.5rem !important;
            padding: 0.35rem 0.2rem !important;
        }
        .corner-jump-title {
            font-size: 0.70rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# ロゴ読み込みヘルパー（添付ダークロゴ最優先 ＋ サイドバーアップロード対応）
# ==============================================================================
FIXED_LOGO_CANDIDATES = [
    "df107c49-0a15-48c9-801a-9e9d1cb4466d-1_all_35151.jpg",
    "assets/df107c49-0a15-48c9-801a-9e9d1cb4466d-1_all_35151.jpg",
    "whisk_logo_dark.jpg", "whisk_logo_dark.jpeg", "whisk_logo.jpg", "whisk_logo.jpeg",
    "assets/whisk_logo_dark.jpg", "assets/whisk_logo.jpg",
    "whisk_logo.png", "assets/whisk_logo.png",
]

LOGO_CANDIDATES = FIXED_LOGO_CANDIDATES

def _read_first_existing(candidates: list[str]) -> tuple[bytes | None, str]:
    found = next((p for p in candidates if os.path.exists(p)), None)
    if not found:
        return None, "jpeg"
    try:
        with open(found, "rb") as f:
            data = f.read()
        ext = os.path.splitext(found)[1].lower().replace(".", "")
        mime = "jpeg" if ext in ("jpg", "jpeg") else "png"
        return data, mime
    except Exception:
        return None, "jpeg"

# ==============================================================================
# コースプリセット（公式名称・全長・縁石定義）
# ==============================================================================
TRACK_PRESETS = {
    "鈴鹿サーキット（フルコース）": {
        "lat0": 34.8433,
        "lon0": 136.5388,
        "default_car": "FF軽自動車 (N-ONE)",
        "default_track_width": 12.0,
        "corners": [
            ("1コーナー", 520, 740),
            ("2コーナー", 750, 960),
            ("S字(1つ目)", 1000, 1120),
            ("S字(2つ目)", 1130, 1250),
            ("S字(3つ目)", 1260, 1380),
            ("逆バンク", 1400, 1680),
            ("NIPPOコーナー", 1720, 1960),
            ("デグナー(1つ目)", 2060, 2240),
            ("デグナー(2つ目)", 2250, 2480),
            ("ヘアピン", 2720, 2980),
            ("200R", 3150, 3450),
            ("スプーン(入口)", 3580, 3860),
            ("スプーン(出口)", 3870, 4150),
            ("130R", 4780, 5020),
            ("シケイン(Astemo)", 5200, 5500),
        ],
        "straights": [
            ("ホームストレート", 0, 500),
            ("西ストレート", 4180, 4750),
        ],
        "curbs": [
            ("1コーナー 進入アウト", 485, 580, "left", "#e53935", "#f5f5f5"),
            ("1〜2コーナー イン連続", 560, 955, "right", "#e53935", "#f5f5f5"),
            ("1〜2コーナー アウト連続", 640, 1005, "left", "#e53935", "#f5f5f5"),
            ("S字1 進入アウト", 985, 1035, "right", "#e53935", "#f5f5f5"),
            ("S字1 イン", 1010, 1115, "left", "#e53935", "#f5f5f5"),
            ("S字1 出口アウト", 1085, 1155, "right", "#e53935", "#f5f5f5"),
            ("S字2 イン", 1130, 1230, "right", "#e53935", "#f5f5f5"),
            ("S字2 出口アウト", 1205, 1275, "left", "#e53935", "#f5f5f5"),
            ("S字3 イン", 1250, 1365, "left", "#e53935", "#f5f5f5"),
            ("S字3 出口アウト", 1335, 1425, "right", "#e53935", "#f5f5f5"),
            ("逆バンク イン", 1440, 1630, "right", "#e53935", "#f5f5f5"),
            ("逆バンク 出口アウト", 1600, 1700, "left", "#e53935", "#f5f5f5"),
            ("NIPPO イン", 1740, 1910, "left", "#e53935", "#f5f5f5"),
            ("NIPPO 出口アウト", 1880, 1995, "right", "#e53935", "#f5f5f5"),
            ("デグナー1 進入アウト", 2030, 2085, "left", "#e53935", "#f5f5f5"),
            ("デグナー1 イン", 2080, 2170, "right", "#e53935", "#f5f5f5"),
            ("デグナー1 出口アウト", 2145, 2245, "left", "#e53935", "#f5f5f5"),
            ("デグナー2 イン", 2270, 2380, "right", "#e53935", "#f5f5f5"),
            ("デグナー2 出口アウト", 2360, 2530, "left", "#e53935", "#f5f5f5"),
            ("ヘアピン 進入アウト", 2680, 2750, "right", "#e53935", "#f5f5f5"),
            ("ヘアピン イン", 2755, 2920, "left", "#e53935", "#f5f5f5"),
            ("ヘアピン 出口アウト", 2890, 3060, "right", "#e53935", "#f5f5f5"),
            ("200R イン", 3180, 3420, "right", "#e53935", "#f5f5f5"),
            ("200R 出口アウト", 3380, 3480, "left", "#e53935", "#f5f5f5"),
            ("スプーン入口・中間 アウト", 3530, 3860, "right", "#e53935", "#f5f5f5"),
            ("スプーン入口 イン", 3600, 3790, "left", "#e53935", "#f5f5f5"),
            ("スプーン出口 イン", 3890, 4040, "left", "#e53935", "#f5f5f5"),
            ("スプーン出口 アウト", 3860, 4240, "right", "#e53935", "#f5f5f5"),
            ("130R イン", 4810, 4970, "left", "#e53935", "#f5f5f5"),
            ("130R 出口アウト", 4940, 5110, "right", "#e53935", "#f5f5f5"),
            ("シケイン1 進入アウト", 5165, 5235, "left", "#e53935", "#f5f5f5"),
            ("シケイン1 イン", 5200, 5355, "right", "#e53935", "#f5f5f5"),
            ("シケイン2 イン", 5345, 5470, "left", "#e53935", "#f5f5f5"),
            ("シケイン 出口アウト", 5440, 5600, "right", "#e53935", "#f5f5f5"),
        ],
    },
    "富士スピードウェイ（レーシングコース）": {
        "lat0": 35.3725,
        "lon0": 138.9220,
        "default_car": "スポーツカー (GR86/Civic)",
        "default_track_width": 15.0,
        "corners": [
            ("TGR(1コーナー)", 1020, 1300),
            ("コカ・コーラ", 1500, 1820),
            ("100R", 1980, 2400),
            ("ADVAN(ヘアピン)", 2480, 2760),
            ("300R", 2850, 3120),
            ("ダンロップ", 3180, 3480),
            ("GRスープラ(最終)", 3820, 4180),
        ],
        "straights": [
            ("ホームストレート", 0, 1000),
            ("100R前・300R周辺", 2760, 2850),
        ],
        "curbs": [],
    },
    "筑波サーキット（TC2000）": {
        "lat0": 36.1927,
        "lon0": 140.0963,
        "default_car": "FF軽自動車 (N-ONE)",
        "default_track_width": 12.0,
        "corners": [
            ("1コーナー", 260, 440),
            ("S字", 480, 660),
            ("1ヘアピン", 700, 900),
            ("ダンロップ", 1020, 1200),
            ("2ヘアピン", 1280, 1480),
            ("最終コーナー", 1720, 1940),
        ],
        "straights": [
            ("バックストレート", 1480, 1710),
        ],
        "curbs": [],
    },
    "その他・フリー設定": {
        "lat0": 34.8433,
        "lon0": 136.5388,
        "default_car": "スポーツカー",
        "default_track_width": 12.0,
        "corners": [],
        "straights": [],
        "curbs": [],
    },
}

TARGET_COLS = [
    "timestamp", "lap_number", "elapsed_time", "distance_traveled",
    "latitude", "longitude", "speed", "lateral_acc", "longitudinal_acc",
    "combined_acc", "rpm", "throttle", "coolant_temp", "afr",
]

# ロス1〜3位の配色定義（ハイライト線, 吹き出し枠・矢印, 文字, 背景）
LOSS_RANK_STYLES = {
    1: ("rgba(186, 104, 200, 0.78)", "#ce93d8", "#f3e5f5", "rgba(42, 22, 50, 0.92)"),
    2: ("rgba(255, 183, 77, 0.75)",  "#ffb74d", "#fff3e0", "rgba(50, 35, 15, 0.92)"),
    3: ("rgba(79, 195, 247, 0.72)",  "#4fc3f7", "#e1f5fe", "rgba(15, 36, 48, 0.92)"),
}

def speed_diff_color(dv: float, thresh: float = 0.2) -> str:
    if pd.isna(dv):
        return "#aaaaaa"
    if dv > thresh:
        return "#38d39f"
    if dv < -thresh:
        return "#ff5c5c"
    return "#d0d7de"

def corner_bottom_diff_color(dv: float, thresh: float = 0.2) -> str:
    if pd.isna(dv):
        return "#cbd5e1"
    if dv > thresh:
        return "#38bdf8"
    if dv < -thresh:
        return "#fb923c"
    return "#c4b5fd"

def speed_diff_status(dv: float, thresh: float = 0.2) -> str:
    if pd.isna(dv):
        return "-"
    if dv > thresh:
        return "ターゲットが速い"
    if dv < -thresh:
        return "ターゲットが遅い"
    return "リファレンスとターゲットが同じ"

def render_speed_hud_card(title: str, value_str: str, dv: float | None = None, sub_label: str = ""):
    color = speed_diff_color(dv) if dv is not None else "#ffffff"
    if dv is not None and pd.notna(dv):
        status_text = speed_diff_status(dv)
        delta_html = (
            f'<div style="color:{color}; font-size:12px; font-weight:600;">{dv:+.1f} km/h</div>'
            f'<div style="color:{color}; font-size:10px; opacity:0.95; white-space:nowrap;">{status_text}</div>'
        )
    else:
        delta_html = '<div style="color:#888888; font-size:12px;">-</div>'
    sub_html = f' <span style="font-size:10px; color:#9aa4b2;">{sub_label}</span>' if sub_label else ""
    st.markdown(
        f"""
        <div style="background-color:#1a1d24; border:1.5px solid #38d39f; border-radius:8px; padding:8px 10px; min-height:84px; box-sizing:border-box;">
          <div style="font-size:11px; color:#aaaaaa; margin-bottom:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{title}{sub_html}</div>
          <div style="font-size:clamp(14px, 2.4vw, 18px); font-weight:bold; color:{color}; line-height:1.2; white-space:nowrap;">{value_str}</div>
          <div style="margin-top:2px;">{delta_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_g_hud_card(
    title: str,
    value_str: str,
    dg: float | None = None,
    accent_color: str = "#e6edf3",
    border_color: str = "#58a6ff",
):
    if dg is not None and pd.notna(dg):
        if dg > 0.03:
            d_col = "#38bdf8"
            d_sub = "ターゲットが大"
        elif dg < -0.03:
            d_col = "#fb923c"
            d_sub = "ターゲットが小"
        else:
            d_col = "#c4b5fd"
            d_sub = "同等"
        delta_html = (
            f'<div style="color:{d_col}; font-size:12px; font-weight:600;">{dg:+.2f} G</div>'
            f'<div style="color:{d_col}; font-size:10px; opacity:0.95; white-space:nowrap;">{d_sub}</div>'
        )
    else:
        delta_html = '<div style="color:#888888; font-size:12px;">-</div>'

    st.markdown(
        f"""
        <div style="background-color:#1a1d24; border:1.5px solid {border_color}; border-radius:8px; padding:8px 10px; min-height:84px; box-sizing:border-box; box-shadow: 0 0 0 1px rgba(88,166,255,0.18);">
          <div style="font-size:11px; color:#9ecbff; font-weight:600; margin-bottom:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{title}</div>
          <div style="font-size:clamp(14px, 2.2vw, 18px); font-weight:bold; color:{accent_color}; line-height:1.2; white-space:nowrap;">{value_str}</div>
          <div style="margin-top:2px;">{delta_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==============================================================================
# 1. rc_loader & lap_summary: キャッシュ・列絞り込み・省メモリ読み込み
# ==============================================================================
def format_lap_time(sec: float) -> str:
    if pd.isna(sec) or sec <= 0:
        return "--:--.---"
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:06.3f}"

def _compute_longitudinal_g_from_speed(speed_kmh: np.ndarray, elapsed_sec: np.ndarray) -> np.ndarray:
    spd = np.asarray(speed_kmh, dtype=float)
    t = np.asarray(elapsed_sec, dtype=float)
    if len(spd) < 3 or len(t) != len(spd):
        return np.zeros_like(spd, dtype=float)
    kernel = np.ones(5, dtype=float) / 5.0
    spd_smooth = np.convolve(np.pad(spd, 2, mode="edge"), kernel, mode="valid")
    dt = np.gradient(t)
    valid_dt = np.where(np.isfinite(dt) & (np.abs(dt) > 1e-3), dt, np.nan)
    dv_ms = np.gradient(spd_smooth / 3.6)
    g_calc = dv_ms / valid_dt / 9.80665
    g_calc = np.where(np.isfinite(g_calc), np.clip(g_calc, -2.5, 2.5), 0.0)
    return g_calc

def _resolve_longitudinal_g(df_lap: pd.DataFrame) -> np.ndarray:
    speed_kmh = df_lap["speed_kmh"].values if "speed_kmh" in df_lap.columns else np.zeros(len(df_lap))
    elapsed_sec = df_lap["elapsed_time"].values if "elapsed_time" in df_lap.columns else np.arange(len(df_lap)) * 0.1
    g_calc = _compute_longitudinal_g_from_speed(speed_kmh, elapsed_sec)

    if "longitudinal_acc" not in df_lap.columns:
        return g_calc.astype("float32")

    g_raw = pd.to_numeric(df_lap["longitudinal_acc"], errors="coerce").values.astype(float)
    valid = np.isfinite(g_raw) & np.isfinite(g_calc)
    if np.sum(valid) < 10:
        return g_calc.astype("float32")

    r_raw = g_raw[valid]
    r_calc = g_calc[valid]
    if np.std(r_raw) > 1e-4 and np.std(r_calc) > 1e-4:
        corr = float(np.corrcoef(r_raw, r_calc)[0, 1])
        if corr < -0.25:
            g_raw = -g_raw

    outlier = (~np.isfinite(g_raw)) | (np.abs(g_raw) > 3.0)
    g_fixed = np.where(outlier, g_calc, g_raw)
    return g_fixed.astype("float32")

@st.cache_data(show_spinner="CSVを読み込んでいます...")
def load_racechrono_v3_csv(file_bytes: bytes) -> pd.DataFrame:
    head_lines = []
    with io.BytesIO(file_bytes) as bio:
        for _ in range(40):
            line = bio.readline()
            if not line:
                break
            head_lines.append(line.decode("utf-8", errors="replace"))

    header_idx = None
    for i, line in enumerate(head_lines):
        if line.startswith("timestamp,"):
            header_idx = i
            break

    target_set = set(TARGET_COLS)
    def col_filter(col_name: str) -> bool:
        return col_name.replace("\\_", "_").strip() in target_set

    if header_idx is None:
        df = pd.read_csv(
            io.BytesIO(file_bytes),
            usecols=col_filter,
            encoding="utf-8",
            encoding_errors="replace",
            low_memory=False,
        )
    else:
        skip_rows = list(range(0, header_idx)) + [header_idx + 1, header_idx + 2]
        df = pd.read_csv(
            io.BytesIO(file_bytes),
            skiprows=skip_rows,
            usecols=col_filter,
            encoding="utf-8",
            encoding_errors="replace",
            low_memory=False,
        )

    df.columns = [c.replace("\\_", "_").strip() for c in df.columns]

    float64_cols = {"timestamp", "elapsed_time", "latitude", "longitude"}
    for col in TARGET_COLS:
        if col in df.columns:
            num_series = pd.to_numeric(df[col], errors="coerce")
            if col in float64_cols:
                df[col] = num_series.astype("float64")
            elif col == "lap_number":
                df[col] = num_series.fillna(0).astype("int32")
            else:
                df[col] = num_series.astype("float32")

    if "speed" in df.columns:
        max_spd = df["speed"].max()
        if pd.notna(max_spd) and max_spd < 95:
            df["speed_kmh"] = (df["speed"] * 3.6).astype("float32")
        else:
            df["speed_kmh"] = df["speed"].astype("float32")

    if "lap_number" not in df.columns or (df["lap_number"] == 0).all():
        df["lap_number"] = 1

    return df

def read_uploaded_log(uploaded_file) -> pd.DataFrame | None:
    name = uploaded_file.name.lower()
    try:
        uploaded_file.seek(0)
        raw = uploaded_file.getvalue()
    except Exception as e:
        st.sidebar.error(f"ファイル読み込みエラー: {e}")
        return None

    if not raw:
        return None

    if name.endswith(".rcz"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as z:
                csv_files = [f for f in z.namelist() if f.lower().endswith(".csv")]
                if not csv_files:
                    st.sidebar.warning(
                        f"{uploaded_file.name} 内に直接読める .csv がありません。"
                        "RaceChronoアプリから「エクスポート → CSV」で書き出してください。"
                    )
                    return None
                with z.open(csv_files[0]) as f:
                    return load_racechrono_v3_csv(f.read())
        except zipfile.BadZipFile:
            st.sidebar.error(f"{uploaded_file.name} を有効なZIP(.rcz)として解凍できませんでした。")
            return None
    else:
        return load_racechrono_v3_csv(raw)

@st.cache_data(show_spinner=False)
def build_lap_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], str]:
    rows = []
    if "session_name" not in df.columns:
        df = df.copy()
        df["session_name"] = "Session1"

    groups = df.groupby(["session_name", "lap_number"], sort=True)
    for (sess, lap), d in groups:
        d = d.sort_values("distance_traveled")
        if len(d) < 5:
            continue
        t_col = "elapsed_time" if "elapsed_time" in d.columns else None
        if t_col and d[t_col].notna().sum() > 2:
            lap_sec = float(d[t_col].max() - d[t_col].min())
        else:
            lap_sec = np.nan
        max_spd = float(d["speed_kmh"].max()) if "speed_kmh" in d.columns else np.nan
        dist_m = float(d["distance_traveled"].max() - d["distance_traveled"].min()) if "distance_traveled" in d.columns else np.nan
        lap_id = f"{sess} | Lap {int(lap)}"
        rows.append({
            "lap_id": lap_id,
            "セッション": sess,
            "lap_number": int(lap),
            "lap_sec": lap_sec,
            "max_speed": max_spd,
            "dist_m": dist_m,
        })

    summary = pd.DataFrame(rows)
    if summary.empty:
        return pd.DataFrame(), [], ""

    valid_secs = summary["lap_sec"].dropna()
    best_sec = valid_secs.min() if not valid_secs.empty else np.nan
    med_sec = valid_secs.median() if not valid_secs.empty else np.nan

    def judge_tag(row):
        if pd.isna(row["lap_sec"]):
            return ""
        if pd.notna(med_sec) and row["lap_sec"] > med_sec * 1.15:
            return "PIT"
        if row["lap_sec"] == best_sec:
            return "BEST"
        return ""

    summary["状態"] = summary.apply(judge_tag, axis=1)
    summary["Lap"] = summary["lap_number"]
    summary["タイム"] = summary["lap_sec"].apply(format_lap_time)
    summary["ベスト差"] = summary["lap_sec"].apply(
        lambda x: f"+{x - best_sec:.3f}" if (pd.notna(x) and pd.notna(best_sec) and x > best_sec) else ("リファレンス" if x == best_sec else "-")
    )
    summary["最高速"] = summary["max_speed"].apply(lambda x: f"{x:.0f}" if pd.notna(x) else "-")

    valid_ids = summary["lap_id"].tolist()
    best_id = summary.loc[valid_secs.idxmin(), "lap_id"] if not valid_secs.empty else valid_ids[0]
    return summary, valid_ids, best_id

@st.cache_data(show_spinner=False)
def generate_demo_df() -> pd.DataFrame:
    n = 600
    theta = np.linspace(0, 2 * np.pi, n)
    dist = np.linspace(0, 5800, n)

    r = 450 + 110 * np.sin(3 * theta) + 55 * np.cos(5 * theta)
    x_ref = r * np.cos(theta)
    y_ref = r * np.sin(theta)
    lat0, lon0 = 34.8433, 136.5388
    R = 6378137.0

    laps_data = []
    lap_configs = [
        ("AMセッション", 1, -18.0, 0.0),
        ("AMセッション", 2, -6.0, 1.2),
        ("AMセッション", 3, -1.5, 0.5),
        ("AMセッション", 4, -3.0, 0.3),
        ("AMセッション", 5, -4.5, -0.2),
        ("PMセッション", 1, -8.0, -0.6),
        ("PMセッション", 2, -2.0, -0.8),
        ("PMセッション", 3, 0.0, 0.0),
        ("PMセッション", 4, -1.0, 0.4),
        ("PMセッション", 5, -2.5, -0.3),
    ]
    for sess, lap_num, spd_bias, offset_amp in lap_configs:
        speed = np.maximum(55, 130 + 42 * np.sin(dist / 280) + 22 * np.cos(dist / 130) + spd_bias)
        rpm = speed * 35.0 + np.random.normal(0, 200, n)
        coolant = 85.0 + 5.0 * np.exp(-dist / 2000)
        afr = 13.5 - 0.5 * np.sin(dist / 500)
        offset = offset_amp * np.exp(-((dist - 1900) / 180) ** 2) - (offset_amp * 0.7) * np.exp(-((dist - 3800) / 200) ** 2)
        x = x_ref + offset * np.cos(theta)
        y = y_ref + offset * np.sin(theta)
        lat = lat0 + np.degrees(y / R)
        lon = lon0 + np.degrees(x / (R * np.cos(np.radians(lat0))))
        dt = np.diff(dist, prepend=0) / (np.maximum(speed, 15) / 3.6)
        t = np.cumsum(dt)
        lon_g = np.gradient(speed / 3.6) / np.maximum(np.gradient(t), 1e-4) / 9.80665
        lat_g = 0.95 * np.sin(3 * theta) + 0.35 * np.cos(5 * theta)
        laps_data.append(pd.DataFrame({
            "session_name": sess,
            "lap_number": np.full(n, lap_num, dtype="int32"),
            "elapsed_time": t,
            "distance_traveled": dist.astype("float32"),
            "speed_kmh": speed.astype("float32"),
            "rpm": rpm.astype("float32"),
            "coolant_temp": coolant.astype("float32"),
            "afr": afr.astype("float32"),
            "latitude": lat,
            "longitude": lon,
            "longitudinal_acc": lon_g.astype("float32"),
            "lateral_acc": lat_g.astype("float32"),
        }))
    return pd.concat(laps_data, ignore_index=True)

# ==============================================================================
# 2. 座標変換・共通距離グリッド補間
# ==============================================================================
def latlon_to_xy(lat, lon, lat0=34.8433, lon0=136.5388):
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    R = 6378137.0
    lat0_rad = np.radians(lat0)
    x = R * np.radians(lon - lon0) * np.cos(lat0_rad)
    y = R * np.radians(lat - lat0)
    return x, y

def classify_accel_state(speed_kmh):
    state = np.zeros(len(speed_kmh), dtype=int)
    state[speed_kmh >= 120] = 1
    state[speed_kmh <= 80] = -1
    return state

@st.cache_data(show_spinner=False)
def prepare_comparison_data(
    _df, ref_sess, lap_ref_num, tgt_sess, lap_tgt_num, lat0, lon0, max_pts=450, tgt_dist_offset=0.0
):
    df_ref = _df[(_df["session_name"] == ref_sess) & (_df["lap_number"] == lap_ref_num)].sort_values("distance_traveled").reset_index(drop=True)
    df_tgt = _df[(_df["session_name"] == tgt_sess) & (_df["lap_number"] == lap_tgt_num)].sort_values("distance_traveled").reset_index(drop=True)

    d_ref = df_ref["distance_traveled"].values - df_ref["distance_traveled"].iloc[0]
    d_tgt = (df_tgt["distance_traveled"].values - df_tgt["distance_traveled"].iloc[0]) + float(tgt_dist_offset)
    df_ref["d_norm"] = d_ref
    df_tgt["d_norm"] = d_tgt
    df_ref = df_ref.drop_duplicates(subset=["d_norm"]).sort_values("d_norm")
    df_tgt = df_tgt.drop_duplicates(subset=["d_norm"]).sort_values("d_norm")

    df_ref = df_ref.copy()
    df_tgt = df_tgt.copy()
    df_ref["longitudinal_acc"] = _resolve_longitudinal_g(df_ref)
    df_tgt["longitudinal_acc"] = _resolve_longitudinal_g(df_tgt)

    max_dist = float(min(df_ref["d_norm"].max(), df_tgt["d_norm"].max()))
    grid_dist = np.linspace(0.0, max_dist, max_pts)

    def interp_df(src_df, target_d):
        src_d = src_df["d_norm"].values
        out = {"distance_traveled": target_d}
        for col in [
            "elapsed_time", "speed_kmh", "rpm", "throttle",
            "longitudinal_acc", "lateral_acc", "afr", "coolant_temp",
            "latitude", "longitude",
        ]:
            if col in src_df.columns:
                vals = pd.to_numeric(src_df[col], errors="coerce").interpolate(limit_direction="both").values
                if col == "elapsed_time":
                    vals = vals - vals[0]
                out[col] = np.interp(target_d, src_d, vals)
        return pd.DataFrame(out)

    df_ref_ds = interp_df(df_ref, grid_dist)
    df_tgt_ds = interp_df(df_tgt, grid_dist)

    v_ref_arr = df_ref_ds["speed_kmh"].values
    v_tgt_arr = df_tgt_ds["speed_kmh"].values

    x_ref, y_ref = latlon_to_xy(df_ref_ds["latitude"], df_ref_ds["longitude"], lat0, lon0)
    x_tgt, y_tgt = latlon_to_xy(df_tgt_ds["latitude"], df_tgt_ds["longitude"], lat0, lon0)
    accel_state_ref = classify_accel_state(v_ref_arr)

    return df_ref_ds, df_tgt_ds, grid_dist, v_ref_arr, v_tgt_arr, x_ref, y_ref, x_tgt, y_tgt, accel_state_ref

def get_current_corner_info(
    curr_d, dist, speed_ref, speed_tgt, corner_defs,
    lon_g_ref=None, lat_g_ref=None, lon_g_tgt=None, lat_g_tgt=None,
):
    for name, d_start, d_end in corner_defs:
        if d_start <= curr_d <= d_end:
            mask = (dist >= d_start) & (dist <= d_end)
            seg_ref = speed_ref[mask]
            seg_tgt = speed_tgt[mask]
            entry_spd = float(seg_ref[0]) if len(seg_ref) > 0 else np.nan
            min_ref = float(np.min(seg_ref)) if len(seg_ref) > 0 else np.nan
            min_tgt = float(np.min(seg_tgt)) if len(seg_tgt) > 0 else np.nan
            exit_spd = float(seg_ref[-1]) if len(seg_ref) > 0 else np.nan
            max_lon_ref = float(np.nanmax(np.abs(lon_g_ref[mask]))) if (lon_g_ref is not None and np.any(mask)) else np.nan
            max_lat_ref = float(np.nanmax(np.abs(lat_g_ref[mask]))) if (lat_g_ref is not None and np.any(mask)) else np.nan
            max_lon_tgt = float(np.nanmax(np.abs(lon_g_tgt[mask]))) if (lon_g_tgt is not None and np.any(mask)) else np.nan
            max_lat_tgt = float(np.nanmax(np.abs(lat_g_tgt[mask]))) if (lat_g_tgt is not None and np.any(mask)) else np.nan
            d_lon_g = (max_lon_tgt - max_lon_ref) if (np.isfinite(max_lon_ref) and np.isfinite(max_lon_tgt)) else np.nan
            d_lat_g = (max_lat_tgt - max_lat_ref) if (np.isfinite(max_lat_ref) and np.isfinite(max_lat_tgt)) else np.nan
            return name, entry_spd, min_ref, min_tgt, exit_spd, max_lon_ref, max_lat_ref, d_lon_g, d_lat_g
    max_lon_ref = float(np.nanmax(np.abs(lon_g_ref))) if lon_g_ref is not None else np.nan
    max_lat_ref = float(np.nanmax(np.abs(lat_g_ref))) if lat_g_ref is not None else np.nan
    max_lon_tgt = float(np.nanmax(np.abs(lon_g_tgt))) if lon_g_tgt is not None else np.nan
    max_lat_tgt = float(np.nanmax(np.abs(lat_g_tgt))) if lat_g_tgt is not None else np.nan
    d_lon_g = (max_lon_tgt - max_lon_ref) if (np.isfinite(max_lon_ref) and np.isfinite(max_lon_tgt)) else np.nan
    d_lat_g = (max_lat_tgt - max_lat_ref) if (np.isfinite(max_lat_ref) and np.isfinite(max_lat_tgt)) else np.nan
    return "ストレート / 区間外", np.nan, np.nan, np.nan, np.nan, max_lon_ref, max_lat_ref, d_lon_g, d_lat_g

# ==============================================================================
# 3. グラフ描画コンポーネント（Canvas版 ベクター直接描画 60fps サーキットマップ）
# ==============================================================================
def _smooth_closed_curve(arr, window=5):
    if window <= 1:
        return arr.copy()
    k = np.ones(window) / window
    pad = window // 2
    padded = np.concatenate([arr[-pad:], arr, arr[:pad]])
    return np.convolve(padded, k, mode="valid")

def render_canvas_circuit_map(
    x_ref, y_ref, x_tgt, y_tgt, speed_ref, speed_tgt, elapsed_time_ref, dist,
    current_idx=0, corner_defs=None, curb_defs=None, show_tgt_line=True, show_curbs=True,
    track_width=12.0, curv_thresh=0.008, worst_segs=None,
    curb_color_1="#e53935", curb_color_2="#f5f5f5",
    auto_scale_to_gps=True, y_scale_ratio=1.0, focus_range=None,
    focus_dist_range=None, compact_layout=False,
    lon_g_ref=None, lon_g_tgt=None, elapsed_time_tgt=None,
):
    n = len(x_ref)
    if focus_dist_range is not None:
        f_mask = (dist >= focus_dist_range[0]) & (dist <= focus_dist_range[1])
        valid_idxs = np.where(f_mask)[0]
        start_i = int(valid_idxs[0]) if len(valid_idxs) > 0 else 0
        end_i = int(valid_idxs[-1]) if len(valid_idxs) > 0 else n - 1
    else:
        start_i, end_i = 0, n - 1

    cx = _smooth_closed_curve(x_ref, window=5)
    cy = _smooth_closed_curve(y_ref, window=5)
    dx = np.gradient(cx)
    dy = np.gradient(cy)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    norm = np.maximum(np.hypot(dx, dy), 1e-6)
    tx, ty = dx / norm, dy / norm
    nx, ny = -ty, tx
    curvature = (dx * ddy - dy * ddx) / (norm ** 3)
    hw = track_width / 2.0
    if auto_scale_to_gps:
        curb_hug_shift = np.clip(curvature / max(curv_thresh, 1e-4), -1.0, 1.0) * (hw * 0.25)
        cx_road = cx - nx * curb_hug_shift
        cy_road = cy - ny * curb_hug_shift
    else:
        cx_road, cy_road = cx, cy

    lx, ly = cx_road + nx * hw, cy_road + ny * hw
    rx, ry = cx_road - nx * hw, cy_road - ny * hw

    curb_w = max(1.8, track_width * 0.22)
    curbs_payload = []
    if show_curbs:
        if curb_defs:
            for _, d_s, d_e, side_str, col1, col2 in curb_defs:
                mask = (dist >= d_s) & (dist <= d_e)
                idxs = np.where(mask)[0]
                if len(idxs) < 2:
                    continue
                side, bx, by = (1, lx, ly) if side_str == "left" else (-1, rx, ry)
                for k, i in enumerate(idxs[:-1]):
                    j = idxs[k + 1]
                    col = col1 if ((k // 2) % 2 == 0) else col2
                    curbs_payload.append({
                        "color": col,
                        "pts": [
                            [round(float(bx[i]), 1), round(float(by[i]), 1)],
                            [round(float(bx[j]), 1), round(float(by[j]), 1)],
                            [round(float(bx[j] + side * nx[j] * curb_w), 1), round(float(by[j] + side * ny[j] * curb_w), 1)],
                            [round(float(bx[i] + side * nx[i] * curb_w), 1), round(float(by[i] + side * ny[i] * curb_w), 1)],
                        ],
                    })
        else:
            for side, bx, by, mask in [(1, lx, ly, curvature > curv_thresh), (-1, rx, ry, curvature < -curv_thresh)]:
                idxs = np.where(mask)[0]
                for i in idxs:
                    j = (i + 1) % n
                    col = curb_color_1 if ((i // 2) % 2 == 0) else curb_color_2
                    curbs_payload.append({
                        "color": col,
                        "pts": [
                            [round(float(bx[i]), 1), round(float(by[i]), 1)],
                            [round(float(bx[j]), 1), round(float(by[j]), 1)],
                            [round(float(bx[j] + side * nx[j] * curb_w), 1), round(float(by[j] + side * ny[j] * curb_w), 1)],
                            [round(float(bx[i] + side * nx[i] * curb_w), 1), round(float(by[i] + side * ny[i] * curb_w), 1)],
                        ],
                    })

    if focus_range is not None:
        zx_min, zx_max = focus_range[0]
        zy_min, zy_max = focus_range[1]
        span = max(zx_max - zx_min, zy_max - zy_min, 80.0)
        pad_x = span * (0.28 if compact_layout else 0.16)
        pad_y = span * (0.20 if compact_layout else 0.14)
        bounds = [float(zx_min - pad_x), float(zx_max + pad_x), float(zy_min - pad_y), float(zy_max + pad_y)]
        canvas_h = 440 if compact_layout else 520
    else:
        all_x = np.concatenate([x_ref, x_tgt])
        all_y = np.concatenate([y_ref, y_tgt])
        x_min, x_max = float(np.nanmin(all_x)), float(np.nanmax(all_x))
        y_min, y_max = float(np.nanmin(all_y)), float(np.nanmax(all_y))
        pad = max(x_max - x_min, y_max - y_min, 200.0) * 0.08
        bounds = [x_min - pad, x_max + pad, y_min - pad, y_max + pad]
        canvas_h = 400 if compact_layout else 520

    corners_payload = []
    if corner_defs:
        for name, d_s, d_e in corner_defs:
            mask = (dist >= d_s) & (dist <= d_e)
            if not np.any(mask):
                continue
            idxs = np.where(mask)[0]
            min_i = idxs[int(np.argmin(speed_ref[idxs]))]
            ax, ay = float(x_ref[min_i]), float(y_ref[min_i])
            if not (bounds[0] <= ax <= bounds[1] and bounds[2] <= ay <= bounds[3]):
                continue
            out_sign = -1.0 if curvature[min_i] >= 0 else 1.0
            onx, ony = float(nx[min_i] * out_sign), float(ny[min_i] * out_sign)
            vr = float(speed_ref[min_i])
            vt = float(np.min(speed_tgt[idxs]))
            dv = vt - vr
            col = corner_bottom_diff_color(dv, thresh=0.2)
            corners_payload.append({
                "name": name,
                "x": round(ax, 1), "y": round(ay, 1),
                "ox": round(onx, 3), "oy": round(ony, 3),
                "text": f"B {vr:.0f}/{vt:.0f} ({dv:+.1f})", "color": col,
            })

    loss_payload = []
    if worst_segs:
        for seg in worst_segs[:3]:
            rank = seg.get("rank", 1)
            _, border_col, _, _ = LOSS_RANK_STYLES.get(rank, LOSS_RANK_STYLES[1])
            w_mask = (dist >= seg["start_m"]) & (dist <= seg["end_m"])
            w_idxs = np.where(w_mask)[0]
            if len(w_idxs) > 1:
                loss_payload.append({
                    "color": border_col,
                    "pts": [[round(float(x_ref[i]), 1), round(float(y_ref[i]), 1)] for i in w_idxs],
                })

    t_ref_arr = elapsed_time_ref if elapsed_time_ref is not None else np.linspace(0, 120, n)
    t_tgt_arr = elapsed_time_tgt if elapsed_time_tgt is not None else t_ref_arr

    if lon_g_ref is not None and len(lon_g_ref) == n:
        g_ref_arr = [round(float(v), 3) if np.isfinite(v) else 0.0 for v in lon_g_ref]
    else:
        g_ref_arr = [round(float(v), 3) for v in _compute_longitudinal_g_from_speed(speed_ref, t_ref_arr)]

    if lon_g_tgt is not None and len(lon_g_tgt) == n:
        g_tgt_arr = [round(float(v), 3) if np.isfinite(v) else 0.0 for v in lon_g_tgt]
    else:
        g_tgt_arr = [round(float(v), 3) for v in _compute_longitudinal_g_from_speed(speed_tgt, t_tgt_arr)]

    payload = {
        "xr": [round(float(v), 1) for v in x_ref],
        "yr": [round(float(v), 1) for v in y_ref],
        "lx": [round(float(v), 1) for v in lx],
        "ly": [round(float(v), 1) for v in ly],
        "rx": [round(float(v), 1) for v in rx],
        "ry": [round(float(v), 1) for v in ry],
        "xt": [round(float(v), 1) for v in x_tgt],
        "yt": [round(float(v), 1) for v in y_tgt],
        "vr": [round(float(v), 1) for v in speed_ref],
        "vt": [round(float(v), 1) for v in speed_tgt],
        "gr": g_ref_arr,
        "gt": g_tgt_arr,
        "tr": [round(float(v), 3) for v in t_ref_arr],
        "tt": [round(float(v), 3) for v in t_tgt_arr],
        "sf": [[round(float(lx[0]), 1), round(float(ly[0]), 1)], [round(float(rx[0]), 1), round(float(ry[0]), 1)]],
        "bounds": bounds,
        "yScale": float(y_scale_ratio),
        "trackWidth": float(track_width),
        "showTgt": bool(show_tgt_line),
        "curbs": curbs_payload,
        "corners": corners_payload,
        "losses": loss_payload,
        "startIdx": start_i,
        "endIdx": end_i,
        "initIdx": int(np.clip(current_idx, start_i, end_i)),
    }

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        body {{ margin: 0; padding: 0; background: #111318; font-family: -apple-system, BlinkMacSystemFont, sans-serif; overflow: hidden; }}
        .wrap {{ display: flex; flex-direction: column; width: 100%; background: #111318; border-radius: 8px; position: relative; }}
        .cv-box {{ position: relative; width: 100%; height: {canvas_h}px; border-radius: 8px 8px 0 0; overflow: hidden; background: #1d2b1d; }}
        canvas {{ width: 100%; height: 100%; display: block; touch-action: none; cursor: grab; }}
        canvas:active {{ cursor: grabbing; }}
        .zoom-ui {{
          position: absolute; top: 8px; right: 8px; display: flex; flex-direction: column; gap: 4px; z-index: 10;
        }}
        .zoom-btn {{
          background: rgba(17, 19, 24, 0.88); color: #e6edf3; border: 1px solid #444b5a; border-radius: 6px;
          width: 30px; height: 28px; padding: 0; font-size: 14px; font-weight: 700; cursor: pointer;
          display: flex; align-items: center; justify-content: center;
        }}
        .zoom-btn:hover {{ background: rgba(48, 54, 61, 0.95); }}
        .floating-reset-btn {{
          position: absolute; top: 10px; left: 50%; transform: translateX(-50%); z-index: 20;
          background: #0f172a; color: #38d39f; border: 2px solid #38d39f;
          border-radius: 999px; padding: 6px 16px; font-size: 12px; font-weight: 700;
          cursor: pointer; box-shadow: 0 4px 14px rgba(0,0,0,0.60);
          display: none; align-items: center; gap: 6px; white-space: nowrap;
        }}
        .floating-reset-btn.visible {{ display: inline-flex; }}
        .zoom-badge {{
          position: absolute; bottom: 6px; right: 8px; z-index: 10;
          background: rgba(17, 19, 24, 0.80); color: #9aa4b2; border: 1px solid #30363d;
          border-radius: 4px; padding: 2px 6px; font-size: 10px; pointer-events: none;
        }}
        .ctrl {{
          display: flex; flex-wrap: wrap; align-items: center; gap: 5px; padding: 7px 8px;
          background: #111318; border-top: 1px solid #30363d;
        }}
        button {{
          background: #1f3b4d; color: #fff; border: 1px solid #38d39f; border-radius: 6px;
          padding: 5px 8px; font-size: 11px; font-weight: 600; cursor: pointer; white-space: nowrap;
        }}
        button.tgt-btn {{
          background: #3d3316; border-color: #ffd54f; color: #fff3c4;
        }}
        button.both-btn {{
          background: #1d2d44; border-color: #7dd3fc; color: #e0f2fe;
        }}
        button.active {{
          box-shadow: 0 0 0 2px rgba(255,255,255,0.45);
        }}
        button:active {{ opacity: 0.8; }}
        input[type=range] {{ flex: 1; min-width: 90px; accent-color: #38d39f; }}
        .spd-badge {{
          min-width: 112px; text-align: right; font-size: 11px; font-weight: 700; color: #38d39f;
          font-variant-numeric: tabular-nums;
        }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <div class="cv-box">
          <canvas id="cv"></canvas>
          <button id="floatingReset" class="floating-reset-btn">⟲ 元の全体表示に戻す</button>
          <div class="zoom-ui">
            <button id="zoomIn" class="zoom-btn" title="拡大">＋</button>
            <button id="zoomOut" class="zoom-btn" title="縮小">－</button>
            <button id="zoomReset" class="zoom-btn" title="リセット">⟲</button>
          </div>
          <div class="zoom-badge" id="zoomBadge">1.0x（ホイール/ピンチ拡大・ドラッグ移動）</div>
        </div>
        <div class="ctrl">
          <button id="playRef" class="active">▶ Ref (1x)</button>
          <button id="playTgt" class="tgt-btn">▶ Tgt (1x)</button>
          <button id="playBoth" class="both-btn">▶ 両方 (1x)</button>
          <button id="pauseBtn">⏸ 停止</button>
          <input id="slider" type="range" min="{start_i}" max="{end_i}" value="{int(np.clip(current_idx, start_i, end_i))}">
          <div class="spd-badge" id="spdBadge">R:-- / T:--</div>
        </div>
      </div>
      <script>
        const D = {json.dumps(payload)};
        const cv = document.getElementById('cv');
        const ctx = cv.getContext('2d');
        const slider = document.getElementById('slider');
        const spdBadge = document.getElementById('spdBadge');
        const zoomBadge = document.getElementById('zoomBadge');
        const floatingReset = document.getElementById('floatingReset');

        let dpr = Math.min(window.devicePixelRatio || 1, 2);
        let W = 0, H = 0, baseScale = 1, baseOx = 0, baseOy = 0;

        let viewZoom = 1.0;
        let panX = 0.0;
        let panY = 0.0;
        const MIN_ZOOM = 0.6;
        const MAX_ZOOM = 10.0;

        function clampPan() {{
          const maxPx = W * Math.max(0.5, viewZoom * 0.90);
          const maxPy = H * Math.max(0.5, viewZoom * 0.90);
          panX = Math.max(-maxPx, Math.min(maxPx, panX));
          panY = Math.max(-maxPy, Math.min(maxPy, panY));
        }}

        function updateZoomBadge() {{
          zoomBadge.textContent = viewZoom.toFixed(1) + 'x（ホイール/ピンチ拡大・ドラッグ移動）';
          const isTransformed = (Math.abs(viewZoom - 1.0) > 0.03) || (Math.abs(panX) > 4) || (Math.abs(panY) > 4);
          floatingReset.classList.toggle('visible', isTransformed);
        }}

        function resetView() {{
          viewZoom = 1.0;
          panX = 0.0;
          panY = 0.0;
          updateZoomBadge();
          drawFrames();
        }}

        function zoomAt(cx, cy, factor) {{
          const newZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, viewZoom * factor));
          const ratio = newZoom / viewZoom;
          panX = cx - (cx - panX) * ratio;
          panY = cy - (cy - panY) * ratio;
          viewZoom = newZoom;
          clampPan();
          updateZoomBadge();
          drawFrames();
        }}

        function toScreen(x, y) {{
          const bx = baseOx + (x - D.bounds[0]) * baseScale;
          const by = baseOy + (D.bounds[3] - y) * baseScale * D.yScale;
          return [bx * viewZoom + panX, by * viewZoom + panY];
        }}

        function resizeCanvas() {{
          const rect = cv.getBoundingClientRect();
          W = Math.max(300, Math.floor(rect.width));
          H = Math.max(200, Math.floor(rect.height));
          cv.width = W * dpr;
          cv.height = H * dpr;
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

          const bw = D.bounds[1] - D.bounds[0];
          const bh = (D.bounds[3] - D.bounds[2]) * D.yScale;
          baseScale = Math.min((W - 24) / bw, (H - 24) / bh);
          baseOx = (W - bw * baseScale) / 2;
          baseOy = (H - bh * baseScale) / 2;
        }}

        function drawCourseVector() {{
          const sScale = baseScale * viewZoom;
          ctx.fillStyle = '#1d2b1d';
          ctx.fillRect(0, 0, W, H);

          for (const cb of D.curbs) {{
            ctx.beginPath();
            for (let k = 0; k < cb.pts.length; k++) {{
              const p = cb.pts[k];
              const [sx, sy] = toScreen(p[0], p[1]);
              if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
            }}
            ctx.closePath();
            ctx.fillStyle = cb.color;
            ctx.fill();
          }}

          ctx.beginPath();
          for (let i = 0; i < D.lx.length; i++) {{
            const [sx, sy] = toScreen(D.lx[i], D.ly[i]);
            if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          }}
          for (let i = D.rx.length - 1; i >= 0; i--) {{
            const [sx, sy] = toScreen(D.rx[i], D.ry[i]);
            ctx.lineTo(sx, sy);
          }}
          ctx.closePath();
          ctx.fillStyle = '#2f333a';
          ctx.fill();

          ctx.strokeStyle = 'rgba(255, 255, 255, 0.88)';
          ctx.lineWidth = Math.min(2.2, Math.max(1.0, 1.3 * Math.pow(viewZoom, 0.25)));
          ctx.beginPath();
          for (let i = 0; i < D.lx.length; i++) {{
            const [sx, sy] = toScreen(D.lx[i], D.ly[i]);
            if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          }}
          ctx.closePath();
          ctx.stroke();

          ctx.beginPath();
          for (let i = 0; i < D.rx.length; i++) {{
            const [sx, sy] = toScreen(D.rx[i], D.ry[i]);
            if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          }}
          ctx.closePath();
          ctx.stroke();

          for (const ls of D.losses) {{
            ctx.beginPath();
            for (let k = 0; k < ls.pts.length; k++) {{
              const p = ls.pts[k];
              const [sx, sy] = toScreen(p[0], p[1]);
              if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
            }}
            ctx.strokeStyle = ls.color;
            ctx.globalAlpha = 0.55;
            ctx.lineWidth = Math.max(3.5, Math.min(18.0, D.trackWidth * sScale * 0.42));
            ctx.stroke();
            ctx.globalAlpha = 1.0;
          }}

          if (D.showTgt) {{
            ctx.beginPath();
            ctx.setLineDash([6, 4]);
            for (let i = 0; i < D.xt.length; i++) {{
              const [sx, sy] = toScreen(D.xt[i], D.yt[i]);
              if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
            }}
            ctx.strokeStyle = 'rgba(255, 213, 79, 0.85)';
            ctx.lineWidth = Math.min(2.6, Math.max(1.3, 1.5 * Math.pow(viewZoom, 0.15)));
            ctx.stroke();
            ctx.setLineDash([]);
          }}

          ctx.beginPath();
          for (let i = 0; i < D.xr.length; i++) {{
            const [sx, sy] = toScreen(D.xr[i], D.yr[i]);
            if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          }}
          ctx.strokeStyle = '#38d39f';
          ctx.lineWidth = Math.min(3.0, Math.max(1.6, 1.8 * Math.pow(viewZoom, 0.15)));
          ctx.stroke();

          const [sf1x, sf1y] = toScreen(D.sf[0][0], D.sf[0][1]);
          const [sf2x, sf2y] = toScreen(D.sf[1][0], D.sf[1][1]);
          ctx.beginPath();
          ctx.moveTo(sf1x, sf1y); ctx.lineTo(sf2x, sf2y);
          ctx.strokeStyle = '#f5c542';
          ctx.lineWidth = 3.5;
          ctx.stroke();

          ctx.font = 'bold 10px sans-serif';
          const halfTrackPx = (D.trackWidth * sScale) * 0.5;
          const offsetPx = Math.max(26, halfTrackPx + 22);
          for (const c of D.corners) {{
            const [ax, ay] = toScreen(c.x, c.y);
            if (ax < -120 || ax > W + 120 || ay < -120 || ay > H + 120) continue;

            const dxS = c.ox;
            const dyS = -c.oy * D.yScale;
            const dLen = Math.max(0.001, Math.hypot(dxS, dyS));
            const ux = dxS / dLen;
            const uy = dyS / dLen;

            const lx = ax + ux * offsetPx;
            const ly = ay + uy * offsetPx;

            ctx.beginPath();
            ctx.moveTo(ax, ay);
            ctx.lineTo(lx, ly);
            ctx.strokeStyle = c.color;
            ctx.globalAlpha = 0.72;
            ctx.lineWidth = 1.0;
            ctx.stroke();
            ctx.globalAlpha = 1.0;

            ctx.fillStyle = c.color;
            ctx.beginPath();
            ctx.arc(ax, ay, 3.0, 0, Math.PI * 2);
            ctx.fill();

            const txt = c.name + ' ' + c.text;
            const tw = ctx.measureText(txt).width + 8;
            ctx.fillStyle = 'rgba(17,19,24,0.92)';
            ctx.fillRect(lx - tw / 2, ly - 8, tw, 16);
            ctx.strokeStyle = c.color;
            ctx.lineWidth = 1.1;
            ctx.strokeRect(lx - tw / 2, ly - 8, tw, 16);
            ctx.fillStyle = c.color;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(txt, lx, ly);
          }}
        }}

        let curTimeRef = D.tr[D.initIdx];
        let curTimeTgt = D.tt[D.initIdx];
        let playRef = false;
        let playTgt = false;
        let lastTs = null;

        function accelMarkerStyle(gVal, vDelta, vTrend) {{
          const isDecelBySpeed = (vDelta < -0.35 && vTrend < -0.25);
          const isAccelBySpeed = (vDelta >= -0.20 || vTrend >= 0.05);

          if (gVal < -0.18 && isDecelBySpeed) {{
            return {{ fill: '#ef4444', stroke: '#ffffff', text: '#f87171' }};
          }}
          if (gVal >= -0.18 && isAccelBySpeed) {{
            return {{ fill: '#22c55e', stroke: '#ffffff', text: '#4ade80' }};
          }}
          if (vTrend < -0.5) {{
            return {{ fill: '#ef4444', stroke: '#ffffff', text: '#f87171' }};
          }}
          return {{ fill: '#22c55e', stroke: '#ffffff', text: '#4ade80' }};
        }}

        function interpAtTime(tArr, xArr, yArr, vArr, gArr, tVal) {{
          let i = D.startIdx;
          while (i < D.endIdx && tArr[i + 1] < tVal) i++;
          const i2 = Math.min(i + 1, D.endIdx);
          const iPrev = Math.max(i - 4, D.startIdx);
          const iNext = Math.min(i + 4, D.endIdx);
          const dt = Math.max(0.0001, tArr[i2] - tArr[i]);
          const f = Math.max(0, Math.min(1, (tVal - tArr[i]) / dt));
          const x = xArr[i] + (xArr[i2] - xArr[i]) * f;
          const y = yArr[i] + (yArr[i2] - yArr[i]) * f;
          const v = vArr[i] + (vArr[i2] - vArr[i]) * f;
          const g = gArr[i] + (gArr[i2] - gArr[i]) * f;
          const dv = vArr[i2] - vArr[i];
          const vTrend = vArr[iNext] - vArr[iPrev];

          // スクリーン座標系での進行方向ベクトルから角度を算出
          const dirA = Math.max(i - 1, D.startIdx);
          const dirB = Math.min(i + 2, D.endIdx);
          const [sAx, sAy] = toScreen(xArr[dirA], yArr[dirA]);
          const [sBx, sBy] = toScreen(xArr[dirB], yArr[dirB]);
          const angle = Math.atan2(sBy - sAy, sBx - sAx);

          return {{ i, x, y, v, g, dv, vTrend, angle }};
        }}

        function drawMarker(pt, tag, ringColor) {{
          const mStyle = accelMarkerStyle(pt.g, pt.dv, pt.vTrend);
          const [sx, sy] = toScreen(pt.x, pt.y);

          if (tag === 'T') {{
            // ターゲット: 進行方向に頂点が向く二等辺三角形
            ctx.save();
            ctx.translate(sx, sy);
            ctx.rotate(pt.angle);
            ctx.beginPath();
            ctx.moveTo(11.0, 0);     // 頂点（進行方向）
            ctx.lineTo(-8.0, 6.0);   // 後方右
            ctx.lineTo(-8.0, -6.0);  // 後方左
            ctx.closePath();
            ctx.fillStyle = mStyle.fill;
            ctx.fill();
            ctx.lineWidth = 2.0;
            ctx.strokeStyle = ringColor;
            ctx.stroke();
            ctx.restore();
          }} else {{
            // リファレンス: 丸（●）
            ctx.beginPath();
            ctx.arc(sx, sy, 7.0, 0, Math.PI * 2);
            ctx.fillStyle = mStyle.fill;
            ctx.fill();
            ctx.lineWidth = 2.2;
            ctx.strokeStyle = ringColor;
            ctx.stroke();
          }}

          const label = tag + ' ' + Math.round(pt.v) + ' km/h';
          ctx.font = 'bold 11px sans-serif';
          const lw = ctx.measureText(label).width + 10;
          const ly = tag === 'R' ? sy - 22 : sy + 22;
          ctx.fillStyle = 'rgba(17,19,24,0.92)';
          ctx.fillRect(sx - lw / 2, ly - 9, lw, 18);
          ctx.strokeStyle = ringColor;
          ctx.lineWidth = 1.2;
          ctx.strokeRect(sx - lw / 2, ly - 9, lw, 18);
          ctx.fillStyle = mStyle.text;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(label, sx, ly);
        }}

        function drawFrames() {{
          const ptR = interpAtTime(D.tr, D.xr, D.yr, D.vr, D.gr, curTimeRef);
          const ptT = interpAtTime(D.tt, D.xt, D.yt, D.vt, D.gt, curTimeTgt);

          drawCourseVector();

          if (D.showTgt) {{
            drawMarker(ptT, 'T', '#ffd54f');
          }}
          drawMarker(ptR, 'R', '#ffffff');

          slider.value = ptR.i;
          spdBadge.textContent = 'R:' + Math.round(ptR.v) + ' / T:' + Math.round(ptT.v);
        }}

        cv.addEventListener('wheel', (e) => {{
          e.preventDefault();
          const rect = cv.getBoundingClientRect();
          const cx = e.clientX - rect.left;
          const cy = e.clientY - rect.top;
          const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
          zoomAt(cx, cy, factor);
        }}, {{ passive: false }});

        let dragging = false, lastMX = 0, lastMY = 0;
        cv.addEventListener('mousedown', (e) => {{
          dragging = true; lastMX = e.clientX; lastMY = e.clientY;
        }});
        window.addEventListener('mousemove', (e) => {{
          if (!dragging) return;
          panX += e.clientX - lastMX;
          panY += e.clientY - lastMY;
          lastMX = e.clientX; lastMY = e.clientY;
          clampPan();
          updateZoomBadge();
          drawFrames();
        }});
        window.addEventListener('mouseup', () => {{ dragging = false; }});

        cv.addEventListener('dblclick', resetView);

        let tMode = null, lastTX = 0, lastTY = 0, lastPinchDist = 0, lastTapTs = 0;
        function pinchDist(t1, t2) {{
          return Math.hypot(t2.clientX - t1.clientX, t2.clientY - t1.clientY);
        }}
        cv.addEventListener('touchstart', (e) => {{
          if (e.touches.length === 1) {{
            const now = Date.now();
            if (now - lastTapTs < 280) {{
              resetView();
              lastTapTs = 0;
              return;
            }}
            lastTapTs = now;
            tMode = 'pan';
            lastTX = e.touches[0].clientX;
            lastTY = e.touches[0].clientY;
          }} else if (e.touches.length === 2) {{
            tMode = 'pinch';
            lastPinchDist = pinchDist(e.touches[0], e.touches[1]);
          }}
        }}, {{ passive: false }});
        cv.addEventListener('touchmove', (e) => {{
          e.preventDefault();
          if (tMode === 'pan' && e.touches.length === 1) {{
            panX += e.touches[0].clientX - lastTX;
            panY += e.touches[0].clientY - lastTY;
            lastTX = e.touches[0].clientX;
            lastTY = e.touches[0].clientY;
            clampPan();
            updateZoomBadge();
            drawFrames();
          }} else if (tMode === 'pinch' && e.touches.length === 2) {{
            const rect = cv.getBoundingClientRect();
            const cx = (e.touches[0].clientX + e.touches[1].clientX) / 2 - rect.left;
            const cy = (e.touches[0].clientY + e.touches[1].clientY) / 2 - rect.top;
            const d = pinchDist(e.touches[0], e.touches[1]);
            if (lastPinchDist > 5) {{
              zoomAt(cx, cy, d / lastPinchDist);
            }}
            lastPinchDist = d;
          }}
        }}, {{ passive: false }});
        cv.addEventListener('touchend', () => {{ tMode = null; }});

        document.getElementById('zoomIn').onclick = () => zoomAt(W / 2, H / 2, 1.35);
        document.getElementById('zoomOut').onclick = () => zoomAt(W / 2, H / 2, 1 / 1.35);
        document.getElementById('zoomReset').onclick = resetView;
        floatingReset.onclick = resetView;

        function setActiveBtn(mode) {{
          document.getElementById('playRef').classList.toggle('active', mode === 'ref');
          document.getElementById('playTgt').classList.toggle('active', mode === 'tgt');
          document.getElementById('playBoth').classList.toggle('active', mode === 'both');
        }}

        // ズーム倍率にかかわらず、常に実時間1.0x（現実の1秒＝ログの1秒）で進行
        function tick(ts) {{
          if (!playRef && !playTgt) {{ lastTs = null; return; }}
          if (lastTs !== null) {{
            const elapsedSec = Math.min((ts - lastTs) / 1000, 0.05);
            if (playRef) {{
              curTimeRef += elapsedSec;
              if (curTimeRef >= D.tr[D.endIdx]) curTimeRef = D.tr[D.startIdx];
            }}
            if (playTgt) {{
              curTimeTgt += elapsedSec;
              if (curTimeTgt >= D.tt[D.endIdx]) curTimeTgt = D.tt[D.startIdx];
            }}
          }}
          lastTs = ts;
          drawFrames();
          requestAnimationFrame(tick);
        }}

        document.getElementById('playRef').onclick = () => {{
          playRef = true; playTgt = false; setActiveBtn('ref');
          lastTs = null; requestAnimationFrame(tick);
        }};
        document.getElementById('playTgt').onclick = () => {{
          playRef = false; playTgt = true; setActiveBtn('tgt');
          lastTs = null; requestAnimationFrame(tick);
        }};
        document.getElementById('playBoth').onclick = () => {{
          playRef = true; playTgt = true; setActiveBtn('both');
          lastTs = null; requestAnimationFrame(tick);
        }};
        document.getElementById('pauseBtn').onclick = () => {{
          playRef = false; playTgt = false; setActiveBtn('none'); lastTs = null;
        }};
        slider.oninput = () => {{
          playRef = false; playTgt = false; setActiveBtn('none'); lastTs = null;
          const idx = parseInt(slider.value);
          curTimeRef = D.tr[idx];
          curTimeTgt = D.tt[idx];
          drawFrames();
        }};

        window.addEventListener('resize', () => {{ resizeCanvas(); drawFrames(); }});
        resizeCanvas();
        updateZoomBadge();
        drawFrames();
      </script>
    </body>
    </html>
    """
    components.html(html, height=canvas_h + 62, scrolling=False)

def plot_multichannel_telemetry(
    dist, channels_cfg, current_idx=0, delta_t=None, compact_layout=False, focus_dist_range=None
):
    channels = [
        {"name": "速度 (— 実線:リファレンス / ┄ 点線:ターゲット)", "data": channels_cfg.get("speed_kmh"), "data2": channels_cfg.get("speed_kmh_tgt"), "color": "#4fc3f7", "unit": "km/h", "is_speed": True},
    ]
    if delta_t is not None:
        channels.append({"name": "Delta-T (— 実線:ターゲット - リファレンス)", "data": delta_t, "data2": None, "color": "#ffd54f", "unit": "s"})
    if channels_cfg.get("rpm") is not None:
        channels.append({"name": "エンジン回転数 (— リファレンス / ┄ ターゲット)", "data": channels_cfg["rpm"], "data2": channels_cfg.get("rpm_tgt"), "color": "#ffb74d", "unit": "rpm"})
    if channels_cfg.get("throttle") is not None:
        channels.append({"name": "スロットル開度 (— リファレンス / ┄ ターゲット)", "data": channels_cfg["throttle"], "data2": channels_cfg.get("throttle_tgt"), "color": "#aed581", "unit": "%"})
    if channels_cfg.get("longitudinal_acc") is not None:
        channels.append({"name": "前後G (— リファレンス / ┄ ターゲット)", "data": channels_cfg["longitudinal_acc"], "data2": channels_cfg.get("longitudinal_acc_tgt"), "color": "#e0e0e0", "unit": "G", "type": "filled_g"})
    if channels_cfg.get("lateral_acc") is not None:
        channels.append({"name": "横G (— リファレンス / ┄ ターゲット)", "data": channels_cfg["lateral_acc"], "data2": channels_cfg.get("lateral_acc_tgt"), "color": "#80cbc4", "unit": "G"})
    if channels_cfg.get("afr") is not None:
        channels.append({"name": "空燃比 (— リファレンス / ┄ ターゲット)", "data": channels_cfg["afr"], "data2": channels_cfg.get("afr_tgt"), "color": "#f06292", "unit": "AFR"})
    if channels_cfg.get("coolant_temp") is not None:
        channels.append({"name": "水温 (— リファレンス / ┄ ターゲット)", "data": channels_cfg["coolant_temp"], "data2": channels_cfg.get("coolant_temp_tgt"), "color": "#ef5350", "unit": "°C"})

    fig = make_subplots(
        rows=len(channels), cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035 if compact_layout else 0.03,
        subplot_titles=[ch["name"] for ch in channels],
    )

    curr_d = dist[current_idx] if current_idx < len(dist) else dist[-1]

    for idx, ch in enumerate(channels, start=1):
        y_data = np.asarray(ch["data"], dtype=float)
        color = ch["color"]

        if ch.get("type") == "filled_g":
            fig.add_trace(go.Scattergl(x=dist, y=np.where(y_data > 0, y_data, 0), mode="lines", line=dict(width=0), fill="tozeroy", fillcolor="rgba(56,211,159,0.20)", hoverinfo="skip", showlegend=False), row=idx, col=1)
            fig.add_trace(go.Scattergl(x=dist, y=np.where(y_data < 0, y_data, 0), mode="lines", line=dict(width=0), fill="tozeroy", fillcolor="rgba(255,92,92,0.20)", hoverinfo="skip", showlegend=False), row=idx, col=1)
            fig.add_hline(y=0, line_width=0.7, line_color="rgba(255,255,255,0.25)", row=idx, col=1)

        if ch.get("is_speed") and ch.get("data2") is not None:
            y_data2 = np.asarray(ch["data2"], dtype=float)
            dv_arr = y_data2 - y_data
            status_arr = [speed_diff_status(v, thresh=0.2) for v in dv_arr]
            customdata = np.stack([y_data2, dv_arr, status_arr], axis=-1)
            fig.add_trace(go.Scattergl(
                x=dist, y=y_data, mode="lines",
                line=dict(color=color, width=1.8, dash="solid"),
                name="リファレンス(実線)",
                customdata=customdata,
                hovertemplate=(
                    "距離: %{x:.0f} m<br>"
                    "リファレンス(実線): %{y:.1f} km/h<br>"
                    "ターゲット(点線): %{customdata[0]:.1f} km/h<br>"
                    "速度差: %{customdata[1]:+.1f} km/h (%{customdata[2]})"
                    "<extra></extra>"
                ),
                showlegend=False,
            ), row=idx, col=1)
            fig.add_trace(go.Scattergl(
                x=dist, y=y_data2, mode="lines",
                line=dict(color="#ff5c5c", width=1.4, dash="dot"),
                name="ターゲット(点線)",
                hoverinfo="skip",
                showlegend=False,
            ), row=idx, col=1)
        else:
            fig.add_trace(go.Scattergl(
                x=dist, y=y_data, mode="lines",
                line=dict(color=color, width=1.8, dash="solid"),
                name="リファレンス(実線)",
                hovertemplate=f"リファレンス(実線): %{{y:.2f}} {ch['unit']}<extra></extra>",
                showlegend=False,
            ), row=idx, col=1)

            if ch.get("data2") is not None:
                y_data2 = np.asarray(ch["data2"], dtype=float)
                fig.add_trace(go.Scattergl(
                    x=dist, y=y_data2, mode="lines",
                    line=dict(color="#ff5c5c", width=1.4, dash="dot"),
                    name="ターゲット(点線)",
                    hovertemplate=f"ターゲット(点線): %{{y:.2f}} {ch['unit']}<extra></extra>",
                    showlegend=False,
                ), row=idx, col=1)

        curr_v = y_data[current_idx] if current_idx < len(y_data) else y_data[-1]
        fig.add_trace(go.Scattergl(x=[curr_d], y=[curr_v], mode="markers", marker=dict(size=7, color="white", line=dict(color=color, width=2)), hoverinfo="skip", showlegend=False), row=idx, col=1)

        fig.add_vline(x=curr_d, line_width=1.0, line_dash="dash", line_color="rgba(255,255,255,0.45)", row=idx, col=1)

        fig.update_yaxes(title_text=ch["unit"], title_font=dict(size=9, color="#aaaaaa"), tickfont=dict(size=8, color="#aaaaaa"), showgrid=True, gridcolor="rgba(255,255,255,0.08)", row=idx, col=1)

    max_d = float(dist[-1]) if len(dist) > 0 else 1000.0
    min_d = float(dist[0]) if len(dist) > 0 else 0.0

    if focus_dist_range is not None:
        margin_m = 100.0
        x_start = max(min_d, float(focus_dist_range[0]) - margin_m)
        x_end = min(max_d, float(focus_dist_range[1]) + margin_m)
    else:
        x_start, x_end = min_d, max_d

    last_row = len(channels)
    fig.update_xaxes(range=[x_start, x_end], row=last_row, col=1)
    fig.update_xaxes(
        title_text="距離 (m)",
        row=last_row, col=1,
        rangeslider=dict(
            visible=True,
            thickness=0.06,
            bgcolor="#1a1d24",
            bordercolor="#444b5a",
            borderwidth=1,
        ),
    )

    fig.update_xaxes(
        showspikes=True,
        spikemode="across+toaxis",
        spikesnap="cursor",
        spikedash="solid",
        spikecolor="rgba(255, 255, 255, 0.9)",
        spikethickness=1.5,
    )

    row_h = 122 if compact_layout else 135
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111318",
        plot_bgcolor="#111318",
        height=row_h * len(channels) + 120,
        margin=dict(l=40 if compact_layout else 45, r=12 if compact_layout else 15, t=28, b=95),
        autosize=True,
        hovermode="x",
        hoverlabel=dict(
            bgcolor="rgba(17, 19, 24, 0.95)",
            bordercolor="#444b5a",
            font=dict(size=10 if compact_layout else 11, color="#e6edf3"),
            align="left",
        ),
        spikedistance=-1,
        hoverdistance=-1,
        dragmode="pan",
    )
    fig.update_annotations(font=dict(size=10 if compact_layout else 11, color="#d0d7de"))
    return fig

def find_nearest_corner_name(start_m, end_m, corner_defs):
    if not corner_defs:
        return "区間外"
    mid_m = (start_m + end_m) / 2.0
    overlaps = [name for name, d_s, d_e in corner_defs if not (end_m < d_s or start_m > d_e)]
    if overlaps:
        return "・".join(overlaps)
    best_name = min(corner_defs, key=lambda c: abs((c[1] + c[2]) / 2.0 - mid_m))[0]
    return f"{best_name}付近"

def extract_straight_acceleration_comparison(
    df_ref: pd.DataFrame, df_tgt: pd.DataFrame, straight_defs: list
) -> list[dict]:
    if not straight_defs:
        return []

    def _seg_stats(df_lap: pd.DataFrame, d_start: float, d_end: float):
        dist = df_lap["distance_traveled"].values
        spd = df_lap["speed_kmh"].values
        mask = (dist >= d_start) & (dist <= d_end)
        if np.sum(mask) < 3:
            return None, None
        seg_spd = spd[mask]
        return float(seg_spd[0]), float(np.max(seg_spd))

    rows = []
    for name, d_start, d_end in straight_defs:
        label = "メインストレート" if name == "ホームストレート" else name
        if label not in ("メインストレート", "西ストレート"):
            continue
        ref_entry, ref_max = _seg_stats(df_ref, d_start, d_end)
        tgt_entry, tgt_max = _seg_stats(df_tgt, d_start, d_end)
        if ref_entry is None and tgt_entry is None:
            continue

        entry_diff = (
            f"{tgt_entry - ref_entry:+.1f}"
            if (ref_entry is not None and tgt_entry is not None)
            else "-"
        )
        max_diff = (
            f"{tgt_max - ref_max:+.1f}"
            if (ref_max is not None and tgt_max is not None)
            else "-"
        )

        rows.append({
            "区間": label,
            "リファレンス進入 (km/h)": round(ref_entry, 1) if ref_entry is not None else "-",
            "フォーカス進入 (km/h)": round(tgt_entry, 1) if tgt_entry is not None else "-",
            "進入差 (km/h)": entry_diff,
            "リファレンス最高速 (km/h)": round(ref_max, 1) if ref_max is not None else "-",
            "フォーカス最高速 (km/h)": round(tgt_max, 1) if tgt_max is not None else "-",
            "最高速差 (km/h)": max_diff,
        })
    return rows

def extract_corner_comparisons(grid_dist, v_ref, v_tgt, dt_arr, corner_defs):
    results = []
    if not corner_defs:
        return results
    diffs = np.diff(grid_dist)
    valid_diffs = diffs[(diffs > 0) & np.isfinite(diffs)]
    step_m = float(np.median(valid_diffs)) if len(valid_diffs) > 0 else 1.0

    for name, d_s, d_e in corner_defs:
        mask = (grid_dist >= d_s) & (grid_dist <= d_e)
        if np.sum(mask) < 3:
            continue
        idxs = np.where(mask)[0]
        v_r = v_ref[idxs]
        v_t = v_tgt[idxs]
        min_r_i = int(np.argmin(v_r))
        min_t_i = int(np.argmin(v_t))
        sec_loss = float(dt_arr[idxs[-1]] - dt_arr[idxs[0]])

        results.append({
            "corner": name,
            "start_m": int(grid_dist[idxs[0]]),
            "end_m": int(grid_dist[idxs[-1]]),
            "time_loss_sec": round(sec_loss, 3),
            "entry_ref": round(float(v_r[0]), 1),
            "entry_tgt": round(float(v_t[0]), 1),
            "entry_diff": round(float(v_t[0] - v_r[0]), 1),
            "bottom_ref": round(float(v_r[min_r_i]), 1),
            "bottom_tgt": round(float(v_t[min_t_i]), 1),
            "bottom_diff": round(float(v_t[min_t_i] - v_r[min_r_i]), 1),
            "bottom_pos_diff_m": round(float((min_t_i - min_r_i) * step_m), 1),
            "exit_ref": round(float(v_r[-1]), 1),
            "exit_tgt": round(float(v_t[-1]), 1),
            "exit_diff": round(float(v_t[-1] - v_r[-1]), 1),
        })
    return results

def build_corner_loss_ranking_and_table(corner_comps: list[dict]) -> tuple[list[dict], pd.DataFrame]:
    if not corner_comps:
        return [], pd.DataFrame()

    sorted_by_loss = sorted(
        corner_comps,
        key=lambda c: (c["time_loss_sec"] > 0, abs(c["time_loss_sec"]), c["time_loss_sec"]),
        reverse=True,
    )
    top3 = [{**c, "rank": rank} for rank, c in enumerate(sorted_by_loss[:3], start=1)]

    table_rows = []
    for c in corner_comps:
        diff_sec = c["time_loss_sec"]
        if diff_sec > 0.005:
            judge = "遅れ (+)"
        elif diff_sec < -0.005:
            judge = "速い (-)"
        else:
            judge = "同等"

        table_rows.append({
            "コーナー": c["corner"],
            "区間 (m)": f"{c['start_m']}〜{c['end_m']}",
            "判定": judge,
            "タイム差 (秒)": f"{diff_sec:+.3f}",
            "リファレンス進入": c["entry_ref"],
            "フォーカス進入": c["entry_tgt"],
            "進入差": f"{c['entry_diff']:+.1f}",
            "リファレンスボトム": c["bottom_ref"],
            "フォーカスボトム": c["bottom_tgt"],
            "ボトム差": f"{c['bottom_diff']:+.1f}",
            "ボトム位置ズレ (m)": f"{c['bottom_pos_diff_m']:+.1f}",
            "リファレンス脱出": c["exit_ref"],
            "フォーカス脱出": c["exit_tgt"],
            "脱出差": f"{c['exit_diff']:+.1f}",
        })

    return top3, pd.DataFrame(table_rows)

@st.cache_data(show_spinner=False)
def compute_theoretical_best(_df, corner_defs, ref_sess, lap_ref_num):
    if not corner_defs or _df is None or _df.empty:
        return None

    sectors = []
    groups = list(_df.groupby(['session_name', 'lap_number'], sort=True))
    ref_sector_times = {}
    ref_lap_total_sec = np.nan

    for (sess, lap), d in groups:
        if sess == ref_sess and int(lap) == int(lap_ref_num):
            if 'elapsed_time' in d.columns and d['elapsed_time'].notna().sum() > 2:
                ref_lap_total_sec = float(d['elapsed_time'].max() - d['elapsed_time'].min())
            break

    total_theo_best_sec = 0.0

    for name, d_s, d_e in corner_defs:
        best_t = np.inf
        best_label = '-'
        best_min_spd = np.nan
        for (sess, lap), d in groups:
            if len(d) < 10 or 'elapsed_time' not in d.columns:
                continue
            d_sorted = d.sort_values('distance_traveled')
            d_norm = d_sorted['distance_traveled'].values - d_sorted['distance_traveled'].iloc[0]
            mask = (d_norm >= d_s) & (d_norm <= d_e)
            if np.sum(mask) < 3:
                continue
            t_vals = d_sorted['elapsed_time'].values[mask]
            sec_t = float(t_vals[-1] - t_vals[0])
            if sec_t <= 0 or not np.isfinite(sec_t):
                continue
            min_spd = float(np.min(d_sorted['speed_kmh'].values[mask]))

            if sess == ref_sess and int(lap) == int(lap_ref_num):
                ref_sector_times[name] = (sec_t, min_spd)
            if sec_t < best_t:
                best_t = sec_t
                best_label = f'{sess} L{int(lap)}'
                best_min_spd = min_spd

        if np.isfinite(best_t):
            total_theo_best_sec += best_t
            ref_t, ref_spd = ref_sector_times.get(name, (np.nan, np.nan))
            diff_t = ref_t - best_t if pd.notna(ref_t) else np.nan
            sectors.append({
                '区間': name,
                '最速ラップ': best_label,
                '理論ベスト(秒)': round(best_t, 3),
                'リファレンス(秒)': round(ref_t, 3) if pd.notna(ref_t) else '-',
                '伸びしろ(秒)': round(diff_t, 3) if pd.notna(diff_t) else '-',
                '最速ボトム(km/h)': round(best_min_spd, 1),
                'リファレンスボトム(km/h)': round(ref_spd, 1) if pd.notna(ref_spd) else '-',
            })

    total_gain = (ref_lap_total_sec - total_theo_best_sec) if pd.notna(ref_lap_total_sec) else np.nan

    return {
        'sectors': sectors,
        'total_gain_sec': round(total_gain, 3) if pd.notna(total_gain) else 0.0,
        'ref_lap_sec': ref_lap_total_sec,
        'theo_best_sec': total_theo_best_sec,
    }

def extract_coaching_features(grid_dist, v_ref, v_tgt, dt_arr, window_m=150, corner_defs=None):
    if len(grid_dist) < 5:
        return []

    diffs = np.diff(grid_dist)
    valid_diffs = diffs[(diffs > 0) & np.isfinite(diffs)]
    step_m = float(np.median(valid_diffs)) if len(valid_diffs) > 0 else 1.0
    step_m = max(step_m, 0.1)
    w_idx = max(1, min(len(grid_dist) - 1, int(window_m / step_m)))

    dt_diff = np.zeros(len(dt_arr))
    dt_diff[w_idx:] = dt_arr[w_idx:] - dt_arr[:-w_idx]

    temp_diff = dt_diff.copy()
    top_segments = []
    for rank in range(1, 4):
        end_idx = int(np.argmax(temp_diff))
        loss = float(temp_diff[end_idx])
        if loss <= 0.01:
            break
        start_idx = max(0, end_idx - w_idx)
        v_ref_seg = v_ref[start_idx:end_idx]
        v_tgt_seg = v_tgt[start_idx:end_idx]
        min_ref_idx = int(np.argmin(v_ref_seg))
        min_tgt_idx = int(np.argmin(v_tgt_seg))

        top_segments.append({
            "rank": rank,
            "corner": find_nearest_corner_name(grid_dist[start_idx], grid_dist[end_idx], corner_defs),
            "start_m": int(grid_dist[start_idx]),
            "end_m": int(grid_dist[end_idx]),
            "time_loss_sec": round(loss, 3),
            "entry_speed_diff_kmh": round(float(v_tgt_seg[0] - v_ref_seg[0]), 1),
            "bottom_speed_diff_kmh": round(float(v_tgt_seg[min_tgt_idx] - v_ref_seg[min_ref_idx]), 1),
            "bottom_pos_diff_m": round(float((min_tgt_idx - min_ref_idx) * step_m), 1),
            "exit_speed_diff_kmh": round(float(v_tgt_seg[-1] - v_ref_seg[-1]), 1),
        })
        mask_start = max(0, start_idx - w_idx // 2)
        mask_end = min(len(temp_diff), end_idx + w_idx // 2)
        temp_diff[mask_start:mask_end] = -999.0
    return top_segments

def generate_driving_advice(segments, straight_comp, track_name, car_info):
    api_key = st.secrets.get("GEMINI_API_KEY") if "GEMINI_API_KEY" in st.secrets else os.environ.get("GEMINI_API_KEY")
    if not HAS_GENAI:
        return "エラー: `google-genai` パッケージがインストールされていません。"
    if not api_key:
        return "エラー: Secretsに `GEMINI_API_KEY` が設定されていません。"

    client = genai.Client(api_key=api_key)

    straight_text = ""
    if straight_comp:
        for row in straight_comp:
            straight_text += (
                f"- {row['区間']}: "
                f"進入 {row['フォーカス進入 (km/h)']} vs {row['リファレンス進入 (km/h)']} km/h (差 {row['進入差 (km/h)']}) / "
                f"最高速 {row['フォーカス最高速 (km/h)']} vs {row['リファレンス最高速 (km/h)']} km/h (差 {row['最高速差 (km/h)']})\n"
            )
    else:
        straight_text = "（定義されたストレート区間なし）\n"

    data_text = ""
    for s in segments:
        data_text += (
            f"\n【差 第{s['rank']}位】{s['corner']}（距離 {s['start_m']}m 〜 {s['end_m']}m / タイム差: {s['time_loss_sec']:+.3f}秒）\n"
            f"- 進入速度差: {s['entry_diff']:+.1f} km/h\n"
            f"- ボトム速度差: {s['bottom_diff']:+.1f} km/h (ボトム地点のズレ: {s['bottom_pos_diff_m']:+.1f} m ※プラスは奥)\n"
            f"- 脱出速度差: {s['exit_diff']:+.1f} km/h\n"
        )

    prompt = f"""
あなたは経験豊富なレーシングチームのチーフエンジニア兼ドライビングコーチです。
以下の走行データ比較（フォーカス vs リファレンス）をもとに、ドライバーがピットイン後3分で理解し、次の走行枠で試せる具体的なアドバイスを出力してください。
- コース: {track_name}
- 車両: {car_info}
- 符号はすべて (フォーカス - リファレンス) です。
※走行ライン（GPS横ズレ）に関する言及は不要です。速度・ブレーキング・立ち上がり加速のみに絞って評価してください。

【ストレート区間 速度比較（フォーカス vs リファレンス）】
{straight_text}

【コーナー別 タイム差が大きい上位区間】
{data_text}
"""
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text

def generate_theoretical_best_advice(theo_data, track_name, car_info):
    api_key = st.secrets.get("GEMINI_API_KEY") if "GEMINI_API_KEY" in st.secrets else os.environ.get("GEMINI_API_KEY")
    if not HAS_GENAI:
        return "エラー: `google-genai` パッケージがインストールされていません。"
    if not api_key:
        return "エラー: Secretsに `GEMINI_API_KEY` が設定されていません。"

    client = genai.Client(api_key=api_key)
    lines = ""
    for s in theo_data["sectors"]:
        lines += (
            f"- {s['区間']}: 最速 {s['理論ベスト(秒)']}s ({s['最速ラップ']}, ボトム {s['最速ボトム(km/h)']}km/h) "
            f"vs リファレンス {s['リファレンス(秒)']}s (ボトム {s['リファレンスボトム(km/h)']}km/h) → 伸びしろ {s['伸びしろ(秒)']}s\n"
        )

    prompt = f"""
あなたは経験豊富なレーシングチームのチーフエンジニア兼ドライビングコーチです。
以下は、読み込んだ全ラップの各コーナー最速をつなぎ合わせた **「理論ベスト」とリファレンスの比較データ** です。
合計で **約 {theo_data['total_gain_sec']:.3f} 秒** の伸びしろがあります。
どのコーナーを優先して取り戻せば最も効率よくタイムを更新できるか、ドライバーに端的なアドバイスを出力してください。
- コース: {track_name}
- 車両: {car_info}
※走行ライン（GPS横ズレ）に関する言及は不要です。

【各コーナー 理論ベスト vs リファレンス】
{lines}
"""
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text

def generate_corner_advice(corner_data, track_name, car_info):
    api_key = st.secrets.get("GEMINI_API_KEY") if "GEMINI_API_KEY" in st.secrets else os.environ.get("GEMINI_API_KEY")
    if not HAS_GENAI:
        return "エラー: `google-genai` パッケージがインストールされていません。"
    if not api_key:
        return "エラー: Secretsに `GEMINI_API_KEY` が設定されていません。"

    client = genai.Client(api_key=api_key)
    c = corner_data
    prompt = f"""
あなたは経験豊富なレーシングチームのチーフエンジニア兼ドライビングコーチです。
以下の **「{c['corner']}」単独の走行データ比較**（フォーカス vs リファレンス）をもとに、
このコーナーでタイムを削るためにドライバーが次の走行枠で試すべき具体的な操作アドバイスを3行〜5行で端的に出力してください。
- コース: {track_name}
- 車両: {car_info}
- 符号はすべて (フォーカス - リファレンス) です。
※走行ライン（GPS横ズレ）に関する言及は不要です。ブレーキング・ボトムスピード・アクセルオンのタイミングのみに絞ってください。

【{c['corner']}（{c['start_m']}m 〜 {c['end_m']}m）のデータ】
- 区間タイム差: {c['time_loss_sec']:+.3f} 秒（※プラスは遅い）
- 進入速度: {c['entry_tgt']} vs {c['entry_ref']} km/h ({c['entry_diff']:+.1f} km/h)
- ボトム速度: {c['bottom_tgt']} vs {c['bottom_ref']} km/h ({c['bottom_diff']:+.1f} km/h)
- ボトム地点のズレ: {c['bottom_pos_diff_m']:+.1f} m（※プラスは奥）
- 脱出速度: {c['exit_tgt']} vs {c['exit_ref']} km/h ({c['exit_diff']:+.1f} km/h)
"""
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text

def sync_ref_from_sidebar():
    st.session_state.ref_id = st.session_state.sidebar_ref

def sync_tgt_from_sidebar():
    st.session_state.tgt_id = st.session_state.sidebar_tgt

# ==============================================================================
# サイドバー最上部に WHISK MOTORSPORT ロゴを常時表示（アップロード切替にも対応）
# ==============================================================================
uploaded_logo = st.sidebar.file_uploader(
    "ロゴ画像を設定 (.png / .jpg)",
    type=["png", "jpg", "jpeg"],
    key="logo_uploader",
)

logo_bytes = None
logo_mime = "jpeg"
if uploaded_logo is not None:
    logo_bytes = uploaded_logo.getvalue()
    ext = os.path.splitext(uploaded_logo.name)[1].lower().replace(".", "")
    logo_mime = "jpeg" if ext in ("jpg", "jpeg") else "png"
else:
    logo_bytes, logo_mime = _read_first_existing(LOGO_CANDIDATES)

# 画面左寄せ固定ロゴ（アップロードロゴ最優先・元画像の縦横比をそのまま維持）
if logo_bytes is not None:
    fixed_logo_bytes, fixed_logo_mime = logo_bytes, logo_mime
else:
    fixed_logo_bytes, fixed_logo_mime = _read_first_existing(FIXED_LOGO_CANDIDATES)

if fixed_logo_bytes:
    _b64_fixed_logo = base64.b64encode(fixed_logo_bytes).decode("utf-8")
    _fixed_logo_inner = f'<img src="data:image/{fixed_logo_mime};base64,{_b64_fixed_logo}" alt="WHISK MOTORSPORT" />'
else:
    _fixed_logo_inner = '<span class="whisk-topbar-text">WHISK MOTORSPORT</span>'

st.markdown(
    f"""
    <style>
    .whisk-topbar-logo {{
        position: fixed;
        top: 0.4rem;
        left: 3.4rem;
        z-index: 1000001;
        display: flex;
        align-items: center;
        pointer-events: none;
    }}
    .whisk-topbar-logo img {{
        height: auto;
        width: auto;
        max-height: 2.1rem;
        max-width: 240px;
        object-fit: contain;
        display: block;
    }}
    .whisk-topbar-text {{
        font-size: 0.95rem;
        font-weight: 900;
        font-style: italic;
        letter-spacing: 1px;
        color: #ffffff;
    }}
    @media (max-width: 768px) {{
        .whisk-topbar-logo {{
            top: 0.45rem;
            left: 3.0rem;
        }}
        .whisk-topbar-logo img {{
            max-height: 1.6rem;
            max-width: 170px;
        }}
    }}
    </style>
    <div class="whisk-topbar-logo">{_fixed_logo_inner}</div>
    """,
    unsafe_allow_html=True,
)

if logo_bytes:
    st.sidebar.image(logo_bytes, use_container_width=True)
else:
    st.sidebar.markdown(
        """
        <div style="background-color:#0b111a; border:1px solid #30363d; border-radius:8px; padding:12px 10px; text-align:center; margin-bottom:8px;">
          <div style="font-size:1.35rem; font-weight:900; font-style:italic; letter-spacing:2px; color:#ffffff; line-height:1.1;">WHISK</div>
          <div style="font-size:0.65rem; font-weight:600; letter-spacing:4px; color:#d0d7de; margin-top:2px;">MOTORSPORT</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
st.sidebar.caption("© 2027 WHISK MOTORSPORT")
st.sidebar.divider()

CACHE_DIR = "cache_logs"
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE_PATH = os.path.join(CACHE_DIR, "last_session.parquet")
CACHE_PKL_PATH = CACHE_PATH + ".pkl"

st.sidebar.header("1. コース・ログ設定")
selected_track = st.sidebar.selectbox("走行コース", list(TRACK_PRESETS.keys()))
track_info = TRACK_PRESETS[selected_track]
car_info = st.sidebar.text_input("車両情報", value=track_info["default_car"])
use_demo = st.sidebar.checkbox("デモデータで動かす", value=True)
view_profile = st.sidebar.selectbox("表示サイズ調整", ["自動（推奨）", "iPhone/スマホ最適化", "タブレット/PC標準"])

uploaded_files = st.sidebar.file_uploader(
    "複数セッション読込可 (.csv / .rcz)",
    type=["csv", "rcz"],
    accept_multiple_files=True,
    key="log_uploader",
)

if os.path.exists(CACHE_PATH) or os.path.exists(CACHE_PKL_PATH):
    if st.sidebar.button("🗑 保存済みログを消去", use_container_width=True):
        if os.path.exists(CACHE_PATH):
            os.remove(CACHE_PATH)
        if os.path.exists(CACHE_PKL_PATH):
            os.remove(CACHE_PKL_PATH)
        for k in ["ref_id", "tgt_id", "sidebar_ref", "sidebar_tgt", "hidden_laps", "lap_marks", "last_upload_sig", "curr_dist_m", "ai_target_mode", "zoom_corner_idx"]:
            if k in st.session_state:
                del st.session_state[k]
        if "d" in st.query_params:
            del st.query_params["d"]
        st.rerun()

current_upload_sig = tuple((uf.name, uf.size) for uf in uploaded_files) if uploaded_files else ()
if uploaded_files and st.session_state.get("last_upload_sig") != current_upload_sig:
    st.session_state.last_upload_sig = current_upload_sig
    for k in ["ref_id", "tgt_id", "sidebar_ref", "sidebar_tgt", "hidden_laps", "lap_marks", "curr_dist_m", "ai_target_mode", "zoom_corner_idx"]:
        if k in st.session_state:
            del st.session_state[k]
    if "d" in st.query_params:
        del st.query_params["d"]

df = None
if uploaded_files:
    dfs = []
    with st.spinner("アップロードされたログを解析・保存しています..."):
        for uf in uploaded_files:
            parsed = read_uploaded_log(uf)
            if parsed is not None and not parsed.empty:
                session_label = os.path.splitext(uf.name)[0]
                parsed["session_name"] = session_label
                dfs.append(parsed)
    if dfs:
        df = pd.concat(dfs, ignore_index=True)
        try:
            df.to_parquet(CACHE_PATH, index=False)
        except Exception:
            df.to_pickle(CACHE_PKL_PATH)
elif os.path.exists(CACHE_PATH):
    try:
        df = pd.read_parquet(CACHE_PATH)
    except Exception:
        pass
elif os.path.exists(CACHE_PKL_PATH):
    try:
        df = pd.read_pickle(CACHE_PKL_PATH)
    except Exception:
        pass
elif use_demo:
    df = generate_demo_df()

if df is None:
    st.info("左のサイドバーからCSV/RCZファイルを選択してください。")
    st.stop()

lap_summary, all_valid_ids, best_id = build_lap_summary(df)

if not all_valid_ids:
    st.error("有効なラップデータを抽出できませんでした。ログを確認してください。")
    st.stop()

if "hidden_laps" not in st.session_state:
    st.session_state.hidden_laps = set()

visible_ids = [lid for lid in all_valid_ids if lid not in st.session_state.hidden_laps]
if not visible_ids:
    st.session_state.hidden_laps.clear()
    visible_ids = all_valid_ids

if "ref_id" not in st.session_state or st.session_state.ref_id not in visible_ids:
    st.session_state.ref_id = best_id if best_id in visible_ids else visible_ids[0]
if "tgt_id" not in st.session_state or st.session_state.tgt_id not in visible_ids:
    default_tgt_idx = 0 if visible_ids.index(st.session_state.ref_id) != 0 else min(1, len(visible_ids) - 1)
    st.session_state.tgt_id = visible_ids[default_tgt_idx]
if "lap_marks" not in st.session_state:
    st.session_state.lap_marks = {}

st.session_state.sidebar_ref = st.session_state.ref_id
st.session_state.sidebar_tgt = st.session_state.tgt_id

st.sidebar.header("2. セッション・ラップ比較選択")
ref_id = st.sidebar.selectbox(
    "リファレンス (基準ラップ)", visible_ids,
    index=visible_ids.index(st.session_state.ref_id),
    key="sidebar_ref",
    on_change=sync_ref_from_sidebar,
)
tgt_id = st.sidebar.selectbox(
    "ターゲット (比較ラップ)", visible_ids,
    index=visible_ids.index(st.session_state.tgt_id),
    key="sidebar_tgt",
    on_change=sync_tgt_from_sidebar,
)

st.sidebar.header("3. 位置ズレ補正")
corner_offset_m = st.sidebar.slider("コーナー＆縁石位置補正 (m)", -2000, 2000, 0, step=20)
tgt_dist_offset = st.sidebar.slider("ターゲットの距離ズレ補正 (m)", -200, 200, 0, step=5)

st.sidebar.header("4. 擬似サーキット設定")
show_curbs = st.sidebar.checkbox("縁石を表示（イン・アウト両側）", value=True)
auto_scale_to_gps = st.sidebar.checkbox("GPSデータに合わせて縮尺＆縁石位置を自動調整", value=True)
y_scale_ratio = st.sidebar.slider("縦横スケール比率（上下縮尺調整）", 0.70, 1.30, 1.00, step=0.02)
default_tw = float(track_info.get("default_track_width", 12.0))
track_width_m = st.sidebar.slider("コース幅 (m)", 8.0, 25.0, default_tw, step=0.5)
curv_thresh = st.sidebar.slider("縁石の曲率しきい値（未定義コース用）", 0.002, 0.020, 0.008, step=0.001, format="%.3f")
curb_color_1 = st.sidebar.color_picker("縁石カラー1（自動生成時）", value="#e53935")
curb_color_2 = st.sidebar.color_picker("縁石カラー2（自動生成時）", value="#f5f5f5")

ref_sess, ref_lap_str = ref_id.split(" | Lap ")
tgt_sess, tgt_lap_str = tgt_id.split(" | Lap ")
lap_ref_num = int(ref_lap_str)
lap_tgt_num = int(tgt_lap_str)

(
    df_ref, df_tgt, grid_dist, v_ref_arr, v_tgt_arr,
    x_ref, y_ref, x_tgt, y_tgt, accel_state_ref
) = prepare_comparison_data(
    df, ref_sess, lap_ref_num, tgt_sess, lap_tgt_num,
    track_info["lat0"], track_info["lon0"], max_pts=450,
    tgt_dist_offset=tgt_dist_offset,
)

active_corners = [
    (name, d_s + corner_offset_m, d_e + corner_offset_m)
    for name, d_s, d_e in track_info["corners"]
]
active_curbs = [
    (c_name, d_s + corner_offset_m, d_e + corner_offset_m, side_str, col1, col2)
    for c_name, d_s, d_e, side_str, col1, col2 in track_info.get("curbs", [])
]

is_compact = (view_profile == "iPhone/スマホ最適化")

st.caption("📋 セッション・ラップ一覧（ボタンでリファレンス・ターゲット・非表示を切替）")

hc1, hc2, hc3, hc4, hc5, hc6 = st.columns([1.6, 0.55, 1.05, 0.85, 0.70, 2.55])
hc1.markdown("<div class='lap-table-row'><b>セッション</b></div>", unsafe_allow_html=True)
hc2.markdown("<div class='lap-table-row'><b>Lap</b></div>", unsafe_allow_html=True)
hc3.markdown("<div class='lap-table-row'><b>タイム</b></div>", unsafe_allow_html=True)
hc4.markdown("<div class='lap-table-row'><b>ベスト差</b></div>", unsafe_allow_html=True)
hc5.markdown("<div class='lap-table-row'><b>最高速</b></div>", unsafe_allow_html=True)
hc6.markdown("<div class='lap-table-row'><b>操作</b></div>", unsafe_allow_html=True)
st.markdown("<hr class='lap-divider'>", unsafe_allow_html=True)

visible_summary = lap_summary[~lap_summary["lap_id"].isin(st.session_state.hidden_laps)]

with st.container(height=260):
    for _, row in visible_summary.iterrows():
        lid = row["lap_id"]
        is_ref = (lid == st.session_state.ref_id)
        is_tgt = (lid == st.session_state.tgt_id)
        mark = st.session_state.lap_marks.get(lid, row["状態"])
        mark_badge = f" <code>{mark}</code>" if mark else ""

        c1, c2, c3, c4, c5, c6 = st.columns([1.6, 0.55, 1.05, 0.85, 0.70, 2.55])
        c1.markdown(f"<div class='lap-table-row'>{row['セッション']}</div>", unsafe_allow_html=True)
        c2.markdown(f"<div class='lap-table-row'>{row['Lap']}{mark_badge}</div>", unsafe_allow_html=True)
        time_html = f"<b>{row['タイム']}</b>" if is_ref else row["タイム"]
        c3.markdown(f"<div class='lap-table-row'>{time_html}</div>", unsafe_allow_html=True)
        c4.markdown(f"<div class='lap-table-row'>{row['ベスト差']}</div>", unsafe_allow_html=True)
        c5.markdown(f"<div class='lap-table-row'>{row['最高速']}</div>", unsafe_allow_html=True)

        b_col1, b_col2, b_col3 = c6.columns([1.35, 1.25, 0.45])
        if b_col1.button(
            "リファレンス" if not is_ref else "✓リファレンス",
            key=f"ref_{lid}",
            type="primary" if is_ref else "secondary",
            use_container_width=True,
        ):
            st.session_state.ref_id = lid
            st.rerun()

        if b_col2.button(
            "ターゲット" if not is_tgt else "✓ターゲット",
            key=f"tgt_{lid}",
            type="primary" if is_tgt else "secondary",
            use_container_width=True,
        ):
            st.session_state.tgt_id = lid
            st.rerun()

        if b_col3.button("×", key=f"hide_{lid}", help="このラップを非表示", use_container_width=True):
            st.session_state.hidden_laps.add(lid)
            st.rerun()

        st.markdown("<hr class='lap-divider'>", unsafe_allow_html=True)

mk0, mk1, mk2, mk3, mk4 = st.columns([1.2, 0.8, 0.8, 0.8, 3.0])
mk0.markdown("<div class='lap-table-row'><b>印を付ける</b></div>", unsafe_allow_html=True)
for col, tag in zip([mk1, mk2, mk3], ["OUT", "PIT", "IN"]):
    cur_mark = st.session_state.lap_marks.get(ref_id, "")
    if col.button(tag, key=f"mark_{tag}", type="primary" if cur_mark == tag else "secondary", use_container_width=True):
        st.session_state.lap_marks[ref_id] = "" if cur_mark == tag else tag
        st.rerun()

if st.session_state.hidden_laps:
    if mk4.button(f"👁 非表示のラップ ({len(st.session_state.hidden_laps)}件) をすべて再表示", use_container_width=False):
        st.session_state.hidden_laps.clear()
        st.rerun()

max_d_int = int(grid_dist[-1]) if len(grid_dist) > 0 else 100
if "curr_dist_m" not in st.session_state:
    st.session_state.curr_dist_m = min(600, max_d_int)

if "d" in st.query_params:
    try:
        q_d = int(st.query_params["d"])
        if 0 <= q_d <= max_d_int and q_d != st.session_state.curr_dist_m:
            st.session_state.curr_dist_m = q_d
    except ValueError:
        pass

st.session_state.curr_dist_m = max(0, min(st.session_state.curr_dist_m, max_d_int))
current_idx = int(np.argmin(np.abs(grid_dist - st.session_state.curr_dist_m)))
curr_d = grid_dist[current_idx]

dt_arr = df_tgt["elapsed_time"].values - df_ref["elapsed_time"].values
segments = extract_coaching_features(
    grid_dist, v_ref_arr, v_tgt_arr, dt_arr, corner_defs=active_corners
)
corner_comps = extract_corner_comparisons(grid_dist, v_ref_arr, v_tgt_arr, dt_arr, active_corners)
corner_top3, corner_all_df = build_corner_loss_ranking_and_table(corner_comps)
map_worst_segs = corner_top3 if corner_top3 else segments

focus_range = None
focus_dist_range = None
zoom_idx = st.session_state.get("zoom_corner_idx")
if zoom_idx is not None and 0 <= zoom_idx < len(active_corners):
    _, d_s, d_e = active_corners[zoom_idx]
    z_start_m = max(0.0, d_s - 40.0)
    z_end_m = min(float(grid_dist[-1]), d_e + 40.0)
    z_mask = (grid_dist >= z_start_m) & (grid_dist <= z_end_m)
    if np.any(z_mask):
        zx = np.concatenate([x_ref[z_mask], x_tgt[z_mask]])
        zy = np.concatenate([y_ref[z_mask], y_tgt[z_mask]])
        zx_min, zx_max = float(np.nanmin(zx)), float(np.nanmax(zx))
        zy_min, zy_max = float(np.nanmin(zy)), float(np.nanmax(zy))
        pad = max(zx_max - zx_min, zy_max - zy_min, 60.0) * 0.35
        focus_range = ([zx_min - pad, zx_max + pad], [zy_min - pad, zy_max + pad])
        focus_dist_range = (z_start_m, z_end_m)

ref_row = lap_summary.loc[lap_summary["lap_id"] == ref_id]
tgt_row = lap_summary.loc[lap_summary["lap_id"] == tgt_id]
ref_time_str = ref_row["タイム"].iloc[0] if not ref_row.empty else "--:--.---"
tgt_time_str = tgt_row["タイム"].iloc[0] if not tgt_row.empty else "--:--.---"
st.markdown(
    f"""
    <div class="map-lap-legend">
      <div><span style="color:#38d39f;"><b>● リファレンス</b></span> {ref_sess} Lap {lap_ref_num} (<b>{ref_time_str}</b>)</div>
      <div><span style="color:#ffd54f;"><b>▲ ターゲット</b></span> {tgt_sess} Lap {lap_tgt_num} (<b>{tgt_time_str}</b>)</div>
      <div><span style="color:#4ade80;">● 加速</span> <span style="color:#f87171;">● 減速</span></div>
      <div><span style="color:#38bdf8;">□ ボトム速い(+)</span> <span style="color:#fb923c;">□ 遅い(-)</span></div>
      <div style="color:#9aa4b2;">コース幅: <b>{track_width_m:.1f} m</b></div>
    </div>
    """,
    unsafe_allow_html=True,
)

elapsed_ref = df_ref["elapsed_time"].values if "elapsed_time" in df_ref.columns else None
elapsed_tgt = df_tgt["elapsed_time"].values if "elapsed_time" in df_tgt.columns else None
lon_g_ref = df_ref["longitudinal_acc"].values if "longitudinal_acc" in df_ref.columns else None
lon_g_tgt = df_tgt["longitudinal_acc"].values if "longitudinal_acc" in df_tgt.columns else None

render_canvas_circuit_map(
    x_ref, y_ref, x_tgt, y_tgt, v_ref_arr, v_tgt_arr, elapsed_ref,
    grid_dist, current_idx, active_corners, curb_defs=active_curbs,
    show_tgt_line=True, show_curbs=show_curbs,
    track_width=track_width_m, curv_thresh=curv_thresh,
    worst_segs=map_worst_segs,
    curb_color_1=curb_color_1, curb_color_2=curb_color_2,
    auto_scale_to_gps=auto_scale_to_gps,
    y_scale_ratio=y_scale_ratio,
    focus_range=focus_range,
    focus_dist_range=focus_dist_range,
    compact_layout=is_compact,
    lon_g_ref=lon_g_ref,
    lon_g_tgt=lon_g_tgt,
    elapsed_time_tgt=elapsed_tgt,
)

if active_corners:
    st.markdown("<div class='corner-jump-wrap'>", unsafe_allow_html=True)
    j_head_col1, j_head_col2 = st.columns([4.0, 1.0])
    j_head_col1.markdown(
        "<div class='corner-jump-title'>コーナーへワンタップ移動＆拡大\n（ボトム地点）</div>",
        unsafe_allow_html=True,
    )
    if zoom_idx is not None:
        if j_head_col2.button("全体表示に\n戻す", key="reset_zoom_btn", use_container_width=True):
            st.session_state.zoom_corner_idx = None
            st.rerun()

    cols_per_row = 3 if is_compact else 5
    c_cols = st.columns(cols_per_row)
    for i, (c_label, d_s, d_e) in enumerate(active_corners):
        mask = (grid_dist >= d_s) & (grid_dist <= d_e)
        if not np.any(mask):
            continue
        idxs = np.where(mask)[0]
        min_idx = idxs[int(np.argmin(v_ref_arr[idxs]))]
        jump_d = int(grid_dist[min_idx])
        is_zoomed = (zoom_idx == i)
        if c_cols[i % cols_per_row].button(
            c_label,
            key=f"jump_{i}",
            type="primary" if is_zoomed else "secondary",
            use_container_width=True,
        ):
            st.session_state.curr_dist_m = jump_d
            st.session_state.zoom_corner_idx = i
            st.query_params["d"] = str(jump_d)
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

lat_g_ref = df_ref["lateral_acc"].values if "lateral_acc" in df_ref.columns else None
lat_g_tgt = df_tgt["lateral_acc"].values if "lateral_acc" in df_tgt.columns else None
c_name, c_entry, c_min_ref, c_min_tgt, c_exit, max_lon_g, max_lat_g, d_lon_g, d_lat_g = get_current_corner_info(
    curr_d, grid_dist, v_ref_arr, v_tgt_arr, active_corners,
    lon_g_ref=lon_g_ref, lat_g_ref=lat_g_ref, lon_g_tgt=lon_g_tgt, lat_g_tgt=lat_g_tgt,
)
dv_min = float(c_min_tgt - c_min_ref) if (pd.notna(c_min_ref) and pd.notna(c_min_tgt)) else None

hud_c1, hud_c2, hud_c3, hud_c4 = st.columns([2.0, 1.6, 1.2, 1.2])
with hud_c1:
    st.markdown(
        f"""
        <div style="background-color:#1a1d24; border:1.5px solid #30363d; border-radius:8px; padding:8px 10px; min-height:84px; box-sizing:border-box;">
          <div style="font-size:11px; color:#aaaaaa; margin-bottom:2px;">現在の区間</div>
          <div style="font-size:clamp(14px, 2.2vw, 17px); font-weight:bold; color:#ffffff; line-height:1.25; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{c_name}</div>
          <div style="font-size:12px; color:#38d39f; margin-top:2px;">{curr_d:.0f} m</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hud_c2:
    render_speed_hud_card("ボトム速度 (リファレンス)", f"{c_min_ref:.0f} km/h" if pd.notna(c_min_ref) else "-", dv=dv_min)
with hud_c3:
    render_g_hud_card("最大前後G", f"{max_lon_g:.2f} G" if pd.notna(max_lon_g) else "-", dg=d_lon_g, accent_color="#f0f6fc")
with hud_c4:
    render_g_hud_card("最大横G", f"{max_lat_g:.2f} G" if pd.notna(max_lat_g) else "-", dg=d_lat_g, accent_color="#80cbc4")

tab1, tab2 = st.tabs(["📊 グラフ（多チャンネル同期）", "🤖 AIアドバイス＆ロス区間"])

with tab1:
    focus_name = (
        active_corners[zoom_idx][0]
        if (zoom_idx is not None and 0 <= zoom_idx < len(active_corners))
        else None
    )
    focus_badge = (
        f'<span style="color:#38d39f;margin-left:auto;"><b>📍 フォーカス: {focus_name}</b></span>'
        if focus_name
        else '<span style="color:#9aa4b2;margin-left:auto;">全体表示（1ラップ）</span>'
    )
    st.markdown(
        f"""
        <div class="telemetry-line-legend">
          <span class="legend-item"><span class="legend-solid"></span><b>実線</b>：リファレンス（{ref_sess} Lap {lap_ref_num}）</span>
          <span class="legend-item"><span class="legend-dotted"></span><b>点線</b>：ターゲット（{tgt_sess} Lap {lap_tgt_num}）</span>
          {focus_badge}
        </div>
        """,
        unsafe_allow_html=True,
    )
    channels_cfg = {
        "speed_kmh": v_ref_arr,
        "speed_kmh_tgt": v_tgt_arr,
        "rpm": df_ref["rpm"].values if "rpm" in df_ref.columns else None,
        "rpm_tgt": df_tgt["rpm"].values if "rpm" in df_tgt.columns else None,
        "throttle": df_ref["throttle"].values if "throttle" in df_ref.columns else None,
        "throttle_tgt": df_tgt["throttle"].values if "throttle" in df_tgt.columns else None,
        "longitudinal_acc": lon_g_ref,
        "longitudinal_acc_tgt": lon_g_tgt,
        "lateral_acc": lat_g_ref,
        "lateral_acc_tgt": lat_g_tgt,
        "afr": df_ref["afr"].values if "afr" in df_ref.columns else None,
        "afr_tgt": df_tgt["afr"].values if "afr" in df_tgt.columns else None,
        "coolant_temp": df_ref["coolant_temp"].values if "coolant_temp" in df_ref.columns else None,
        "coolant_temp_tgt": df_tgt["coolant_temp"].values if "coolant_temp" in df_tgt.columns else None,
    }
    fig_full = plot_multichannel_telemetry(
        grid_dist, channels_cfg, current_idx, delta_t=dt_arr,
        compact_layout=is_compact, focus_dist_range=focus_dist_range,
    )
    st.plotly_chart(
        fig_full,
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )

with tab2:
    straight_defs = track_info.get("straights", [])
    straight_comp = extract_straight_acceleration_comparison(df_ref, df_tgt, straight_defs)

    mode_options = ["全体・ロス上位3", "理論ベスト"] + [c["corner"] for c in corner_comps]
    if "ai_target_mode" not in st.session_state or st.session_state.ai_target_mode not in mode_options:
        st.session_state.ai_target_mode = "全体・ロス上位3"

    st.caption("アドバイス対象をボタンで切り替え")
    n_cols = 3 if is_compact else 5
    for row_start in range(0, len(mode_options), n_cols):
        row_items = mode_options[row_start:row_start + n_cols]
        cols = st.columns(n_cols)
        for col, opt in zip(cols, row_items):
            is_active = (st.session_state.ai_target_mode == opt)
            if col.button(
                opt,
                key=f"ai_btn_{opt}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.ai_target_mode = opt
                st.rerun()

    st.divider()
    active_mode = st.session_state.ai_target_mode

    if active_mode == "全体・ロス上位3":
        if straight_comp:
            st.subheader("ストレート区間 速度比較（フォーカス vs リファレンス）")
            st.dataframe(pd.DataFrame(straight_comp), hide_index=True, use_container_width=True)

        if corner_top3:
            st.subheader("コーナー別 タイム差が大きい区間 ベスト3（フォーカス vs リファレンス）")
            top_cols = st.columns(len(corner_top3))
            for col, seg in zip(top_cols, corner_top3):
                rank = seg["rank"]
                _, border_col, font_col, bg_col = LOSS_RANK_STYLES.get(rank, LOSS_RANK_STYLES[1])
                col.markdown(
                    f"""
                    <div style="background-color:{bg_col}; border:1px solid {border_col}; border-radius:8px; padding:8px 12px;">
                      <div style="font-size:11px; color:{border_col}; font-weight:bold;">差 第{rank}位</div>
                      <div style="font-size:15px; color:{font_col}; font-weight:bold;">{seg['corner']}</div>
                      <div style="font-size:12px; color:#e6edf3;">{seg['start_m']}m 〜 {seg['end_m']}m / <b>{seg['time_loss_sec']:+.3f} 秒</b></div>
                      <div style="font-size:11px; color:#cfd8dc;">ボトム: {seg['bottom_tgt']} vs {seg['bottom_ref']} km/h ({seg['bottom_diff']:+.1f})</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if not corner_all_df.empty:
            st.subheader("全コーナー 比較一覧（フォーカス − リファレンス / ±表示）")
            st.dataframe(corner_all_df, hide_index=True, use_container_width=True)

        if st.button("Gemini AIアドバイスを生成（全体）", key="gen_ai_all", type="primary"):
            with st.spinner("全体の走行データを解析中..."):
                advice = generate_driving_advice(corner_top3 or segments, straight_comp, selected_track, car_info)
                st.markdown(advice)
    elif active_mode == "理論ベスト":
        theo_data = compute_theoretical_best(df, active_corners, ref_sess, lap_ref_num)
        if theo_data and theo_data["sectors"]:
            st.subheader("🏆 理論ベスト（全ラップ最速つなぎ合わせ） vs リファレンス")

            tb1, tb2, tb3 = st.columns(3)
            tb1.metric("リファレンスタイム", format_lap_time(theo_data["ref_lap_sec"]))
            tb2.metric(
                "理論ベストタイム",
                format_lap_time(theo_data["theo_best_sec"]),
                delta=f"-{theo_data['total_gain_sec']:.3f} 秒",
                delta_color="normal",
            )
            tb3.metric("各コーナー伸びしろ合計", f"{theo_data['total_gain_sec']:.3f} 秒")

            st.dataframe(pd.DataFrame(theo_data["sectors"]), hide_index=True, use_container_width=True)
            if st.button("Gemini AIアドバイスを生成（理論ベスト）", key="gen_ai_theo", type="primary"):
                with st.spinner("理論ベストとのギャップを解析中..."):
                    advice = generate_theoretical_best_advice(theo_data, selected_track, car_info)
                    st.markdown(advice)
        else:
            st.warning("理論ベストを算出できる区間データがありません。")
    else:
        c_data = next((c for c in corner_comps if c["corner"] == active_mode), None)
        if c_data:
            st.subheader(f"📍 {c_data['corner']}（{c_data['start_m']}m 〜 {c_data['end_m']}m）")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("区間タイム差", f"{c_data['time_loss_sec']:+.3f} s")
            with m2:
                render_speed_hud_card("進入速度 (ターゲット)", f"{c_data['entry_tgt']} km/h", dv=c_data["entry_diff"])
            with m3:
                render_speed_hud_card("ボトム速度 (ターゲット)", f"{c_data['bottom_tgt']} km/h", dv=c_data["bottom_diff"])
            m4.metric("ボトム位置ズレ", f"{c_data['bottom_pos_diff_m']:+.1f} m", help="プラスは奥（ブレーキ遅め）")
            with m5:
                render_speed_hud_card("脱出速度 (ターゲット)", f"{c_data['exit_tgt']} km/h", dv=c_data["exit_diff"])

            if st.button(f"Gemini AIアドバイスを生成（{c_data['corner']}）", key=f"gen_ai_{c_data['corner']}", type="primary"):
                with st.spinner(f"{c_data['corner']} を解析中..."):
                    advice = generate_corner_advice(c_data, selected_track, car_info)
                    st.markdown(advice)

st.divider()
st.caption("© 2027 WHISK MOTORSPORT. All rights reserved.")
