import base64
import io
import os
import zipfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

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

# 画面幅いっぱいを使うための余白調整CSS＋ボタン・HUD・ラップ一覧テーブル超コンパクト化＋固定ヘッダー＋モバイル最適化
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 0.4rem;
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
    /* 常時表示される固定ブランド＆サーキット名ヘッダー */
    .whisk-sticky-header {
        position: sticky;
        top: 0;
        z-index: 999;
        background-color: #0b111a;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 8px 14px;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
    }
    .whisk-header-left {
        display: flex;
        align-items: center;
        gap: 14px;
        min-width: 0;
    }
    .whisk-header-logo-img {
        height: clamp(28px, 5vw, 40px);
        width: auto;
        object-fit: contain;
        border-radius: 4px;
        display: block;
    }
    .whisk-header-logo-text {
        display: flex;
        flex-direction: column;
        line-height: 1.05;
        padding-right: 12px;
        border-right: 1px solid #30363d;
    }
    .whisk-header-logo-main {
        font-size: clamp(0.95rem, 2.4vw, 1.15rem);
        font-weight: 900;
        font-style: italic;
        letter-spacing: 1.5px;
        color: #ffffff;
    }
    .whisk-header-logo-sub {
        font-size: 0.55rem;
        font-weight: 600;
        letter-spacing: 3px;
        color: #d0d7de;
    }
    .whisk-track-name {
        font-size: clamp(0.82rem, 2.1vw, 1.05rem);
        font-weight: 700;
        color: #e6edf3;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .whisk-copyright {
        font-size: 0.68rem;
        color: #8b949e;
        white-space: nowrap;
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
            padding-left: 0.35rem;
            padding-right: 0.35rem;
        }
        .whisk-sticky-header {
            padding: 6px 10px;
            gap: 8px;
        }
        .whisk-header-left {
            gap: 8px;
        }
        .whisk-copyright {
            display: none;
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
# ロゴ読み込みヘルパー（ローカルファイル検出 ＋ サイドバーからのアップロード対応）
# ==============================================================================
LOGO_CANDIDATES = [
    "whisk_logo.png", "whisk_logo.jpg", "whisk_logo.jpeg",
    "assets/whisk_logo.png", "assets/whisk_logo.jpg",
]

def get_logo_path() -> str | None:
    return next((p for p in LOGO_CANDIDATES if os.path.exists(p)), None)

def build_logo_html(logo_bytes: bytes | None, mime: str = "jpeg") -> str:
    if logo_bytes:
        b64 = base64.b64encode(logo_bytes).decode("utf-8")
        return f'<img src="data:image/{mime};base64,{b64}" class="whisk-header-logo-img" alt="WHISK MOTORSPORT" />'
    return (
        '<div class="whisk-header-logo-text">'
        '<span class="whisk-header-logo-main">WHISK</span>'
        '<span class="whisk-header-logo-sub">MOTORSPORT</span>'
        '</div>'
    )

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

# 速度差カラー判定ヘルパー（速い: 緑 / 遅い: 赤 / 同じ: グレー）
def speed_diff_color(dv: float, thresh: float = 0.2) -> str:
    if pd.isna(dv):
        return "#aaaaaa"
    if dv > thresh:
        return "#38d39f"
    if dv < -thresh:
        return "#ff5c5c"
    return "#d0d7de"

# 速度差の状態テキスト判定ヘルパー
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
        <div style="background-color:#1a1d24; border:1px solid #30363d; border-radius:8px; padding:8px 10px;">
          <div style="font-size:11px; color:#aaaaaa; margin-bottom:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{title}{sub_html}</div>
          <div style="font-size:clamp(14px, 2.4vw, 18px); font-weight:bold; color:{color}; line-height:1.2; white-space:nowrap;">{value_str}</div>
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

def get_current_corner_info(curr_d, dist, speed_ref, speed_tgt, corner_defs):
    for name, d_start, d_end in corner_defs:
        if d_start <= curr_d <= d_end:
            mask = (dist >= d_start) & (dist <= d_end)
            seg_ref = speed_ref[mask]
            seg_tgt = speed_tgt[mask]
            entry_spd = float(seg_ref[0]) if len(seg_ref) > 0 else np.nan
            min_ref = float(np.min(seg_ref)) if len(seg_ref) > 0 else np.nan
            min_tgt = float(np.min(seg_tgt)) if len(seg_tgt) > 0 else np.nan
            exit_spd = float(seg_ref[-1]) if len(seg_ref) > 0 else np.nan
            return name, entry_spd, min_ref, min_tgt, exit_spd
    return "ストレート / 区間外", np.nan, np.nan, np.nan, np.nan

# ==============================================================================
# 3. グラフ描画コンポーネント
# ==============================================================================
def _smooth_closed_curve(arr, window=5):
    if window <= 1:
        return arr.copy()
    k = np.ones(window) / window
    pad = window // 2
    padded = np.concatenate([arr[-pad:], arr, arr[:pad]])
    return np.convolve(padded, k, mode="valid")

def _compute_safe_callout_pos(anchor_x, anchor_y, nx_val, ny_val, cx_road, cy_road, placed_pts, min_track_clearance, min_label_dist, base_dist, max_dist, step_dist):
    centroid_x = float(np.mean(cx_road))
    centroid_y = float(np.mean(cy_road))

    candidates = []
    for sign in (1.0, -1.0):
        vx, vy = sign * nx_val, sign * ny_val
        test_x = anchor_x + vx * base_dist
        test_y = anchor_y + vy * base_dist
        dist_from_centroid = np.hypot(test_x - centroid_x, test_y - centroid_y)
        candidates.append((dist_from_centroid, vx, vy))

    candidates.sort(key=lambda item: item[0], reverse=True)

    best_pos = (anchor_x + candidates[0][1] * base_dist, anchor_y + candidates[0][2] * base_dist)
    best_score = -1e9

    for _, vx, vy in candidates:
        d = base_dist
        while d <= max_dist:
            px = anchor_x + vx * d
            py = anchor_y + vy * d
            track_clear = float(np.min(np.hypot(cx_road - px, cy_road - py)))
            if placed_pts:
                label_clear = min(np.hypot(px - qx, py - qy) for qx, qy in placed_pts)
            else:
                label_clear = min_label_dist * 2.0

            if track_clear >= min_track_clearance and label_clear >= min_label_dist:
                return float(px), float(py)

            score = min(track_clear - min_track_clearance, label_clear - min_label_dist)
            if score > best_score:
                best_score = score
                best_pos = (float(px), float(py))
            d += step_dist

    return best_pos

def plot_pseudo_circuit_map(
    x_ref, y_ref, x_tgt, y_tgt, speed_ref, speed_tgt, elapsed_time_ref, dist,
    current_idx=0, corner_defs=None, curb_defs=None, show_tgt_line=True, show_curbs=True,
    track_width=12.0, curv_thresh=0.008, worst_segs=None,
    curb_color_1="#e53935", curb_color_2="#f5f5f5",
    auto_scale_to_gps=True, y_scale_ratio=1.0, focus_range=None,
    focus_dist_range=None, compact_layout=False,
):
    fig = go.Figure()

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

    # 1) アスファルト路面ポリゴン
    road_x = np.concatenate([lx, rx[::-1], [lx[0]]])
    road_y = np.concatenate([ly, ry[::-1], [ly[0]]])
    fig.add_trace(go.Scatter(
        x=road_x, y=road_y,
        fill="toself",
        fillcolor="#2f333a",
        line=dict(color="rgba(0,0,0,0)", width=0),
        hoverinfo="skip", showlegend=False,
    ))

    # 2) コース端の白線（トラックリミット）
    fig.add_trace(go.Scatter(
        x=np.append(lx, lx[0]), y=np.append(ly, ly[0]),
        mode="lines",
        line=dict(color="rgba(255,255,255,0.8)", width=1.4),
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=np.append(rx, rx[0]), y=np.append(ry, ry[0]),
        mode="lines",
        line=dict(color="rgba(255,255,255,0.8)", width=1.4),
        hoverinfo="skip", showlegend=False,
    ))

    # 3) 縁石の描画
    curb_w = max(1.8, track_width * 0.22)
    if show_curbs:
        n = len(cx)
        if curb_defs:
            for c_name, d_s, d_e, side_str, col1, col2 in curb_defs:
                mask = (dist >= d_s) & (dist <= d_e)
                idxs = np.where(mask)[0]
                if len(idxs) < 2:
                    continue
                if side_str == "left":
                    side, bx, by = 1, lx, ly
                else:
                    side, bx, by = -1, rx, ry
                c1_x, c1_y = [], []
                c2_x, c2_y = [], []
                for k, i in enumerate(idxs[:-1]):
                    j = idxs[k + 1]
                    seg_x = [bx[i], bx[j], bx[j] + side * nx[j] * curb_w, bx[i] + side * nx[i] * curb_w, None]
                    seg_y = [by[i], by[j], by[j] + side * ny[j] * curb_w, by[i] + side * ny[i] * curb_w, None]
                    if (k // 2) % 2 == 0:
                        c1_x.extend(seg_x)
                        c1_y.extend(seg_y)
                    else:
                        c2_x.extend(seg_x)
                        c2_y.extend(seg_y)
                if c1_x:
                    fig.add_trace(go.Scatter(
                        x=c1_x, y=c1_y, mode="lines",
                        line=dict(color=col1, width=4.0),
                        hoverinfo="skip", showlegend=False,
                    ))
                if c2_x:
                    fig.add_trace(go.Scatter(
                        x=c2_x, y=c2_y, mode="lines",
                        line=dict(color=col2, width=4.0),
                        hoverinfo="skip", showlegend=False,
                    ))
        else:
            for side, bx, by, mask in [
                (1, lx, ly, curvature > curv_thresh),
                (-1, rx, ry, curvature < -curv_thresh),
            ]:
                idxs = np.where(mask)[0]
                if len(idxs) == 0:
                    continue
                c1_x, c1_y = [], []
                c2_x, c2_y = [], []
                for i in idxs:
                    j = (i + 1) % n
                    seg_x = [bx[i], bx[j], bx[j] + side * nx[j] * curb_w, bx[i] + side * nx[i] * curb_w, None]
                    seg_y = [by[i], by[j], by[j] + side * ny[j] * curb_w, by[i] + side * ny[i] * curb_w, None]
                    if (i // 2) % 2 == 0:
                        c1_x.extend(seg_x)
                        c1_y.extend(seg_y)
                    else:
                        c2_x.extend(seg_x)
                        c2_y.extend(seg_y)
                if c1_x:
                    fig.add_trace(go.Scatter(
                        x=c1_x, y=c1_y, mode="lines",
                        line=dict(color=curb_color_1, width=3.5),
                        hoverinfo="skip", showlegend=False,
                    ))
                if c2_x:
                    fig.add_trace(go.Scatter(
                        x=c2_x, y=c2_y, mode="lines",
                        line=dict(color=curb_color_2, width=3.5),
                        hoverinfo="skip", showlegend=False,
                    ))

    # 4) ロス1〜3位（ワースト上位3区間）ハイライト
    if worst_segs:
        for seg in reversed(worst_segs[:3]):
            rank = seg.get("rank", 1)
            line_col, _, _, _ = LOSS_RANK_STYLES.get(rank, LOSS_RANK_STYLES[1])
            w_mask = (dist >= seg["start_m"]) & (dist <= seg["end_m"])
            if np.any(w_mask):
                fig.add_trace(go.Scatter(
                    x=x_ref[w_mask], y=y_ref[w_mask],
                    mode="lines",
                    line=dict(color=line_col, width=7 if rank == 1 else 6),
                    hoverinfo="skip", showlegend=False,
                ))

    # 5) ターゲットのGPSライン
    if show_tgt_line:
        fig.add_trace(go.Scatter(
            x=x_tgt, y=y_tgt,
            mode="lines",
            line=dict(color="rgba(255, 213, 79, 0.65)", width=1.6, dash="dot"),
            hoverinfo="skip", showlegend=False,
        ))

    # 6) リファレンスのGPSライン
    fig.add_trace(go.Scatter(
        x=x_ref, y=y_ref,
        mode="lines",
        line=dict(color="#38d39f", width=2.2),
        hoverinfo="skip", showlegend=False,
    ))

    # 7) S/F ライン
    fig.add_trace(go.Scatter(
        x=[lx[0], rx[0]], y=[ly[0], ry[0]],
        mode="lines",
        line=dict(color="#f5c542", width=3.5),
        hoverinfo="skip", showlegend=False,
    ))

    if focus_range is not None:
        base_span = max(focus_range[0][1] - focus_range[0][0], focus_range[1][1] - focus_range[1][0])
    else:
        base_span = max(float(np.nanmax(road_x) - np.nanmin(road_x)), float(np.nanmax(road_y) - np.nanmin(road_y)), 200.0)

    min_track_clearance = hw + curb_w + max(base_span * 0.085, 24.0)
    min_label_dist = max(base_span * 0.11, 52.0)
    base_dist = max(base_span * 0.12, 46.0)
    max_dist = max(base_span * 0.34, 220.0)
    step_dist = max(base_span * 0.03, 16.0)

    placed_label_pts = []
    callout_xs, callout_ys = [], []

    # S/F ラベル（全体表示時のみ）
    if focus_range is None:
        sf_ax, sf_ay = _compute_safe_callout_pos(
            float(cx_road[0]), float(cy_road[0]), float(nx[0]), float(ny[0]),
            cx_road, cy_road, placed_label_pts,
            min_track_clearance, min_label_dist, base_dist, max_dist, step_dist
        )
        placed_label_pts.append((sf_ax, sf_ay))
        callout_xs.append(sf_ax)
        callout_ys.append(sf_ay)
        fig.add_annotation(
            x=float(cx_road[0]), y=float(cy_road[0]),
            ax=sf_ax, ay=sf_ay, axref="x", ayref="y",
            text="<b>S/F</b>",
            showarrow=True, arrowhead=0, arrowwidth=1.5, arrowcolor="#f5c542",
            font=dict(color="#f5c542", size=10 if compact_layout else 11),
            bgcolor="rgba(20, 22, 28, 0.92)",
            bordercolor="#f5c542", borderwidth=1, borderpad=2,
        )

    # ロス1〜3位（ワースト上位3区間）ラベル
    if worst_segs:
        for seg in worst_segs[:3]:
            rank = seg.get("rank", 1)
            _, border_col, font_col, bg_col = LOSS_RANK_STYLES.get(rank, LOSS_RANK_STYLES[1])
            w_mask = (dist >= seg["start_m"]) & (dist <= seg["end_m"])
            if np.any(w_mask):
                w_idxs = np.where(w_mask)[0]
                mid_i = int(w_idxs[len(w_idxs) // 2])
                ax_x, ax_y = float(x_ref[mid_i]), float(y_ref[mid_i])
                if focus_range is not None:
                    if not (focus_range[0][0] <= ax_x <= focus_range[0][1] and focus_range[1][0] <= ax_y <= focus_range[1][1]):
                        continue
                w_ax, w_ay = _compute_safe_callout_pos(
                    ax_x, ax_y, float(nx[mid_i]), float(ny[mid_i]),
                    cx_road, cy_road, placed_label_pts,
                    min_track_clearance, min_label_dist, base_dist * (1.2 + 0.1 * (rank - 1)), max_dist, step_dist
                )
                placed_label_pts.append((w_ax, w_ay))
                callout_xs.append(w_ax)
                callout_ys.append(w_ay)
                fig.add_annotation(
                    x=ax_x, y=ax_y,
                    ax=w_ax, ay=w_ay, axref="x", ayref="y",
                    text=f"<b>ロス{rank}位 (+{seg['time_loss_sec']}s)</b>",
                    showarrow=True, arrowhead=2, arrowsize=0.9, arrowwidth=1.5,
                    arrowcolor=border_col,
                    font=dict(color=font_col, size=9 if compact_layout else 11),
                    bgcolor=bg_col,
                    bordercolor=border_col, borderwidth=1, borderpad=2 if compact_layout else 3,
                )

    # 8) コーナーラベル（拡大時は画面外をスキップしてDOM負荷を削減）
    if corner_defs:
        for name, d_start, d_end in corner_defs:
            mask = (dist >= d_start) & (dist <= d_end)
            if not np.any(mask):
                continue
            idxs = np.where(mask)[0]
            min_idx = idxs[int(np.argmin(speed_ref[idxs]))]
            ax_x, ax_y = float(x_ref[min_idx]), float(y_ref[min_idx])
            if focus_range is not None:
                if not (focus_range[0][0] <= ax_x <= focus_range[0][1] and focus_range[1][0] <= ax_y <= focus_range[1][1]):
                    continue
            v_min_ref = float(speed_ref[min_idx])
            v_min_tgt = float(np.min(speed_tgt[idxs]))
            dv = v_min_tgt - v_min_ref
            badge_color = speed_diff_color(dv, thresh=0.2)
            status_text = speed_diff_status(dv, thresh=0.2)
            if focus_range is not None:
                label = f"<b>{name}</b><br>{v_min_ref:.0f}/{v_min_tgt:.0f} ({dv:+.1f}km/h)<br>{status_text}"
            else:
                label = f"<b>{name}</b><br>{v_min_ref:.0f}/{v_min_tgt:.0f} ({dv:+.1f}km/h)"

            c_ax, c_ay = _compute_safe_callout_pos(
                ax_x, ax_y, float(nx[min_idx]), float(ny[min_idx]),
                cx_road, cy_road, placed_label_pts,
                min_track_clearance, min_label_dist, base_dist, max_dist, step_dist
            )
            placed_label_pts.append((c_ax, c_ay))
            callout_xs.append(c_ax)
            callout_ys.append(c_ay)

            fig.add_trace(go.Scatter(
                x=[ax_x], y=[ax_y],
                mode="markers",
                marker=dict(size=6, color=badge_color),
                hoverinfo="skip", showlegend=False,
            ))
            fig.add_annotation(
                x=ax_x, y=ax_y,
                ax=c_ax, ay=c_ay, axref="x", ayref="y",
                text=label,
                showarrow=True, arrowhead=2, arrowsize=0.8, arrowwidth=1.2,
                arrowcolor=badge_color,
                font=dict(color=badge_color, size=8 if compact_layout else 10),
                bgcolor="rgba(17, 19, 24, 0.92)",
                bordercolor=badge_color, borderwidth=1, borderpad=2 if compact_layout else 3,
            )

    # 9) 現在位置マーカー＆アニメーションフレーム（徹底軽量化＋実時間1倍速対応）
    if focus_dist_range is not None:
        f_mask = (dist >= focus_dist_range[0]) & (dist <= focus_dist_range[1])
        valid_pool = np.where(f_mask)[0]
        if len(valid_pool) < 2:
            valid_pool = np.arange(len(x_ref))
    else:
        valid_pool = np.arange(len(x_ref))

    max_frames = 50 if focus_dist_range is not None else 75
    n_frames = min(max_frames, len(valid_pool))
    frame_indices = valid_pool[np.linspace(0, len(valid_pool) - 1, n_frames, dtype=int)].tolist()

    if elapsed_time_ref is not None and len(valid_pool) > 1:
        seg_times = elapsed_time_ref[valid_pool]
        total_seg_sec = float(np.nanmax(seg_times) - np.nanmin(seg_times))
        if total_seg_sec <= 0 or not np.isfinite(total_seg_sec):
            total_seg_sec = 10.0 if focus_dist_range is not None else 120.0
    else:
        total_seg_sec = 10.0 if focus_dist_range is not None else 120.0

    dur_1x_ms = max(40, int((total_seg_sec * 1000.0) / max(1, n_frames - 1)))
    dur_2x_ms = max(25, dur_1x_ms // 2)

    init_idx = current_idx if current_idx in valid_pool else frame_indices[0]
    fig.add_trace(go.Scatter(
        x=[float(x_ref[init_idx])],
        y=[float(y_ref[init_idx])],
        mode="markers",
        marker=dict(size=13, color="#38d39f", line=dict(color="#ffffff", width=2)),
        hoverinfo="skip",
        showlegend=False,
    ))
    moving_trace_idx = len(fig.data) - 1

    # 座標のみ更新（text / markerスタイル変更を外して最速化）
    frames = [
        go.Frame(
            data=[{"x": [float(x_ref[i])], "y": [float(y_ref[i])]}],
            traces=[moving_trace_idx],
            name=str(i),
        )
        for i in frame_indices
    ]
    fig.frames = frames

    if focus_range is not None:
        zx_min, zx_max = focus_range[0]
        zy_min, zy_max = focus_range[1]
        span = max(zx_max - zx_min, zy_max - zy_min, 80.0)
        pad_x = span * (0.28 if compact_layout else 0.16)
        pad_y = span * (0.20 if compact_layout else 0.14)
        x_range = [zx_min - pad_x, zx_max + pad_x]
        y_range = [zy_min - pad_y, zy_max + pad_y]
        fig_height = 460 if compact_layout else 540
    else:
        extra_x = np.array(callout_xs) if callout_xs else np.array([])
        extra_y = np.array(callout_ys) if callout_ys else np.array([])
        if auto_scale_to_gps:
            all_x = np.concatenate([x_ref, x_tgt, road_x, extra_x])
            all_y = np.concatenate([y_ref, y_tgt, road_y, extra_y])
        else:
            all_x = np.concatenate([road_x, extra_x])
            all_y = np.concatenate([road_y, extra_y])
        x_min, x_max = float(np.nanmin(all_x)), float(np.nanmax(all_x))
        y_min, y_max = float(np.nanmin(all_y)), float(np.nanmax(all_y))
        x_pad = max((x_max - x_min) * 0.03, 14.0)
        y_pad = max((y_max - y_min) * 0.04, 14.0)
        x_range = [x_min - x_pad, x_max + x_pad]
        y_range = [y_min - y_pad, y_max + y_pad]
        span_x = max(x_range[1] - x_range[0], 1.0)
        span_y = max(y_range[1] - y_range[0], 1.0)
        aspect = (span_y / span_x) * max(0.5, float(y_scale_ratio))
        fig_height = int(np.clip(aspect * (980 if compact_layout else 1150), 400, 650))

    frame_indices_str = [str(i) for i in frame_indices]
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111318",
        plot_bgcolor="#1d2b1d",
        xaxis=dict(
            range=x_range,
            showgrid=False, zeroline=False, showticklabels=False,
            scaleanchor="y", scaleratio=float(y_scale_ratio),
            domain=[0.0, 1.0],
        ),
        yaxis=dict(
            range=y_range,
            showgrid=False, zeroline=False, showticklabels=False,
            domain=[0.14, 1.0],
        ),
        margin=dict(l=4, r=4, t=4, b=52),
        height=fig_height,
        autosize=True,
        updatemenus=[dict(
            type="buttons", showactive=False, direction="left",
            x=0.01, y=0.01, xanchor="left", yanchor="bottom",
            bgcolor="#1f3b4d", bordercolor="#38d39f",
            font=dict(color="white", size=10 if compact_layout else 11),
            buttons=[
                dict(
                    label="▶ 1x再生",
                    method="animate",
                    args=[
                        frame_indices_str,
                        {
                            "frame": {"duration": dur_1x_ms, "redraw": False},
                            "fromcurrent": True,
                            "transition": {"duration": 0},
                        },
                    ],
                ),
                dict(
                    label="▶ 2x",
                    method="animate",
                    args=[
                        frame_indices_str,
                        {
                            "frame": {"duration": dur_2x_ms, "redraw": False},
                            "fromcurrent": True,
                            "transition": {"duration": 0},
                        },
                    ],
                ),
                dict(
                    label="⏸ 停止",
                    method="animate",
                    args=[
                        [None],
                        {
                            "frame": {"duration": 0, "redraw": False},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        },
                    ],
                ),
            ],
        )],
        sliders=[dict(
            active=0,
            x=0.40 if compact_layout else 0.24,
            y=0.01,
            len=0.58 if compact_layout else 0.74,
            bgcolor="#262b36", bordercolor="#444b5a",
            font=dict(color="#aaaaaa", size=9),
            currentvalue=dict(visible=False),
            steps=[dict(method="animate", args=[[str(i)], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}, "transition": {"duration": 0}}], label="") for i in frame_indices],
        )],
    )
    return fig

def plot_multichannel_telemetry(dist, channels_cfg, current_idx=0, delta_t=None, compact_layout=False):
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
    view_span = min(750.0 if compact_layout else 1200.0, max_d)
    x_start = max(0.0, float(curr_d) - view_span * 0.5)
    x_end = min(max_d, x_start + view_span)
    if x_end - x_start < view_span:
        x_start = max(0.0, x_end - view_span)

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

def extract_straight_acceleration(df_lap: pd.DataFrame, straight_defs: list) -> list[dict]:
    if not straight_defs:
        return []
    results = []
    dist = df_lap["distance_traveled"].values
    spd = df_lap["speed_kmh"].values
    t = df_lap["elapsed_time"].values if "elapsed_time" in df_lap.columns else None
    lon_g = df_lap["longitudinal_acc"].values if "longitudinal_acc" in df_lap.columns else None

    for name, d_start, d_end in straight_defs:
        mask = (dist >= d_start) & (dist <= d_end)
        if np.sum(mask) < 3:
            continue
        seg_spd = spd[mask]
        entry_v = float(seg_spd[0])
        max_v = float(np.max(seg_spd))
        elapsed = float(t[mask][-1] - t[mask][0]) if t is not None else np.nan
        avg_g = float(np.nanmean(lon_g[mask])) if lon_g is not None else np.nan
        results.append({
            "区間": name,
            "進入速度(km/h)": round(entry_v, 1),
            "最高速(km/h)": round(max_v, 1),
            "所要時間(秒)": round(elapsed, 2) if pd.notna(elapsed) else "-",
            "平均加速G": round(avg_g, 3) if pd.notna(avg_g) else "-",
        })
    return results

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

def generate_driving_advice(segments, straight_ref, straight_tgt, track_name, car_info):
    api_key = st.secrets.get("GEMINI_API_KEY") if "GEMINI_API_KEY" in st.secrets else os.environ.get("GEMINI_API_KEY")
    if not HAS_GENAI:
        return "エラー: `google-genai` パッケージがインストールされていません。"
    if not api_key:
        return "エラー: Secretsに `GEMINI_API_KEY` が設定されていません。"

    client = genai.Client(api_key=api_key)

    straight_text = ""
    if straight_ref and straight_tgt:
        for r, t in zip(straight_ref, straight_tgt):
            straight_text += (
                f"- {r['区間']}: "
                f"進入 {t['進入速度(km/h)']} vs {r['進入速度(km/h)']} km/h / "
                f"最高速 {t['最高速(km/h)']} vs {r['最高速(km/h)']} km/h / "
                f"所要時間 {t['所要時間(秒)']} vs {r['所要時間(秒)']} 秒 / "
                f"平均加速G {t['平均加速G']} vs {r['平均加速G']}\n"
            )
    else:
        straight_text = "（定義されたストレート区間なし）\n"

    data_text = ""
    for s in segments:
        data_text += (
            f"\n【ワースト{s['rank']}】{s['corner']}（距離 {s['start_m']}m 〜 {s['end_m']}m / ロス: +{s['time_loss_sec']}秒）\n"
            f"- 進入速度差: {s['entry_speed_diff_kmh']:+.1f} km/h\n"
            f"- ボトム速度差: {s['bottom_speed_diff_kmh']:+.1f} km/h (ボトム地点のズレ: {s['bottom_pos_diff_m']:+.1f} m ※プラスは奥)\n"
            f"- 脱出速度差: {s['exit_speed_diff_kmh']:+.1f} km/h\n"
        )

    prompt = f"""
あなたは経験豊富なレーシングチームのチーフエンジニア兼ドライビングコーチです。
以下の走行データ比較（ターゲット vs リファレンス）をもとに、ドライバーがピットイン後3分で理解し、次の走行枠で試せる具体的なアドバイスを出力してください。
- コース: {track_name}
- 車両: {car_info}
- 符号はすべて (ターゲット - リファレンス) です。
※走行ライン（GPS横ズレ）に関する言及は不要です。速度・ブレーキング・立ち上がり加速のみに絞って評価してください。

【最重要：ストレート区間の加速分析】
（左がターゲット、右がリファレンス）
{straight_text}
※特に立ち上がり速度から最高速への伸び、所要時間、平均加速Gの差に注目し、加速で損をしていないか・シフトタイミングやアクセル全開の遅れがないかを最優先で評価してください。

【タイムロスが大きいワースト区間】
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
以下の **「{c['corner']}」単独の走行データ比較**（ターゲット vs リファレンス）をもとに、
このコーナーでタイムを削るためにドライバーが次の走行枠で試すべき具体的な操作アドバイスを3行〜5行で端的に出力してください。
- コース: {track_name}
- 車両: {car_info}
- 符号はすべて (ターゲット - リファレンス) です。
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
    found_path = get_logo_path()
    if found_path:
        try:
            with open(found_path, "rb") as f:
                logo_bytes = f.read()
            ext = os.path.splitext(found_path)[1].lower().replace(".", "")
            logo_mime = "jpeg" if ext in ("jpg", "jpeg") else "png"
        except Exception:
            logo_bytes = None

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

# --- メイン画面最上部にロゴ＋サーキット名＋著作権表記を常時固定表示 ---
st.markdown(
    f"""
    <div class="whisk-sticky-header">
      <div class="whisk-header-left">
        {build_logo_html(logo_bytes, logo_mime)}
        <div class="whisk-track-name">🏁 {selected_track}</div>
      </div>
      <div class="whisk-copyright">© 2027 WHISK MOTORSPORT</div>
    </div>
    """,
    unsafe_allow_html=True,
)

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

# 操作列を広げて「リファレンス」「ターゲット」の文字が完全に見えるように配置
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

# --- 距離の内部状態管理 ---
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

# --- コーナージャンプによる拡大範囲＆再生距離範囲の計算 ---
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

# マップ直前の識別バー（拡大時もコース・吹き出しと一切重ならない）
ref_row = lap_summary.loc[lap_summary["lap_id"] == ref_id]
tgt_row = lap_summary.loc[lap_summary["lap_id"] == tgt_id]
ref_time_str = ref_row["タイム"].iloc[0] if not ref_row.empty else "--:--.---"
tgt_time_str = tgt_row["タイム"].iloc[0] if not tgt_row.empty else "--:--.---"
st.markdown(
    f"""
    <div class="map-lap-legend">
      <div><span style="color:#38d39f;"><b>■ リファレンス</b></span> {ref_sess} Lap {lap_ref_num} (<b>{ref_time_str}</b>)</div>
      <div><span style="color:#ffd54f;"><b>┄ ターゲット</b></span> {tgt_sess} Lap {lap_tgt_num} (<b>{tgt_time_str}</b>)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 擬似サーキット＋GPSデータ重ね合わせマップ ---
elapsed_ref = df_ref["elapsed_time"].values if "elapsed_time" in df_ref.columns else None
fig_map = plot_pseudo_circuit_map(
    x_ref, y_ref, x_tgt, y_tgt, v_ref_arr, v_tgt_arr, elapsed_ref,
    grid_dist, current_idx, active_corners, curb_defs=active_curbs,
    show_tgt_line=True, show_curbs=show_curbs,
    track_width=track_width_m, curv_thresh=curv_thresh,
    worst_segs=segments,
    curb_color_1=curb_color_1, curb_color_2=curb_color_2,
    auto_scale_to_gps=auto_scale_to_gps,
    y_scale_ratio=y_scale_ratio,
    focus_range=focus_range,
    focus_dist_range=focus_dist_range,
    compact_layout=is_compact,
)
st.plotly_chart(
    fig_map,
    use_container_width=True,
    config={"displayModeBar": False, "scrollZoom": False, "responsive": True},
)

# --- マップ直下のコーナーへワンタップ移動＆拡大ボタン（2行見出し＋縦長ボタン） ---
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

# --- 同期HUD ---
c_name, c_entry, c_min_ref, c_min_tgt, c_exit = get_current_corner_info(
    curr_d, grid_dist, v_ref_arr, v_tgt_arr, active_corners
)
dv_min = float(c_min_tgt - c_min_ref) if (pd.notna(c_min_ref) and pd.notna(c_min_tgt)) else None
state_label = "加速中" if accel_state_ref[current_idx] == 1 else ("減速中" if accel_state_ref[current_idx] == -1 else "一定")
dv_now = float(v_tgt_arr[current_idx] - v_ref_arr[current_idx])

hud_c1, hud_c2, hud_c3, hud_c4, hud_c5 = st.columns([1.8, 1.3, 1.3, 0.8, 0.8])
with hud_c1:
    st.markdown(
        f"""
        <div style="background-color:#1a1d24; border:1px solid #30363d; border-radius:8px; padding:8px 10px;">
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
    render_speed_hud_card("現在速度", f"{v_ref_arr[current_idx]:.1f} km/h", dv=dv_now, sub_label=f"({state_label})")
hud_c4.metric("前後G", f"{df_ref['longitudinal_acc'].iloc[current_idx]:+.2f} G" if "longitudinal_acc" in df_ref.columns else "-")
hud_c5.metric("横G", f"{df_ref['lateral_acc'].iloc[current_idx]:+.2f} G" if "lateral_acc" in df_ref.columns else "-")

tab1, tab2 = st.tabs(["📊 グラフ（多チャンネル同期）", "🤖 AIアドバイス＆ロス区間"])

with tab1:
    st.markdown(
        f"""
        <div class="telemetry-line-legend">
          <span class="legend-item"><span class="legend-solid"></span><b>実線</b>：リファレンス（{ref_sess} Lap {lap_ref_num}）</span>
          <span class="legend-item"><span class="legend-dotted"></span><b>点線</b>：ターゲット（{tgt_sess} Lap {lap_tgt_num}）</span>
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
        "longitudinal_acc": df_ref["longitudinal_acc"].values if "longitudinal_acc" in df_ref.columns else None,
        "longitudinal_acc_tgt": df_tgt["longitudinal_acc"].values if "longitudinal_acc" in df_tgt.columns else None,
        "lateral_acc": df_ref["lateral_acc"].values if "lateral_acc" in df_ref.columns else None,
        "lateral_acc_tgt": df_tgt["lateral_acc"].values if "lateral_acc" in df_tgt.columns else None,
        "afr": df_ref["afr"].values if "afr" in df_ref.columns else None,
        "afr_tgt": df_tgt["afr"].values if "afr" in df_tgt.columns else None,
        "coolant_temp": df_ref["coolant_temp"].values if "coolant_temp" in df_ref.columns else None,
        "coolant_temp_tgt": df_tgt["coolant_temp"].values if "coolant_temp" in df_tgt.columns else None,
    }
    fig_full = plot_multichannel_telemetry(
        grid_dist, channels_cfg, current_idx, delta_t=dt_arr, compact_layout=is_compact
    )
    st.plotly_chart(
        fig_full,
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )

with tab2:
    straight_defs = track_info.get("straights", [])
    straight_ref = extract_straight_acceleration(df_ref, straight_defs)
    straight_tgt = extract_straight_acceleration(df_tgt, straight_defs)
    corner_comps = extract_corner_comparisons(grid_dist, v_ref_arr, v_tgt_arr, dt_arr, active_corners)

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
        if straight_ref:
            st.subheader("ストレート区間 加速比較（リファレンス）")
            st.dataframe(pd.DataFrame(straight_ref), hide_index=True, use_container_width=True)

        if segments:
            st.subheader("タイムロスが大きい区間 ベスト3")
            top_cols = st.columns(len(segments[:3]))
            for col, seg in zip(top_cols, segments[:3]):
                rank = seg["rank"]
                _, border_col, font_col, bg_col = LOSS_RANK_STYLES.get(rank, LOSS_RANK_STYLES[1])
                col.markdown(
                    f"""
                    <div style="background-color:{bg_col}; border:1px solid {border_col}; border-radius:8px; padding:8px 12px;">
                      <div style="font-size:11px; color:{border_col}; font-weight:bold;">ロス{rank}位</div>
                      <div style="font-size:15px; color:{font_col}; font-weight:bold;">{seg['corner']}</div>
                      <div style="font-size:12px; color:#e6edf3;">{seg['start_m']}m 〜 {seg['end_m']}m / <b>+{seg['time_loss_sec']} 秒</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.dataframe(pd.DataFrame(segments), hide_index=True, use_container_width=True)

        if st.button("Gemini AIアドバイスを生成（全体）", key="gen_ai_all", type="primary"):
            with st.spinner("全体の走行データを解析中..."):
                advice = generate_driving_advice(segments, straight_ref, straight_tgt, selected_track, car_info)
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
