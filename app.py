import io
import os
import time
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
    page_title="サーキット走行ログ分析 (RaceChrono Pro)",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# コースプリセット（位置情報＆主要コーナー＆ストレート区間定義）
# ==============================================================================
TRACK_PRESETS = {
    "鈴鹿サーキット（フルコース）": {
        "lat0": 34.8433,
        "lon0": 136.5388,
        "default_car": "FF軽自動車 (N-ONE)",
        "corners": [
            ("1-2コーナー", 600, 1050),
            ("S字(2つ目)", 1150, 1450),
            ("S字(3-4つ目)", 1450, 1780),
            ("デグナー(1つ目)", 1800, 2020),
            ("デグナー(2つ目)", 2020, 2260),
            ("ヘアピン", 2500, 2780),
            ("200R", 2950, 3250),
            ("スプーン(入口)", 3400, 3720),
            ("スプーン(出口)", 3720, 4050),
            ("130R", 4400, 4680),
            ("シケイン", 5000, 5350),
        ],
        "straights": [
            ("ホームストレート", 0, 580),
            ("西ストレート", 4050, 4400),
        ],
    },
    "富士スピードウェイ（レーシングコース）": {
        "lat0": 35.3725,
        "lon0": 138.9220,
        "default_car": "スポーツカー (GR86/Civic)",
        "corners": [
            ("TGR(1コーナー)", 1200, 1550),
            ("コカ・コーラ", 1700, 2100),
            ("100R", 2300, 2700),
            ("アドバン", 2800, 3150),
            ("ダンロップ", 3400, 3750),
        ],
        "straights": [
            ("ホームストレート", 0, 1150),
        ],
    },
    "筑波サーキット（TC2000）": {
        "lat0": 36.1927,
        "lon0": 140.0963,
        "default_car": "FF軽自動車 (N-ONE)",
        "corners": [
            ("1コーナー", 250, 480),
            ("1ヘアピン", 700, 950),
            ("ダンロップ", 1100, 1300),
            ("2ヘアピン", 1350, 1580),
            ("最終コーナー", 1750, 2020),
        ],
        "straights": [
            ("バックストレート", 1580, 1750),
        ],
    },
    "その他・フリー設定": {
        "lat0": 34.8433,
        "lon0": 136.5388,
        "default_car": "スポーツカー",
        "corners": [],
        "straights": [],
    },
}

TARGET_COLS = [
    "timestamp", "lap_number", "elapsed_time", "distance_traveled",
    "latitude", "longitude", "speed", "lateral_acc", "longitudinal_acc",
    "combined_acc", "rpm", "throttle", "coolant_temp", "afr",
]

# ==============================================================================
# 1. rc_loader & lap_summary: セッション管理・列絞り込み・float32最適化
# ==============================================================================
def format_lap_time(sec: float) -> str:
    if pd.isna(sec) or sec <= 0:
        return "--:--.---"
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:06.3f}"

@st.cache_data(show_spinner="CSVを読み込んでいます...")
def load_racechrono_v3_csv(file_bytes: bytes) -> pd.DataFrame:
    text = file_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines(keepends=True)

    header_idx = None
    for i, line in enumerate(lines[:40]):
        if line.startswith("timestamp,"):
            header_idx = i
            break

    target_set = set(TARGET_COLS)
    def col_filter(col_name: str) -> bool:
        return col_name.replace("\\_", "_").strip() in target_set

    if header_idx is None:
        df = pd.read_csv(io.StringIO(text), usecols=col_filter, low_memory=False)
    else:
        csv_body = "".join([lines[header_idx]] + lines[header_idx + 3 :])
        df = pd.read_csv(io.StringIO(csv_body), usecols=col_filter, low_memory=False)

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
    raw = uploaded_file.getvalue()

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

def build_lap_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], str]:
    rows = []
    if "session_name" not in df.columns:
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
            return "PIT/OUT"
        if row["lap_sec"] == best_sec:
            return "BEST"
        return ""

    summary["状態"] = summary.apply(judge_tag, axis=1)
    summary["Lap"] = summary["lap_number"]
    summary["タイム"] = summary["lap_sec"].apply(format_lap_time)
    summary["ベスト差"] = summary["lap_sec"].apply(
        lambda x: f"+{x - best_sec:.3f}" if (pd.notna(x) and pd.notna(best_sec) and x > best_sec) else ("基準" if x == best_sec else "-")
    )
    summary["最高速"] = summary["max_speed"].apply(lambda x: f"{x:.0f}" if pd.notna(x) else "-")

    valid_ids = summary["lap_id"].tolist()
    best_id = summary.loc[valid_secs.idxmin(), "lap_id"] if not valid_secs.empty else valid_ids[0]
    return summary, valid_ids, best_id

def generate_demo_df() -> pd.DataFrame:
    n = 1000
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
        ("PMセッション", 1, -8.0, -0.6),
        ("PMセッション", 2, -2.0, -0.8),
        ("PMセッション", 3, 0.0, 0.0),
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
# 2. 座標変換 & 横ズレ解析（緯度の余弦補正でコース形状を維持）
# ==============================================================================
def latlon_to_xy(lat, lon, lat0=34.8433, lon0=136.5388):
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    R = 6378137.0
    lat0_rad = np.radians(lat0)
    x = R * np.radians(lon - lon0) * np.cos(lat0_rad)
    y = R * np.radians(lat - lat0)
    return x, y

def compute_spatial_alignment(d_ref, d_tgt, lat0, lon0):
    x_ref, y_ref = latlon_to_xy(d_ref["latitude"], d_ref["longitude"], lat0, lon0)
    x_tgt, y_tgt = latlon_to_xy(d_tgt["latitude"], d_tgt["longitude"], lat0, lon0)

    n_pts = min(len(x_ref), len(x_tgt))
    x_ref, y_ref = x_ref[:n_pts], y_ref[:n_pts]
    x_tgt, y_tgt = x_tgt[:n_pts], y_tgt[:n_pts]

    dx = np.gradient(x_ref)
    dy = np.gradient(y_ref)
    norm = np.where(np.hypot(dx, dy) == 0, 1e-6, np.hypot(dx, dy))
    nx = -dy / norm
    ny = dx / norm

    lat_offset = (x_tgt - x_ref) * nx + (y_tgt - y_ref) * ny
    return lat_offset, x_ref, y_ref, x_tgt, y_tgt

def classify_accel_state(speed_kmh):
    state = np.zeros(len(speed_kmh), dtype=int)
    state[speed_kmh >= 120] = 1
    state[speed_kmh <= 80] = -1
    return state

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
# 3. グラフ描画コンポーネント（WebGL高速化 ＋ ボトムスピード差マップ表示）
# ==============================================================================
def plot_track_map_with_corners(
    x_ref, y_ref, x_tgt, y_tgt, speed_ref, speed_tgt, dist, accel_state,
    current_idx=0, corner_defs=None, show_tgt_line=True
):
    fig = go.Figure()
    color_map = {1: "#38d39f", -1: "#ff5c5c", 0: "#888888"}

    colors = [color_map[int(s)] for s in accel_state]
    fig.add_trace(go.Scattergl(
        x=x_ref, y=y_ref, mode="markers",
        marker=dict(color=colors, size=4),
        name="基準ラップ(Ref)", hoverinfo="skip", showlegend=False,
    ))

    if show_tgt_line:
        fig.add_trace(go.Scattergl(
            x=x_tgt, y=y_tgt, mode="lines",
            line=dict(color="rgba(255,213,79,0.55)", width=1.5, dash="dot"),
            name="比較ラップ(Target)", hoverinfo="skip", showlegend=False,
        ))

    fig.add_trace(go.Scattergl(
        x=[x_ref[0]], y=[y_ref[0]], mode="markers+text",
        marker=dict(symbol="square", size=9, color="#f5c542"),
        text=["S/F"], textposition="middle right",
        textfont=dict(color="white", size=11), showlegend=False,
    ))

    # 再生カーソル（基準ラップ＆比較ラップ）
    if current_idx < len(x_ref):
        curr_x, curr_y, curr_v = x_ref[current_idx], y_ref[current_idx], speed_ref[current_idx]
        curr_v_tgt = speed_tgt[current_idx] if current_idx < len(speed_tgt) else np.nan
        fig.add_trace(go.Scattergl(
            x=[curr_x], y=[curr_y], mode="markers",
            marker=dict(size=13, color="#ffffff", line=dict(color="#111111", width=2)),
            showlegend=False,
        ))
        diff_txt = f" (比 {curr_v_tgt - curr_v:+.0f})" if pd.notna(curr_v_tgt) else ""
        fig.add_annotation(
            x=curr_x, y=curr_y, text=f"<b>{curr_v:.0f} km/h{diff_txt}</b>",
            showarrow=True, arrowhead=0, ax=0, ay=-26,
            bgcolor="white", font=dict(color="#111111", size=11), borderpad=3,
        )

    # コーナーごとのボトムスピードをマップ表示（Ref と Target 比較）
    if corner_defs:
        for name, d_start, d_end in corner_defs:
            mask = (dist >= d_start) & (dist <= d_end)
            if not np.any(mask):
                continue
            idxs = np.where(mask)[0]
            min_idx = idxs[int(np.argmin(speed_ref[idxs]))]
            v_min_ref = float(speed_ref[min_idx])
            v_min_tgt = float(np.min(speed_tgt[idxs]))
            dv = v_min_tgt - v_min_ref

            badge_color = "#38d39f" if dv > 0.5 else ("#ff5c5c" if dv < -0.5 else "#f5c542")
            label = f"{name}<br><b>{v_min_ref:.0f}</b> (比{v_min_tgt:.0f} / {dv:+.0f})"

            fig.add_annotation(
                x=x_ref[min_idx], y=y_ref[min_idx], text=label,
                showarrow=True, arrowhead=0, arrowcolor=badge_color, arrowwidth=1.2,
                ax=22, ay=-18,
                bgcolor="rgba(20,22,28,0.88)", bordercolor=badge_color, borderwidth=1,
                font=dict(color="white", size=9), borderpad=2,
            )

    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#111318", plot_bgcolor="#111318",
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
        margin=dict(l=5, r=5, t=5, b=5), height=420,
    )
    return fig

def plot_multichannel_telemetry(dist, channels_cfg, current_idx=0, delta_t=None):
    channels = [
        {"name": "速度 (青:基準 / 赤点線:比較)", "data": channels_cfg.get("speed_kmh"), "color": "#4fc3f7", "unit": "km/h", "data2": channels_cfg.get("speed_kmh_tgt")},
    ]
    if delta_t is not None:
        channels.append({"name": "Delta-T (比較 - 基準)", "data": delta_t, "color": "#ffd54f", "unit": "s"})
    if "rpm" in channels_cfg and channels_cfg["rpm"] is not None:
        channels.append({"name": "エンジン回転数", "data": channels_cfg["rpm"], "color": "#ffb74d", "unit": "rpm"})
    if "throttle" in channels_cfg and channels_cfg["throttle"] is not None:
        channels.append({"name": "スロットル開度", "data": channels_cfg["throttle"], "color": "#aed581", "unit": "%"})
    if "longitudinal_acc" in channels_cfg and channels_cfg["longitudinal_acc"] is not None:
        channels.append({"name": "前後G", "data": channels_cfg["longitudinal_acc"], "color": "#e0e0e0", "unit": "G", "type": "filled_g"})
    if "lateral_acc" in channels_cfg and channels_cfg["lateral_acc"] is not None:
        channels.append({"name": "横G", "data": channels_cfg["lateral_acc"], "color": "#80cbc4", "unit": "G"})
    if "afr" in channels_cfg and channels_cfg["afr"] is not None:
        channels.append({"name": "空燃比", "data": channels_cfg["afr"], "color": "#f06292", "unit": "AFR"})
    if "coolant_temp" in channels_cfg and channels_cfg["coolant_temp"] is not None:
        channels.append({"name": "水温", "data": channels_cfg["coolant_temp"], "color": "#ef5350", "unit": "°C"})

    fig = make_subplots(
        rows=len(channels), cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=[ch["name"] for ch in channels],
    )

    curr_d = dist[current_idx] if current_idx < len(dist) else dist[-1]

    for idx, ch in enumerate(channels, start=1):
        y_data = np.asarray(ch["data"], dtype=float)
        color = ch["color"]

        if ch.get("type") == "filled_g":
            fig.add_trace(go.Scattergl(x=dist, y=np.where(y_data > 0, y_data, 0), mode="lines", line=dict(width=0), fill="tozeroy", fillcolor="rgba(56,211,159,0.25)", showlegend=False), row=idx, col=1)
            fig.add_trace(go.Scattergl(x=dist, y=np.where(y_data < 0, y_data, 0), mode="lines", line=dict(width=0), fill="tozeroy", fillcolor="rgba(255,92,92,0.25)", showlegend=False), row=idx, col=1)
            fig.add_hline(y=0, line_width=0.7, line_color="rgba(255,255,255,0.25)", row=idx, col=1)

        fig.add_trace(go.Scattergl(x=dist, y=y_data, mode="lines", line=dict(color=color, width=1.8), name=ch["name"], showlegend=False), row=idx, col=1)
        if ch.get("data2") is not None:
            fig.add_trace(go.Scattergl(x=dist, y=ch["data2"], mode="lines", line=dict(color="#ff5c5c", width=1.4, dash="dot"), showlegend=False), row=idx, col=1)

        curr_v = y_data[current_idx] if current_idx < len(y_data) else y_data[-1]
        fig.add_trace(go.Scattergl(x=[curr_d], y=[curr_v], mode="markers", marker=dict(size=6, color="white", line=dict(color=color, width=2)), showlegend=False), row=idx, col=1)

        fig.update_yaxes(title_text=ch["unit"], title_font=dict(size=9, color="#aaaaaa"), tickfont=dict(size=8, color="#aaaaaa"), showgrid=True, gridcolor="rgba(255,255,255,0.08)", row=idx, col=1)

    fig.add_vline(x=curr_d, line_width=1.2, line_color="rgba(255,255,255,0.7)")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111318",
        plot_bgcolor="#111318",
        height=140 * len(channels),
        margin=dict(l=45, r=15, t=25, b=30),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="距離 (m)", row=len(channels), col=1)
    return fig

def plot_line_comparison(lat_offset, dist):
    fig = go.Figure()
    fig.add_hline(y=0, line_width=1, line_color="#888888", line_dash="dash")
    fig.add_trace(go.Scattergl(
        x=dist, y=lat_offset, mode="lines",
        line=dict(color="#ff5c5c", width=2),
        fill="tozeroy", fillcolor="rgba(255,92,92,0.1)",
        hovertemplate="距離: %{x:.0f} m<br>横ズレ: %{y:+.2f} m<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#111318", plot_bgcolor="#111318",
        title="走行ライン比較（Target - Ref 基準比）",
        xaxis_title="距離 (m)", yaxis_title="横ズレ量 (m)",
        height=320, margin=dict(l=40, r=20, t=40, b=30),
    )
    return fig

# ==============================================================================
# 4. ストレート加速分析・ロス区間抽出 & Gemini AIコーチ
# ==============================================================================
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

def extract_coaching_features(grid_dist, v_ref, v_tgt, dt_arr, lat_offset=None, window_m=150):
    step_m = grid_dist[1] - grid_dist[0] if len(grid_dist) > 1 else 1.0
    w_idx = max(1, int(window_m / step_m))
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

        seg_info = {
            "rank": rank,
            "start_m": int(grid_dist[start_idx]),
            "end_m": int(grid_dist[end_idx]),
            "time_loss_sec": round(loss, 3),
            "entry_speed_diff_kmh": round(float(v_tgt_seg[0] - v_ref_seg[0]), 1),
            "bottom_speed_diff_kmh": round(float(v_tgt_seg[min_tgt_idx] - v_ref_seg[min_ref_idx]), 1),
            "bottom_pos_diff_m": round(float((min_tgt_idx - min_ref_idx) * step_m), 1),
            "exit_speed_diff_kmh": round(float(v_tgt_seg[-1] - v_ref_seg[-1]), 1),
        }
        if lat_offset is not None:
            seg_lat = lat_offset[start_idx:end_idx]
            seg_info["avg_line_offset_m"] = round(float(np.mean(seg_lat)), 2)
            seg_info["max_line_offset_m"] = round(float(seg_lat[np.argmax(np.abs(seg_lat))]), 2)
        top_segments.append(seg_info)
        mask_start = max(0, start_idx - w_idx // 2)
        mask_end = min(len(temp_diff), end_idx + w_idx // 2)
        temp_diff[mask_start:mask_end] = -999.0
    return top_segments

def generate_driving_advice(segments, straight_ref, straight_tgt, track_name, car_info):
    api_key = os.environ.get("GEMINI_API_KEY")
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
            f"\n【ワースト{s['rank']}】距離 {s['start_m']}m 〜 {s['end_m']}m (ロス: +{s['time_loss_sec']}秒)\n"
            f"- 進入速度差: {s['entry_speed_diff_kmh']:+.1f} km/h\n"
            f"- ボトム速度差: {s['bottom_speed_diff_kmh']:+.1f} km/h (ボトム地点のズレ: {s['bottom_pos_diff_m']:+.1f} m ※プラスは奥)\n"
            f"- 脱出速度差: {s['exit_speed_diff_kmh']:+.1f} km/h\n"
        )
        if "max_line_offset_m" in s:
            data_text += f"- 走行ラインのズレ(基準比): 平均 {s['avg_line_offset_m']:+.2f}m / 最大 {s['max_line_offset_m']:+.2f}m\n"

    prompt = f"""
あなたは経験豊富なレーシングチームのチーフエンジニア兼ドライビングコーチです。
以下の走行データ比較（ターゲットラップ vs 基準ラップ）をもとに、ドライバーがピットイン後3分で理解し、次の走行枠で試せる具体的なアドバイスを出力してください。
- コース: {track_name}
- 車両: {car_info}
- 符号はすべて (ターゲット - 基準) です。

【最重要：ストレート区間の加速分析】
（左がターゲット、右が基準）
{straight_text}
※特に立ち上がり速度から最高速への伸び、所要時間、平均加速Gの差に注目し、加速で損をしていないか・シフトタイミングやアクセル全開の遅れがないかを最優先で評価してください。

【タイムロスが大きいワースト区間】
{data_text}
"""
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text

# ==============================================================================
# 5. メインUI（セッション比較 ＋ 再生ボタン ＋ マップボトムスピード比較）
# ==============================================================================
st.sidebar.header("1. コース・ログ設定")
selected_track = st.sidebar.selectbox("走行コース", list(TRACK_PRESETS.keys()))
track_info = TRACK_PRESETS[selected_track]
car_info = st.sidebar.text_input("車両情報", value=track_info["default_car"])
use_demo = st.sidebar.checkbox("デモデータで動かす", value=True)

uploaded_files = st.sidebar.file_uploader(
    "複数セッション読込可 (.csv / .rcz)", type=["csv", "rcz"], accept_multiple_files=True
)

df = None
if uploaded_files:
    dfs = []
    for uf in uploaded_files:
        parsed = read_uploaded_log(uf)
        if parsed is not None:
            session_label = os.path.splitext(uf.name)[0]
            parsed["session_name"] = session_label
            dfs.append(parsed)
    if dfs:
        df = pd.concat(dfs, ignore_index=True)
elif use_demo:
    df = generate_demo_df()

if df is None:
    st.info("左のサイドバーからCSV/RCZファイルを選択してください。")
    st.stop()

lap_summary, valid_ids, best_id = build_lap_summary(df)

if not valid_ids:
    st.error("有効なラップデータを抽出できませんでした。ログを確認してください。")
    st.stop()

# セッション単位・ラップ単位で基準と比較を選択
default_ref_idx = valid_ids.index(best_id) if best_id in valid_ids else 0
default_tgt_idx = 0 if default_ref_idx != 0 else min(1, len(valid_ids) - 1)

st.sidebar.header("2. セッション・ラップ比較選択")
ref_id = st.sidebar.selectbox("基準 (Ref)", valid_ids, index=default_ref_idx)
tgt_id = st.sidebar.selectbox("比較 (Target)", valid_ids, index=default_tgt_idx)

ref_sess, ref_lap_str = ref_id.split(" | Lap ")
tgt_sess, tgt_lap_str = tgt_id.split(" | Lap ")
lap_ref_num = int(ref_lap_str)
lap_tgt_num = int(tgt_lap_str)

df_ref = df[(df["session_name"] == ref_sess) & (df["lap_number"] == lap_ref_num)].sort_values("distance_traveled").reset_index(drop=True)
df_tgt = df[(df["session_name"] == tgt_sess) & (df["lap_number"] == lap_tgt_num)].sort_values("distance_traveled").reset_index(drop=True)

n_pts = min(len(df_ref), len(df_tgt))
df_ref = df_ref.iloc[:n_pts].reset_index(drop=True)
df_tgt = df_tgt.iloc[:n_pts].reset_index(drop=True)

grid_dist = df_ref["distance_traveled"].values
v_ref_arr = df_ref["speed_kmh"].values
v_tgt_arr = df_tgt["speed_kmh"].values

lat_offset, x_ref, y_ref, x_tgt, y_tgt = compute_spatial_alignment(
    df_ref, df_tgt, track_info["lat0"], track_info["lon0"]
)
accel_state_ref = classify_accel_state(v_ref_arr)

# --- タイトル & 横長タイムテーブル ---
st.title(f"🏁 {selected_track}")

st.caption("📋 セッション・ラップ一覧（自動判定）")
st.dataframe(
    lap_summary[["セッション", "Lap", "状態", "タイム", "ベスト差", "最高速"]],
    hide_index=True,
    use_container_width=True,
    height=180,
)

# --- 再生コントロール ---
if "curr_idx" not in st.session_state:
    st.session_state.curr_idx = 0
if "is_playing" not in st.session_state:
    st.session_state.is_playing = False

# ラップ変更時に範囲外なら戻す
if st.session_state.curr_idx >= len(grid_dist):
    st.session_state.curr_idx = 0

ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([0.9, 0.9, 0.9, 1.5, 4.0])
with ctrl1:
    if st.button("▶ 再生", use_container_width=True):
        st.session_state.is_playing = True
with ctrl2:
    if st.button("⏸ 停止", use_container_width=True):
        st.session_state.is_playing = False
with ctrl3:
    if st.button("⏮ 先頭へ", use_container_width=True):
        st.session_state.is_playing = False
        st.session_state.curr_idx = 0
with ctrl4:
    play_step = st.select_slider("速度", options=[5, 10, 20, 40], value=10, label_visibility="collapsed")
with ctrl5:
    current_idx = st.slider(
        "再生位置", 0, len(grid_dist) - 1, st.session_state.curr_idx,
        format="地点インデックス: %d", label_visibility="collapsed"
    )
    if not st.session_state.is_playing:
        st.session_state.curr_idx = current_idx

curr_d = grid_dist[st.session_state.curr_idx]

# --- 3カラム HUD（マップ ＋ コーナー比較 ＋ 現在地HUD）---
col_map, col_corner, col_hud = st.columns([2.6, 1.1, 1.0])

with col_map:
    fig_map = plot_track_map_with_corners(
        x_ref, y_ref, x_tgt, y_tgt, v_ref_arr, v_tgt_arr,
        grid_dist, accel_state_ref, st.session_state.curr_idx, track_info["corners"]
    )
    st.plotly_chart(fig_map, use_container_width=True)

with col_corner:
    c_name, c_entry, c_min_ref, c_min_tgt, c_exit = get_current_corner_info(
        curr_d, grid_dist, v_ref_arr, v_tgt_arr, track_info["corners"]
    )
    st.caption("コーナー情報（基準 vs 比較）")
    st.markdown(f"**{c_name}**")
    st.metric("進入速度 (基準)", f"{c_entry:.0f} km/h" if pd.notna(c_entry) else "-")
    delta_min = f"{c_min_tgt - c_min_ref:+.1f} km/h" if (pd.notna(c_min_ref) and pd.notna(c_min_tgt)) else None
    st.metric("ボトム速度 (基準)", f"{c_min_ref:.0f} km/h" if pd.notna(c_min_ref) else "-", delta=delta_min)
    st.metric("脱出速度 (基準)", f"{c_exit:.0f} km/h" if pd.notna(c_exit) else "-")

with col_hud:
    idx_now = st.session_state.curr_idx
    state_label = "加速中" if accel_state_ref[idx_now] == 1 else ("減速中" if accel_state_ref[idx_now] == -1 else "一定")
    st.caption(f"{ref_sess} L{lap_ref_num} / {curr_d:.0f} m")
    dv_now = f"{v_tgt_arr[idx_now] - v_ref_arr[idx_now]:+.1f} km/h"
    st.metric(state_label, f"{v_ref_arr[idx_now]:.1f} km/h", delta=dv_now)
    if "longitudinal_acc" in df_ref.columns:
        st.metric("前後G", f"{df_ref['longitudinal_acc'].iloc[idx_now]:+.2f} G")
    if "lateral_acc" in df_ref.columns:
        st.metric("横G", f"{df_ref['lateral_acc'].iloc[idx_now]:+.2f} G")

# --- 下段マルチチャンネル ＆ AI ---
tab1, tab2, tab3 = st.tabs(["📊 グラフ（多チャンネル同期）", "📐 走行ライン比較", "🤖 AIアドバイス＆ロス区間"])

with tab1:
    dt_arr = df_tgt["elapsed_time"].values - df_ref["elapsed_time"].values
    channels_cfg = {
        "speed_kmh": v_ref_arr,
        "speed_kmh_tgt": v_tgt_arr,
        "rpm": df_ref["rpm"].values if "rpm" in df_ref.columns else None,
        "throttle": df_ref["throttle"].values if "throttle" in df_ref.columns else None,
        "longitudinal_acc": df_ref["longitudinal_acc"].values if "longitudinal_acc" in df_ref.columns else None,
        "lateral_acc": df_ref["lateral_acc"].values if "lateral_acc" in df_ref.columns else None,
        "afr": df_ref["afr"].values if "afr" in df_ref.columns else None,
        "coolant_temp": df_ref["coolant_temp"].values if "coolant_temp" in df_ref.columns else None,
    }
    fig_full = plot_multichannel_telemetry(grid_dist, channels_cfg, st.session_state.curr_idx, delta_t=dt_arr)
    st.plotly_chart(fig_full, use_container_width=True)

with tab2:
    fig_line = plot_line_comparison(lat_offset, grid_dist)
    st.plotly_chart(fig_line, use_container_width=True)

with tab3:
    straight_defs = track_info.get("straights", [])
    straight_ref = extract_straight_acceleration(df_ref, straight_defs)
    straight_tgt = extract_straight_acceleration(df_tgt, straight_defs)

    if straight_ref:
        st.subheader("ストレート区間 加速比較（基準ラップ）")
        st.dataframe(pd.DataFrame(straight_ref), hide_index=True, use_container_width=True)

    segments = extract_coaching_features(grid_dist, v_ref_arr, v_tgt_arr, dt_arr, lat_offset)
    if segments:
        top = segments[0]
        st.warning(f"いちばんタイムを縮められそうな場所：**{top['start_m']}m 〜 {top['end_m']}m（+{top['time_loss_sec']} 秒ロス）**")
        st.dataframe(pd.DataFrame(segments), hide_index=True, use_container_width=True)

    if st.button("Gemini AIアドバイスを生成する"):
        with st.spinner("解析中..."):
            advice = generate_driving_advice(segments, straight_ref, straight_tgt, selected_track, car_info)
            st.markdown(advice)

# --- 再生ループ ---
if st.session_state.is_playing:
    next_idx = st.session_state.curr_idx + play_step
    if next_idx >= len(grid_dist):
        st.session_state.curr_idx = 0
        st.session_state.is_playing = False
    else:
        st.session_state.curr_idx = next_idx
        time.sleep(0.15)
        st.rerun()
