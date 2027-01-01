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
        "default_car": "スポーツカー (GR86/Civic)",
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

# 読み込み対象の列（ポイント4：不要な列を読み込まない）
TARGET_COLS = [
    "timestamp", "lap_number", "elapsed_time", "distance_traveled",
    "latitude", "longitude", "speed", "lateral_acc", "longitudinal_acc",
    "combined_acc", "rpm", "throttle", "coolant_temp", "afr",
]

# ==============================================================================
# 1. rc_loader & lap_summary: キャッシュ・列絞り込み・float32最適化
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

    # 必要な列だけを読み込むフィルタ関数（列名揺れ・バックスラッシュ対策付き）
    target_set = set(TARGET_COLS)
    def col_filter(col_name: str) -> bool:
        return col_name.replace("\\_", "_").strip() in target_set

    if header_idx is None:
        df = pd.read_csv(io.StringIO(text), usecols=col_filter, low_memory=False)
    else:
        csv_body = "".join([lines[header_idx]] + lines[header_idx + 3 :])
        df = pd.read_csv(io.StringIO(csv_body), usecols=col_filter, low_memory=False)

    df.columns = [c.replace("\\_", "_").strip() for c in df.columns]

    # メモリ節約のため float32 にキャスト（緯度経度・時間は精度維持のため float64）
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

def build_lap_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, list[int], int]:
    rows = []
    laps = sorted(df["lap_number"].dropna().unique())
    for lap in laps:
        d = df[df["lap_number"] == lap].sort_values("distance_traveled")
        if len(d) < 5:
            continue
        t_col = "elapsed_time" if "elapsed_time" in d.columns else None
        if t_col and d[t_col].notna().sum() > 2:
            lap_sec = float(d[t_col].max() - d[t_col].min())
        else:
            lap_sec = np.nan
        max_spd = float(d["speed_kmh"].max()) if "speed_kmh" in d.columns else np.nan
        dist_m = float(d["distance_traveled"].max() - d["distance_traveled"].min()) if "distance_traveled" in d.columns else np.nan
        rows.append({
            "lap_number": int(lap),
            "lap_sec": lap_sec,
            "max_speed": max_spd,
            "dist_m": dist_m,
        })

    summary = pd.DataFrame(rows)
    if summary.empty:
        return pd.DataFrame(), [], 0

    valid_secs = summary["lap_sec"].dropna()
    best_sec = valid_secs.min() if not valid_secs.empty else np.nan
    med_sec = valid_secs.median() if not valid_secs.empty else np.nan

    def judge_tag(row):
        if pd.isna(row["lap_sec"]):
            return ""
        if pd.notna(med_sec) and row["lap_sec"] > med_sec * 1.15:
            if row["lap_number"] == summary["lap_number"].max():
                return "IN"
            return "PIT"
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
    valid_laps = summary["Lap"].tolist()
    if not valid_secs.empty:
        best_lap = int(summary.loc[valid_secs.idxmin(), "Lap"])
    else:
        best_lap = valid_laps[0]
    return summary, valid_laps, best_lap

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
        (1, -25.0, 0.0),
        (2, -12.0, 0.0),
        (3, -3.5, 1.5),
        (4, -0.8, 0.6),
        (5, -1.2, -0.8),
        (6, 0.0, 0.0),
    ]
    for lap_num, spd_bias, offset_amp in lap_configs:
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

def classify_accel_state(speed_kmh, accel_th=0.12, decel_th=-0.12):
    state = np.zeros(len(speed_kmh), dtype=int)
    state[speed_kmh >= 120] = 1
    state[speed_kmh <= 80] = -1
    return state

def get_current_corner_info(curr_d, dist, speed, corner_defs):
    for name, d_start, d_end in corner_defs:
        if d_start <= curr_d <= d_end:
            mask = (dist >= d_start) & (dist <= d_end)
            seg_spd = speed[mask]
            entry_spd = float(seg_spd[0]) if len(seg_spd) > 0 else np.nan
            min_spd = float(np.min(seg_spd)) if len(seg_spd) > 0 else np.nan
            exit_spd = float(seg_spd[-1]) if len(seg_spd) > 0 else np.nan
            return name, entry_spd, min_spd, exit_spd
    return "ストレート / 区間外", np.nan, np.nan, np.nan

# ==============================================================================
# 3. グラフ描画コンポーネント（ポイント3：go.Scattergl でWebGL高速化）
# ==============================================================================
def plot_track_map_with_corners(x_ref, y_ref, x_tgt, y_tgt, speed, dist, accel_state, current_idx=0, corner_defs=None):
    fig = go.Figure()
    color_map = {1: "#38d39f", -1: "#ff5c5c", 0: "#888888"}

    # WebGL版 Scattergl で一括描画
    colors = [color_map[int(s)] for s in accel_state]
    fig.add_trace(go.Scattergl(
        x=x_ref, y=y_ref, mode="markers",
        marker=dict(color=colors, size=4),
        hoverinfo="skip", showlegend=False,
    ))

    fig.add_trace(go.Scattergl(
        x=[x_ref[0]], y=[y_ref[0]], mode="markers+text",
        marker=dict(symbol="square", size=9, color="#f5c542"),
        text=["S/F"], textposition="middle right",
        textfont=dict(color="white", size=11), showlegend=False,
    ))

    if current_idx < len(x_ref):
        curr_x, curr_y, curr_v = x_ref[current_idx], y_ref[current_idx], speed[current_idx]
        fig.add_trace(go.Scattergl(
            x=[curr_x], y=[curr_y], mode="markers",
            marker=dict(size=12, color="white", line=dict(color="#111111", width=2)),
            showlegend=False,
        ))
        fig.add_annotation(
            x=curr_x, y=curr_y, text=f"<b>{curr_v:.0f} km/h</b>",
            showarrow=True, arrowhead=0, ax=0, ay=-24,
            bgcolor="white", font=dict(color="#111111", size=11), borderpad=3,
        )

    if corner_defs:
        for name, d_start, d_end in corner_defs:
            mask = (dist >= d_start) & (dist <= d_end)
            if not np.any(mask):
                continue
            idxs = np.where(mask)[0]
            min_idx = idxs[int(np.argmin(speed[idxs]))]
            fig.add_annotation(
                x=x_ref[min_idx], y=y_ref[min_idx], text=f"{name} <b>{speed[min_idx]:.0f}</b>",
                showarrow=True, arrowhead=0, arrowcolor="#f5c542", arrowwidth=1, ax=18, ay=-16,
                bgcolor="rgba(25,25,30,0.85)", bordercolor="#f5c542", borderwidth=1,
                font=dict(color="white", size=9), borderpad=2,
            )

    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#111318", plot_bgcolor="#111318",
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
        margin=dict(l=5, r=5, t=5, b=5), height=360,
    )
    return fig

def plot_multichannel_telemetry(dist, channels_cfg, current_idx=0, delta_t=None):
    channels = [
        {"name": "速度", "data": channels_cfg.get("speed_kmh"), "color": "#4fc3f7", "unit": "km/h", "data2": channels_cfg.get("speed_kmh_tgt")},
    ]
    if delta_t is not None:
        channels.append({"name": "Delta-T", "data": delta_t, "color": "#ffd54f", "unit": "s"})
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
# 5. メインUI（横長タイムテーブル＋フルレイアウト）
# ==============================================================================
st.sidebar.header("1. コース・ログ設定")
selected_track = st.sidebar.selectbox("走行コース", list(TRACK_PRESETS.keys()))
track_info = TRACK_PRESETS[selected_track]
car_info = st.sidebar.text_input("車両情報", value=track_info["default_car"])
use_demo = st.sidebar.checkbox("デモデータで動かす", value=True)
uploaded_files = st.sidebar.file_uploader(
    "RaceChronoの .csv / .rcz", type=["csv", "rcz"], accept_multiple_files=True
)

df = None
if uploaded_files:
    dfs = []
    for i, uf in enumerate(uploaded_files):
        parsed = read_uploaded_log(uf)
        if parsed is not None:
            parsed["_source"] = uf.name
            if len(uploaded_files) > 1 and parsed["lap_number"].nunique() == 1:
                parsed["lap_number"] = i + 1
            dfs.append(parsed)
    if dfs:
        df = pd.concat(dfs, ignore_index=True)
elif use_demo:
    df = generate_demo_df()

if df is None:
    st.info("左のサイドバーからファイルを選択してください。")
    st.stop()

lap_summary, valid_laps, best_lap = build_lap_summary(df)

if not valid_laps:
    st.error("有効なラップデータを抽出できませんでした。ログを確認してください。")
    st.stop()

default_ref_idx = valid_laps.index(best_lap) if best_lap in valid_laps else 0
default_tgt_idx = min(len(valid_laps) - 1, max(0, default_ref_idx - 1))

st.sidebar.header("2. 比較ラップ選択")
lap_ref = st.sidebar.selectbox("基準ラップ (Ref)", valid_laps, index=default_ref_idx)
lap_tgt = st.sidebar.selectbox("比較ラップ (Target)", valid_laps, index=default_tgt_idx)

df_ref = df[df["lap_number"] == lap_ref].sort_values("distance_traveled").reset_index(drop=True)
df_tgt = df[df["lap_number"] == lap_tgt].sort_values("distance_traveled").reset_index(drop=True)

n_pts = min(len(df_ref), len(df_tgt))
df_ref = df_ref.iloc[:n_pts].reset_index(drop=True)
df_tgt = df_tgt.iloc[:n_pts].reset_index(drop=True)

grid_dist = df_ref["distance_traveled"].values

lat_offset, x_ref, y_ref, x_tgt, y_tgt = compute_spatial_alignment(
    df_ref, df_tgt, track_info["lat0"], track_info["lon0"]
)

accel_state_ref = classify_accel_state(df_ref["speed_kmh"].values)

# --- タイトル & 横長タイムテーブル ---
st.title(f"🏁 {selected_track}")

st.caption("📋 ラップ一覧（自動判定）")
st.dataframe(
    lap_summary[["Lap", "状態", "タイム", "ベスト差", "最高速"]],
    hide_index=True,
    use_container_width=True,
    height=180,
)

if "curr_idx" not in st.session_state:
    st.session_state.curr_idx = min(300, len(grid_dist) - 1)

current_idx = st.slider(
    "再生位置（距離 m）", 0, len(grid_dist) - 1, st.session_state.curr_idx,
    format="地点インデックス: %d"
)
st.session_state.curr_idx = current_idx
curr_d = grid_dist[current_idx]

# --- 3カラム HUD（マップ ＋ コーナー情報 ＋ 現在地HUD）---
col_map, col_corner, col_hud = st.columns([2.5, 1.0, 1.0])

with col_map:
    v_ref_arr = df_ref["speed_kmh"].values
    fig_map = plot_track_map_with_corners(
        x_ref, y_ref, x_tgt, y_tgt, v_ref_arr, grid_dist, accel_state_ref, current_idx, track_info["corners"]
    )
    st.plotly_chart(fig_map, use_container_width=True)

with col_corner:
    c_name, c_entry, c_min, c_exit = get_current_corner_info(curr_d, grid_dist, v_ref_arr, track_info["corners"])
    st.caption("コーナー情報")
    st.markdown(f"**{c_name}**")
    st.metric("進入速度", f"{c_entry:.0f} km/h" if pd.notna(c_entry) else "-")
    st.metric("ボトム速度", f"{c_min:.0f} km/h" if pd.notna(c_min) else "-")
    st.metric("脱出速度", f"{c_exit:.0f} km/h" if pd.notna(c_exit) else "-")

with col_hud:
    state_label = "加速中" if accel_state_ref[current_idx] == 1 else ("減速中" if accel_state_ref[current_idx] == -1 else "一定")
    st.caption(f"Lap {lap_ref} / {curr_d:.0f} m")
    st.metric(state_label, f"{v_ref_arr[current_idx]:.1f} km/h")
    if "longitudinal_acc" in df_ref.columns:
        st.metric("前後G", f"{df_ref['longitudinal_acc'].iloc[current_idx]:+.2f} G")
    if "lateral_acc" in df_ref.columns:
        st.metric("横G", f"{df_ref['lateral_acc'].iloc[current_idx]:+.2f} G")

# --- 下段マルチチャンネル ＆ AI ---
tab1, tab2, tab3 = st.tabs(["📊 グラフ（多チャンネル同期）", "📐 走行ライン比較", "🤖 AIアドバイス＆ロス区間"])

with tab1:
    dt_arr = df_tgt["elapsed_time"].values - df_ref["elapsed_time"].values
    channels_cfg = {
        "speed_kmh": df_ref["speed_kmh"].values,
        "speed_kmh_tgt": df_tgt["speed_kmh"].values,
        "rpm": df_ref["rpm"].values if "rpm" in df_ref.columns else None,
        "throttle": df_ref["throttle"].values if "throttle" in df_ref.columns else None,
        "longitudinal_acc": df_ref["longitudinal_acc"].values if "longitudinal_acc" in df_ref.columns else None,
        "lateral_acc": df_ref["lateral_acc"].values if "lateral_acc" in df_ref.columns else None,
        "afr": df_ref["afr"].values if "afr" in df_ref.columns else None,
        "coolant_temp": df_ref["coolant_temp"].values if "coolant_temp" in df_ref.columns else None,
    }
    fig_full = plot_multichannel_telemetry(grid_dist, channels_cfg, current_idx, delta_t=dt_arr)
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

    segments = extract_coaching_features(grid_dist, v_ref_arr, df_tgt["speed_kmh"].values, dt_arr, lat_offset)
    if segments:
        top = segments[0]
        st.warning(f"いちばんタイムを縮められそうな場所：**{top['start_m']}m 〜 {top['end_m']}m（+{top['time_loss_sec']} 秒ロス）**")
        st.dataframe(pd.DataFrame(segments), hide_index=True, use_container_width=True)

    if st.button("Gemini AIアドバイスを生成する"):
        with st.spinner("解析中..."):
            advice = generate_driving_advice(segments, straight_ref, straight_tgt, selected_track, car_info)
            st.markdown(advice)
