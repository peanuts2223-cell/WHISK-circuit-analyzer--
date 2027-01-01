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

st.title("🏁 サーキット走行ログ分析ツール")

# ==============================================================================
# コースプリセット（位置情報に基づく基準設定）
# ==============================================================================
TRACK_PRESETS = {
    "鈴鹿サーキット（フルコース）": {"lat0": 34.8433, "lon0": 136.5388, "default_car": "スポーツカー (GR86/Civic)"},
    "富士スピードウェイ（レーシングコース）": {"lat0": 35.3725, "lon0": 138.9220, "default_car": "スポーツカー (GR86/Civic)"},
    "筑波サーキット（TC2000）": {"lat0": 36.1927, "lon0": 140.0963, "default_car": "FF軽自動車 (N-ONE/Alto)"},
    "その他・フリー設定": {"lat0": 34.8433, "lon0": 136.5388, "default_car": "スポーツカー"},
}

# ==============================================================================
# 1. rc_loader: RaceChrono Pro v3 CSV / RCZ ローダー
# ==============================================================================
@st.cache_data
def load_racechrono_v3_csv(file_bytes: bytes) -> pd.DataFrame:
    text = file_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines(keepends=True)

    header_idx = None
    for i, line in enumerate(lines[:40]):
        if line.startswith("timestamp,"):
            header_idx = i
            break

    if header_idx is None:
        df = pd.read_csv(io.StringIO(text), low_memory=False)
    else:
        csv_body = "".join([lines[header_idx]] + lines[header_idx + 3 :])
        df = pd.read_csv(io.StringIO(csv_body), low_memory=False)

    df.columns = [c.replace("\\_", "_").strip() for c in df.columns]

    num_cols = [
        "timestamp", "lap_number", "elapsed_time", "distance_traveled",
        "latitude", "longitude", "speed", "lateral_acc", "longitudinal_acc",
        "combined_acc", "rpm", "throttle", "coolant_temp", "afr",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "speed" in df.columns:
        max_spd = df["speed"].max()
        if pd.notna(max_spd) and max_spd < 95:
            df["speed_kmh"] = df["speed"] * 3.6
        else:
            df["speed_kmh"] = df["speed"]

    if "lap_number" not in df.columns or df["lap_number"].notna().sum() == 0:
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

def generate_demo_df() -> pd.DataFrame:
    n = 900
    theta = np.linspace(0, 2 * np.pi, n)
    dist = np.linspace(0, 2200, n)

    r = 320 + 80 * np.sin(3 * theta) + 40 * np.cos(5 * theta)
    x_ref = r * np.cos(theta)
    y_ref = r * np.sin(theta)
    offset_demo = 2.2 * np.exp(-((dist - 700) / 80) ** 2) - 1.5 * np.exp(-((dist - 1500) / 90) ** 2)
    x_tgt = x_ref + offset_demo * np.cos(theta)
    y_tgt = y_ref + offset_demo * np.sin(theta)

    lat0, lon0 = 34.8433, 136.5388
    R = 6378137.0
    lat_ref = lat0 + np.degrees(y_ref / R)
    lon_ref = lon0 + np.degrees(x_ref / (R * np.cos(np.radians(lat0))))
    lat_tgt = lat0 + np.degrees(y_tgt / R)
    lon_tgt = lon0 + np.degrees(x_tgt / (R * np.cos(np.radians(lat0))))

    speed_ref = 105 + 32 * np.sin(dist / 130) + 18 * np.cos(dist / 65)
    speed_tgt = (
        speed_ref
        - 4.5 * np.exp(-((dist - 700) / 70) ** 2)
        - 2.8 * np.exp(-((dist - 1500) / 80) ** 2)
        + 1.5 * np.exp(-((dist - 1100) / 90) ** 2)
    )

    dt_ref = np.diff(dist, prepend=0) / (np.maximum(speed_ref, 15) / 3.6)
    dt_tgt = np.diff(dist, prepend=0) / (np.maximum(speed_tgt, 15) / 3.6)
    t_ref = np.cumsum(dt_ref)
    t_tgt = np.cumsum(dt_tgt)

    lon_g_ref = np.gradient(speed_ref / 3.6) / np.maximum(np.gradient(t_ref), 1e-4) / 9.80665
    lon_g_tgt = np.gradient(speed_tgt / 3.6) / np.maximum(np.gradient(t_tgt), 1e-4) / 9.80665
    lat_g_ref = 0.85 * np.sin(3 * theta) + 0.35 * np.cos(5 * theta)
    lat_g_tgt = lat_g_ref * 0.96

    df_ref = pd.DataFrame({
        "lap_number": 1, "elapsed_time": t_ref, "distance_traveled": dist,
        "speed_kmh": speed_ref, "latitude": lat_ref, "longitude": lon_ref,
        "longitudinal_acc": lon_g_ref, "lateral_acc": lat_g_ref,
    })
    df_tgt = pd.DataFrame({
        "lap_number": 2, "elapsed_time": t_tgt, "distance_traveled": dist,
        "speed_kmh": speed_tgt, "latitude": lat_tgt, "longitude": lon_tgt,
        "longitudinal_acc": lon_g_tgt, "lateral_acc": lat_g_tgt,
    })
    return pd.concat([df_ref, df_tgt], ignore_index=True)

# ==============================================================================
# 2. line_analysis: 緯度・経度 -> 平面座標 & 横ズレ量 (lat_offset)
# ==============================================================================
def latlon_to_xy(lat, lon, lat0=None, lon0=None):
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    if lat0 is None: lat0 = lat[0]
    if lon0 is None: lon0 = lon[0]
    R = 6378137.0
    lat0_rad = np.radians(lat0)
    x = R * np.radians(lon - lon0) * np.cos(lat0_rad)
    y = R * np.radians(lat - lat0)
    return x, y

def compute_lateral_offset(grid_dist, d_ref, d_tgt, lat_col, lon_col, lat0=34.8433, lon0=136.5388):
    lat_ref_i = np.interp(grid_dist, d_ref["distance_traveled"], d_ref[lat_col].ffill().bfill())
    lon_ref_i = np.interp(grid_dist, d_ref["distance_traveled"], d_ref[lon_col].ffill().bfill())
    lat_tgt_i = np.interp(grid_dist, d_tgt["distance_traveled"], d_tgt[lat_col].ffill().bfill())
    lon_tgt_i = np.interp(grid_dist, d_tgt["distance_traveled"], d_tgt[lon_col].ffill().bfill())

    x_ref, y_ref = latlon_to_xy(lat_ref_i, lon_ref_i, lat0, lon0)
    x_tgt, y_tgt = latlon_to_xy(lat_tgt_i, lon_tgt_i, lat0, lon0)

    dx = np.gradient(x_ref)
    dy = np.gradient(y_ref)
    norm = np.where(np.hypot(dx, dy) == 0, 1e-6, np.hypot(dx, dy))
    nx = -dy / norm
    ny = dx / norm

    lat_offset = (x_tgt - x_ref) * nx + (y_tgt - y_ref) * ny
    return lat_offset, x_ref, y_ref, x_tgt, y_tgt

def plot_line_comparison(x_ref, y_ref, x_tgt, y_tgt, grid_dist, lat_offset, start_m=None, end_m=None):
    mask = (grid_dist >= start_m) & (grid_dist <= end_m) if (start_m is not None and end_m is not None) else np.ones(len(grid_dist), dtype=bool)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_ref[mask], y=y_ref[mask], mode="lines", name="Ref (基準)",
        line=dict(color="#4fc3f7", width=2.5),
        hovertemplate="距離: %{customdata:.0f}m<extra>Ref</extra>",
        customdata=grid_dist[mask],
    ))
    fig.add_trace(go.Scatter(
        x=x_tgt[mask], y=y_tgt[mask], mode="lines", name="Target (比較)",
        line=dict(color="#ff5c5c", width=2.5),
        hovertemplate="距離: %{customdata[0]:.0f}m<br>横ズレ: %{customdata[1]:+.2f}m<extra>Target</extra>",
        customdata=np.column_stack((grid_dist[mask], lat_offset[mask])),
    ))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#111318", plot_bgcolor="#111318",
        title="走行ライン比較 (基準比 +が左 / -が右)",
        xaxis_title="X [m]", yaxis_title="Y [m]",
        yaxis=dict(scaleanchor="x", scaleratio=1), height=480,
        margin=dict(l=20, r=20, t=40, b=30),
    )
    return fig

# ==============================================================================
# 3. ui_components: 加減速カラーマップ & 全チャンネル同期グラフ
# ==============================================================================
def classify_accel_state(speed_kmh, dist_m, accel_th=0.12, decel_th=-0.12):
    v_ms = np.asarray(speed_kmh, dtype=float) / 3.6
    d = np.asarray(dist_m, dtype=float)
    dv = np.gradient(v_ms)
    dd = np.maximum(np.gradient(d), 1e-6)
    lon_g = (v_ms * (dv / dd)) / 9.80665

    state = np.zeros(len(lon_g), dtype=int)
    state[lon_g >= accel_th] = 1
    state[lon_g <= decel_th] = -1
    return state, lon_g

def plot_track_map_with_corners(x, y, speed, dist, accel_state, current_idx=0, corner_defs=None):
    fig = go.Figure()
    color_map = {1: "#38d39f", -1: "#ff5c5c", 0: "#888888"}

    n = len(x)
    start = 0
    for i in range(1, n):
        if accel_state[i] != accel_state[start] or i == n - 1:
            end = i + 1
            fig.add_trace(go.Scatter(
                x=x[start:end], y=y[start:end], mode="lines",
                line=dict(color=color_map[int(accel_state[start])], width=4),
                hoverinfo="skip", showlegend=False,
            ))
            start = i

    fig.add_trace(go.Scatter(
        x=[x[0]], y=[y[0]], mode="markers+text",
        marker=dict(symbol="square", size=10, color="#f5c542"),
        text=["S/F"], textposition="middle right",
        textfont=dict(color="white", size=11), showlegend=False,
    ))

    curr_x, curr_y, curr_v = x[current_idx], y[current_idx], speed[current_idx]
    fig.add_trace(go.Scatter(
        x=[curr_x], y=[curr_y], mode="markers",
        marker=dict(size=12, color="white", line=dict(color="#111111", width=2)),
        hovertemplate=f"距離: {dist[current_idx]:.0f} m<br>速度: {curr_v:.0f} km/h<extra></extra>",
        showlegend=False,
    ))
    fig.add_annotation(
        x=curr_x, y=curr_y, text=f"<b>{curr_v:.0f} km/h</b>",
        showarrow=True, arrowhead=0, ax=0, ay=-26,
        bgcolor="white", font=dict(color="#111111", size=11), borderpad=4,
    )

    if corner_defs:
        for name, d_start, d_end in corner_defs:
            mask = (dist >= d_start) & (dist <= d_end)
            if not np.any(mask): continue
            idxs = np.where(mask)[0]
            min_idx = idxs[int(np.argmin(speed[idxs]))]
            fig.add_annotation(
                x=x[min_idx], y=y[min_idx], text=f"{name} <b>{speed[min_idx]:.0f}</b>",
                showarrow=True, arrowhead=0, arrowcolor="#f5c542", arrowwidth=1, ax=24, ay=-20,
                bgcolor="rgba(25,25,30,0.85)", bordercolor="#f5c542", borderwidth=1,
                font=dict(color="white", size=10), borderpad=3,
            )

    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#111318", plot_bgcolor="#111318",
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
        margin=dict(l=10, r=10, t=10, b=10), height=400,
    )
    return fig

def plot_full_telemetry(
    dist, speed, accel_state, current_idx=0,
    delta_t=None, rpm=None, afr=None, coolant_temp=None, lon_g=None, lat_g=None,
):
    channels = [{"name": "速度", "data": speed, "color": "#4fc3f7", "unit": "km/h", "type": "line"}]
    if delta_t is not None: channels.append({"name": "Delta-T", "data": delta_t, "color": "#ffd54f", "unit": "s", "type": "line"})
    if rpm is not None: channels.append({"name": "回転数", "data": rpm, "color": "#ffb74d", "unit": "rpm", "type": "line"})
    if afr is not None: channels.append({"name": "空燃比", "data": afr, "color": "#f06292", "unit": "", "type": "line"})
    if coolant_temp is not None: channels.append({"name": "水温", "data": coolant_temp, "color": "#ef5350", "unit": "°C", "type": "line"})
    if lon_g is not None: channels.append({"name": "前後G", "data": lon_g, "color": "#e0e0e0", "unit": "G", "type": "filled_g"})
    if lat_g is not None: channels.append({"name": "横G", "data": lat_g, "color": "#80cbc4", "unit": "G", "type": "line"})

    total_rows = 1 + len(channels)
    row_heights = [0.06] + [0.94 / len(channels)] * len(channels)

    fig = make_subplots(rows=total_rows, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=row_heights)

    fig.add_trace(go.Heatmap(
        x=dist, y=["加減速"], z=[accel_state],
        colorscale=[[0.0, "#ff5c5c"], [0.5, "#666666"], [1.0, "#38d39f"]],
        zmin=-1, zmax=1, showscale=False, hoverinfo="skip",
    ), row=1, col=1)

    curr_d = dist[current_idx]
    for idx, ch in enumerate(channels, start=2):
        y_data = np.asarray(ch["data"], dtype=float)
        curr_v = y_data[current_idx]
        color = ch["color"]

        if ch["type"] == "filled_g":
            fig.add_trace(go.Scatter(x=dist, y=np.where(y_data > 0, y_data, 0), mode="lines", line=dict(width=0), fill="tozeroy", fillcolor="rgba(56,211,159,0.25)", hoverinfo="skip", showlegend=False), row=idx, col=1)
            fig.add_trace(go.Scatter(x=dist, y=np.where(y_data < 0, y_data, 0), mode="lines", line=dict(width=0), fill="tozeroy", fillcolor="rgba(255,92,92,0.25)", hoverinfo="skip", showlegend=False), row=idx, col=1)
            fig.add_hline(y=0, line_width=0.7, line_color="rgba(255,255,255,0.25)", row=idx, col=1)

        fig.add_trace(go.Scatter(x=dist, y=y_data, mode="lines", name=ch["name"], line=dict(color=color, width=1.8)), row=idx, col=1)
        fig.add_trace(go.Scatter(x=[curr_d], y=[curr_v], mode="markers", marker=dict(size=7, color=color, line=dict(color="white", width=1)), showlegend=False, hoverinfo="skip"), row=idx, col=1)

        fmt = ".3f" if ch["name"] == "Delta-T" else (".2f" if ch["name"] in ["前後G", "横G", "空燃比"] else (".1f" if ch["name"] == "水温" else ".0f"))
        fig.add_annotation(x=curr_d, y=curr_v, text=f"<b>{curr_v:{fmt}}</b>", showarrow=False, xanchor="left", yanchor="bottom", xshift=5, yshift=4, font=dict(color=color, size=10), row=idx, col=1)
        fig.update_yaxes(title_text=f"{ch['name']}<br>({ch['unit']})" if ch["unit"] else ch["name"], title_font=dict(color=color, size=10), tickfont=dict(size=9, color="#aaaaaa"), showgrid=True, gridcolor="rgba(255,255,255,0.08)", row=idx, col=1)

    fig.add_vline(x=curr_d, line_width=1, line_color="rgba(255,255,255,0.6)")
    fig.update_layout(template="plotly_dark", paper_bgcolor="#111318", plot_bgcolor="#111318", height=120 + 95 * len(channels), margin=dict(l=55, r=15, t=10, b=30), showlegend=False, hovermode="x unified")
    fig.update_xaxes(title_text="距離 (m)", row=total_rows, col=1)
    return fig

# ==============================================================================
# 4. coach: ロス区間抽出 & Gemini API ドライビングアドバイス
# ==============================================================================
def extract_coaching_features(grid_dist, v_ref, v_tgt, dt_arr, lat_offset=None, window_m=150):
    step_m = grid_dist[1] - grid_dist[0]
    w_idx = max(1, int(window_m / step_m))

    dt_diff = np.zeros(len(dt_arr))
    dt_diff[w_idx:] = dt_arr[w_idx:] - dt_arr[:-w_idx]

    temp_diff = dt_diff.copy()
    top_segments = []

    for rank in range(1, 4):
        end_idx = int(np.argmax(temp_diff))
        loss = float(temp_diff[end_idx])
        if loss <= 0.01: break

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

def generate_driving_advice(segments, track_name="サーキット", car_info="FF軽自動車(N-ONE)"):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not HAS_GENAI: return "エラー: `google-genai` パッケージがインストールされていません。"
    if not api_key: return "エラー: Secretsに `GEMINI_API_KEY` が設定されていません。"

    client = genai.Client(api_key=api_key)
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

【前提条件】
- コース: {track_name}
- 車両: {car_info}
- 数値の符号はすべて (ターゲット - 基準) です。

【抽出された主なタイムロス区間】
{data_text}

【出力ルール】
1. 専門的かつ簡潔に、各区間について「何が起きているか（原因）」と「次の枠で試すアクション（1点のみ）」を提示する。
2. 全体を通して「最も優先して直すべき1ポイント」を最後に1行でまとめる。
3. 抽象的な表現は避け、距離・速度・荷重移動・ブレーキリリースなどの具体語で書く。
"""
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text

# ==============================================================================
# 5. メインUI（サイドバー & 3タブ構成）
# ==============================================================================
st.sidebar.header("1. コース・ログ読み込み")
selected_track = st.sidebar.selectbox("走行コース選択", list(TRACK_PRESETS.keys()))
track_info = TRACK_PRESETS[selected_track]
car_info = st.sidebar.text_input("車両情報", value=track_info["default_car"])

use_demo = st.sidebar.checkbox("デモデータ（2ラップ）で動かす", value=True)
uploaded_files = st.sidebar.file_uploader(
    "RaceChronoの .csv または .rcz（複数選択可）",
    type=["csv", "rcz"], accept_multiple_files=True,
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
    if dfs: df = pd.concat(dfs, ignore_index=True)
elif use_demo:
    df = generate_demo_df()

if df is None:
    st.info("左のサイドバーからファイルを選択してください。")
    st.stop()

# ダッシュボード上部のKPIカード表示
st.sidebar.header("2. 比較ラップ設定")
laps = sorted(df["lap_number"].dropna().unique())
lap_ref = st.sidebar.selectbox("基準ラップ (Ref)", laps, index=0)
lap_tgt = st.sidebar.selectbox("比較ラップ (Target)", laps, index=min(1, len(laps) - 1))

df_ref = df[df["lap_number"] == lap_ref].sort_values("distance_traveled").reset_index(drop=True)
df_tgt = df[df["lap_number"] == lap_tgt].sort_values("distance_traveled").reset_index(drop=True)

# 共通距離テーブルの生成
max_dist = min(df_ref["distance_traveled"].max(), df_tgt["distance_traveled"].max())
grid_dist = np.linspace(0, max_dist, 900)

lat_offset, x_ref, y_ref, x_tgt, y_tgt = compute_lateral_offset(
    grid_dist, df_ref, df_tgt, "latitude", "longitude", track_info["lat0"], track_info["lon0"]
)

# スライダーで現在位置を同期
current_idx = st.sidebar.slider("現在位置 (距離)", 0, len(grid_dist) - 1, 450)

# 3タブ構成
tab1, tab2, tab3 = st.tabs(["📊 同期テレメトリー＆マップ", "📐 ライン分析", "🤖 Geminiドライビングコーチ"])

with tab1:
    st.subheader("全体同期ビュー")
    accel_state, lon_g = classify_accel_state(
        np.interp(grid_dist, df_ref["distance_traveled"], df_ref["speed_kmh"]), grid_dist
    )
    fig_full = plot_full_telemetry(
        grid_dist, np.interp(grid_dist, df_ref["distance_traveled"], df_ref["speed_kmh"]),
        accel_state, current_idx, lon_g=lon_g
    )
    st.plotly_chart(fig_full, use_container_width=True)

    fig_map = plot_track_map_with_corners(x_ref, y_ref, np.interp(grid_dist, df_ref["distance_traveled"], df_ref["speed_kmh"]), grid_dist, accel_state, current_idx)
    st.plotly_chart(fig_map, use_container_width=True)

with tab2:
    st.subheader("走行ライン偏差")
    fig_line = plot_line_comparison(x_ref, y_ref, x_tgt, y_tgt, grid_dist, lat_offset)
    st.plotly_chart(fig_line, use_container_width=True)

with tab3:
    st.subheader("AI ドライビングコーチ")
    dt_arr = np.interp(grid_dist, df_tgt["distance_traveled"], df_tgt["elapsed_time"]) - np.interp(grid_dist, df_ref["distance_traveled"], df_ref["elapsed_time"])
    v_ref = np.interp(grid_dist, df_ref["distance_traveled"], df_ref["speed_kmh"])
    v_tgt = np.interp(grid_dist, df_tgt["distance_traveled"], df_tgt["speed_kmh"])

    segments = extract_coaching_features(grid_dist, v_ref, v_tgt, dt_arr, lat_offset)
    advice = generate_driving_advice(segments, selected_track, car_info)
    st.markdown(advice)
