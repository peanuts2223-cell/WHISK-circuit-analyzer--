# WHISK-circuit-analyzer--
WHISK MOTORSPORT用 サーキット走行データ解析・GPSライン比較・AIコーチングツール
# Circuit Analyzer（サーキット走行ログ分析ツール）

RaceChrono Pro で記録した走行ログ（`.csv` / `.rcz`）を読み込み、距離ベースでの比較・GPS走行ライン分析・AIドライビングアドバイスを行う Web アプリです。

## 主な機能
- **マップ & テレメトリ**：加減速カラー（緑：加速 / 赤：減速 / 灰：一定）付きコースマップと、速度・Delta-T・前後G・横Gなどの同期グラフ
- **走行ライン比較**：緯度・経度から平面座標へ変換し、基準ラップに対する横方向ズレ量（`lat_offset`）を可視化
- **AIドライビングアドバイス**：タイムロスが大きい区間を自動抽出し、Gemini API で具体的な改善ポイントを生成

## ファイル構成
- `app.py`：アプリ本体（Streamlit）
- `requirements.txt`：必要な Python パッケージ一覧

## 起動方法（Streamlit Community Cloud）
1. `share.streamlit.io` でこのリポジトリを選択して Deploy（メインファイル：`app.py`）
2. AI機能を使う場合は、Settings → Secrets に以下を追加
   ```toml
   GEMINI_API_KEY = "あなたのAPIキー"
