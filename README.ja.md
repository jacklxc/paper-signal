# paper-signal

🌐 [English](README.md) | [中文](README.zh.md) | **日本語**

研究者のための**注意力優先（attention-first）**文献発見パイプライン＋ローカル Web ダッシュボード。キーワードにマッチした論文を毎日数十本も受信箱に投げ込むのではなく、**トピックの関連性**と**実際に読む価値**を分離し、最優先で読むべき `must_read` 論文を最大 **0–3 本**だけ提示して、論文横断の簡潔な **macro learnings** を添えます。残りはすべて SQLite にきれいにアーカイブされます。

特定の LLM ベンダーやエージェント・フレームワークには依存しません。ローカルモデル（llama.cpp / NInfer / Ollama / vLLM）でも、到達不能時にクラウドへ自動フォールバック（例: Responses API 経由の Meta Muse Ember）でも、`cron`/`launchd` のプレーンな定期実行でも、エージェント・オーケストレーター経由でも動作します。

## 主な機能

- **3 つの発見軸 ＋ リビング・ドシエ**
  - `daily` —— **Frontier Radar（フロンティア・レーダー）**: **arXiv + OpenAlex**（任意で Semantic Scholar）から、最近のプレプリントや新しく公開された会議・ジャーナル論文を取得します。
  - `expand` —— **引用グラフ展開**: 後方参照（基礎文献）＆前方引用（異なる用語の追随研究）。
  - `backfill` —— **歴史・会場バックフィル**: 全 venue・全年代の高被引用ランドマーク論文やサーベイ。
  - `brief` —— **Living Topic Dossier（活きたトピック・ドシエ）**: ローカル DB から対象トピックの `基礎 → 変遷 → フロンティア → 未解決のギャップ` ブリーフを合成します。
- **読む価値によるトリアージ（注意力の希少性）**
  - Stage 1 の厳密なルールスクリーニング（単語境界マッチング＋負の venue フィルタ `avoid_venues`。例: `Zenodo`）。
  - Stage 2 の低トークン・バッチ関連性スコアリング（`quick_score_batch`）。
  - Stage 2.5 の選択的 **Read-Value** 判定（`must_read` / `skim` / `skip`）、1 行の `learning`、1 行の率直な理由、そして論文横断の `macro_learnings`。
  - 候補をコンパクトな **Review Packet**（`.md`/`.json`）として書き出し、より高性能な任意のモデルにレビューさせ、`apply-verdicts` または `POST /api/verdicts` で判定を書き戻せます。
- **2 階層トピックツリー・ダッシュボード（Research Signal Cockpit）**
  - 折りたたみ可能な `pillar → サブトピック` 階層、ライブ集計カウント、`must_read` バッジ、ワンクリック・フィードバック（`read` / `seed` / `skip`）、`Learnings` タブ、`Library` 検索、`Idea Board`。
  - 一時停止したトピックは SQLite にそのまま保持され（決して削除されず）、デフォルトでは非表示です。
- **トークン効率が高く、エージェントは任意**
  - 決定的な単一 CLI が多ターン型エージェント・スクリプトを置き換えます（日常運用で **実行あたりツールコール 1 回・入力 <25K トークン** を実測）。

## クイックスタート

```bash
# 1. インストール
git clone https://github.com/jacklxc/paper-signal.git
cd paper-signal
pip install -e ".[all]"   # requests + flask + pymupdf/pypdf をインストール

# 2. 設定（個人設定はすべてリポジトリの外に置きます）
cp .env.example .env
paper-signal-profile init

# 3. 初回の発見サイクルを実行
paper-signal daily --days 7 --max-push 3 --skip-deep-read

# 4. Research Signal Cockpit ダッシュボードを起動
paper-signal-dashboard --host 127.0.0.1 --port 8080
# 信頼できる LAN 内の別デバイスから閲覧したい場合は --host 0.0.0.0 を指定
```

> **ストレージのヒント（macOS）:** `LRA_STORAGE` は内蔵 APFS ディスク上に置いてください（デフォルト: `~/LiteratureReview`）。SQLite WAL データベースを外付け exFAT ドライブに置かないでください——macOS の TCC がバックグラウンドの cron ジョブをブロックする可能性があり、exFAT では WAL ロックも信頼できません。

## CLI リファレンス

```bash
# フロンティア・レーダー（日次インクリメンタル）
paper-signal daily --days 7 --sources arxiv,openalex --max-push 3 --max-deep-read 2

# トピックの基礎・サーベイ論文を全 venue からバックフィル
paper-signal backfill --topic coding_agent_safety --min-citations 10 --limit 25

# シード/高スコア論文から引用グラフを展開（後方参照＋前方引用）
paper-signal expand --min-score 4 --limit-seeds 10

# ローカル DB からリビング・トピック・ドシエを生成
paper-signal brief --topic rl_coding_agent --output ./rl_brief.md

# 外部/より高性能な LLM の Review Packet 判定を取り込み
paper-signal apply-verdicts --file ./verdicts.json --source external_brain

# DB 統計と簡易チェック
paper-signal-db stats
```

## パーソナライズ（`~/LiteratureReview/profile/interest_profile.json`）

すべての個人設定はコードの外に置かれます（環境変数が JSON を上書きします）:

```json
{
  "display_name": "Your Name",
  "role": "Applied Scientist",
  "author_aliases": ["Your Name"],
  "s2_author_ids": [],
  "paused_topics": [],
  "avoid_venues": ["Zenodo"],
  "dashboard_url": "http://localhost:8080"
}
```

## LLM 設定

すべての呼び出しは単一の OpenAI 互換クライアント（`paper_signal/deepseek_client.py`）を経由します:

| 変数 | デフォルト | 説明 |
|---|---|---|
| `LLM_BASE_URL` / `LLM_URL` | `http://127.0.0.1:5010/v1` | プライマリ・エンドポイント（`/chat/completions` を自動付加） |
| `LLM_MODEL` | `qwen` | プライマリ・モデル ID |
| `LLM_API_KEY` | `dummy` | プライマリ API キー |
| `LLM_FALLBACK_BASE_URL` | `https://api.meta.ai/v1` | プライマリ到達不能時の自動フォールバック先 |
| `LLM_FALLBACK_MODEL` | `muse-ember-1.1` | フォールバック・モデル ID |
| `LLM_FALLBACK_API_MODE` | `responses` | `responses` または `chat_completions` |
| `LLM_FALLBACK_API_KEY` | *（未設定）* | `META_MODEL_API_KEY` も使用可 |

レガシーの `DEEPSEEK_URL` / `DEEPSEEK_MODEL` / `DEEPSEEK_API_KEY` 環境変数もフォールバックとして引き続きサポートされます。

## スケジュール実行（ゼロトークン cron、またはエージェント駆動）

- **ゼロトークン（`cron` / `launchd`）**: `paper-signal daily --days 7 --max-push 3 --slack-webhook "$LRA_SLACK_WEBHOOK"` をそのまま実行します。
- **エージェント駆動**: `paper-signal daily --skip-triage` をプレランとして実行し、コンパクトな Review Packet だけをエージェントのコンテキストに入れてから、エージェントに `must_read`/`skim`/`skip` を判定させて `POST http://127.0.0.1:8080/api/verdicts` で書き戻します。

## ライセンス

MIT —— [LICENSE](LICENSE) を参照してください。
