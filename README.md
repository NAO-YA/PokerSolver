# AKQ

CFR (Counterfactual Regret Minimization) によるポーカーソルバー。

- **AKQ ゲーム** (3 枚のトイゲーム)
  - `akq_cfr.py` … 純 Python 版 + CLI
  - `akq_rs/` … Rust (PyO3) による高速版。`akq_cfr.py` から自動で使われる
  - `test_equivalence.py` … 同じ配牌列で Python 版と Rust 版の数値が一致することを確認
- **ホールデムソルバー** (ヘッズアップ・ノーリミット、ターンまたはリバーから)
  - `holdem_rs/` … Rust 製の本体 (役判定・レンジ解析・ツリー・CFR・最適反応)
  - `holdem_solver.py` … CLI

## ビルド

Rust ツールチェーン (`cargo`) と [maturin](https://www.maturin.rs/) が必要です。

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install maturin
cd akq_rs && maturin develop --release && cd ..
cd holdem_rs && maturin develop --release && cd ..
```

## ホールデムソルバー

ボード・両者のレンジ・ポット・スタック・ベットサイズを与えると、均衡戦略を求めます。
**ボードが 4 枚ならターンから、5 枚ならリバーから**解きます。

```bash
python3 holdem_solver.py                         # サンプルのリバーを解く
python3 holdem_solver.py --board "Qs Jh 6d 3c"   # 同じ状況をターンから解く
python3 holdem_solver.py --board "Ks7h2d4c" --oop "QQ-88,AKs,AQs" --ip "AA-TT,KQs" \
    --pot 100 --stack 200 --bet-sizes 33,75 --raise-sizes 100 --turn-bet-sizes 50
python3 holdem_solver.py --help
```

- OOP = 先に行動する側、IP = 後に行動する側。
- ベットサイズはポットに対する %、レイズサイズはコール後のポットに対する %。
  `--bet-sizes` / `--raise-sizes` はリバー用で、`--turn-bet-sizes` / `--turn-raise-sizes` を省くとターンも同じサイズになります。
  IP だけ変えたいときは `--ip-bet-sizes` などを使います (省くと同じストリートの OOP と同じ)。
  スタックを超える額はオールインになり、`--no-allin` を付けない限りオールインも選択肢に入ります。
- レンジの書式: `AA, AKs, AKo, AK, AhKh, TT+, ATs+, QQ-99, A5s-A2s, T9s-76s`。`AQs:0.5` のように重みも付けられます。
- 期待値 (EV) は「開始時点からのチップの増減」で、ポットを取ると +ポット。
- 「エクスプロイタビリティ」は、相手が最善の対策をしたときに失う量 (ポットに対する %)。
  0 に近いほど均衡に近く、既定ではリバーは 0.02%、ターンは 0.1% 以下になったら止めます (`--target` で変更)。

### 結果の見方

`--path` で見る場所を指定します。行動とカードをカンマで区切ります。

```bash
python3 holdem_solver.py --board "Qs Jh 6d 3c" --path "check,bet 50"         # ターンで check -> bet 50 を受けた OOP
python3 holdem_solver.py --board "Qs Jh 6d 3c" --path "check,check"          # リバーカード 48 枚ごとのまとめ
python3 holdem_solver.py --board "Qs Jh 6d 3c" --path "check,check,9s"       # リバーに 9s が出たときの OOP
python3 holdem_solver.py --board "Qs Jh 6d 3c" --path "bet 50,call,9s,check" # その先の IP
```

`--combos` を付けると、AKs などの分類でまとめずコンボ単位で表示します。

### Python から使う

```python
import holdem_rs
s = holdem_rs.Solver(board="Ks7h2d4c", oop_range="QQ-88,AKs", ip_range="AA-TT,KQs",
                     pot=100, stack=200, bet_sizes=[0.5, 1.0], raise_sizes=[1.0],
                     turn_bet_sizes=[0.75])
s.solve(500, target=0.1)                # 戻り値はエクスプロイタビリティ (ポットに対する %)
s.children(["check", "check"])          # 次に選べるもの (ここではリバーカード 48 枚)
node = s.node(["check", "check", "9s"])  # .actions / .hands / .strategy / .ev / .action_ev / .weight
```

### 仕組み

- 配牌を 1 つずつサンプリングせず、ツリーを 1 回たどる間に相手レンジ全体の到達確率を運び、
  自分の全ハンドの値をまとめて計算します (ベクトル化 CFR)。更新則は Discounted CFR です。
- フォールド/ショーダウンは総当たりではなく、強さ順の累積和とカード別の和
  (同じカードを両者が持てないことの補正) で、ハンド数に比例する時間で評価します。
- ターンから解くときは、ターンのベッティングが終わるたびに「リバーカードが配られる」分岐が入り、
  その下に 48 枚ぶんのリバーの木がぶら下がります。カードごとの計算は独立なので並列に処理します。

### 速度とメモリの目安 (4 コア)

| 状況 | 手番ノード | メモリ | 時間 |
|---|---|---|---|
| リバー、各約 200 コンボ、ベット 2 サイズ | 12 | 0.1 MB | 0.03 秒 (0.02% まで) |
| リバー、全ハンド同士、ベット 3・レイズ 2 サイズ | 74 | 2 MB | 約 1.7 秒 (0.05% まで) |
| ターン、各約 200 コンボ、ベット 2 サイズ | 1,740 | 7 MB | 約 0.7 秒 (0.1% まで) |
| ターン、全ハンド同士、ベット 3・レイズ 2 サイズ、スタック 10 倍 | 26,744 | 630 MB | 200 反復で約 55 秒 (0.5% まで) |

ツリーはベットサイズの数で急に大きくなります。必要メモリが `--max-memory-gb` (既定 8) を超えると、解く前にエラーで止まります。

### テスト

```bash
cd holdem_rs && cargo test
cd holdem_rs && cargo test --release -- --ignored   # 7 枚 1.3 億通りの役判定 (数秒)
```

確認していること:

- 役判定: 5 枚の全 2,598,960 通り・7 枚の全 133,784,560 通りで、役ごとの数が既知の値と一致。
- 高速な終端評価が、全ハンドペアを調べる素朴な計算と一致 (ターンでは 48 通りのリバーすべて)。
- ベクトル化した期待値が、ハンドペア × リバーカードごとにツリーをたどる素朴な計算と一致。
- 理論解のあるゲーム (ナッツ or ブラフ 対 ブラフキャッチャー) で、頻度と期待値が理論値に一致。
- ターンでベットできない設定にすると、ターンの値が「48 通りのリバーを別々に解いた値の平均」と一致。

### まだできないこと

- フロップからの計算 (次の段階。メモリ削減のため、スートの対称性の利用やデータの圧縮が必要)。
- レーキ、プレイヤーごとに違うスタック、3 人以上。

## AKQ ゲームの実行

```bash
python3 akq_cfr.py --iters 100000000              # Rust 版があれば Rust で実行
python3 akq_cfr.py --iters 100000 --backend python  # 純 Python 版
python3 test_equivalence.py                         # 一致テスト
```

## AKQ ゲームの速度 (学習部分のみ)

| 反復回数 | Python | Rust | 倍率 |
|---|---|---|---|
| 100,000 | 0.31 秒 | 0.001 秒 | 約 300 倍 |
| 1,000,000 | 3.26 秒 | 0.011 秒 | 約 300 倍 |
| 100,000,000 | (約 5 分の見込み) | 1.09 秒 | |

注: 乱数生成器が異なる (Python: `random.Random`, Rust: SplitMix64) ため、
同じ `--seed` でも配牌列は一致せず、結果は小数点以下でわずかに異なります。
アルゴリズムそのものの一致は `test_equivalence.py` で確認しています。
