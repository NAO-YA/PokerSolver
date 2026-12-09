# AKQ

CFR (Counterfactual Regret Minimization) によるポーカーソルバー。

- **AKQ ゲーム** (3 枚のトイゲーム)
  - `akq_cfr.py` … 純 Python 版 + CLI
  - `akq_rs/` … Rust (PyO3) による高速版。`akq_cfr.py` から自動で使われる
  - `test_equivalence.py` … 同じ配牌列で Python 版と Rust 版の数値が一致することを確認
- **リバーソルバー** (ヘッズアップ・ノーリミットホールデム)
  - `holdem_rs/` … Rust 製の本体 (役判定・レンジ解析・ツリー・CFR・最適反応)
  - `river_solver.py` … CLI

## ビルド

Rust ツールチェーン (`cargo`) と [maturin](https://www.maturin.rs/) が必要です。

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install maturin
cd akq_rs && maturin develop --release && cd ..
cd holdem_rs && maturin develop --release && cd ..
```

## リバーソルバー

ボード 5 枚・両者のレンジ・ポット・スタック・ベットサイズを与えると、リバーの均衡戦略を求めます。

```bash
python3 river_solver.py                        # サンプルの状況を解く
python3 river_solver.py --board "Ks7h2d4c9s" --oop "QQ-88,AKs,AQs" --ip "AA-TT,KQs" \
    --pot 100 --stack 200 --bet-sizes 33,75 --raise-sizes 100
python3 river_solver.py --path "check,bet 50"  # check -> bet 50 を受けた OOP の戦略
python3 river_solver.py --combos               # 169 分類でまとめずコンボ単位で表示
python3 river_solver.py --help
```

- OOP = 先に行動する側、IP = 後に行動する側。
- ベットサイズはポットに対する %、レイズサイズはコール後のポットに対する %。
  スタックを超える額はオールインになり、`--no-allin` を付けない限りオールインも選択肢に入ります。
- レンジの書式: `AA, AKs, AKo, AK, AhKh, TT+, ATs+, QQ-99, A5s-A2s, T9s-76s`。`AQs:0.5` のように重みも付けられます。
- 期待値 (EV) は「リバー開始時からのチップの増減」で、ポットを取ると +ポット。
- 「エクスプロイタビリティ」は、相手が最善の対策をしたときに失う量 (ポットに対する %)。
  0 に近いほど均衡に近く、既定では 0.02% 以下になったら止めます。

Python から直接使うこともできます。

```python
import holdem_rs
s = holdem_rs.RiverSolver(board="Ks7h2d4c9s", oop_range="QQ-88,AKs", ip_range="AA-TT,KQs",
                          pot=100, stack=200, bet_sizes=[0.5, 1.0], raise_sizes=[1.0])
s.solve(1000, target=0.02)          # 戻り値はエクスプロイタビリティ (ポットに対する %)
node = s.node(["check", "bet 50"])  # .actions / .hands / .strategy / .ev / .action_ev / .weight
```

### 仕組み

- 配牌を 1 つずつサンプリングせず、ツリーを 1 回たどる間に相手レンジ全体の到達確率を運び、
  自分の全ハンドの値をまとめて計算します (ベクトル化 CFR)。更新則は Discounted CFR です。
- フォールド/ショーダウンは総当たりではなく、強さ順の累積和とカード別の和
  (同じカードを両者が持てないことの補正) で、ハンド数に比例する時間で評価します。
- 速度の目安: 両者とも全ハンド (各 1081 コンボ)、ベット 3 サイズ・レイズ 2 サイズで約 1.6 秒 (0.05% まで)。

### テスト

```bash
cd holdem_rs && cargo test
cd holdem_rs && cargo test --release -- --ignored   # 7 枚 1.3 億通りの役判定 (数秒)
```

確認していること:

- 役判定: 5 枚の全 2,598,960 通り・7 枚の全 133,784,560 通りで、役ごとの数が既知の値と一致。
- 高速な終端評価が、全ハンドペアを調べる素朴な計算と一致。
- ベクトル化した期待値が、ハンドペアごとにツリーをたどる素朴な計算と一致。
- 理論解のあるゲーム (ナッツ or ブラフ 対 ブラフキャッチャー) で、頻度と期待値が理論値に一致。

### まだできないこと

- ターン・フロップからの計算 (次の段階)。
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
