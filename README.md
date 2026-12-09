# AKQ

AKQ ゲームの CFR (Counterfactual Regret Minimization) 実装。

- `akq_cfr.py` … 純 Python 版 + CLI
- `akq_rs/` … Rust (PyO3) による高速版。`akq_cfr.py` から自動で使われる
- `test_equivalence.py` … 同じ配牌列で Python 版と Rust 版の数値が一致することを確認

## Rust 版のビルド

Rust ツールチェーン (`cargo`) と [maturin](https://www.maturin.rs/) が必要です。

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install maturin
cd akq_rs && maturin develop --release && cd ..
```

## 実行

```bash
python3 akq_cfr.py --iters 100000000              # Rust 版があれば Rust で実行
python3 akq_cfr.py --iters 100000 --backend python  # 純 Python 版
python3 test_equivalence.py                         # 一致テスト
```

## 速度 (学習部分のみ)

| 反復回数 | Python | Rust | 倍率 |
|---|---|---|---|
| 100,000 | 0.31 秒 | 0.001 秒 | 約 300 倍 |
| 1,000,000 | 3.26 秒 | 0.011 秒 | 約 300 倍 |
| 100,000,000 | (約 5 分の見込み) | 1.09 秒 | |

注: 乱数生成器が異なる (Python: `random.Random`, Rust: SplitMix64) ため、
同じ `--seed` でも配牌列は一致せず、結果は小数点以下でわずかに異なります。
アルゴリズムそのものの一致は `test_equivalence.py` で確認しています。
