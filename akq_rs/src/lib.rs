//! AKQ ゲームの CFR (akq_cfr.py) を Rust で実装した高速版。
//!
//! 情報集合は 6 個 (P1: A/K/Q の手番, P2: A/K/Q で bet を受けた手番)、
//! 行動は各 2 個しかないため、HashMap や文字列キーを使わず固定長配列で持つ。
//! 更新の順序・式は Python 版の vanilla CFR (chance sampling) と同じ。

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use std::collections::HashMap;

/// カード: 0 = A, 1 = K, 2 = Q (値が小さいほど強い)
const CARDS: [&str; 3] = ["A", "K", "Q"];
/// 配牌 (P1, P2) の全 6 通り
const DEALS: [(usize, usize); 6] = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)];

#[derive(Clone, Copy, Default)]
struct Node {
    regret_sum: [f64; 2],
    strategy_sum: [f64; 2],
}

impl Node {
    #[inline(always)]
    fn current_strategy(&mut self, reach_weight: f64) -> [f64; 2] {
        let p0 = self.regret_sum[0].max(0.0);
        let p1 = self.regret_sum[1].max(0.0);
        let total = p0 + p1;
        let s = if total > 0.0 { [p0 / total, p1 / total] } else { [0.5, 0.5] };
        self.strategy_sum[0] += reach_weight * s[0];
        self.strategy_sum[1] += reach_weight * s[1];
        s
    }

    fn average_strategy(&self) -> [f64; 2] {
        let total = self.strategy_sum[0] + self.strategy_sum[1];
        if total > 0.0 {
            [self.strategy_sum[0] / total, self.strategy_sum[1] / total]
        } else {
            [0.5, 0.5]
        }
    }
}

/// 依存クレートなしの軽量乱数 (SplitMix64)
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// 0..n の一様乱数 (乗算による範囲縮小)
    #[inline(always)]
    fn below(&mut self, n: u64) -> usize {
        (((self.next_u64() as u128) * (n as u128)) >> 64) as usize
    }
}

#[pyclass]
pub struct AKQGame {
    #[pyo3(get)]
    pot: f64,
    #[pyo3(get)]
    bet: f64,
    /// [0..3] = P1 の情報集合 "A:", "K:", "Q:"
    /// [3..6] = P2 の情報集合 "A:bet", "K:bet", "Q:bet"
    nodes: [Node; 6],
    /// 一度でも訪問した情報集合 (Python 版の dict と同じく未訪問は存在しない扱い)
    visited: [bool; 6],
}

impl AKQGame {
    /// 1 回の配牌に対する CFR。P1 視点の効用を返す。
    #[inline(always)]
    fn cfr(&mut self, c1: usize, c2: usize) -> f64 {
        let half_pot = self.pot * 0.5;
        let p1_wins = c1 < c2;
        let showdown = if p1_wins { half_pot } else { -half_pot };
        let called = if p1_wins { half_pot + self.bet } else { -(half_pot + self.bet) };

        // --- P1 の手番 (p1_reach = p2_reach = 1) ---
        self.visited[c1] = true;
        let s1 = self.nodes[c1].current_strategy(1.0);

        // check -> ショーダウン
        let u_check = showdown;

        // bet -> P2 の手番 (p1_reach = s1[1], p2_reach = 1)
        let p2 = 3 + c2;
        self.visited[p2] = true;
        let s2 = self.nodes[p2].current_strategy(1.0);
        let u_fold = half_pot;
        let u_call = called;
        let u_bet = s2[0] * u_fold + s2[1] * u_call;
        // P2 の利得は P1 の符号反転、相手 (P1) の到達確率で重み付け
        let opp = s1[1];
        let n2 = &mut self.nodes[p2];
        n2.regret_sum[0] += opp * -(u_fold - u_bet);
        n2.regret_sum[1] += opp * -(u_call - u_bet);

        let util = s1[0] * u_check + s1[1] * u_bet;
        // P1 のリグレット (相手の到達確率 = 1)
        let n1 = &mut self.nodes[c1];
        n1.regret_sum[0] += u_check - util;
        n1.regret_sum[1] += u_bet - util;
        util
    }

    fn payoff(&self, c1: usize, c2: usize, history: &str) -> f64 {
        let half_pot = self.pot / 2.0;
        let p1_wins = c1 < c2;
        match history {
            "check" => if p1_wins { half_pot } else { -half_pot },
            "bet,fold" => half_pot,
            "bet,call" => if p1_wins { half_pot + self.bet } else { -(half_pot + self.bet) },
            _ => unreachable!(),
        }
    }

    fn index_of(key: &str) -> Option<usize> {
        let (card, history) = key.split_once(':')?;
        let c = CARDS.iter().position(|&x| x == card)?;
        match history {
            "" => Some(c),
            "bet" => Some(3 + c),
            _ => None,
        }
    }
}

#[pymethods]
impl AKQGame {
    #[new]
    #[pyo3(signature = (pot = 2.0, bet = 1.0))]
    fn new(pot: f64, bet: f64) -> Self {
        AKQGame { pot, bet, nodes: [Node::default(); 6], visited: [false; 6] }
    }

    /// CFR を iterations 回まわし、学習中の P1 平均利得を返す。
    /// 計算中は GIL を解放する。
    #[pyo3(signature = (iterations, seed = 0))]
    fn train(&mut self, py: Python<'_>, iterations: u64, seed: u64) -> f64 {
        py.detach(|| {
            let mut rng = SplitMix64(seed);
            let mut total = 0.0;
            for _ in 0..iterations {
                let (c1, c2) = DEALS[rng.below(6)];
                total += self.cfr(c1, c2);
            }
            if iterations == 0 { 0.0 } else { total / iterations as f64 }
        })
    }

    /// 情報集合キー ("Q:" や "K:bet") の平均戦略
    fn average_strategy(&self, key: &str) -> PyResult<Vec<f64>> {
        match Self::index_of(key) {
            Some(i) if self.visited[i] => Ok(self.nodes[i].average_strategy().to_vec()),
            _ => Err(PyKeyError::new_err(key.to_string())),
        }
    }

    /// 情報集合キー -> (累積リグレット, 累積戦略)
    fn node_sums(&self) -> HashMap<String, (Vec<f64>, Vec<f64>)> {
        let mut out = HashMap::new();
        for i in 0..6 {
            if !self.visited[i] {
                continue;
            }
            let key = if i < 3 { format!("{}:", CARDS[i]) } else { format!("{}:bet", CARDS[i - 3]) };
            out.insert(key, (self.nodes[i].regret_sum.to_vec(), self.nodes[i].strategy_sum.to_vec()));
        }
        out
    }

    /// 平均戦略同士で対戦したときの P1 の期待利得 (配牌は一様)
    fn expected_value(&self) -> f64 {
        let mut total = 0.0;
        for &(c1, c2) in DEALS.iter() {
            let s1 = self.nodes[c1].average_strategy();
            let s2 = self.nodes[3 + c2].average_strategy();
            total += s1[0] * self.payoff(c1, c2, "check")
                + s1[1] * (s2[0] * self.payoff(c1, c2, "bet,fold") + s2[1] * self.payoff(c1, c2, "bet,call"));
        }
        total / DEALS.len() as f64
    }

    fn theoretical(&self) -> HashMap<&'static str, f64> {
        let p = self.pot / self.bet;
        HashMap::from([
            ("P1 Q bet (bluff)", 1.0 / (p + 1.0)),
            ("P2 K call", (p - 1.0) / (p + 1.0)),
            ("game value", self.bet * (p - 1.0) / (6.0 * (p + 1.0))),
        ])
    }

    /// 決定的な配牌列 (P1 カード, P2 カード) で 1 回ずつ CFR を回す。
    /// Python 版との数値一致テスト用。カードは "A"/"K"/"Q"。
    fn train_deals(&mut self, deals: Vec<(String, String)>) -> PyResult<f64> {
        let mut total = 0.0;
        let n = deals.len();
        for (a, b) in deals {
            let c1 = CARDS.iter().position(|&x| x == a).ok_or_else(|| PyKeyError::new_err(a.clone()))?;
            let c2 = CARDS.iter().position(|&x| x == b).ok_or_else(|| PyKeyError::new_err(b.clone()))?;
            total += self.cfr(c1, c2);
        }
        Ok(if n == 0 { 0.0 } else { total / n as f64 })
    }
}

#[pymodule]
fn akq_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AKQGame>()?;
    Ok(())
}
