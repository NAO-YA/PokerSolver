//! ソルバー本体: ベクトル化した CFR (Discounted CFR) と最適反応。
//!
//! AKQ 版との違い:
//!   - 配牌を 1 つずつサンプリングせず、公開ツリーを 1 回たどる間に
//!     「相手レンジ全体の到達確率ベクトル」を運び、自分の全ハンドの値を一度に計算する。
//!   - 終端 (フォールド/ショーダウン) は総当たり O(n^2) ではなく、
//!     強さ順の累積和とカード別の和 (ブロッカー補正) で O(n) で評価する。
//!   - ターンから解くときは、リバーカードごとの部分木を並列に処理する。
//!
//! 「反事実価値 (cfv)」= 自分のハンド h について、
//!     Σ_{h と重ならない相手ハンド o} (o の到達確率) × (h 対 o の利得)
//!
//! ハンドの番号は開始時のボードで決め、最後まで変えない。あとから配られたカードを含むハンドは
//! 「到達確率 0」として扱う (そのハンドの欄は使われないだけで、場所は確保したまま)。

use rayon::prelude::*;

use crate::cards::{card_to_string, hand_to_string, Card};
use crate::eval::evaluate;
use crate::range::Range;
use crate::tree::{build_tree, Node, TreeConfig};

const NO_HAND: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct SortedHand {
    strength: u32,
    c1: u8,
    c2: u8,
    index: u32,
}

/// 解く対象 (ボード・レンジ・ツリー)。学習中は変化しない。
pub struct Game {
    /// 開始時のボード (4 枚 = ターン, 5 枚 = リバー)
    pub board: Vec<Card>,
    pub pot: f64,
    pub tree: Vec<Node>,
    /// 各プレイヤーのハンド (c1 < c2)。開始時のボードと重なるもの・重み 0 のものは除いてある
    pub hands: [Vec<(Card, Card)>; 2],
    /// レンジ内の重み (= ルートでの到達確率)
    pub weights: [Vec<f32>; 2],
    /// [最終ボードの番号][プレイヤー] 強さの昇順に並べたハンド (そのボードと重なるハンドは含まない)
    sorted: Vec<[Vec<SortedHand>; 2]>,
    /// 相手レンジ内で同じ 2 枚を持つハンドの番号 (なければ NO_HAND)
    same: [Vec<u32>; 2],
    /// 両者のハンドが重ならない組の重みの合計 (期待値の正規化に使う)
    pub norm: f64,
}

fn contains(hand: (Card, Card), card: Card) -> bool {
    hand.0 == card || hand.1 == card
}

impl Game {
    pub fn new(board: &[Card], ranges: [&Range; 2], cfg: &TreeConfig) -> Result<Game, String> {
        let tree = build_tree(cfg, board)?;

        let mut hands: [Vec<(Card, Card)>; 2] = [Vec::new(), Vec::new()];
        let mut weights: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            for (c1, c2, w) in ranges[p].combos() {
                if board.contains(&c1) || board.contains(&c2) {
                    continue;
                }
                hands[p].push((c1, c2));
                weights[p].push(w);
            }
            if hands[p].is_empty() {
                let name = ["OOP", "IP"][p];
                return Err(format!("{name} のレンジにボードと重ならないハンドがありません"));
            }
        }

        let sorted = tree
            .boards
            .iter()
            .map(|final_board| {
                [0, 1].map(|p| {
                    let mut seven = [0u8; 7];
                    seven[..5].copy_from_slice(final_board);
                    let mut list: Vec<SortedHand> = hands[p]
                        .iter()
                        .enumerate()
                        .filter(|(_, &(c1, c2))| !final_board.contains(&c1) && !final_board.contains(&c2))
                        .map(|(i, &(c1, c2))| {
                            seven[5] = c1;
                            seven[6] = c2;
                            SortedHand { strength: evaluate(&seven), c1, c2, index: i as u32 }
                        })
                        .collect();
                    list.sort_by_key(|h| h.strength);
                    list
                })
            })
            .collect();

        let mut same: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let mut lookup = vec![NO_HAND; 52 * 52];
            for (i, &(c1, c2)) in hands[1 - p].iter().enumerate() {
                lookup[c1 as usize * 52 + c2 as usize] = i as u32;
            }
            same[p] = hands[p].iter().map(|&(c1, c2)| lookup[c1 as usize * 52 + c2 as usize]).collect();
        }

        let mut game =
            Game { board: board.to_vec(), pot: cfg.pot, tree: tree.nodes, hands, weights, sorted, same, norm: 0.0 };
        game.norm = game.pair_mass(&game.weights);
        if !(game.norm > 0.0) {
            return Err("両者のレンジで同時に持てるハンドの組がありません".to_string());
        }
        Ok(game)
    }

    pub fn hand_strings(&self, player: usize) -> Vec<String> {
        self.hands[player].iter().map(|&(c1, c2)| hand_to_string(c1, c2)).collect()
    }

    /// 学習用データ (累積リグレットと累積戦略) に必要なバイト数
    pub fn memory_bytes(&self) -> u64 {
        let floats: u64 = self
            .tree
            .iter()
            .map(|n| match n {
                Node::Action { player, actions, .. } => (actions.len() * self.hands[*player].len()) as u64,
                _ => 0,
            })
            .sum();
        floats * 2 * std::mem::size_of::<f32>() as u64
    }

    pub fn num_action_nodes(&self) -> usize {
        self.tree.iter().filter(|n| matches!(n, Node::Action { .. })).count()
    }

    /// 相手の到達確率の合計と、カード別の合計
    fn opp_sums(&self, opp: usize, reach: &[f32]) -> (f64, [f64; 52]) {
        let mut total = 0.0;
        let mut card = [0.0; 52];
        for (&(c1, c2), &r) in self.hands[opp].iter().zip(reach) {
            let r = r as f64;
            total += r;
            card[c1 as usize] += r;
            card[c2 as usize] += r;
        }
        (total, card)
    }

    /// player の各ハンドについて、カードが重ならない相手ハンドの到達確率の合計。
    /// 包除原理: 全体 − (1 枚目を含む相手) − (2 枚目を含む相手) + (2 枚とも同じ相手)
    pub fn unblocked_mass(&self, player: usize, reach_opp: &[f32]) -> Vec<f64> {
        let (total, card) = self.opp_sums(1 - player, reach_opp);
        self.hands[player]
            .iter()
            .zip(&self.same[player])
            .map(|(&(c1, c2), &s)| {
                let same = if s != NO_HAND { reach_opp[s as usize] as f64 } else { 0.0 };
                total - card[c1 as usize] - card[c2 as usize] + same
            })
            .collect()
    }

    /// 両者のハンドが重ならない組について (OOP の到達確率 × IP の到達確率) を合計する
    fn pair_mass(&self, reach: &[Vec<f32>; 2]) -> f64 {
        self.unblocked_mass(0, &reach[1]).iter().zip(&reach[0]).map(|(m, &r)| m * r as f64).sum()
    }

    /// card を含むハンドの到達確率を 0 にしたものを返す
    fn remove_card(&self, player: usize, reach: &[f32], card: Card) -> Vec<f32> {
        self.hands[player].iter().zip(reach).map(|(&h, &r)| if contains(h, card) { 0.0 } else { r }).collect()
    }

    /// チャンスノード: カードごとの結果を合計する。自分がそのカードを持っている場合は起こりえないので除く
    fn combine_chance(&self, traverser: usize, cards: &[Card], results: &[Vec<f32>], prob: f64) -> Vec<f32> {
        let hands = &self.hands[traverser];
        let mut out = vec![0f32; hands.len()];
        for (cfv, &card) in results.iter().zip(cards) {
            for ((o, &v), &h) in out.iter_mut().zip(cfv).zip(hands) {
                if !contains(h, card) {
                    *o += v;
                }
            }
        }
        let prob = prob as f32;
        out.iter_mut().for_each(|o| *o *= prob);
        out
    }

    /// 誰かが降りた終端。value は traverser から見た利得 (全ハンド共通)
    fn eval_fold(&self, traverser: usize, reach_opp: &[f32], value: f64) -> Vec<f32> {
        self.unblocked_mass(traverser, reach_opp).iter().map(|m| (value * m) as f32).collect()
    }

    /// ショーダウン。強さ順に並べた両者のハンドを 2 本のポインタで走査する。
    /// 「自分より弱い相手の和」から「自分のカードを含む相手の和」を引くと、重ならない相手だけの和になる
    /// (同じ 2 枚の相手は同じ強さなので、弱い側にも強い側にも現れない)。
    fn eval_showdown(&self, board_id: usize, traverser: usize, reach_opp: &[f32], payoff: f64) -> Vec<f32> {
        let me = &self.sorted[board_id][traverser];
        let opp = &self.sorted[board_id][1 - traverser];
        let mut out = vec![0f64; self.hands[traverser].len()];

        // 勝ち: 自分より弱い相手
        let mut sum = 0.0;
        let mut card = [0f64; 52];
        let mut j = 0;
        for h in me {
            while j < opp.len() && opp[j].strength < h.strength {
                let r = reach_opp[opp[j].index as usize] as f64;
                sum += r;
                card[opp[j].c1 as usize] += r;
                card[opp[j].c2 as usize] += r;
                j += 1;
            }
            out[h.index as usize] = sum - card[h.c1 as usize] - card[h.c2 as usize];
        }

        // 負け: 自分より強い相手
        let mut sum = 0.0;
        let mut card = [0f64; 52];
        let mut j = opp.len();
        for h in me.iter().rev() {
            while j > 0 && opp[j - 1].strength > h.strength {
                j -= 1;
                let r = reach_opp[opp[j].index as usize] as f64;
                sum += r;
                card[opp[j].c1 as usize] += r;
                card[opp[j].c2 as usize] += r;
            }
            out[h.index as usize] -= sum - card[h.c1 as usize] - card[h.c2 as usize];
        }
        out.iter().map(|x| (x * payoff) as f32).collect()
    }

    fn eval_terminal(&self, node: &Node, traverser: usize, reach_opp: &[f32]) -> Vec<f32> {
        match node {
            Node::Fold { folder, payoff } => {
                self.eval_fold(traverser, reach_opp, if *folder == traverser { -*payoff } else { *payoff })
            }
            Node::Showdown { payoff, board_id } => self.eval_showdown(*board_id, traverser, reach_opp, *payoff),
            _ => unreachable!(),
        }
    }
}

/// 行動ごとの値 [行動 * n + ハンド] を、ハンドごとに合計 1 の確率に直す。
/// 負の値は 0 とみなし、全部 0 のハンドは一様にする (リグレットマッチング / 平均戦略の正規化)。
fn normalize(values: &[f32], num_actions: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; values.len()];
    let mut sum = vec![0f32; n];
    for a in 0..num_actions {
        for h in 0..n {
            let v = values[a * n + h].max(0.0);
            out[a * n + h] = v;
            sum[h] += v;
        }
    }
    let uniform = 1.0 / num_actions as f32;
    for a in 0..num_actions {
        for h in 0..n {
            out[a * n + h] = if sum[h] > 0.0 { out[a * n + h] / sum[h] } else { uniform };
        }
    }
    out
}

/// Discounted CFR の割引率 (その反復で、過去の累積値に掛ける係数)
struct Discount {
    positive_regret: f32,
    negative_regret: f32,
    strategy: f32,
}

/// 手番ノード 1 つ分の学習データ [行動 * n + ハンド] (手番ノード以外は空)
#[derive(Clone, Default)]
struct NodeData {
    regrets: Vec<f32>,
    strategy_sum: Vec<f32>,
}

/// 部分木のノード数がこれ以上なら、子を並列に処理する
const PARALLEL_THRESHOLD: usize = 256;

/// 子の部分木ごとにデータを切り分ける。rest は最初の子から部分木の終わり (end) までのスライス。
/// ノードは深さ優先の順に並んでいるので、各子の部分木は連続した範囲になる。
fn split_children<'a>(mut rest: &'a mut [NodeData], children: &[usize], end: usize) -> Vec<&'a mut [NodeData]> {
    let mut parts = Vec::with_capacity(children.len());
    for (i, &child) in children.iter().enumerate() {
        let next = children.get(i + 1).copied().unwrap_or(end);
        let (part, tail) = std::mem::take(&mut rest).split_at_mut(next - child);
        parts.push(part);
        rest = tail;
    }
    parts
}

/// 子ごとに f(子の番号, その子のデータ) を計算する。結果は子の順に並ぶ (並列でも同じ)
fn map_children<'a, F>(parallel: bool, parts: Vec<&'a mut [NodeData]>, f: F) -> Vec<Vec<f32>>
where
    F: Fn(usize, &'a mut [NodeData]) -> Vec<f32> + Sync + Send,
{
    if parallel {
        parts.into_par_iter().enumerate().map(|(i, part)| f(i, part)).collect()
    } else {
        parts.into_iter().enumerate().map(|(i, part)| f(i, part)).collect()
    }
}

/// traverser の全ハンドの反事実価値を返しつつ、リグレットと累積戦略を更新する。
/// data はこの部分木のぶんだけを切り出したスライスで、data[0] がこのノードに対応する。
fn cfr(game: &Game, data: &mut [NodeData], node: usize, traverser: usize, reach_opp: &[f32], d: &Discount) -> Vec<f32> {
    match &game.tree[node] {
        Node::Action { player, actions, children, end } => {
            let (player, num_actions) = (*player, actions.len());
            let n = game.hands[player].len();
            let parallel = *end - node >= PARALLEL_THRESHOLD;
            let (own, rest) = data.split_at_mut(1);
            let own = &mut own[0];
            let parts = split_children(rest, children, *end);
            let strategy = normalize(&own.regrets, num_actions, n);

            if player == traverser {
                let action_cfv =
                    map_children(parallel, parts, |a, part| cfr(game, part, children[a], traverser, reach_opp, d));
                let mut node_cfv = vec![0f32; n];
                for (a, cfv) in action_cfv.iter().enumerate() {
                    for h in 0..n {
                        node_cfv[h] += strategy[a * n + h] * cfv[h];
                    }
                }
                for (a, cfv) in action_cfv.iter().enumerate() {
                    for h in 0..n {
                        let r = &mut own.regrets[a * n + h];
                        let discount = if *r > 0.0 { d.positive_regret } else { d.negative_regret };
                        *r = *r * discount + cfv[h] - node_cfv[h];
                    }
                }
                node_cfv
            } else {
                // 相手の手番: reach_opp はこのノードの手番プレイヤー自身の到達確率なので、
                // 平均戦略の累積はここで行う
                let sum = &mut own.strategy_sum;
                for a in 0..num_actions {
                    for h in 0..n {
                        sum[a * n + h] = sum[a * n + h] * d.strategy + reach_opp[h] * strategy[a * n + h];
                    }
                }
                let results = map_children(parallel, parts, |a, part| {
                    let reach: Vec<f32> = (0..n).map(|h| reach_opp[h] * strategy[a * n + h]).collect();
                    cfr(game, part, children[a], traverser, &reach, d)
                });
                let mut out = vec![0f32; game.hands[traverser].len()];
                for cfv in &results {
                    for (o, c) in out.iter_mut().zip(cfv) {
                        *o += c;
                    }
                }
                out
            }
        }
        Node::Chance { cards, children, end, prob } => {
            let parallel = *end - node >= PARALLEL_THRESHOLD;
            let parts = split_children(&mut data[1..], children, *end);
            let results = map_children(parallel, parts, |i, part| {
                let reach = game.remove_card(1 - traverser, reach_opp, cards[i]);
                cfr(game, part, children[i], traverser, &reach, d)
            });
            game.combine_chance(traverser, cards, &results, *prob)
        }
        terminal => game.eval_terminal(terminal, traverser, reach_opp),
    }
}

/// 1 つの手番ノードを見るための出力
pub struct NodeView {
    pub player: usize,
    pub actions: Vec<String>,
    pub hands: Vec<String>,
    /// [ハンド][行動] の平均戦略
    pub strategy: Vec<Vec<f64>>,
    /// このノードに「そのハンドで」到達する確率 (経路上のカードが配られたという条件付き)
    pub weight: Vec<f64>,
    /// ハンドごとの期待値 (開始時からのチップ増減。ポットを取れば +ポット)。持てないハンドは NaN
    pub ev: Vec<f64>,
    /// [ハンド][行動] その行動を取ったときの期待値
    pub action_ev: Vec<Vec<f64>>,
    /// このノードに到達する確率 (経路上のカードが配られたという条件付き)
    pub reach_prob: f64,
}

/// 経路をたどった結果
struct Walk {
    node: usize,
    /// 各プレイヤーの到達確率 (平均戦略)
    reach: [Vec<f32>; 2],
    /// 経路上で配られたカードを含むため、持てなくなったハンド
    dead: [Vec<bool>; 2],
    /// 配られたカードを除いた、両者のハンドの組の重みの合計
    norm: f64,
}

pub struct Solver {
    pub game: Game,
    data: Vec<NodeData>,
    pub iterations: u32,
}

impl Solver {
    pub fn new(game: Game) -> Solver {
        let data = game
            .tree
            .iter()
            .map(|node| match node {
                Node::Action { player, actions, .. } => {
                    let size = actions.len() * game.hands[*player].len();
                    NodeData { regrets: vec![0.0; size], strategy_sum: vec![0.0; size] }
                }
                _ => NodeData::default(),
            })
            .collect();
        Solver { game, data, iterations: 0 }
    }

    /// CFR を 1 反復 (両プレイヤーを交互に更新)
    pub fn iterate(&mut self) {
        self.iterations += 1;
        // DCFR (α = 1.5, β = 0, γ = 2): 反復 t の更新前に、過去の累積値を割り引く
        let prev = (self.iterations - 1) as f64;
        let pa = prev.powf(1.5);
        let d = Discount {
            positive_regret: (pa / (pa + 1.0)) as f32,
            negative_regret: 0.5,
            strategy: (prev / (prev + 1.0)).powi(2) as f32,
        };
        for traverser in 0..2 {
            cfr(&self.game, &mut self.data, 0, traverser, &self.game.weights[1 - traverser], &d);
        }
    }

    /// 平均戦略 [行動 * n + ハンド]。これがナッシュ均衡に収束する
    pub fn average_strategy(&self, node: usize) -> Vec<f32> {
        match &self.game.tree[node] {
            Node::Action { player, actions, .. } => {
                normalize(&self.data[node].strategy_sum, actions.len(), self.game.hands[*player].len())
            }
            _ => Vec::new(),
        }
    }

    /// 相手が平均戦略で打つときの traverser の反事実価値。
    /// best_response = true なら traverser は各ハンドで最善の行動を選び、false なら自分も平均戦略で打つ。
    fn values(&self, node: usize, traverser: usize, reach_opp: &[f32], best_response: bool) -> Vec<f32> {
        let game = &self.game;
        // 子ごとに f(子の番号) を計算する (部分木が大きければ並列)
        let map = |end: usize, count: usize, f: &(dyn Fn(usize) -> Vec<f32> + Sync)| -> Vec<Vec<f32>> {
            if end - node >= PARALLEL_THRESHOLD {
                (0..count).into_par_iter().map(f).collect()
            } else {
                (0..count).map(f).collect()
            }
        };
        match &game.tree[node] {
            Node::Action { player, children, end, .. } => {
                let n = game.hands[*player].len();
                if *player == traverser {
                    let results = map(*end, children.len(), &|a| self.values(children[a], traverser, reach_opp, best_response));
                    if best_response {
                        let mut best = vec![f32::NEG_INFINITY; n];
                        for cfv in &results {
                            for (b, c) in best.iter_mut().zip(cfv) {
                                *b = b.max(*c);
                            }
                        }
                        best
                    } else {
                        let strategy = self.average_strategy(node);
                        let mut out = vec![0f32; n];
                        for (a, cfv) in results.iter().enumerate() {
                            for h in 0..n {
                                out[h] += strategy[a * n + h] * cfv[h];
                            }
                        }
                        out
                    }
                } else {
                    let strategy = self.average_strategy(node);
                    let results = map(*end, children.len(), &|a| {
                        let reach: Vec<f32> = (0..n).map(|h| reach_opp[h] * strategy[a * n + h]).collect();
                        self.values(children[a], traverser, &reach, best_response)
                    });
                    let mut out = vec![0f32; game.hands[traverser].len()];
                    for cfv in &results {
                        for (o, c) in out.iter_mut().zip(cfv) {
                            *o += c;
                        }
                    }
                    out
                }
            }
            Node::Chance { cards, children, end, prob } => {
                // カードを見てから行動を選べるので、最適反応でもカードごとに独立に計算してよい
                let results = map(*end, children.len(), &|i| {
                    let reach = game.remove_card(1 - traverser, reach_opp, cards[i]);
                    self.values(children[i], traverser, &reach, best_response)
                });
                game.combine_chance(traverser, cards, &results, *prob)
            }
            terminal => game.eval_terminal(terminal, traverser, reach_opp),
        }
    }

    /// ルートでの期待利得 (ゼロサム換算、チップ単位)
    fn root_value(&self, player: usize, best_response: bool) -> f64 {
        let cfv = self.values(0, player, &self.game.weights[1 - player], best_response);
        let total: f64 = cfv.iter().zip(&self.game.weights[player]).map(|(&v, &w)| v as f64 * w as f64).sum();
        total / self.game.norm
    }

    /// エクスプロイタビリティ (チップ単位、1 プレイヤーあたりの平均)。
    /// 各プレイヤーが相手の平均戦略に最適反応したときの利得の平均で、均衡なら 0。
    pub fn exploitability(&self) -> f64 {
        (self.root_value(0, true) + self.root_value(1, true)) / 2.0
    }

    /// 平均戦略同士での各プレイヤーの期待値 (ポットの取り分を含む。両者の合計 = ポット)
    pub fn ev(&self) -> [f64; 2] {
        [0, 1].map(|p| self.root_value(p, false) + self.game.pot / 2.0)
    }

    /// 最大 max_iterations 回まわす。target > 0 なら check_every 回ごとにエクスプロイタビリティを調べ、
    /// target (チップ単位) 以下になったら止める。最後のエクスプロイタビリティを返す。
    pub fn solve(&mut self, max_iterations: u32, target: f64, check_every: u32) -> f64 {
        let check_every = check_every.max(1);
        for i in 1..=max_iterations {
            self.iterate();
            if target > 0.0 && i % check_every == 0 && i < max_iterations {
                let e = self.exploitability();
                if e <= target {
                    return e;
                }
            }
        }
        self.exploitability()
    }

    /// 経路 (行動ラベルまたはカード名の列。例: ["check", "check", "9s", "bet 50"]) をたどる
    fn walk(&self, path: &[String]) -> Result<Walk, String> {
        let key = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>().to_lowercase();
        let game = &self.game;
        let mut w = Walk {
            node: 0,
            reach: game.weights.clone(),
            dead: [0, 1].map(|p| vec![false; game.hands[p].len()]),
            norm: game.norm,
        };
        let mut alive = game.weights.clone();
        for label in path {
            match &game.tree[w.node] {
                Node::Action { player, actions, children, .. } => {
                    let a = actions.iter().position(|x| key(&x.label()) == key(label)).ok_or_else(|| {
                        let choices: Vec<String> = actions.iter().map(|x| x.label()).collect();
                        format!("行動 '{label}' はありません (選択肢: {})", choices.join(", "))
                    })?;
                    let n = game.hands[*player].len();
                    let strategy = self.average_strategy(w.node);
                    for h in 0..n {
                        w.reach[*player][h] *= strategy[a * n + h];
                    }
                    w.node = children[a];
                }
                Node::Chance { cards, children, .. } => {
                    let i = cards.iter().position(|&c| key(&card_to_string(c)) == key(label)).ok_or_else(|| {
                        format!("ここでは次のカードを指定してください (例: 9s)。'{label}' は配れません")
                    })?;
                    for p in 0..2 {
                        w.reach[p] = game.remove_card(p, &w.reach[p], cards[i]);
                        alive[p] = game.remove_card(p, &alive[p], cards[i]);
                        for (dead, &h) in w.dead[p].iter_mut().zip(&game.hands[p]) {
                            *dead |= contains(h, cards[i]);
                        }
                    }
                    w.norm = game.pair_mass(&alive);
                    w.node = children[i];
                }
                _ => return Err(format!("'{label}' の前でゲームが終わっています")),
            }
        }
        Ok(w)
    }

    /// 経路の先のノードの種類: "action" (手番), "chance" (カードが配られる), "terminal" (終了)
    pub fn node_kind(&self, path: &[String]) -> Result<&'static str, String> {
        Ok(match &self.game.tree[self.walk(path)?.node] {
            Node::Action { .. } => "action",
            Node::Chance { .. } => "chance",
            _ => "terminal",
        })
    }

    /// 経路の先で選べるラベル (行動、またはカード)
    pub fn children(&self, path: &[String]) -> Result<Vec<String>, String> {
        Ok(match &self.game.tree[self.walk(path)?.node] {
            Node::Action { actions, .. } => actions.iter().map(|a| a.label()).collect(),
            Node::Chance { cards, .. } => cards.iter().map(|&c| card_to_string(c)).collect(),
            _ => Vec::new(),
        })
    }

    /// 経路の先にある手番ノードへの経路を深さ優先で列挙する (同じストリートのみ。次のカードの先は含まない)
    pub fn action_paths(&self, path: &[String]) -> Result<Vec<Vec<String>>, String> {
        fn collect(tree: &[Node], node: usize, path: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
            if let Node::Action { actions, children, .. } = &tree[node] {
                out.push(path.clone());
                for (a, &child) in actions.iter().zip(children) {
                    path.push(a.label());
                    collect(tree, child, path, out);
                    path.pop();
                }
            }
        }
        let mut out = Vec::new();
        collect(&self.game.tree, self.walk(path)?.node, &mut path.to_vec(), &mut out);
        Ok(out)
    }

    /// 経路でたどった手番ノードの戦略と期待値
    pub fn node_view(&self, path: &[String]) -> Result<NodeView, String> {
        let game = &self.game;
        let w = self.walk(path)?;
        let (player, actions, children) = match &game.tree[w.node] {
            Node::Action { player, actions, children, .. } => (*player, actions, children),
            Node::Chance { .. } => {
                return Err("この経路の次はカードが配られます。カードを指定してください (例: 9s)".to_string())
            }
            _ => return Err("この経路は終端です (手番ノードを指定してください)".to_string()),
        };
        let n = game.hands[player].len();
        let reach_opp = &w.reach[1 - player];
        let half_pot = game.pot / 2.0;

        let mass = game.unblocked_mass(player, reach_opp);
        let to_ev = |cfv: &[f32]| -> Vec<f64> {
            (0..n)
                .map(|h| if mass[h] > 0.0 && !w.dead[player][h] { cfv[h] as f64 / mass[h] + half_pot } else { f64::NAN })
                .collect()
        };
        let ev = to_ev(&self.values(w.node, player, reach_opp, false));
        let child_ev: Vec<Vec<f64>> =
            children.iter().map(|&c| to_ev(&self.values(c, player, reach_opp, false))).collect();
        let strategy = self.average_strategy(w.node);
        let weight: Vec<f64> = (0..n).map(|h| w.reach[player][h] as f64 * mass[h] / w.norm).collect();

        Ok(NodeView {
            player,
            actions: actions.iter().map(|a| a.label()).collect(),
            hands: game.hand_strings(player),
            strategy: (0..n).map(|h| (0..actions.len()).map(|a| strategy[a * n + h] as f64).collect()).collect(),
            reach_prob: weight.iter().sum(),
            weight,
            ev,
            action_ev: (0..n).map(|h| child_ev.iter().map(|e| e[h]).collect()).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::parse_cards;
    use crate::tree::StreetConfig;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    fn street(bets: &[f64], raises: &[f64]) -> StreetConfig {
        StreetConfig { bet_sizes: [bets.to_vec(), bets.to_vec()], raise_sizes: [raises.to_vec(), raises.to_vec()] }
    }

    /// ターンとリバーで同じサイズを使う設定
    fn config(pot: f64, stack: f64, bets: &[f64], raises: &[f64], max_bets: usize, add_allin: bool) -> TreeConfig {
        TreeConfig { pot, stack, turn: street(bets, raises), river: street(bets, raises), max_bets, add_allin }
    }

    fn solver(board: &str, oop: &str, ip: &str, cfg: &TreeConfig) -> Solver {
        let board = parse_cards(board).unwrap();
        let (oop, ip) = (Range::parse(oop).unwrap(), Range::parse(ip).unwrap());
        Solver::new(Game::new(&board, [&oop, &ip], cfg).unwrap())
    }

    fn path(labels: &[&str]) -> Vec<String> {
        labels.iter().map(|s| s.to_string()).collect()
    }

    /// ランダムな重みのレンジ (約 keep の割合のコンボを残す)
    fn random_range(rng: &mut Rng, keep: f32) -> Range {
        let mut r = Range::empty();
        for c1 in 0..52u8 {
            for c2 in c1 + 1..52 {
                if rng.unit() < keep {
                    r.set(c1, c2, 0.05 + 0.95 * rng.unit());
                }
            }
        }
        r
    }

    /// [最終ボード][プレイヤー][ハンド] の強さ (そのボードで持てないハンドは None)
    fn strength_table(game: &Game) -> Vec<[Vec<Option<u32>>; 2]> {
        game.sorted
            .iter()
            .map(|both| {
                [0, 1].map(|p| {
                    let mut v = vec![None; game.hands[p].len()];
                    for h in &both[p] {
                        v[h.index as usize] = Some(h.strength);
                    }
                    v
                })
            })
            .collect()
    }

    fn overlap(a: (Card, Card), b: (Card, Card)) -> bool {
        a.0 == b.0 || a.0 == b.1 || a.1 == b.0 || a.1 == b.1
    }

    const WIDE_OOP: &str = "QQ-22,AQs-A2s,KQs-K9s,QJs-Q9s,JTs-J9s,T9s-T8s,98s-97s,87s,76s,65s,AQo-ATo,KQo-KJo,QJo";
    const WIDE_IP: &str = "AA-22,AKs-A2s,KQs-K8s,QJs-Q9s,JTs-J9s,T9s,98s,87s,76s,AKo-ATo,KQo-KJo,QJo";
    const SMALL_OOP: &str = "QQ-99,AKs-AJs,KQs,87s,65s,AKo";
    const SMALL_IP: &str = "AA-TT,AQs-ATs,KJs,98s,76s,KQo";

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    /// 高速な終端評価 (O(n)) が、全ペアを調べる素朴な計算 (O(n^2)) と一致する。
    /// ターン開始 (4 枚) のときは、リバーカードごとのショーダウンをすべて調べる。
    #[test]
    fn terminal_evaluation_matches_naive() {
        let mut rng = Rng(7);
        let cfg = config(100.0, 100.0, &[1.0], &[], 1, false);
        for board in ["Ks7h2d4c9s", "AhKhQhJh2c", "8s8d8c3h3d", "5c6d7h8s9c", "2h2d2c2sAh", "Ks7h2d4c", "9h8h7h2c"] {
            let board = parse_cards(board).unwrap();
            let ranges = [random_range(&mut rng, 0.5), random_range(&mut rng, 0.5)];
            let game = Game::new(&board, [&ranges[0], &ranges[1]], &cfg).unwrap();
            let strength = strength_table(&game);
            assert_eq!(strength.len(), if board.len() == 5 { 1 } else { 48 });
            for traverser in 0..2 {
                let opp = 1 - traverser;
                let reach: Vec<f32> = game.hands[opp].iter().map(|_| rng.unit()).collect();
                let fold = game.eval_fold(traverser, &reach, -37.5);
                for (i, &a) in game.hands[traverser].iter().enumerate() {
                    let f: f64 = (0..reach.len())
                        .filter(|&j| !overlap(a, game.hands[opp][j]))
                        .map(|j| -37.5 * reach[j] as f64)
                        .sum();
                    assert!(close(fold[i] as f64, f, 1e-5), "fold {} vs {}", fold[i], f);
                }
                for board_id in 0..strength.len() {
                    let showdown = game.eval_showdown(board_id, traverser, &reach, 150.0);
                    for (i, &a) in game.hands[traverser].iter().enumerate() {
                        let mut s = 0f64;
                        if let Some(x) = strength[board_id][traverser][i] {
                            for (j, &b) in game.hands[opp].iter().enumerate() {
                                let Some(y) = strength[board_id][opp][j] else { continue };
                                if overlap(a, b) {
                                    continue;
                                }
                                if x > y {
                                    s += 150.0 * reach[j] as f64;
                                } else if x < y {
                                    s -= 150.0 * reach[j] as f64;
                                }
                            }
                        }
                        assert!(close(showdown[i] as f64, s, 1e-5), "showdown {} vs {}", showdown[i], s);
                    }
                }
            }
        }
    }

    /// ハンドの組 1 つについて、平均戦略同士の OOP の利得をツリーを素朴にたどって計算する
    fn scalar_value(
        s: &Solver,
        avg: &[Vec<f32>],
        strength: &[[Vec<Option<u32>>; 2]],
        node: usize,
        hands: [usize; 2],
    ) -> f64 {
        let g = &s.game;
        match &g.tree[node] {
            Node::Fold { folder, payoff } => if *folder == 0 { -*payoff } else { *payoff },
            Node::Showdown { payoff, board_id } => {
                let a = strength[*board_id][0][hands[0]].unwrap();
                let b = strength[*board_id][1][hands[1]].unwrap();
                if a > b { *payoff } else if a < b { -*payoff } else { 0.0 }
            }
            Node::Action { player, children, .. } => {
                let n = g.hands[*player].len();
                children
                    .iter()
                    .enumerate()
                    .map(|(a, &c)| avg[node][a * n + hands[*player]] as f64 * scalar_value(s, avg, strength, c, hands))
                    .sum()
            }
            Node::Chance { cards, children, prob, .. } => {
                let mut count = 0;
                let mut total = 0.0;
                for (&card, &child) in cards.iter().zip(children) {
                    if contains(g.hands[0][hands[0]], card) || contains(g.hands[1][hands[1]], card) {
                        continue;
                    }
                    count += 1;
                    total += prob * scalar_value(s, avg, strength, child, hands);
                }
                assert!((count as f64 * prob - 1.0).abs() < 1e-12, "確率の合計が 1 でない");
                total
            }
        }
    }

    /// ベクトル化した期待値が、全ハンドペア (ターンなら × 全リバーカード) の素朴な列挙と一致する
    fn check_against_enumeration(s: &Solver) {
        let avg: Vec<Vec<f32>> = (0..s.game.tree.len()).map(|i| s.average_strategy(i)).collect();
        let g = &s.game;
        let strength = strength_table(g);

        let cfv = s.values(0, 0, &g.weights[1], false);
        let mut total = 0.0;
        for (i, &a) in g.hands[0].iter().enumerate() {
            let mut hand_total = 0.0;
            for (j, &b) in g.hands[1].iter().enumerate() {
                if !overlap(a, b) {
                    hand_total += g.weights[1][j] as f64 * scalar_value(s, &avg, &strength, 0, [i, j]);
                }
            }
            assert!(close(cfv[i] as f64, hand_total, 1e-4), "{} vs {}", cfv[i], hand_total);
            total += g.weights[0][i] as f64 * hand_total;
        }
        let oop = s.root_value(0, false);
        let ip = s.root_value(1, false);
        assert!(close(oop, total / g.norm, 1e-5));
        assert!(close(oop, -ip, 1e-4), "zero-sum: {oop} vs {ip}");
        let ev = s.ev();
        assert!(close(ev[0] + ev[1], g.pot, 1e-4));
    }

    #[test]
    fn river_values_match_pair_enumeration() {
        let cfg = config(60.0, 150.0, &[0.5, 1.0], &[0.75], 3, true);
        let mut s = solver("Ks7h2d4c9s", "QQ-66,AKs-ATs,KQs-KTs,98s-76s,AKo,KQo", "AA-99,AQs-A8s,KJs-K9s,T9s,87s,AQo,KJo", &cfg);
        s.solve(30, 0.0, 10);
        check_against_enumeration(&s);
    }

    #[test]
    fn turn_values_match_pair_enumeration() {
        let cfg = config(60.0, 150.0, &[0.5], &[1.0], 2, true);
        let mut s = solver("Ks7h2d4c", SMALL_OOP, "AA-TT,AQs-ATs,KJs,98s,76s,KQo,AcKc:0.5,7d7c:0.3", &cfg);
        s.solve(20, 0.0, 10);
        check_against_enumeration(&s);
    }

    /// 理論解が分かっている「ナッツ or ブラフ 対 ブラフキャッチャー」のゲーム。
    /// OOP: AA (必ず勝つ) と QQ (必ず負ける) が半々、IP: KK。ポット 100、ベットは 100 (ポットサイズ) のみ。
    ///   OOP: AA は常にベット、QQ は 1/2 でベット (ブラフ : バリュー = 1 : 2)
    ///   IP : ベットに対して 1/2 でコール
    ///   期待値: OOP 75 (AA = 150, QQ = 0), IP 25
    #[test]
    fn polarized_toy_game_matches_theory() {
        let cfg = config(100.0, 300.0, &[1.0], &[], 1, false);
        let mut s = solver("2c3d7h8sTc", "AA,QQ", "KK", &cfg);
        let e = s.solve(3000, 0.0, 100);
        assert!(e < 0.02, "exploitability {e}");

        let root = s.node_view(&[]).unwrap();
        assert_eq!(root.actions, ["check", "bet 100"]);
        for (hand, strat) in root.hands.iter().zip(&root.strategy) {
            let expected = if hand.starts_with('A') { 1.0 } else { 0.5 };
            assert!((strat[1] - expected).abs() < 0.01, "{hand}: bet {}", strat[1]);
        }
        for (hand, ev) in root.hands.iter().zip(&root.ev) {
            let expected = if hand.starts_with('A') { 150.0 } else { 0.0 };
            assert!((ev - expected).abs() < 0.5, "{hand}: ev {ev}");
        }

        let facing = s.node_view(&path(&["bet 100"])).unwrap();
        assert_eq!(facing.actions, ["fold", "call"]);
        assert!((facing.reach_prob - 0.75).abs() < 0.01);
        for strat in &facing.strategy {
            assert!((strat[1] - 0.5).abs() < 0.01, "call {}", strat[1]);
        }

        let ev = s.ev();
        assert!((ev[0] - 75.0).abs() < 0.1 && (ev[1] - 25.0).abs() < 0.1, "{ev:?}");
    }

    /// 現実的なレンジ・ツリーで、エクスプロイタビリティが 0 に向かって減る
    #[test]
    fn river_exploitability_converges() {
        let cfg = config(100.0, 200.0, &[0.5, 1.0], &[1.0], 3, true);
        let mut s = solver("Qs Jh 6d 3c 2s", WIDE_OOP, WIDE_IP, &cfg);
        let start = s.exploitability();
        assert!(start > 5.0, "初期 (一様戦略) は大きく搾取できるはず: {start}");
        s.solve(50, 0.0, 10);
        let mid = s.exploitability();
        s.solve(450, 0.0, 10);
        let end = s.exploitability();
        assert!(mid < start && end < mid, "{start} -> {mid} -> {end}");
        assert!(end >= -1e-3, "エクスプロイタビリティは負にならない: {end}");
        assert!(end < 0.1, "500 反復でポットの 0.1% 未満: {end}");
        // 目標値を指定すると早く止まる
        let mut s2 = solver("Qs Jh 6d 3c 2s", WIDE_OOP, WIDE_IP, &cfg);
        let e = s2.solve(10_000, 1.0, 10);
        assert!(e <= 1.0 && s2.iterations < 10_000);
    }

    #[test]
    fn turn_exploitability_converges() {
        let cfg = config(100.0, 200.0, &[0.5, 1.0], &[1.0], 3, true);
        let mut s = solver("Qs Jh 6d 3c", WIDE_OOP, WIDE_IP, &cfg);
        let start = s.exploitability();
        s.solve(30, 0.0, 10);
        let mid = s.exploitability();
        s.solve(270, 0.0, 10);
        let end = s.exploitability();
        assert!(mid < start && end < mid, "{start} -> {mid} -> {end}");
        assert!(end >= -1e-3 && end < 0.3, "300 反復でポットの 0.3% 未満: {end}");
        // 並列に計算しても結果は毎回同じ
        let mut s2 = solver("Qs Jh 6d 3c", WIDE_OOP, WIDE_IP, &cfg);
        s2.solve(300, 0.0, 10);
        assert_eq!(s2.exploitability(), end);
    }

    /// ターンでベットできない設定にすると、ターンの値は「48 通りのリバーを別々に解いた値」の平均になるはず。
    /// (リバーカード r の重みは、r を含まないハンドの組の重みの合計に比例する)
    #[test]
    fn turn_without_betting_equals_average_of_river_solves() {
        let mut cfg = config(100.0, 200.0, &[0.5, 1.0], &[1.0], 3, false);
        cfg.turn = street(&[], &[]);
        let mut turn = solver("Ks7h2d4c", SMALL_OOP, SMALL_IP, &cfg);
        assert_eq!(turn.children(&[]).unwrap(), ["check"]);
        let e = turn.solve(1500, 0.0, 100);
        assert!(e < 0.02, "turn exploitability {e}");

        let (mut total, mut weight) = (0.0, 0.0);
        for card in turn.children(&path(&["check", "check"])).unwrap() {
            let mut river = solver(&format!("Ks7h2d4c{card}"), SMALL_OOP, SMALL_IP, &cfg);
            let e = river.solve(1500, 0.0, 100);
            assert!(e < 0.02, "river {card} exploitability {e}");
            total += river.game.norm * river.ev()[0];
            weight += river.game.norm;
        }
        // どのハンドの組も、ちょうど 44 枚のリバーカードと両立する
        assert!(close(weight, 44.0 * turn.game.norm, 1e-9));
        let expected = total / weight;
        let actual = turn.ev()[0];
        assert!((actual - expected).abs() < 0.03, "turn {actual} vs rivers {expected}");
    }

    /// 経路にカードを含めてリバーのノードを見る
    #[test]
    fn turn_node_views() {
        let cfg = config(100.0, 200.0, &[0.5], &[1.0], 2, true);
        let mut s = solver("Ks7h2d4c", SMALL_OOP, SMALL_IP, &cfg);
        s.solve(200, 0.0, 10);

        assert_eq!(s.node_kind(&[]).unwrap(), "action");
        assert_eq!(s.node_kind(&path(&["check", "check"])).unwrap(), "chance");
        assert_eq!(s.node_kind(&path(&["allin 200", "fold"])).unwrap(), "terminal");
        assert_eq!(s.children(&path(&["check", "check"])).unwrap().len(), 48);
        assert!(s.node_view(&path(&["check", "check"])).is_err());
        assert!(s.node_view(&path(&["check", "check", "Ks"])).is_err()); // ボードにあるカード
        assert!(s.node_view(&path(&["check", "check", "bet 50"])).is_err());

        // ターンの経路一覧はリバーに入らない
        let turn_paths = s.action_paths(&[]).unwrap();
        assert!(turn_paths.contains(&vec![]) && turn_paths.contains(&path(&["check", "bet 50"])));
        assert!(turn_paths.iter().all(|p| s.node_kind(p).unwrap() == "action"));
        let river_paths = s.action_paths(&path(&["check", "check", "Ah"])).unwrap();
        assert!(river_paths.iter().all(|p| p.starts_with(&path(&["check", "check", "Ah"]))));

        // ルートの各行動の到達率の合計は 1。期待値の加重平均は全体の期待値と一致
        let root = s.node_view(&[]).unwrap();
        assert!(close(root.reach_prob, 1.0, 1e-5));
        let ev: f64 = root.weight.iter().zip(&root.ev).map(|(w, e)| w * e).sum();
        assert!(close(ev, s.ev()[0], 1e-4), "{ev} vs {:?}", s.ev());
        // ルートの期待値 = Σ 行動確率 × その行動の期待値
        for h in 0..root.hands.len() {
            let mix: f64 = root.strategy[h].iter().zip(&root.action_ev[h]).map(|(p, e)| p * e).sum();
            assert!(close(mix, root.ev[h], 1e-3), "{}: {mix} vs {}", root.hands[h], root.ev[h]);
        }

        // check-check -> Ah: A を含むハンドは持てない (重み 0・期待値 NaN)
        let river = s.node_view(&path(&["check", "check", "Ah"])).unwrap();
        assert_eq!(river.player, 0);
        let mut alive = 0;
        for (h, hand) in river.hands.iter().enumerate() {
            if hand.contains("Ah") {
                assert!(river.weight[h] == 0.0 && river.ev[h].is_nan(), "{hand}");
            } else {
                assert!(river.ev[h].is_finite(), "{hand}");
                alive += 1;
            }
        }
        assert!(alive > 0 && alive < river.hands.len());
        // 到達率は「リバーに Ah が出た」条件付きの、ターン check-check の確率
        let turn_ip = s.node_view(&path(&["check"])).unwrap();
        let check_back: f64 =
            turn_ip.weight.iter().zip(&turn_ip.strategy).map(|(w, st)| w * st[0]).sum();
        assert!(river.reach_prob > 0.0 && river.reach_prob <= 1.0);
        assert!((river.reach_prob - check_back).abs() < 0.15, "{} vs {check_back}", river.reach_prob);
        // リバーカードは大文字小文字を区別しない
        assert!(s.node_view(&path(&["CHECK", "check", "aH", "bet50"])).is_ok());
    }

    /// ブロッカー: 両者が同じハンドしか持てないなら、必ず引き分けか「同時に持てない」になる
    #[test]
    fn identical_ranges_are_symmetric_at_showdown() {
        let cfg = config(100.0, 100.0, &[], &[], 0, false);
        for board in ["Ks7h2d4c9s", "Ks7h2d4c"] {
            let s = solver(board, "AA,KQs", "AA,KQs", &cfg);
            let ev = s.ev();
            assert!(close(ev[0], 50.0, 1e-5) && close(ev[1], 50.0, 1e-5), "{ev:?}");
        }
    }

    #[test]
    fn memory_estimate() {
        let cfg = config(100.0, 200.0, &[0.5], &[], 1, false);
        let s = solver("Ks7h2d4c9s", "AA", "QQ,JJ", &cfg);
        // OOP ルート (2 行動 × 6), IP チェック後 (2 × 12), IP ベット後 (2 × 12), OOP チェック-ベット後 (2 × 6)
        assert_eq!(s.game.num_action_nodes(), 4);
        assert_eq!(s.game.memory_bytes(), (12 + 24 + 24 + 12) * 2 * 4);
    }

    #[test]
    fn errors() {
        let cfg = config(100.0, 100.0, &[1.0], &[], 1, false);
        let r = |s| Range::parse(s).unwrap();
        let board = parse_cards("AsAhKd7c2s").unwrap();
        // ボードが 4 枚でも 5 枚でもない
        assert!(Game::new(&board[..3], [&r("QQ"), &r("JJ")], &cfg).is_err());
        // レンジが全部ボードと重なる
        assert!(Game::new(&board, [&r("AsAh"), &r("JJ")], &cfg).is_err());
        // 両者が同時に持てる組がない
        assert!(Game::new(&board, [&r("QhQd"), &r("QhQd")], &cfg).is_err());
        // 存在しない行動
        let s = solver("Ks7h2d4c9s", "AA", "QQ", &cfg);
        assert!(s.node_view(&path(&["raise 5"])).is_err());
        assert!(s.node_view(&path(&["check", "check"])).is_err());
        assert!(s.node_view(&path(&["check", "check", "check"])).is_err());
    }
}
