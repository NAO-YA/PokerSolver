//! リバーソルバー本体: ベクトル化した CFR (Discounted CFR) と最適反応。
//!
//! AKQ 版との違い:
//!   - 配牌を 1 つずつサンプリングせず、公開ツリーを 1 回たどる間に
//!     「相手レンジ全体の到達確率ベクトル」を運び、自分の全ハンドの値を一度に計算する。
//!   - 終端 (フォールド/ショーダウン) は総当たり O(n^2) ではなく、
//!     強さ順の累積和とカード別の和 (ブロッカー補正) で O(n) で評価する。
//!
//! 「反事実価値 (cfv)」= 自分のハンド h について、
//!     Σ_{h と重ならない相手ハンド o} (o の到達確率) × (h 対 o の利得)

use crate::cards::{hand_to_string, Card};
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
    pub board: Vec<Card>,
    pub pot: f64,
    pub tree: Vec<Node>,
    /// 各プレイヤーのハンド (c1 < c2)。ボードと重なるもの・重み 0 のものは除いてある
    pub hands: [Vec<(Card, Card)>; 2],
    /// レンジ内の重み (= ルートでの到達確率)
    pub weights: [Vec<f32>; 2],
    /// 役の強さ
    pub strength: [Vec<u32>; 2],
    /// 強さの昇順に並べたハンド
    sorted: [Vec<SortedHand>; 2],
    /// 相手レンジ内で同じ 2 枚を持つハンドの番号 (なければ NO_HAND)
    same: [Vec<u32>; 2],
    /// 両者のハンドが重ならない組の重みの合計 (期待値の正規化に使う)
    pub norm: f64,
}

impl Game {
    pub fn new(board: &[Card], ranges: [&Range; 2], cfg: &TreeConfig) -> Result<Game, String> {
        if board.len() != 5 {
            return Err(format!("リバーのボードは 5 枚で指定してください ({} 枚でした)", board.len()));
        }
        for (i, c) in board.iter().enumerate() {
            if *c >= 52 || board[..i].contains(c) {
                return Err("ボードのカードが不正です".to_string());
            }
        }
        let tree = build_tree(cfg)?;

        let mut hands: [Vec<(Card, Card)>; 2] = [Vec::new(), Vec::new()];
        let mut weights: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut strength: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        let mut sorted: [Vec<SortedHand>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            for (c1, c2, w) in ranges[p].combos() {
                if board.contains(&c1) || board.contains(&c2) {
                    continue;
                }
                let mut seven = [0u8; 7];
                seven[..5].copy_from_slice(board);
                seven[5] = c1;
                seven[6] = c2;
                hands[p].push((c1, c2));
                weights[p].push(w);
                strength[p].push(evaluate(&seven));
            }
            if hands[p].is_empty() {
                let name = ["OOP", "IP"][p];
                return Err(format!("{name} のレンジにボードと重ならないハンドがありません"));
            }
            sorted[p] = (0..hands[p].len())
                .map(|i| SortedHand {
                    strength: strength[p][i],
                    c1: hands[p][i].0,
                    c2: hands[p][i].1,
                    index: i as u32,
                })
                .collect();
            sorted[p].sort_by_key(|h| h.strength);
        }

        let mut same: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let mut lookup = vec![NO_HAND; 52 * 52];
            for (i, &(c1, c2)) in hands[1 - p].iter().enumerate() {
                lookup[c1 as usize * 52 + c2 as usize] = i as u32;
            }
            same[p] = hands[p].iter().map(|&(c1, c2)| lookup[c1 as usize * 52 + c2 as usize]).collect();
        }

        let mut game = Game { board: board.to_vec(), pot: cfg.pot, tree, hands, weights, strength, sorted, same, norm: 0.0 };
        let mass = game.unblocked_mass(0, &game.weights[1]);
        game.norm = mass.iter().zip(&game.weights[0]).map(|(m, &w)| m * w as f64).sum();
        if !(game.norm > 0.0) {
            return Err("両者のレンジで同時に持てるハンドの組がありません".to_string());
        }
        Ok(game)
    }

    pub fn hand_strings(&self, player: usize) -> Vec<String> {
        self.hands[player].iter().map(|&(c1, c2)| hand_to_string(c1, c2)).collect()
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

    /// 誰かが降りた終端。value は traverser から見た利得 (全ハンド共通)
    fn eval_fold(&self, traverser: usize, reach_opp: &[f32], value: f64) -> Vec<f32> {
        self.unblocked_mass(traverser, reach_opp).iter().map(|m| (value * m) as f32).collect()
    }

    /// ショーダウン。強さ順に並べた両者のハンドを 2 本のポインタで走査する。
    /// 「自分より弱い相手の和」から「自分のカードを含む相手の和」を引くと、重ならない相手だけの和になる
    /// (同じ 2 枚の相手は同じ強さなので、弱い側にも強い側にも現れない)。
    fn eval_showdown(&self, traverser: usize, reach_opp: &[f32], payoff: f64) -> Vec<f32> {
        let me = &self.sorted[traverser];
        let opp = &self.sorted[1 - traverser];
        let mut out = vec![0f64; me.len()];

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
            Node::Showdown { payoff } => self.eval_showdown(traverser, reach_opp, *payoff),
            Node::Action { .. } => unreachable!(),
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

/// 1 つの情報集合ノードを見るための出力
pub struct NodeView {
    pub player: usize,
    pub actions: Vec<String>,
    pub hands: Vec<String>,
    /// [ハンド][行動] の平均戦略
    pub strategy: Vec<Vec<f64>>,
    /// このノードに「そのハンドで」到達する確率 (全体で正規化済み)
    pub weight: Vec<f64>,
    /// ハンドごとの期待値 (リバー開始時からのチップ増減。ポットを取れば +ポット)。到達しないハンドは NaN
    pub ev: Vec<f64>,
    /// [ハンド][行動] その行動を取ったときの期待値
    pub action_ev: Vec<Vec<f64>>,
    /// このノードに到達する確率
    pub reach_prob: f64,
}

pub struct Solver {
    pub game: Game,
    /// ノードごとの累積リグレット [行動 * n + ハンド] (終端ノードは空)
    regrets: Vec<Vec<f32>>,
    /// ノードごとの累積戦略
    strategy_sum: Vec<Vec<f32>>,
    pub iterations: u32,
}

impl Solver {
    pub fn new(game: Game) -> Solver {
        let size = |node: &Node| match node {
            Node::Action { player, actions, .. } => actions.len() * game.hands[*player].len(),
            _ => 0,
        };
        let regrets: Vec<Vec<f32>> = game.tree.iter().map(|n| vec![0.0; size(n)]).collect();
        let strategy_sum = regrets.clone();
        Solver { game, regrets, strategy_sum, iterations: 0 }
    }

    /// traverser の全ハンドの反事実価値を返しつつ、リグレットと累積戦略を更新する
    fn cfr(&mut self, node: usize, traverser: usize, reach_opp: &[f32], d: &Discount) -> Vec<f32> {
        let (player, num_actions) = match &self.game.tree[node] {
            Node::Action { player, actions, .. } => (*player, actions.len()),
            terminal => return self.game.eval_terminal(terminal, traverser, reach_opp),
        };
        let child = |s: &Solver, a: usize| match &s.game.tree[node] {
            Node::Action { children, .. } => children[a],
            _ => unreachable!(),
        };
        let n = self.game.hands[player].len();
        let strategy = normalize(&self.regrets[node], num_actions, n);

        if player == traverser {
            let mut node_cfv = vec![0f32; n];
            let mut action_cfv = Vec::with_capacity(num_actions);
            for a in 0..num_actions {
                let cfv = self.cfr(child(self, a), traverser, reach_opp, d);
                for h in 0..n {
                    node_cfv[h] += strategy[a * n + h] * cfv[h];
                }
                action_cfv.push(cfv);
            }
            let regrets = &mut self.regrets[node];
            for (a, cfv) in action_cfv.iter().enumerate() {
                for h in 0..n {
                    let r = &mut regrets[a * n + h];
                    let discount = if *r > 0.0 { d.positive_regret } else { d.negative_regret };
                    *r = *r * discount + cfv[h] - node_cfv[h];
                }
            }
            node_cfv
        } else {
            // 相手の手番: reach_opp はこのノードの手番プレイヤー自身の到達確率なので、
            // 平均戦略の累積はここで行う
            let sum = &mut self.strategy_sum[node];
            for a in 0..num_actions {
                for h in 0..n {
                    sum[a * n + h] = sum[a * n + h] * d.strategy + reach_opp[h] * strategy[a * n + h];
                }
            }
            let mut out = vec![0f32; self.game.hands[traverser].len()];
            let mut reach = vec![0f32; n];
            for a in 0..num_actions {
                for h in 0..n {
                    reach[h] = reach_opp[h] * strategy[a * n + h];
                }
                let cfv = self.cfr(child(self, a), traverser, &reach, d);
                for (o, c) in out.iter_mut().zip(&cfv) {
                    *o += c;
                }
            }
            out
        }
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
            let reach = self.game.weights[1 - traverser].clone();
            self.cfr(0, traverser, &reach, &d);
        }
    }

    /// 平均戦略 [行動 * n + ハンド]。これがナッシュ均衡に収束する
    pub fn average_strategy(&self, node: usize) -> Vec<f32> {
        match &self.game.tree[node] {
            Node::Action { player, actions, .. } => {
                normalize(&self.strategy_sum[node], actions.len(), self.game.hands[*player].len())
            }
            _ => Vec::new(),
        }
    }

    /// 相手が平均戦略で打つときの traverser の反事実価値。
    /// best_response = true なら traverser は各ハンドで最善の行動を選び、false なら自分も平均戦略で打つ。
    fn values(&self, node: usize, traverser: usize, reach_opp: &[f32], best_response: bool) -> Vec<f32> {
        let (player, children) = match &self.game.tree[node] {
            Node::Action { player, children, .. } => (*player, children),
            terminal => return self.game.eval_terminal(terminal, traverser, reach_opp),
        };
        let n = self.game.hands[player].len();
        if player == traverser && best_response {
            let mut best = vec![f32::NEG_INFINITY; n];
            for &child in children {
                let cfv = self.values(child, traverser, reach_opp, true);
                for (b, c) in best.iter_mut().zip(&cfv) {
                    *b = b.max(*c);
                }
            }
            best
        } else if player == traverser {
            let strategy = self.average_strategy(node);
            let mut out = vec![0f32; n];
            for (a, &child) in children.iter().enumerate() {
                let cfv = self.values(child, traverser, reach_opp, false);
                for h in 0..n {
                    out[h] += strategy[a * n + h] * cfv[h];
                }
            }
            out
        } else {
            let strategy = self.average_strategy(node);
            let mut out = vec![0f32; self.game.hands[traverser].len()];
            let mut reach = vec![0f32; n];
            for (a, &child) in children.iter().enumerate() {
                for h in 0..n {
                    reach[h] = reach_opp[h] * strategy[a * n + h];
                }
                let cfv = self.values(child, traverser, &reach, best_response);
                for (o, c) in out.iter_mut().zip(&cfv) {
                    *o += c;
                }
            }
            out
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

    /// すべての手番ノードへの経路 (行動ラベルの列) を深さ優先で列挙する
    pub fn action_paths(&self) -> Vec<Vec<String>> {
        fn walk(tree: &[Node], node: usize, path: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
            if let Node::Action { actions, children, .. } = &tree[node] {
                out.push(path.clone());
                for (a, &child) in actions.iter().zip(children) {
                    path.push(a.label());
                    walk(tree, child, path, out);
                    path.pop();
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.game.tree, 0, &mut Vec::new(), &mut out);
        out
    }

    /// 行動ラベルの列 (例: ["check", "bet 50"]) でたどったノードの戦略と期待値
    pub fn node_view(&self, path: &[String]) -> Result<NodeView, String> {
        let key = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>().to_lowercase();
        let game = &self.game;
        let mut reach = [game.weights[0].clone(), game.weights[1].clone()];
        let mut node = 0;
        for label in path {
            let Node::Action { player, actions, children } = &game.tree[node] else {
                return Err(format!("'{label}' の前でゲームが終わっています"));
            };
            let a = actions.iter().position(|x| key(&x.label()) == key(label)).ok_or_else(|| {
                let choices: Vec<String> = actions.iter().map(|x| x.label()).collect();
                format!("行動 '{label}' はありません (選択肢: {})", choices.join(", "))
            })?;
            let n = game.hands[*player].len();
            let strategy = self.average_strategy(node);
            for h in 0..n {
                reach[*player][h] *= strategy[a * n + h];
            }
            node = children[a];
        }
        let Node::Action { player, actions, children } = &game.tree[node] else {
            return Err("この経路は終端です (手番ノードを指定してください)".to_string());
        };
        let (player, n) = (*player, game.hands[*player].len());
        let reach_opp = &reach[1 - player];
        let half_pot = game.pot / 2.0;

        let mass = game.unblocked_mass(player, reach_opp);
        let to_ev = |cfv: &[f32]| -> Vec<f64> {
            cfv.iter().zip(&mass).map(|(&v, &m)| if m > 0.0 { v as f64 / m + half_pot } else { f64::NAN }).collect()
        };
        let ev = to_ev(&self.values(node, player, reach_opp, false));
        let child_ev: Vec<Vec<f64>> =
            children.iter().map(|&c| to_ev(&self.values(c, player, reach_opp, false))).collect();
        let strategy = self.average_strategy(node);
        let weight: Vec<f64> = (0..n).map(|h| reach[player][h] as f64 * mass[h] / game.norm).collect();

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

    fn config(pot: f64, stack: f64, bets: &[f64], raises: &[f64], max_bets: usize, add_allin: bool) -> TreeConfig {
        TreeConfig {
            pot,
            stack,
            bet_sizes: [bets.to_vec(), bets.to_vec()],
            raise_sizes: [raises.to_vec(), raises.to_vec()],
            max_bets,
            add_allin,
        }
    }

    fn solver(board: &str, oop: &str, ip: &str, cfg: &TreeConfig) -> Solver {
        let board = parse_cards(board).unwrap();
        let (oop, ip) = (Range::parse(oop).unwrap(), Range::parse(ip).unwrap());
        Solver::new(Game::new(&board, [&oop, &ip], cfg).unwrap())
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

    const WIDE_OOP: &str = "QQ-22,AQs-A2s,KQs-K9s,QJs-Q9s,JTs-J9s,T9s-T8s,98s-97s,87s,76s,65s,AQo-ATo,KQo-KJo,QJo";
    const WIDE_IP: &str = "AA-22,AKs-A2s,KQs-K8s,QJs-Q9s,JTs-J9s,T9s,98s,87s,76s,AKo-ATo,KQo-KJo,QJo";

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    /// 高速な終端評価 (O(n)) が、全ペアを調べる素朴な計算 (O(n^2)) と一致する
    #[test]
    fn terminal_evaluation_matches_naive() {
        let mut rng = Rng(7);
        let cfg = config(100.0, 100.0, &[1.0], &[], 1, false);
        for board in ["Ks7h2d4c9s", "AhKhQhJh2c", "8s8d8c3h3d", "5c6d7h8s9c", "2h2d2c2sAh"] {
            let board = parse_cards(board).unwrap();
            let ranges = [random_range(&mut rng, 0.5), random_range(&mut rng, 0.5)];
            let game = Game::new(&board, [&ranges[0], &ranges[1]], &cfg).unwrap();
            for traverser in 0..2 {
                let opp = 1 - traverser;
                let reach: Vec<f32> = game.hands[opp].iter().map(|_| rng.unit()).collect();
                let fold = game.eval_fold(traverser, &reach, -37.5);
                let showdown = game.eval_showdown(traverser, &reach, 150.0);
                for (i, &(a1, a2)) in game.hands[traverser].iter().enumerate() {
                    let (mut f, mut s) = (0f64, 0f64);
                    for (j, &(b1, b2)) in game.hands[opp].iter().enumerate() {
                        if a1 == b1 || a1 == b2 || a2 == b1 || a2 == b2 {
                            continue;
                        }
                        let r = reach[j] as f64;
                        f += -37.5 * r;
                        let (x, y) = (game.strength[traverser][i], game.strength[opp][j]);
                        if x > y {
                            s += 150.0 * r;
                        } else if x < y {
                            s -= 150.0 * r;
                        }
                    }
                    assert!(close(fold[i] as f64, f, 1e-5), "fold {} vs {}", fold[i], f);
                    assert!(close(showdown[i] as f64, s, 1e-5), "showdown {} vs {}", showdown[i], s);
                }
            }
        }
    }

    /// ハンドの組 1 つについて、平均戦略同士の OOP の利得をツリーを素朴にたどって計算する
    fn scalar_value(s: &Solver, avg: &[Vec<f32>], node: usize, hands: [usize; 2]) -> f64 {
        match &s.game.tree[node] {
            Node::Fold { folder, payoff } => if *folder == 0 { -*payoff } else { *payoff },
            Node::Showdown { payoff } => {
                let (a, b) = (s.game.strength[0][hands[0]], s.game.strength[1][hands[1]]);
                if a > b { *payoff } else if a < b { -*payoff } else { 0.0 }
            }
            Node::Action { player, children, .. } => {
                let n = s.game.hands[*player].len();
                children
                    .iter()
                    .enumerate()
                    .map(|(a, &c)| avg[node][a * n + hands[*player]] as f64 * scalar_value(s, avg, c, hands))
                    .sum()
            }
        }
    }

    /// ベクトル化した期待値計算が、全ハンドペアの素朴な列挙と一致する (両者の利得はゼロサム)
    #[test]
    fn vectorized_values_match_pair_enumeration() {
        let cfg = config(60.0, 150.0, &[0.5, 1.0], &[0.75], 3, true);
        let mut s = solver("Ks7h2d4c9s", "QQ-66,AKs-ATs,KQs-KTs,98s-76s,AKo,KQo", "AA-99,AQs-A8s,KJs-K9s,T9s,87s,AQo,KJo", &cfg);
        s.solve(30, 0.0, 10);
        let avg: Vec<Vec<f32>> = (0..s.game.tree.len()).map(|i| s.average_strategy(i)).collect();
        let g = &s.game;

        let cfv = s.values(0, 0, &g.weights[1], false);
        let mut total = 0.0;
        for (i, &(a1, a2)) in g.hands[0].iter().enumerate() {
            let mut hand_total = 0.0;
            for (j, &(b1, b2)) in g.hands[1].iter().enumerate() {
                if a1 == b1 || a1 == b2 || a2 == b1 || a2 == b2 {
                    continue;
                }
                hand_total += g.weights[1][j] as f64 * scalar_value(&s, &avg, 0, [i, j]);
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

        let facing = s.node_view(&["bet 100".to_string()]).unwrap();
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
    fn exploitability_converges() {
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

    /// ブロッカー: 両者が同じハンドしか持てないなら、必ず引き分けか「同時に持てない」になる
    #[test]
    fn identical_ranges_are_symmetric_at_showdown() {
        let cfg = config(100.0, 100.0, &[], &[], 0, false);
        let s = solver("Ks7h2d4c9s", "AA,KQs", "AA,KQs", &cfg);
        let ev = s.ev();
        assert!(close(ev[0], 50.0, 1e-5) && close(ev[1], 50.0, 1e-5), "{ev:?}");
    }

    #[test]
    fn errors() {
        let cfg = config(100.0, 100.0, &[1.0], &[], 1, false);
        let r = |s| Range::parse(s).unwrap();
        let board = parse_cards("AsAhKd7c2s").unwrap();
        // ボードが 5 枚でない
        assert!(Game::new(&board[..4], [&r("QQ"), &r("JJ")], &cfg).is_err());
        // レンジが全部ボードと重なる
        assert!(Game::new(&board, [&r("AsAh"), &r("JJ")], &cfg).is_err());
        // 両者が同時に持てる組がない
        assert!(Game::new(&board, [&r("QhQd"), &r("QhQd")], &cfg).is_err());
        // 存在しない行動
        let s = solver("Ks7h2d4c9s", "AA", "QQ", &cfg);
        assert!(s.node_view(&["raise 5".to_string()]).is_err());
        assert!(s.node_view(&["check".to_string(), "check".to_string()]).is_err());
    }
}
