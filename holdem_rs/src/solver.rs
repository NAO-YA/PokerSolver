//! ソルバー本体: ベクトル化した CFR (Discounted CFR) と最適反応。
//!
//! AKQ 版との違い:
//!   - 配牌を 1 つずつサンプリングせず、公開ツリーを 1 回たどる間に
//!     「相手レンジ全体の到達確率ベクトル」を運び、自分の全ハンドの値を一度に計算する。
//!   - 終端 (フォールド/ショーダウン) は総当たり O(n^2) ではなく、
//!     強さ順の累積和とカード別の和 (ブロッカー補正) で O(n) で評価する。
//!   - フロップやターンから解くときは、次に配られるカードごとの部分木を並列に処理する。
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
use crate::tree::{build_tree, validate, IsoCard, Node, TreeConfig, NO_SYMMETRY};

const NO_HAND: u32 = u32::MAX;

/// ツリーのノード 1 つあたりのメモリ使用量の目安 (ノード本体・子の一覧・学習データの管理情報)。
/// フロップから解いたときの実測で 230〜250 バイト
pub const NODE_BYTES: u64 = 240;

#[derive(Clone, Copy)]
struct SortedHand {
    strength: u32,
    c1: u8,
    c2: u8,
    index: u32,
}

/// ショーダウンの走査で使う、相手の到達確率の和 (全体と、カード別)
struct ReachSum {
    total: f64,
    card: [f64; 52],
}

impl ReachSum {
    #[inline]
    fn add(&mut self, hand: &SortedHand, reach: &[f32]) {
        // 木の深いところでは、その経路を通らないハンド (到達確率 0) が多い
        let r = reach[hand.index as usize];
        if r != 0.0 {
            let r = r as f64;
            self.total += r;
            self.card[hand.c1 as usize] += r;
            self.card[hand.c2 as usize] += r;
        }
    }

    /// ここまでに足した相手のうち、hand とカードが重ならないものの和
    /// (hand と同じ 2 枚の相手は 2 回引かれる。呼び出し側で打ち消すこと)
    #[inline]
    fn unblocked(&self, hand: &SortedHand) -> f64 {
        self.total - self.card[hand.c1 as usize] - self.card[hand.c2 as usize]
    }
}

/// 解く対象 (ボード・レンジ・ツリー)。学習中は変化しない。
pub struct Game {
    /// 開始時のボード (3 枚 = フロップ, 4 枚 = ターン, 5 枚 = リバー)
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
    /// [プレイヤー][カード] そのカードを含むハンドの番号
    with_card: [Vec<Vec<u32>>; 2],
    /// [スート a * 4 + スート b][プレイヤー][ハンド] a と b を入れ替えたハンドの番号。
    /// 入れ替えても両者のレンジが変わらないスートの組だけ埋まっている (それ以外は空)
    swap_hands: Vec<[Vec<u32>; 2]>,
    /// 両者のハンドが重ならない組の重みの合計 (期待値の正規化に使う)
    pub norm: f64,
}

fn contains(hand: (Card, Card), card: Card) -> bool {
    hand.0 == card || hand.1 == card
}

/// スート a と b を入れ替えたカード
fn swap_suit(card: Card, a: u8, b: u8) -> Card {
    let suit = card & 3;
    if suit == a {
        card - a + b
    } else if suit == b {
        card - b + a
    } else {
        card
    }
}

impl Game {
    /// use_isomorphism = true なら、スートを入れ替えても同じ状況になるカードの部分木を 1 つにまとめる
    pub fn new(board: &[Card], ranges: [&Range; 2], cfg: &TreeConfig, use_isomorphism: bool) -> Result<Game, String> {
        validate(cfg, board)?;

        let mut hands: [Vec<(Card, Card)>; 2] = [Vec::new(), Vec::new()];
        let mut weights: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        // [プレイヤー][c1 * 52 + c2] -> ハンドの番号
        let mut index: [Vec<u32>; 2] = [vec![NO_HAND; 52 * 52], vec![NO_HAND; 52 * 52]];
        for p in 0..2 {
            for (c1, c2, w) in ranges[p].combos() {
                if board.contains(&c1) || board.contains(&c2) {
                    continue;
                }
                index[p][c1 as usize * 52 + c2 as usize] = hands[p].len() as u32;
                hands[p].push((c1, c2));
                weights[p].push(w);
            }
            if hands[p].is_empty() {
                let name = ["OOP", "IP"][p];
                return Err(format!("{name} のレンジにボードと重ならないハンドがありません"));
            }
        }

        // スート a, b を入れ替えても両者のレンジ (ハンドと重み) が変わらないかを調べる
        let mut range_sym = NO_SYMMETRY;
        let mut swap_hands: Vec<[Vec<u32>; 2]> = vec![[Vec::new(), Vec::new()]; 16];
        for a in 0..4u8 {
            for b in a + 1..4 {
                if !use_isomorphism {
                    continue;
                }
                let swapped = [0, 1].map(|p| {
                    hands[p]
                        .iter()
                        .zip(&weights[p])
                        .map(|(&(c1, c2), &w)| {
                            let (d1, d2) = (swap_suit(c1, a, b), swap_suit(c2, a, b));
                            let i = index[p][d1.min(d2) as usize * 52 + d1.max(d2) as usize];
                            (i != NO_HAND && weights[p][i as usize] == w).then_some(i)
                        })
                        .collect::<Option<Vec<u32>>>()
                });
                if let [Some(oop), Some(ip)] = swapped {
                    range_sym[a as usize][b as usize] = true;
                    range_sym[b as usize][a as usize] = true;
                    swap_hands[(a * 4 + b) as usize] = [oop.clone(), ip.clone()];
                    swap_hands[(b * 4 + a) as usize] = [oop, ip];
                }
            }
        }

        let tree = build_tree(cfg, board, range_sym)?;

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

        let same = [0, 1].map(|p| {
            hands[p].iter().map(|&(c1, c2)| index[1 - p][c1 as usize * 52 + c2 as usize]).collect::<Vec<u32>>()
        });

        let with_card = [0, 1].map(|p| {
            let mut lists = vec![Vec::new(); 52];
            for (i, &(c1, c2)) in hands[p].iter().enumerate() {
                lists[c1 as usize].push(i as u32);
                lists[c2 as usize].push(i as u32);
            }
            lists
        });

        let mut game = Game {
            board: board.to_vec(),
            pot: cfg.pot,
            tree: tree.nodes,
            hands,
            weights,
            sorted,
            same,
            with_card,
            swap_hands,
            norm: 0.0,
        };
        game.norm = game.pair_mass(&game.weights);
        if !(game.norm > 0.0) {
            return Err("両者のレンジで同時に持てるハンドの組がありません".to_string());
        }
        Ok(game)
    }

    pub fn hand_strings(&self, player: usize) -> Vec<String> {
        self.hands[player].iter().map(|&(c1, c2)| hand_to_string(c1, c2)).collect()
    }

    /// 学習用データ (累積リグレットと累積戦略) のバイト数。compress = true なら 16 bit で数える
    pub fn data_bytes(&self, compress: bool) -> u64 {
        let values: u64 = self
            .tree
            .iter()
            .map(|n| match n {
                Node::Action { player, actions, .. } => (actions.len() * self.hands[*player].len()) as u64,
                _ => 0,
            })
            .sum();
        values * 2 * if compress { 2 } else { 4 }
    }

    /// 解くのに必要なメモリの見積もり: 学習用データ + ツリーそのもの
    pub fn memory_bytes(&self, compress: bool) -> u64 {
        self.data_bytes(compress) + self.tree.len() as u64 * NODE_BYTES
    }

    /// スートの対称性でどれだけ減ったか: (ストリート, 実際に計算する数, まとめない場合の数)。
    ///   フロップから: [("turn", ターンカードの枚数, 49), ("river", ターンとリバーのカードの組の数, 49 × 48)]
    ///   ターンから  : [("river", リバーカードの枚数, 48)]
    ///   リバーから  : 空
    pub fn runout_summary(&self) -> Vec<(&'static str, usize, usize)> {
        // ノードは深さ優先の順なので、範囲内で最初に現れるチャンスノードが、いちばん浅いもの
        let first_chance = |from: usize, to: usize| {
            self.tree[from..to].iter().find_map(|n| match n {
                Node::Chance { cards, children, end, .. } => Some((cards.len(), children, *end)),
                _ => None,
            })
        };
        let Some((count, children, end)) = first_chance(0, self.tree.len()) else {
            return Vec::new();
        };
        if self.board.len() == 4 {
            return vec![("river", count, 48)];
        }
        // ターンカードごとに、その下の最初のリバーの分岐を数える (同じターンカードの下ではどこでも同じ枚数)
        let rivers: usize = children
            .iter()
            .enumerate()
            .map(|(i, &child)| {
                let next = children.get(i + 1).copied().unwrap_or(end);
                first_chance(child, next).map_or(0, |(count, ..)| count)
            })
            .sum();
        vec![("turn", count, 49), ("river", rivers, 49 * 48)]
    }

    pub fn num_action_nodes(&self) -> usize {
        self.tree.iter().filter(|n| matches!(n, Node::Action { .. })).count()
    }

    /// 相手の到達確率の合計と、カード別の合計
    fn opp_sums(&self, opp: usize, reach: &[f32]) -> (f64, [f64; 52]) {
        let mut total = 0.0;
        let mut card = [0.0; 52];
        for (&(c1, c2), &r) in self.hands[opp].iter().zip(reach) {
            // 木の深いところでは、その経路を通らないハンド (到達確率 0) が多い
            if r != 0.0 {
                let r = r as f64;
                total += r;
                card[c1 as usize] += r;
                card[c2 as usize] += r;
            }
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
        let mut out = reach.to_vec();
        for &h in &self.with_card[player][card as usize] {
            out[h as usize] = 0.0;
        }
        out
    }

    /// チャンスノード: カードごとの結果を合計する。自分がそのカードを持っている場合は起こりえないので除く。
    /// スート同型でまとめたカード (iso) は、代表カードの結果のハンドを入れ替えて使う。
    fn combine_chance(
        &self,
        traverser: usize,
        cards: &[Card],
        iso: &[IsoCard],
        mut results: Vec<Vec<f32>>,
        prob: f64,
    ) -> Vec<f32> {
        // 配られたカードを含むハンドの欄を 0 にしておく。
        // まとめたカードについては「入れ替え先のハンドが代表カードを含む」ことと同じなので、これで両方除ける
        for (cfv, &card) in results.iter_mut().zip(cards) {
            for &h in &self.with_card[traverser][card as usize] {
                cfv[h as usize] = 0.0;
            }
        }
        let mut out = vec![0f32; self.hands[traverser].len()];
        for cfv in &results {
            for (o, &v) in out.iter_mut().zip(cfv) {
                *o += v;
            }
        }
        for i in iso {
            let cfv = &results[i.rep];
            let swap = &self.swap_hands[(i.suits.0 * 4 + i.suits.1) as usize][traverser];
            for (o, &s) in out.iter_mut().zip(swap) {
                *o += cfv[s as usize];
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

    /// ショーダウン。強さ順に並べた両者のハンドを 2 本のポインタで 1 回だけ走査する。
    ///
    /// ハンド h の値 = (h より弱い相手の和) − (h より強い相手の和)。ただしカードが重なる相手は除く。
    /// 「強い相手の和」=「全体」−「h 以下の相手の和」なので、
    ///     値 = (弱い相手の和) + (h 以下の相手の和) − (全体)
    /// と書ける。それぞれ「到達確率の和 − h の 1 枚目を含む相手の和 − h の 2 枚目を含む相手の和」で、
    /// 重なる相手を除いた和になる (h と同じ 2 枚の相手は 2 回引かれるが、「h 以下」と「全体」で打ち消し合う)。
    /// 相手のハンドを足し込む回数が 1 回で済むので、勝ちと負けを別々に走査するより速い。
    fn eval_showdown(&self, board_id: usize, traverser: usize, reach_opp: &[f32], payoff: f64) -> Vec<f32> {
        let me = &self.sorted[board_id][traverser];
        let opp = &self.sorted[board_id][1 - traverser];
        let mut value = vec![0f64; me.len()];
        let mut acc = ReachSum { total: 0.0, card: [0.0; 52] };

        let (mut i, mut j) = (0, 0);
        while i < me.len() {
            let strength = me[i].strength;
            while j < opp.len() && opp[j].strength < strength {
                acc.add(&opp[j], reach_opp);
                j += 1;
            }
            // 同じ強さの自分のハンドをまとめて処理する: まず「弱い相手の和」
            let start = i;
            while i < me.len() && me[i].strength == strength {
                value[i] = acc.unblocked(&me[i]);
                i += 1;
            }
            // 同じ強さの相手を足してから「自分以下の相手の和」
            while j < opp.len() && opp[j].strength == strength {
                acc.add(&opp[j], reach_opp);
                j += 1;
            }
            for k in start..i {
                value[k] += acc.unblocked(&me[k]);
            }
        }
        for o in &opp[j..] {
            acc.add(o, reach_opp);
        }

        let mut out = vec![0f32; self.hands[traverser].len()];
        for (h, v) in me.iter().zip(&value) {
            out[h.index as usize] = ((v - acc.unblocked(h)) * payoff) as f32;
        }
        out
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
/// 比だけが意味を持つので、圧縮した整数のままでも計算できる。
fn normalize<T: Copy + Into<f32>>(values: &[T], num_actions: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; values.len()];
    let mut sum = vec![0f32; n];
    for (row, src) in out.chunks_exact_mut(n).zip(values.chunks_exact(n)) {
        for ((o, &v), s) in row.iter_mut().zip(src).zip(sum.iter_mut()) {
            let v: f32 = v.into();
            let v = v.max(0.0);
            *o = v;
            *s += v;
        }
    }
    let uniform = 1.0 / num_actions as f32;
    for row in out.chunks_exact_mut(n) {
        for (o, &s) in row.iter_mut().zip(&sum) {
            *o = if s > 0.0 { *o / s } else { uniform };
        }
    }
    out
}

/// Discounted CFR の設定。
///   正のリグレットは t^α / (t^α + 1) 倍、負のリグレットは 1/2 倍 (論文の β = 0)、
///   累積戦略は (s / (s + 1))^γ 倍してから、その反復の値を足す。
/// reset_strategy = true のとき、反復回数が 4 のべき乗になるたびに累積戦略を捨てて作り直す
/// (序盤の質の悪い戦略を平均から完全に外す。s はリセットからの反復数)。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcfrParams {
    pub alpha: f64,
    pub gamma: f64,
    pub reset_strategy: bool,
}

impl DcfrParams {
    /// 論文 (Brown & Sandholm 2019) の推奨値
    pub const PAPER: DcfrParams = DcfrParams { alpha: 1.5, gamma: 2.0, reset_strategy: false };
    /// postflop-solver (b-inary) と同じ設定
    pub const RESET: DcfrParams = DcfrParams { alpha: 1.5, gamma: 3.0, reset_strategy: true };

    /// done = これまでに終えた反復の回数
    fn discount(&self, done: u32) -> Discount {
        let pa = (done as f64).powf(self.alpha);
        // done 以下で最大の 4 のべき乗 (0 なら 0)
        let reset_at = match done {
            0 => 0,
            x if self.reset_strategy => 1u32 << ((31 - x.leading_zeros()) & !1),
            _ => 0,
        };
        let since = (done - reset_at) as f64;
        Discount {
            positive_regret: (pa / (pa + 1.0)) as f32,
            negative_regret: 0.5,
            strategy: (since / (since + 1.0)).powf(self.gamma) as f32,
            seed: done.wrapping_mul(0x9E37_79B9).wrapping_add(0x7F4A_7C15),
        }
    }
}

/// その反復で、過去の累積値に掛ける係数
struct Discount {
    positive_regret: f32,
    negative_regret: f32,
    strategy: f32,
    /// 圧縮時の丸めに使う乱数の種 (反復ごとに変わる)
    seed: u32,
}

const I16_MAX: f32 = i16::MAX as f32;

/// 手番ノードの学習データ [行動 * n + ハンド]。
/// 圧縮時は 16 bit 整数で持ち、ノードごとに 1 つの倍率 (値 = 整数 × scale) を掛けて戻す。
/// メモリは半分になるが、ノード内の最大値の 1/32767 より細かい差は丸められる。
#[derive(Clone)]
enum Store {
    F32(Vec<f32>),
    I16 { data: Vec<i16>, scale: f32 },
}

impl Default for Store {
    fn default() -> Store {
        Store::F32(Vec::new())
    }
}

impl Store {
    fn new(len: usize, compress: bool) -> Store {
        if compress {
            Store::I16 { data: vec![0; len], scale: 0.0 }
        } else {
            Store::F32(vec![0.0; len])
        }
    }

    fn normalized(&self, num_actions: usize, n: usize) -> Vec<f32> {
        match self {
            Store::F32(v) => normalize(v, num_actions, n),
            Store::I16 { data, .. } => normalize(data, num_actions, n),
        }
    }

    /// 全要素を 新しい値 = f(行動, ハンド, 古い値) で置き換える。rounding は圧縮時の丸め方
    fn update<F: Fn(usize, usize, f32) -> f32>(&mut self, n: usize, rounding: Rounding, f: F) {
        match self {
            Store::F32(v) => {
                for (a, row) in v.chunks_exact_mut(n).enumerate() {
                    for (h, x) in row.iter_mut().enumerate() {
                        *x = f(a, h, *x);
                    }
                }
            }
            Store::I16 { data, scale } => {
                let old_scale = *scale;
                let mut values = Vec::with_capacity(data.len());
                for (a, row) in data.chunks_exact(n).enumerate() {
                    values.extend(row.iter().enumerate().map(|(h, &x)| f(a, h, x as f32 * old_scale)));
                }
                // 絶対値の最大がちょうど 32767 になるように倍率を決め直す
                let max = max_abs(&values);
                let encode = if max > 0.0 { I16_MAX / max } else { 0.0 };
                match rounding {
                    Rounding::Nearest => {
                        for (d, &v) in data.iter_mut().zip(&values) {
                            // ±0.5 を足して 0 方向へ切り捨てる = 四捨五入 (範囲外は as が丸め込む)
                            *d = (v * encode + 0.5f32.copysign(v)) as i16;
                        }
                    }
                    Rounding::Stochastic(seed) => {
                        let seed = mix(seed);
                        for (i, (d, &v)) in data.iter_mut().zip(&values).enumerate() {
                            // [0, 1) の乱数。要素ごとには安い計算で済ませ、反復ごとの乱雑さは seed に任せる
                            let x = (i as u32).wrapping_mul(0x9E37_79B1) ^ seed;
                            let u = (x >> 8) as f32 * (1.0 / 16_777_216.0);
                            // floor(y) と端数に分け、端数の確率で 1 つ上に丸める。
                            // ちょうど整数の値 (特に 0) は必ずそのままになる
                            let y = v * encode;
                            let t = y as i32; // 0 方向への切り捨て
                            let floor = t - (y < t as f32) as i32;
                            let frac = y - floor as f32;
                            // 最大の要素は誤差で 32767 をわずかに超えることがあるので、範囲内に収める
                            *d = (floor + (u < frac) as i32).clamp(-(i16::MAX as i32), i16::MAX as i32) as i16;
                        }
                    }
                }
                *scale = max / I16_MAX;
            }
        }
    }
}

/// 圧縮時 (16 bit) の丸め方
#[derive(Clone, Copy)]
enum Rounding {
    /// 最も近い整数に丸める
    Nearest,
    /// 確率的丸め: 平均が元の値になるように、上下どちらかの整数へランダムに丸める (中身は乱数の種)。
    /// 累積戦略は毎反復「少し割り引いて、小さな値を足す」更新なので、四捨五入だと
    /// 目盛りより小さな変化が毎回切り捨てられて値が動かなくなる。確率的丸めなら平均では正しく積み上がる
    Stochastic(u32),
}

/// 32 bit のハッシュ (MurmurHash3 の仕上げ処理)。似た入力でも出力はばらばらになる
fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^ (x >> 16)
}

/// 絶対値の最大。8 本の途中結果に分けて、SIMD で計算できるようにしている
fn max_abs(values: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let mut chunks = values.chunks_exact(8);
    for chunk in &mut chunks {
        for (m, v) in lanes.iter_mut().zip(chunk) {
            let v = v.abs();
            *m = if v > *m { v } else { *m };
        }
    }
    let mut max = 0f32;
    for &v in lanes.iter().chain(chunks.remainder()) {
        max = max.max(v.abs());
    }
    max
}

/// 手番ノード 1 つ分の学習データ (手番ノード以外は空)
#[derive(Clone, Default)]
struct NodeData {
    regrets: Store,
    strategy_sum: Store,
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
            let strategy = own.regrets.normalized(num_actions, n);

            if player == traverser {
                let action_cfv =
                    map_children(parallel, parts, |a, part| cfr(game, part, children[a], traverser, reach_opp, d));
                let mut node_cfv = vec![0f32; n];
                for (a, cfv) in action_cfv.iter().enumerate() {
                    for h in 0..n {
                        node_cfv[h] += strategy[a * n + h] * cfv[h];
                    }
                }
                own.regrets.update(n, Rounding::Nearest, |a, h, r| {
                    let discount = if r > 0.0 { d.positive_regret } else { d.negative_regret };
                    r * discount + action_cfv[a][h] - node_cfv[h]
                });
                node_cfv
            } else {
                // 相手の手番: reach_opp はこのノードの手番プレイヤー自身の到達確率なので、
                // 平均戦略の累積はここで行う
                let rounding = Rounding::Stochastic(d.seed ^ (node as u32).wrapping_mul(0x1656_67B1));
                own.strategy_sum.update(n, rounding, |a, h, sum| sum * d.strategy + reach_opp[h] * strategy[a * n + h]);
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
        Node::Chance { cards, children, iso, end, prob } => {
            let parallel = *end - node >= PARALLEL_THRESHOLD;
            let parts = split_children(&mut data[1..], children, *end);
            let results = map_children(parallel, parts, |i, part| {
                let reach = game.remove_card(1 - traverser, reach_opp, cards[i]);
                cfr(game, part, children[i], traverser, &reach, d)
            });
            game.combine_chance(traverser, cards, iso, results, *prob)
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
    /// スート同型でまとめたカードを通ったあとは、代表カード側の部分木を「スートを入れ替えて」見ている。
    /// perm[プレイヤー][呼び出し側のハンド番号] = 部分木側のハンド番号 (reach は部分木側の番号で持つ)
    perm: [Vec<u32>; 2],
    /// suit_map[呼び出し側のスート] = 部分木側のスート
    suit_map: [u8; 4],
}

pub struct Solver {
    pub game: Game,
    data: Vec<NodeData>,
    pub iterations: u32,
    pub params: DcfrParams,
}

impl Solver {
    /// compress = true なら学習データを 16 bit に圧縮して持つ
    pub fn new(game: Game, compress: bool) -> Solver {
        let data = game
            .tree
            .iter()
            .map(|node| match node {
                Node::Action { player, actions, .. } => {
                    let size = actions.len() * game.hands[*player].len();
                    NodeData { regrets: Store::new(size, compress), strategy_sum: Store::new(size, compress) }
                }
                _ => NodeData::default(),
            })
            .collect();
        Solver { game, data, iterations: 0, params: DcfrParams::PAPER }
    }

    /// CFR を 1 反復 (両プレイヤーを交互に更新)
    pub fn iterate(&mut self) {
        let d = self.params.discount(self.iterations);
        self.iterations += 1;
        for traverser in 0..2 {
            cfr(&self.game, &mut self.data, 0, traverser, &self.game.weights[1 - traverser], &d);
        }
    }

    /// 平均戦略 [行動 * n + ハンド]。これがナッシュ均衡に収束する
    pub fn average_strategy(&self, node: usize) -> Vec<f32> {
        match &self.game.tree[node] {
            Node::Action { player, actions, .. } => {
                self.data[node].strategy_sum.normalized(actions.len(), self.game.hands[*player].len())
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
            Node::Chance { cards, children, iso, end, prob } => {
                // カードを見てから行動を選べるので、最適反応でもカードごとに独立に計算してよい
                let results = map(*end, children.len(), &|i| {
                    let reach = game.remove_card(1 - traverser, reach_opp, cards[i]);
                    self.values(children[i], traverser, &reach, best_response)
                });
                game.combine_chance(traverser, cards, iso, results, *prob)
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
            perm: [0, 1].map(|p| (0..game.hands[p].len() as u32).collect()),
            suit_map: [0, 1, 2, 3],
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
                Node::Chance { cards, children, iso, .. } => {
                    let err = || format!("ここでは次のカードを指定してください (例: 9s)。'{label}' は配れません");
                    let user_card = (0..52u8).find(|&c| key(&card_to_string(c)) == key(label)).ok_or_else(err)?;
                    // 部分木側のカードに直す
                    let card = user_card - (user_card & 3) + w.suit_map[(user_card & 3) as usize];
                    let rep = cards.iter().position(|&c| c == card);
                    let merged = iso.iter().find(|i| i.card == card);
                    if rep.is_none() && merged.is_none() {
                        return Err(err());
                    }
                    for p in 0..2 {
                        w.reach[p] = game.remove_card(p, &w.reach[p], card);
                        alive[p] = game.remove_card(p, &alive[p], card);
                        for (dead, &h) in w.dead[p].iter_mut().zip(&game.hands[p]) {
                            *dead |= contains(h, user_card);
                        }
                    }
                    w.norm = game.pair_mass(&alive);
                    if let Some(i) = rep {
                        w.node = children[i];
                    } else if let Some(i) = merged {
                        // まとめられたカード: 2 つのスートを入れ替えて、代表カードの部分木を見る
                        let (a, b) = i.suits;
                        for p in 0..2 {
                            let swap = &game.swap_hands[(a * 4 + b) as usize][p];
                            let permute = |v: &[f32]| {
                                let mut out = vec![0f32; v.len()];
                                for (&x, &to) in v.iter().zip(swap) {
                                    out[to as usize] = x;
                                }
                                out
                            };
                            w.reach[p] = permute(&w.reach[p]);
                            alive[p] = permute(&alive[p]);
                            for x in w.perm[p].iter_mut() {
                                *x = swap[*x as usize];
                            }
                        }
                        for s in w.suit_map.iter_mut() {
                            *s = if *s == a { b } else if *s == b { a } else { *s };
                        }
                        w.node = children[i.rep];
                    }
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
        let w = self.walk(path)?;
        Ok(match &self.game.tree[w.node] {
            Node::Action { actions, .. } => actions.iter().map(|a| a.label()).collect(),
            Node::Chance { cards, iso, .. } => {
                // 部分木側のカードを、呼び出し側のスートに戻す
                let mut all: Vec<Card> = cards
                    .iter()
                    .copied()
                    .chain(iso.iter().map(|i| i.card))
                    .map(|c| {
                        let suit = w.suit_map.iter().position(|&s| s == c & 3).unwrap() as u8;
                        c - (c & 3) + suit
                    })
                    .collect();
                all.sort();
                all.iter().map(|&c| card_to_string(c)).collect()
            }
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
        // 呼び出し側のハンド番号 -> 部分木側のハンド番号
        let at = |h: usize| w.perm[player][h] as usize;

        let mass = game.unblocked_mass(player, reach_opp);
        let to_ev = |cfv: &[f32]| -> Vec<f64> {
            (0..n)
                .map(|h| {
                    let m = mass[at(h)];
                    if m > 0.0 && !w.dead[player][h] { cfv[at(h)] as f64 / m + half_pot } else { f64::NAN }
                })
                .collect()
        };
        let ev = to_ev(&self.values(w.node, player, reach_opp, false));
        let child_ev: Vec<Vec<f64>> =
            children.iter().map(|&c| to_ev(&self.values(c, player, reach_opp, false))).collect();
        let strategy = self.average_strategy(w.node);
        let weight: Vec<f64> = (0..n).map(|h| w.reach[player][at(h)] as f64 * mass[at(h)] / w.norm).collect();

        Ok(NodeView {
            player,
            actions: actions.iter().map(|a| a.label()).collect(),
            hands: game.hand_strings(player),
            strategy: (0..n).map(|h| (0..actions.len()).map(|a| strategy[a * n + at(h)] as f64).collect()).collect(),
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

    /// どのストリートでも同じサイズを使う設定
    fn config(pot: f64, stack: f64, bets: &[f64], raises: &[f64], max_bets: usize, add_allin: bool) -> TreeConfig {
        let st = street(bets, raises);
        TreeConfig {
            pot,
            stack,
            flop: st.clone(),
            turn: st.clone(),
            river: st,
            max_bets,
            add_allin,
            force_cbet: false,
            no_donk: false,
            max_nodes: usize::MAX,
        }
    }

    fn solver(board: &str, oop: &str, ip: &str, cfg: &TreeConfig) -> Solver {
        solver_with(board, oop, ip, cfg, true, false)
    }

    fn solver_with(board: &str, oop: &str, ip: &str, cfg: &TreeConfig, isomorphism: bool, compress: bool) -> Solver {
        let board = parse_cards(board).unwrap();
        let (oop, ip) = (Range::parse(oop).unwrap(), Range::parse(ip).unwrap());
        Solver::new(Game::new(&board, [&oop, &ip], cfg, isomorphism).unwrap(), compress)
    }

    /// 最初のチャンスノードの (部分木を作ったカードの枚数, まとめたカードの枚数)
    fn chance_sizes(s: &Solver) -> (usize, usize) {
        s.game
            .tree
            .iter()
            .find_map(|n| match n {
                Node::Chance { cards, iso, .. } => Some((cards.len(), iso.len())),
                _ => None,
            })
            .unwrap()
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
            let game = Game::new(&board, [&ranges[0], &ranges[1]], &cfg, true).unwrap();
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
            Node::Chance { cards, children, iso, prob, .. } => {
                let mut count = 0;
                let mut total = 0.0;
                for (&card, &child) in cards.iter().zip(children) {
                    if contains(g.hands[0][hands[0]], card) || contains(g.hands[1][hands[1]], card) {
                        continue;
                    }
                    count += 1;
                    total += prob * scalar_value(s, avg, strength, child, hands);
                }
                for i in iso {
                    if contains(g.hands[0][hands[0]], i.card) || contains(g.hands[1][hands[1]], i.card) {
                        continue;
                    }
                    let swap = &g.swap_hands[(i.suits.0 * 4 + i.suits.1) as usize];
                    let swapped = [swap[0][hands[0]] as usize, swap[1][hands[1]] as usize];
                    count += 1;
                    total += prob * scalar_value(s, avg, strength, children[i.rep], swapped);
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
        assert_eq!(s.game.data_bytes(false), (12 + 24 + 24 + 12) * 2 * 4);
        assert_eq!(s.game.data_bytes(true), (12 + 24 + 24 + 12) * 2 * 2);
        // 全体の見積もりは、ツリーのぶん (手番 4 + フォールド 2 + ショーダウン 3 = 9 ノード) だけ多い
        assert_eq!(s.game.tree.len(), 9);
        assert_eq!(s.game.memory_bytes(true), s.game.data_bytes(true) + 9 * NODE_BYTES);
        assert!(s.game.runout_summary().is_empty());
    }

    #[test]
    fn errors() {
        let cfg = config(100.0, 100.0, &[1.0], &[], 1, false);
        let r = |s| Range::parse(s).unwrap();
        let board = parse_cards("AsAhKd7c2s").unwrap();
        // ボードが 3〜5 枚でない
        assert!(Game::new(&board[..2], [&r("QQ"), &r("JJ")], &cfg, true).is_err());
        // レンジが全部ボードと重なる
        assert!(Game::new(&board, [&r("AsAh"), &r("JJ")], &cfg, true).is_err());
        // 両者が同時に持てる組がない
        assert!(Game::new(&board, [&r("QhQd"), &r("QhQd")], &cfg, true).is_err());
        // 存在しない行動
        let s = solver("Ks7h2d4c9s", "AA", "QQ", &cfg);
        assert!(s.node_view(&path(&["raise 5"])).is_err());
        assert!(s.node_view(&path(&["check", "check"])).is_err());
        assert!(s.node_view(&path(&["check", "check", "check"])).is_err());
    }

    /// スート同型を使って解いた戦略を、同型を使わない木に書き写す。
    /// perm[プレイヤー][full 側のハンド番号] = iso 側のハンド番号 / suit_map[full 側のスート] = iso 側のスート
    fn expand(iso: &Solver, full: &mut Solver, iso_node: usize, full_node: usize, perm: &[Vec<u32>; 2], suit_map: [u8; 4]) {
        let full_tree_node = full.game.tree[full_node].clone();
        match (&iso.game.tree[iso_node], &full_tree_node) {
            (Node::Action { player, actions, children: ic, .. }, Node::Action { children: fc, .. }) => {
                let n = iso.game.hands[*player].len();
                let avg = iso.average_strategy(iso_node);
                let mut v = vec![0f32; avg.len()];
                for a in 0..actions.len() {
                    for h in 0..n {
                        v[a * n + h] = avg[a * n + perm[*player][h] as usize];
                    }
                }
                full.data[full_node].strategy_sum = Store::F32(v);
                assert_eq!(ic.len(), fc.len());
                for (&i, &f) in ic.iter().zip(fc) {
                    expand(iso, full, i, f, perm, suit_map);
                }
            }
            (Node::Chance { cards: icards, children: ic, iso: merged, .. }, Node::Chance { cards: fcards, children: fc, iso: none, .. }) => {
                assert!(none.is_empty());
                assert_eq!(icards.len() + merged.len(), fcards.len());
                for (&fcard, &fchild) in fcards.iter().zip(fc) {
                    let card = fcard - (fcard & 3) + suit_map[(fcard & 3) as usize];
                    if let Some(i) = icards.iter().position(|&c| c == card) {
                        expand(iso, full, ic[i], fchild, perm, suit_map);
                    } else {
                        let m = merged.iter().find(|m| m.card == card).unwrap();
                        let (a, b) = m.suits;
                        let swap = &iso.game.swap_hands[(a * 4 + b) as usize];
                        let new_perm = [0, 1].map(|p| perm[p].iter().map(|&x| swap[p][x as usize]).collect::<Vec<u32>>());
                        let new_map = suit_map.map(|s| if s == a { b } else if s == b { a } else { s });
                        expand(iso, full, ic[m.rep], fchild, &new_perm, new_map);
                    }
                }
            }
            (Node::Fold { .. }, Node::Fold { .. }) | (Node::Showdown { .. }, Node::Showdown { .. }) => {}
            (a, b) => panic!("木の形が違う: {a:?} vs {b:?}"),
        }
    }

    /// スート同型でまとめた木で解いた戦略を、まとめない木に書き写して評価し直すと、
    /// 期待値もエクスプロイタビリティも一致する (= まとめ方が正しい)。
    #[test]
    fn isomorphism_matches_full_tree() {
        let cfg = config(100.0, 200.0, &[0.5], &[1.0], 2, true);
        // (ボード, 部分木を作るリバーカードの枚数)
        let cases = [
            ("Ks7s2h4h", 35), // クラブ = ダイヤ
            ("Ks7s2s4s", 22), // クラブ = ダイヤ = ハート
            ("KsKh7d2c", 36), // ペアボード: スペード = ハート
            ("Ks7h2d4c", 48), // 4 スートとも違う: まとめられない
        ];
        for (board, reps) in cases {
            let mut iso = solver(board, SMALL_OOP, SMALL_IP, &cfg);
            assert_eq!(chance_sizes(&iso), (reps, 48 - reps), "{board}");
            let mut full = solver_with(board, SMALL_OOP, SMALL_IP, &cfg, false, false);
            assert_eq!(chance_sizes(&full), (48, 0));
            assert!(iso.game.data_bytes(false) <= full.game.data_bytes(false));
            if reps < 48 {
                assert!(iso.game.data_bytes(false) < full.game.data_bytes(false) * (reps as u64 + 6) / 48);
            }
            assert_eq!(iso.game.runout_summary(), [("river", reps, 48)]);

            iso.solve(60, 0.0, 10);
            check_against_enumeration(&iso);

            let identity = [0, 1].map(|p| (0..iso.game.hands[p].len() as u32).collect::<Vec<u32>>());
            expand(&iso, &mut full, 0, 0, &identity, [0, 1, 2, 3]);
            let (a, b) = (iso.ev(), full.ev());
            assert!(close(a[0], b[0], 1e-4) && close(a[1], b[1], 1e-4), "{board}: {a:?} vs {b:?}");
            let (a, b) = (iso.exploitability(), full.exploitability());
            assert!((a - b).abs() < 2e-3, "{board}: exploitability {a} vs {b}");

            // 圧縮ありでも同じ。丸めの乱数はハンドごとに違うので、ターンの戦略はスートについて
            // 厳密には対称でなくなるが、まとめた木での評価はまとめない木での評価とほぼ一致する
            let mut packed = solver_with(board, SMALL_OOP, SMALL_IP, &cfg, true, true);
            packed.solve(60, 0.0, 10);
            expand(&packed, &mut full, 0, 0, &identity, [0, 1, 2, 3]);
            let (a, b) = (packed.ev(), full.ev());
            assert!(close(a[0], b[0], 1e-4) && close(a[1], b[1], 1e-4), "{board}: {a:?} vs {b:?}");
            let (a, b) = (packed.exploitability(), full.exploitability());
            assert!((a - b).abs() < 2e-3, "{board}: exploitability {a} vs {b}");

            // まとめないで最初から解いても、同じ反復回数でほぼ同じ値になる
            let mut scratch = solver_with(board, SMALL_OOP, SMALL_IP, &cfg, false, false);
            scratch.solve(60, 0.0, 10);
            let (a, b) = (iso.ev()[0], scratch.ev()[0]);
            assert!((a - b).abs() < 0.05, "{board}: ev {a} vs {b}");
            let (a, b) = (iso.exploitability(), scratch.exploitability());
            assert!((a - b).abs() < 0.05, "{board}: exploitability {a} vs {b}");
        }
    }

    /// レンジがスートについて対称でないときは、そのスートをまとめない
    #[test]
    fn isomorphism_requires_symmetric_ranges() {
        let cfg = config(100.0, 200.0, &[0.5], &[], 1, false);
        // ダイヤの AK だけ重みが違う: クラブとダイヤを区別する必要がある
        let s = solver("Ks7s2h4h", "QQ-99,AKs,AdQd:0.5", SMALL_IP, &cfg);
        assert_eq!(chance_sizes(&s), (48, 0));
        let s = solver("Ks7s2h4h", SMALL_OOP, "AA-TT,AcJc", &cfg);
        assert_eq!(chance_sizes(&s), (48, 0));
        // モノトーンで、クラブだけ特別: ダイヤとハートはまとめられる
        let s = solver("Ks7s2s4s", "QQ-99,AKs,AcQc:0.5", SMALL_IP, &cfg);
        assert_eq!(chance_sizes(&s), (48 - 13, 13));
    }

    /// まとめられたカード (例: 9d) を経路に指定すると、代表カード (9c) の結果のスートを入れ替えたものが返る
    #[test]
    fn isomorphic_card_in_path() {
        let cfg = config(100.0, 200.0, &[0.5], &[1.0], 2, true);
        let mut s = solver("Ks7s2h4h", SMALL_OOP, SMALL_IP, &cfg);
        s.solve(100, 0.0, 10);
        let cards = s.children(&path(&["check", "check"])).unwrap();
        assert_eq!(cards.len(), 48);
        assert!(cards.contains(&"9c".to_string()) && cards.contains(&"9d".to_string()));

        let swap_cd = |hand: &str| -> String {
            let swapped: String = hand.chars().map(|c| match c { 'c' => 'd', 'd' => 'c', x => x }).collect();
            // 強いカードを先にする表示順に直す
            let (a, b) = (parse_cards(&swapped[..2]).unwrap()[0], parse_cards(&swapped[2..]).unwrap()[0]);
            hand_to_string(a, b)
        };
        for tail in [vec![], vec!["check"], vec!["bet 50"], vec!["check", "bet 50"]] {
            let mut pc = vec!["check", "check", "9c"];
            let mut pd = vec!["check", "check", "9d"];
            pc.extend(&tail);
            pd.extend(&tail);
            let (c, d) = (s.node_view(&path(&pc)).unwrap(), s.node_view(&path(&pd)).unwrap());
            assert_eq!(c.actions, d.actions);
            assert!(close(c.reach_prob, d.reach_prob, 1e-4), "{} vs {}", c.reach_prob, d.reach_prob);
            let mut compared = 0;
            for (i, hand) in c.hands.iter().enumerate() {
                let j = d.hands.iter().position(|h| *h == swap_cd(hand)).unwrap();
                assert!(close(c.weight[i], d.weight[j], 1e-4), "{hand}: weight {} vs {}", c.weight[i], d.weight[j]);
                assert_eq!(c.ev[i].is_nan(), d.ev[j].is_nan(), "{hand}");
                if hand.contains("9c") {
                    assert!(c.ev[i].is_nan() && c.weight[i] == 0.0);
                    continue;
                }
                assert!(close(c.ev[i], d.ev[j], 1e-4), "{hand}: ev {} vs {}", c.ev[i], d.ev[j]);
                for a in 0..c.actions.len() {
                    assert!((c.strategy[i][a] - d.strategy[j][a]).abs() < 1e-5, "{hand}");
                }
                compared += 1;
            }
            assert!(compared > 50);
            // 9d を含むハンドは 9d のリバーでは持てない
            assert!(d.hands.iter().zip(&d.weight).all(|(h, &w)| !h.contains("9d") || w == 0.0));
        }
        // スペードやハートのカードはまとめられていないので、そのまま見られる
        assert!(s.node_view(&path(&["check", "check", "9s"])).is_ok());
        assert!(s.node_view(&path(&["check", "check", "Ks"])).is_err());
    }

    // ---- フロップから ----

    const TINY_OOP: &str = "KK,QQ,AJs,76s";
    const TINY_IP: &str = "AA,JJ,KQs,98s";

    /// どのストリートも「チェック or ハーフポット 1 回」だけの小さな木
    fn tiny_config() -> TreeConfig {
        config(60.0, 150.0, &[0.5], &[], 1, false)
    }

    /// フロップから: ベクトル化した期待値が、ハンドの組 × ターン × リバーの素朴な列挙と一致する
    /// (2 トーンのフロップでは、ターンとリバーの両方でスートをまとめた木をたどる)
    #[test]
    fn flop_values_match_pair_enumeration() {
        for (board, summary) in [("Ks7s2h", [("turn", 36, 49), ("river", 23 * 35 + 13 * 48, 49 * 48)]),
                                 ("Ks7h2d", [("turn", 49, 49), ("river", 49 * 48, 49 * 48)])] {
            let mut s = solver(board, TINY_OOP, TINY_IP, &tiny_config());
            assert_eq!(s.game.runout_summary(), summary, "{board}");
            s.solve(8, 0.0, 10);
            check_against_enumeration(&s);
        }
    }

    /// force_cbet / no_donk で選択肢を外した木でも、ベクトル化した期待値が素朴な列挙と一致する
    #[test]
    fn forced_flop_values_match_pair_enumeration() {
        for (force_cbet, no_donk) in [(true, false), (false, true), (true, true)] {
            let mut cfg = tiny_config();
            (cfg.force_cbet, cfg.no_donk) = (force_cbet, no_donk);
            let mut s = solver("Ks7s2h", TINY_OOP, TINY_IP, &cfg);
            s.solve(8, 0.0, 10);
            check_against_enumeration(&s);
        }
    }

    /// 選択肢を外された側は得をしない: IP に CB を強制すると OOP の期待値は下がらず、
    /// OOP のドンクを禁止すると OOP の期待値は上がらない
    #[test]
    fn forced_flop_options_never_help_the_restricted_player() {
        let solve = |force_cbet: bool, no_donk: bool| {
            let mut cfg = tiny_config();
            (cfg.force_cbet, cfg.no_donk) = (force_cbet, no_donk);
            let mut s = solver("Ks7s2h", TINY_OOP, TINY_IP, &cfg);
            let e = s.solve(2000, 0.03, 20);
            assert!(e <= 0.03, "exploitability {e} (force_cbet {force_cbet}, no_donk {no_donk})");
            s
        };
        let base = solve(false, false);
        let forced = solve(true, false);
        let no_donk = solve(false, true);
        let both = solve(true, true);
        // 均衡の値の誤差は、エクスプロイタビリティ (両者の平均) の 2 倍まで
        let tol = 4.0 * 0.03;
        let oop = |s: &Solver| s.ev()[0];
        assert!(oop(&forced) >= oop(&base) - tol, "{} vs {}", oop(&forced), oop(&base));
        assert!(oop(&no_donk) <= oop(&base) + tol, "{} vs {}", oop(&no_donk), oop(&base));
        assert!(oop(&both) >= oop(&no_donk) - tol && oop(&both) <= oop(&forced) + tol);

        // チェックされた IP の選択肢はベットだけで、全ハンドが 100% ベットする
        assert_eq!(both.children(&[]).unwrap(), ["check"]);
        let ip = both.node_view(&path(&["check"])).unwrap();
        assert_eq!((ip.player, &ip.actions), (1, &vec!["bet 30".to_string()]));
        assert!(ip.strategy.iter().all(|s| s.len() == 1 && (s[0] - 1.0).abs() < 1e-6));
        assert!(close(ip.reach_prob, 1.0, 1e-6));
        // OOP はそのベットに応じる
        let facing = both.node_view(&path(&["check", "bet 30"])).unwrap();
        assert_eq!((facing.player, &facing.actions), (0, &vec!["fold".to_string(), "call".to_string()]));
        // ドンクを受けたとき (force_cbet だけの木) は、IP は今までどおり
        assert_eq!(forced.children(&[]).unwrap(), ["check", "bet 30"]);
        assert_eq!(forced.children(&path(&["bet 30"])).unwrap(), ["fold", "call"]);
    }

    /// フロップでベットできない設定にすると、フロップの値は「49 通りのターンを別々に解いた値」の平均になるはず
    #[test]
    fn flop_without_betting_equals_average_of_turn_solves() {
        let mut cfg = tiny_config();
        cfg.flop = street(&[], &[]);
        let mut flop = solver("Ks7h2d", TINY_OOP, TINY_IP, &cfg);
        assert_eq!(flop.children(&[]).unwrap(), ["check"]);
        let e = flop.solve(2000, 0.02, 50);
        assert!(e <= 0.02, "flop exploitability {e}");

        let cards = flop.children(&path(&["check", "check"])).unwrap();
        assert_eq!(cards.len(), 49);
        let (mut total, mut weight) = (0.0, 0.0);
        for card in cards {
            let mut turn = solver(&format!("Ks7h2d{card}"), TINY_OOP, TINY_IP, &cfg);
            let e = turn.solve(2000, 0.02, 50);
            assert!(e <= 0.02, "turn {card} exploitability {e}");
            total += turn.game.norm * turn.ev()[0];
            weight += turn.game.norm;
        }
        // どのハンドの組も、ちょうど 45 枚のターンカードと両立する
        assert!(close(weight, 45.0 * flop.game.norm, 1e-9));
        let expected = total / weight;
        let actual = flop.ev()[0];
        assert!((actual - expected).abs() < 0.04, "flop {actual} vs turns {expected}");
    }

    fn assert_views_match(a: &NodeView, b: &NodeView, what: &str) {
        assert_eq!((a.player, &a.actions, &a.hands), (b.player, &b.actions, &b.hands), "{what}");
        assert!(close(a.reach_prob, b.reach_prob, 1e-4), "{what}: reach {} vs {}", a.reach_prob, b.reach_prob);
        for h in 0..a.hands.len() {
            let hand = &a.hands[h];
            assert!(close(a.weight[h], b.weight[h], 1e-4), "{what} {hand}: weight {} vs {}", a.weight[h], b.weight[h]);
            assert_eq!(a.ev[h].is_nan(), b.ev[h].is_nan(), "{what} {hand}");
            if !a.ev[h].is_nan() {
                assert!(close(a.ev[h], b.ev[h], 1e-3), "{what} {hand}: ev {} vs {}", a.ev[h], b.ev[h]);
            }
            for x in 0..a.actions.len() {
                assert!((a.strategy[h][x] - b.strategy[h][x]).abs() < 1e-6, "{what} {hand}");
            }
        }
    }

    /// フロップから: ターンとリバーの 2 段でスートをまとめた木で解いた戦略を、まとめない木に書き写して
    /// 評価し直すと、期待値もエクスプロイタビリティも、経路ごとの表示も一致する
    #[test]
    fn flop_isomorphism_matches_full_tree() {
        let cfg = tiny_config();
        let (oop, ip) = ("QQ-TT,AKs,AQs,87s,AKo", "AA-JJ,KQs,98s,AQo");
        // (ボード, ターンカードの枚数, ターンとリバーの組の数, 調べる経路)
        let cases: [(&str, usize, usize, &[&[&str]]); 2] = [
            // モノトーン: クラブ・ダイヤ・ハートが同じ。ターンにハートが出たあとのリバーのクラブは、2 回入れ替えた先を見る
            ("Ks7s2s", 23, 10 * 22 + 13 * 35, &[
                &["check", "check", "9h"],
                &["check", "check", "9h", "check", "check", "5c"],
                &["check", "check", "9h", "check", "check", "5d", "check"],
                &["bet 30", "call", "9d", "bet 60", "call", "9h"],
                &["check", "check", "As", "check", "check", "5h", "check"],
            ]),
            // 2 トーン: クラブとダイヤが同じ。ターンにクラブかダイヤが出ると、リバーはもうまとめられない
            ("Ks7s2h", 36, 23 * 35 + 13 * 48, &[
                &["check", "check", "9d", "check"],
                &["check", "check", "9d", "check", "check", "5c"],
                &["check", "check", "9h", "check", "check", "5d", "check"],
            ]),
        ];
        for (board, turns, rivers, paths) in cases {
            let mut full = solver_with(board, oop, ip, &cfg, false, false);
            assert_eq!(full.game.runout_summary(), [("turn", 49, 49), ("river", 49 * 48, 49 * 48)]);
            let identity = [0, 1].map(|p| (0..full.game.hands[p].len() as u32).collect::<Vec<u32>>());
            for compress in [false, true] {
                let mut iso = solver_with(board, oop, ip, &cfg, true, compress);
                assert_eq!(iso.game.runout_summary(), [("turn", turns, 49), ("river", rivers, 49 * 48)], "{board}");
                iso.solve(20, 0.0, 10);
                expand(&iso, &mut full, 0, 0, &identity, [0, 1, 2, 3]);
                let (a, b) = (iso.ev(), full.ev());
                assert!(close(a[0], b[0], 1e-4) && close(a[1], b[1], 1e-4), "{board}: {a:?} vs {b:?}");
                let (a, b) = (iso.exploitability(), full.exploitability());
                assert!((a - b).abs() < 2e-3, "{board}: exploitability {a} vs {b}");
                for labels in paths {
                    let p = path(labels);
                    assert_eq!(iso.children(&p).unwrap(), full.children(&p).unwrap(), "{board} {labels:?}");
                    let what = format!("{board} {labels:?}");
                    assert_views_match(&iso.node_view(&p).unwrap(), &full.node_view(&p).unwrap(), &what);
                }
            }
        }
    }

    /// フロップから解いても、エクスプロイタビリティが 0 に向かって減る。並列に計算しても結果は毎回同じ
    #[test]
    fn flop_exploitability_converges() {
        let cfg = config(100.0, 200.0, &[0.5], &[1.0], 2, true);
        let mut s = solver("Qs7s2s", SMALL_OOP, SMALL_IP, &cfg);
        let start = s.exploitability();
        s.solve(10, 0.0, 10);
        let mid = s.exploitability();
        let mut again = solver("Qs7s2s", SMALL_OOP, SMALL_IP, &cfg);
        again.solve(10, 0.0, 10);
        assert_eq!(again.exploitability(), mid);
        s.solve(50, 0.0, 10);
        let end = s.exploitability();
        assert!(mid < start && end < mid, "{start} -> {mid} -> {end}");
        assert!(end >= -1e-3 && end < 1.0, "60 反復でポットの 1% 未満: {end}");

        // 経路にターンとリバーのカードを含めて見る
        assert_eq!(s.node_kind(&path(&["check", "check"])).unwrap(), "chance");
        assert_eq!(s.children(&path(&["check", "check"])).unwrap().len(), 49);
        assert_eq!(s.children(&path(&["check", "check", "9h", "check", "check"])).unwrap().len(), 48);
        let root = s.node_view(&[]).unwrap();
        let ev: f64 = root.weight.iter().zip(&root.ev).map(|(w, e)| w * e).sum();
        assert!(close(ev, s.ev()[0], 1e-4), "{ev} vs {:?}", s.ev());
        let river = s.node_view(&path(&["check", "check", "9h", "check", "check", "Ad"])).unwrap();
        for (h, hand) in river.hands.iter().enumerate() {
            let dead = hand.contains("9h") || hand.contains("Ad");
            assert_eq!(river.ev[h].is_nan(), dead, "{hand}");
            assert!(!dead || river.weight[h] == 0.0, "{hand}");
        }
        assert!(river.reach_prob > 0.0 && river.reach_prob <= 1.0);
    }

    /// 16 bit に圧縮しても、理論解のあるゲームで同じ答えに収束する
    #[test]
    fn compressed_toy_game_matches_theory() {
        let cfg = config(100.0, 300.0, &[1.0], &[], 1, false);
        let mut s = solver_with("2c3d7h8sTc", "AA,QQ", "KK", &cfg, true, true);
        let e = s.solve(3000, 0.0, 100);
        assert!(e < 0.05, "exploitability {e}");
        let root = s.node_view(&[]).unwrap();
        for (hand, strat) in root.hands.iter().zip(&root.strategy) {
            let expected = if hand.starts_with('A') { 1.0 } else { 0.5 };
            assert!((strat[1] - expected).abs() < 0.02, "{hand}: bet {}", strat[1]);
        }
        let ev = s.ev();
        assert!((ev[0] - 75.0).abs() < 0.1 && (ev[1] - 25.0).abs() < 0.1, "{ev:?}");
    }

    /// 圧縮ありでも、圧縮なしとほぼ同じ速さで収束する (メモリは半分)
    #[test]
    fn compressed_turn_converges() {
        let cfg = config(100.0, 200.0, &[0.5, 1.0], &[1.0], 3, true);
        let mut plain = solver("Qs Jh 6d 3c", WIDE_OOP, WIDE_IP, &cfg);
        let mut packed = solver_with("Qs Jh 6d 3c", WIDE_OOP, WIDE_IP, &cfg, true, true);
        assert_eq!(packed.game.data_bytes(true) * 2, plain.game.data_bytes(false));
        let (a, b) = (plain.solve(300, 0.0, 10), packed.solve(300, 0.0, 10));
        assert!(b < 0.3, "compressed: {b}");
        assert!(b < a * 1.5 + 0.02, "compressed {b} vs plain {a}");
        assert!((plain.ev()[0] - packed.ev()[0]).abs() < 0.1);
    }

    /// 16 bit への丸め。四捨五入は誤差が目盛りの半分以下。
    /// 確率的丸めは誤差が目盛り 1 つ未満で、平均すると元の値に一致し、0 は必ず 0 のまま
    #[test]
    fn store_rounding() {
        let n = 4;
        let values = [1000.0f32, -250.3, 0.0, 0.0101, 3.3, -0.004, 999.9999, 12.5];
        let mut s = Store::new(8, true);
        s.update(n, Rounding::Nearest, |a, h, _| values[a * n + h]);
        let Store::I16 { data, scale } = &s else { panic!() };
        assert_eq!(data[0], i16::MAX);
        for (&d, v) in data.iter().zip(values) {
            assert!((d as f32 * scale - v).abs() <= scale * 0.5001, "{d} {v}");
        }

        let positive = values.map(f32::abs);
        let rounds = 20000;
        let mut mean = [0f64; 8];
        for seed in 0..rounds {
            let mut s = Store::new(8, true);
            s.update(n, Rounding::Stochastic(seed), |a, h, _| positive[a * n + h]);
            let Store::I16 { data, scale } = &s else { panic!() };
            assert!(data[0] >= i16::MAX - 1 && data[2] == 0, "{data:?}");
            for ((m, &d), v) in mean.iter_mut().zip(data).zip(positive) {
                assert!((d as f32 * scale - v).abs() < scale * 1.0001, "{d} {v}");
                *m += (d as f32 * scale) as f64 / rounds as f64;
            }
        }
        // 目盛りは 1000 / 32767 = 0.03。平均の標準偏差は最大でも 0.015 / sqrt(20000) = 0.0001
        for (m, v) in mean.iter().zip(positive) {
            assert!((m - v as f64).abs() < 6e-4, "mean {m} vs {v}");
        }
    }

    #[test]
    fn discount_schedule() {
        let d = DcfrParams::PAPER.discount(0);
        assert_eq!((d.positive_regret, d.negative_regret, d.strategy), (0.0, 0.5, 0.0));
        assert_ne!(DcfrParams::PAPER.discount(1).seed, DcfrParams::PAPER.discount(2).seed);
        let d = DcfrParams::PAPER.discount(4);
        assert!((d.positive_regret - 8.0 / 9.0).abs() < 1e-6 && (d.strategy - 0.64).abs() < 1e-6);
        // リセットあり: 4 のべき乗の反復を終えた直後は、累積戦略を捨てる
        for done in [1, 4, 16, 64, 256, 1024] {
            assert_eq!(DcfrParams::RESET.discount(done).strategy, 0.0, "{done}");
        }
        let d = DcfrParams::RESET.discount(6); // 4 でリセットしてから 2 反復
        assert!((d.strategy - (2.0f32 / 3.0).powi(3)).abs() < 1e-6);
        let d = DcfrParams::RESET.discount(255); // 64 でリセットしてから 191 反復
        assert!((d.strategy - (191.0f32 / 192.0).powi(3)).abs() < 1e-6);
        assert_eq!(DcfrParams::RESET.discount(255).positive_regret, DcfrParams::PAPER.discount(255).positive_regret);
    }
}
