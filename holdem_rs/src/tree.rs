//! ベッティングツリー (フロップ・ターン・リバーのどこからでも始められる)。
//!
//! プレイヤー 0 = OOP (先に行動), 1 = IP。
//! 利得はゼロサムに直してある: 開始時のポット P は両者が半分ずつ出したものとみなし、
//! 「勝者の利得 = P/2 + 敗者が開始後に出した額」「敗者の利得 = その符号反転」とする。
//!
//! ノードは深さ優先の順に並ぶ (あるノードの部分木は連続した番号の範囲になる)。
//! チャンスノードの子を並列に処理するとき、この性質でデータを安全に分割できる。

use crate::cards::Card;
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Fold,
    Check,
    Call,
    /// ベット額
    Bet(f64),
    /// レイズ後の合計額 (そのストリートで出した額の合計, raise to)
    Raise(f64),
    /// オールイン後の合計額 (そのストリートで出した額の合計)
    AllIn(f64),
}

fn fmt_amount(x: f64) -> String {
    if (x - x.round()).abs() < 1e-9 {
        format!("{}", x.round() as i64)
    } else {
        format!("{x:.2}")
    }
}

impl Action {
    pub fn label(&self) -> String {
        match self {
            Action::Fold => "fold".to_string(),
            Action::Check => "check".to_string(),
            Action::Call => "call".to_string(),
            Action::Bet(x) => format!("bet {}", fmt_amount(*x)),
            Action::Raise(x) => format!("raise {}", fmt_amount(*x)),
            Action::AllIn(x) => format!("allin {}", fmt_amount(*x)),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Node {
    /// 手番。end は部分木の終わり (最後のノード番号 + 1)
    Action { player: usize, actions: Vec<Action>, children: Vec<usize>, end: usize },
    /// 次のカードが配られる。children[i] は cards[i] が出たときの続き。
    /// スートを入れ替えると cards のどれかと同じ状況になるカードは iso に入れ、部分木を作らない。
    /// prob は 1 枚あたりの確率 (両者の手札 4 枚を除いた残りから一様)
    Chance { cards: Vec<Card>, children: Vec<usize>, iso: Vec<IsoCard>, end: usize, prob: f64 },
    /// folder が降りた。相手の利得は +payoff
    Fold { folder: usize, payoff: f64 },
    /// ショーダウン。勝者の利得は +payoff、引き分けは 0。board_id は Tree::boards の番号
    Showdown { payoff: f64, board_id: usize },
}

/// 代表カードとスートを入れ替えただけの関係にあるカード (スート同型)。
/// このカードが出たときの結果は、代表カードの結果のハンドを入れ替えたものになる。
#[derive(Clone, Debug)]
pub struct IsoCard {
    pub card: Card,
    /// 代表カードの、Chance::cards 内での位置
    pub rep: usize,
    /// 入れ替える 2 つのスート (代表のスート, このカードのスート)
    pub suits: (u8, u8),
}

/// 1 つのストリートのベットサイズ
#[derive(Clone, Debug, Default)]
pub struct StreetConfig {
    /// ベットサイズ (ポットに対する割合)。[OOP, IP]
    pub bet_sizes: [Vec<f64>; 2],
    /// レイズサイズ (コール後のポットに対する割合)。[OOP, IP]
    pub raise_sizes: [Vec<f64>; 2],
}

#[derive(Clone, Debug)]
pub struct TreeConfig {
    /// 開始時のポット
    pub pot: f64,
    /// 開始時の有効スタック (両者共通)
    pub stack: f64,
    pub flop: StreetConfig,
    pub turn: StreetConfig,
    pub river: StreetConfig,
    /// 1 ストリートあたりのベット + レイズの回数の上限 (3 なら bet, raise, re-raise まで)
    pub max_bets: usize,
    /// ベット/レイズの選択肢に常にオールインを加える
    pub add_allin: bool,
    /// フロップで OOP にチェックされた IP は、必ずベットする (チェックを選択肢から外す)。
    /// IP のレンジ全体で CB を打つ簡易化戦略を調べるためのもの。フロップから解くときだけ使える
    pub force_cbet: bool,
    /// OOP はフロップで自分からベットしない (ドンクベットを選択肢から外す。チェックレイズはできる)。
    /// フロップから解くときだけ使える
    pub no_donk: bool,
    /// ノード数がこれを超えるツリーは作らずにエラーにする (メモリを使い切る前に止めるため)
    pub max_nodes: usize,
}

pub struct Tree {
    /// 根はインデックス 0
    pub nodes: Vec<Node>,
    /// ショーダウンで使う最終ボード (5 枚) の一覧
    pub boards: Vec<Vec<Card>>,
}

const EPS: f64 = 1e-9;

/// ストリート開始時の状況
#[derive(Clone, Copy)]
struct Street {
    pot: f64,
    stack: f64,
    /// このストリートより前に各プレイヤーが出した額
    invested: f64,
}

struct Builder<'a> {
    cfg: &'a TreeConfig,
    nodes: Vec<Node>,
    board: Vec<Card>,
    boards: Vec<Vec<Card>>,
    board_ids: HashMap<u64, usize>,
    /// sym[a][b]: ここまでの間ずっと、スート a と b を入れ替えても状況が変わらなかった
    /// (両者のレンジが変わらず、カードが配られたどの時点のボードでも 2 つのスートのランクが同じ)。
    /// 途中で一度でも区別がついたスートは、あとでボード上のランクがそろっても、もうまとめられない
    /// (それまでの戦略がスートによって違っているので、到達確率が対称でなくなっている)
    sym: [[bool; 4]; 4],
    /// ノード数が上限を超えたので、作るのをやめた
    too_big: bool,
}

impl Builder<'_> {
    /// 上限を超えていたら true (呼び出し側は、これ以上部分木を作らずに戻る)
    fn over_limit(&mut self) -> bool {
        self.too_big |= self.nodes.len() > self.cfg.max_nodes;
        self.too_big
    }

    fn push(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn sizes(&self) -> &StreetConfig {
        match self.board.len() {
            3 => &self.cfg.flop,
            4 => &self.cfg.turn,
            _ => &self.cfg.river,
        }
    }

    fn board_id(&mut self) -> usize {
        let mask = self.board.iter().fold(0u64, |m, &c| m | 1 << c);
        if let Some(&id) = self.board_ids.get(&mask) {
            return id;
        }
        self.boards.push(self.board.clone());
        self.board_ids.insert(mask, self.boards.len() - 1);
        self.boards.len() - 1
    }

    /// 今のボードでも区別がつかないスートの組だけを残した sym
    fn narrowed_sym(&self) -> [[bool; 4]; 4] {
        let mut ranks = [0u16; 4];
        for &c in &self.board {
            ranks[(c & 3) as usize] |= 1 << (c >> 2);
        }
        let mut sym = self.sym;
        for s in 0..4 {
            for t in 0..4 {
                sym[s][t] &= ranks[s] == ranks[t];
            }
        }
        sym
    }

    /// 候補額を「スタックで頭打ち・昇順・重複なし」に整える
    fn clean_sizes(&self, mut sizes: Vec<f64>, min: f64, stack: f64) -> Vec<f64> {
        for s in sizes.iter_mut() {
            *s = s.max(min).min(stack);
        }
        if self.cfg.add_allin {
            sizes.push(stack);
        }
        sizes.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sizes.dedup_by(|a, b| (*a - *b).abs() < EPS);
        sizes
    }

    /// ストリートの最初 (OOP の手番) から作る
    fn build_street(&mut self, invested: f64) -> usize {
        let st = Street { pot: self.cfg.pot + 2.0 * invested, stack: self.cfg.stack - invested, invested };
        self.build_action(st, 0, [0.0, 0.0], 0, 0.0)
    }

    /// ストリートのベッティングが終わった (両者が invested ずつ出した状態)。
    /// リバーならショーダウン、そうでなければ次のカードを配る。
    fn end_street(&mut self, invested: f64) -> usize {
        if self.board.len() == 5 {
            let board_id = self.board_id();
            return self.push(Node::Showdown { payoff: self.cfg.pot / 2.0 + invested, board_id });
        }
        let idx = self.push(Node::Fold { folder: 0, payoff: 0.0 }); // 仮置き
        if self.over_limit() {
            return idx;
        }
        // 区別がつかないスート同士は、番号の小さい方を代表にする
        let sym = self.narrowed_sym();
        let suit_rep = [0, 1, 2, 3].map(|s| (0..s).find(|&t| sym[s][t]).unwrap_or(s) as u8);
        let mut cards: Vec<Card> = Vec::new();
        let mut iso: Vec<IsoCard> = Vec::new();
        for card in (0..52u8).filter(|c| !self.board.contains(c)) {
            let suit = card & 3;
            let rep_suit = suit_rep[suit as usize];
            if rep_suit == suit {
                cards.push(card);
            } else {
                // 代表カードは同じランクでスートが小さいので、すでに cards に入っている
                let rep = cards.iter().position(|&c| c == card - suit + rep_suit).unwrap();
                iso.push(IsoCard { card, rep, suits: (rep_suit, suit) });
            }
        }
        let prob = 1.0 / (52 - self.board.len() - 4) as f64;
        let all_in = self.cfg.stack - invested <= EPS;
        let mut children = Vec::with_capacity(cards.len());
        let outer_sym = std::mem::replace(&mut self.sym, sym);
        for &card in &cards {
            self.board.push(card);
            // オールイン済みなら、もうベッティングはない
            children.push(if all_in { self.end_street(invested) } else { self.build_street(invested) });
            self.board.pop();
        }
        self.sym = outer_sym;
        self.nodes[idx] = Node::Chance { cards, children, iso, end: self.nodes.len(), prob };
        idx
    }

    /// commit: 各プレイヤーがこのストリートで出した額 / last_raise: 直前のベット・レイズの上乗せ額
    fn build_action(&mut self, st: Street, player: usize, commit: [f64; 2], num_bets: usize, last_raise: f64) -> usize {
        let cfg = self.cfg;
        let opp = 1 - player;
        let half_pot = cfg.pot / 2.0;
        let idx = self.push(Node::Fold { folder: 0, payoff: 0.0 }); // 仮置き
        if self.over_limit() {
            return idx;
        }
        let mut actions = Vec::new();
        let mut children = Vec::new();

        if commit[opp] > commit[player] + EPS {
            // ベット/レイズを受けている
            actions.push(Action::Fold);
            children.push(self.push(Node::Fold { folder: player, payoff: half_pot + st.invested + commit[player] }));
            actions.push(Action::Call);
            children.push(self.end_street(st.invested + commit[opp]));

            if num_bets < cfg.max_bets && commit[opp] < st.stack - EPS {
                let pot_after_call = st.pot + 2.0 * commit[opp];
                let candidates =
                    self.sizes().raise_sizes[player].iter().map(|f| commit[opp] + f * pot_after_call).collect();
                // ミニマムレイズ: 直前の上乗せ額以上
                for to in self.clean_sizes(candidates, commit[opp] + last_raise, st.stack) {
                    let mut next = commit;
                    next[player] = to;
                    actions.push(if to >= st.stack - EPS { Action::AllIn(to) } else { Action::Raise(to) });
                    children.push(self.build_action(st, opp, next, num_bets + 1, to - commit[opp]));
                }
            }
        } else {
            let flop = self.board.len() == 3;
            let no_donk = cfg.no_donk && flop && player == 0;
            let bets = if cfg.max_bets > 0 && st.stack > EPS && !no_donk {
                let candidates = self.sizes().bet_sizes[player].iter().map(|f| f * st.pot).collect();
                self.clean_sizes(candidates, 0.0, st.stack)
            } else {
                Vec::new()
            };
            // force_cbet: フロップでチェックされた IP はチェックできない (ベットの選択肢がある限り)
            let force_bet = cfg.force_cbet && flop && player == 1 && !bets.is_empty();
            if !force_bet {
                actions.push(Action::Check);
                if player == 0 {
                    children.push(self.build_action(st, 1, commit, num_bets, 0.0));
                } else {
                    children.push(self.end_street(st.invested));
                }
            }
            for amount in bets {
                let mut next = commit;
                next[player] = amount;
                actions.push(if amount >= st.stack - EPS { Action::AllIn(amount) } else { Action::Bet(amount) });
                children.push(self.build_action(st, opp, next, 1, amount));
            }
        }
        self.nodes[idx] = Node::Action { player, actions, children, end: self.nodes.len() };
        idx
    }
}

/// ボードと設定の誤りを調べる
pub fn validate(cfg: &TreeConfig, board: &[Card]) -> Result<(), String> {
    if !(3..=5).contains(&board.len()) {
        return Err(format!(
            "ボードは 3 枚 (フロップ)・4 枚 (ターン)・5 枚 (リバー) のどれかで指定してください ({} 枚でした)",
            board.len()
        ));
    }
    for (i, c) in board.iter().enumerate() {
        if *c >= 52 || board[..i].contains(c) {
            return Err("ボードのカードが不正です".to_string());
        }
    }
    if !(cfg.pot > 0.0) {
        return Err("ポットは正の値にしてください".to_string());
    }
    if !(cfg.stack >= 0.0) {
        return Err("スタックは 0 以上にしてください".to_string());
    }
    for st in [&cfg.flop, &cfg.turn, &cfg.river] {
        if st.bet_sizes.iter().chain(st.raise_sizes.iter()).flatten().any(|&s| !(s > 0.0)) {
            return Err("ベット/レイズサイズは正の値にしてください".to_string());
        }
    }
    if (cfg.force_cbet || cfg.no_donk) && board.len() != 3 {
        return Err("force_cbet / no_donk はフロップ (ボード 3 枚) から解くときだけ使えます".to_string());
    }
    if cfg.force_cbet {
        let has_bet = cfg.max_bets > 0 && cfg.stack > EPS && (cfg.add_allin || !cfg.flop.bet_sizes[1].is_empty());
        if !has_bet {
            return Err("force_cbet には、IP がフロップで打てるベットが 1 つ以上必要です \
                        (フロップのベットサイズ・max_bets・スタックを確認してください)"
                .to_string());
        }
    }
    Ok(())
}

/// スートの対称性を使わない (すべてのカードの部分木を作る) ときの range_sym
pub const NO_SYMMETRY: [[bool; 4]; 4] = [[false; 4]; 4];

/// ツリーを作る。board が 3 枚ならフロップから、4 枚ならターンから、5 枚ならリバーから。
/// range_sym[a][b] (入れ替えても両者のレンジが変わらない) が true のスートの組は、
/// ボード上でも区別がつかない間、配られるカードを 1 つにまとめる。
pub fn build_tree(cfg: &TreeConfig, board: &[Card], range_sym: [[bool; 4]; 4]) -> Result<Tree, String> {
    validate(cfg, board)?;
    let mut b = Builder {
        cfg,
        nodes: Vec::new(),
        board: board.to_vec(),
        boards: Vec::new(),
        board_ids: HashMap::new(),
        sym: range_sym,
        too_big: false,
    };
    b.build_street(0.0);
    if b.too_big || b.nodes.len() > cfg.max_nodes {
        return Err(format!(
            "ツリーが大きすぎます (ノード数が {} を超えました)。\
             ベット/レイズサイズの数か max_bets を減らしてください",
            cfg.max_nodes
        ));
    }
    Ok(Tree { nodes: b.nodes, boards: b.boards })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{card_to_string, parse_cards};

    fn street(bets: &[f64], raises: &[f64]) -> StreetConfig {
        StreetConfig { bet_sizes: [bets.to_vec(), bets.to_vec()], raise_sizes: [raises.to_vec(), raises.to_vec()] }
    }

    fn cfg(bets: &[f64], raises: &[f64], max_bets: usize, add_allin: bool) -> TreeConfig {
        let st = street(bets, raises);
        TreeConfig {
            pot: 100.0,
            stack: 200.0,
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

    fn river(c: &TreeConfig) -> Vec<Node> {
        build_tree(c, &parse_cards("Ks7h2d4c9s").unwrap(), NO_SYMMETRY).unwrap().nodes
    }

    fn labels(tree: &[Node], idx: usize) -> Vec<String> {
        match &tree[idx] {
            Node::Action { actions, .. } => actions.iter().map(|a| a.label()).collect(),
            other => panic!("action node expected: {other:?}"),
        }
    }

    /// 行動ラベルまたはカード名で子をたどる
    fn child(tree: &[Node], idx: usize, label: &str) -> usize {
        match &tree[idx] {
            Node::Action { actions, children, .. } => {
                children[actions.iter().position(|a| a.label() == label).unwrap()]
            }
            Node::Chance { cards, children, .. } => {
                children[cards.iter().position(|&c| card_to_string(c) == label).unwrap()]
            }
            other => panic!("no children: {other:?}"),
        }
    }

    fn follow(tree: &[Node], path: &[&str]) -> usize {
        path.iter().fold(0, |node, label| child(tree, node, label))
    }

    #[test]
    fn check_only() {
        let tree = river(&cfg(&[], &[], 0, true));
        assert_eq!(labels(&tree, 0), ["check"]);
        let ip = child(&tree, 0, "check");
        assert_eq!(labels(&tree, ip), ["check"]);
        assert!(matches!(tree[child(&tree, ip, "check")], Node::Showdown { payoff, .. } if payoff == 50.0));
    }

    #[test]
    fn bets_and_raises() {
        let tree = river(&cfg(&[0.5, 1.0], &[1.0], 3, true));
        assert_eq!(labels(&tree, 0), ["check", "bet 50", "bet 100", "allin 200"]);

        // OOP が 50 ベット -> IP
        let ip = child(&tree, 0, "bet 50");
        assert!(matches!(tree[ip], Node::Action { player: 1, .. }));
        // ポットレイズ: コール後のポット 200 を上乗せ -> 合計 250 だがスタック 200 で頭打ち
        assert_eq!(labels(&tree, ip), ["fold", "call", "allin 200"]);
        assert!(matches!(tree[child(&tree, ip, "fold")], Node::Fold { folder: 1, payoff } if payoff == 50.0));
        assert!(matches!(tree[child(&tree, ip, "call")], Node::Showdown { payoff, .. } if payoff == 100.0));

        // オールインを受けた OOP は fold / call のみ
        let oop = child(&tree, ip, "allin 200");
        assert_eq!(labels(&tree, oop), ["fold", "call"]);
        assert!(matches!(tree[child(&tree, oop, "fold")], Node::Fold { folder: 0, payoff } if payoff == 100.0));
        assert!(matches!(tree[child(&tree, oop, "call")], Node::Showdown { payoff, .. } if payoff == 250.0));

        // check -> IP は同じベットの選択肢を持つ
        let ip = child(&tree, 0, "check");
        assert_eq!(labels(&tree, ip), ["check", "bet 50", "bet 100", "allin 200"]);
    }

    #[test]
    fn raise_sizing_and_cap() {
        let mut c = cfg(&[0.25], &[0.5], 2, false);
        c.stack = 1000.0;
        let tree = river(&c);
        // 25 ベット -> コール後のポット 150 の半分 = 75 を上乗せ -> 合計 100
        let ip = child(&tree, 0, "bet 25");
        assert_eq!(labels(&tree, ip), ["fold", "call", "raise 100"]);
        // max_bets = 2 なのでこれ以上レイズできない
        assert_eq!(labels(&tree, child(&tree, ip, "raise 100")), ["fold", "call"]);
    }

    #[test]
    fn min_raise() {
        let mut c = cfg(&[1.0], &[0.1], 3, false);
        c.stack = 1000.0;
        let tree = river(&c);
        // 100 ベットに対する 10% レイズ (上乗せ 30) はミニマムレイズ (上乗せ 100) に切り上げ
        let ip = child(&tree, 0, "bet 100");
        assert_eq!(labels(&tree, ip), ["fold", "call", "raise 200"]);
    }

    #[test]
    fn invalid_config() {
        let board = parse_cards("Ks7h2d4c9s").unwrap();
        let mut c = cfg(&[0.5], &[1.0], 3, true);
        c.pot = 0.0;
        assert!(build_tree(&c, &board, NO_SYMMETRY).is_err());
        assert!(build_tree(&cfg(&[-0.5], &[1.0], 3, true), &board, NO_SYMMETRY).is_err());
        let c = cfg(&[0.5], &[1.0], 3, true);
        assert!(build_tree(&c, &board[..2], NO_SYMMETRY).is_err()); // 2 枚では始められない
        assert!(build_tree(&c, &[0, 1, 2, 3, 4, 5], NO_SYMMETRY).is_err());
        assert!(build_tree(&c, &[47, 47, 2, 9], NO_SYMMETRY).is_err()); // カードの重複

        // ノード数の上限: ちょうど足りれば作れて、1 つでも足りなければエラー (途中でやめる)
        let flop = parse_cards("Ks7h2d").unwrap();
        let n = build_tree(&c, &flop, NO_SYMMETRY).unwrap().nodes.len();
        let mut limited = c.clone();
        limited.max_nodes = n;
        assert_eq!(build_tree(&limited, &flop, NO_SYMMETRY).unwrap().nodes.len(), n);
        limited.max_nodes = n - 1;
        assert!(build_tree(&limited, &flop, NO_SYMMETRY).is_err());
        limited.max_nodes = 1000;
        assert!(build_tree(&limited, &flop, NO_SYMMETRY).err().unwrap().contains("1000"));
    }

    #[test]
    fn turn_tree() {
        let mut c = cfg(&[0.5], &[1.0], 3, true);
        c.turn = street(&[0.5], &[]);
        let t = build_tree(&c, &parse_cards("Ks7h2d4c").unwrap(), NO_SYMMETRY).unwrap();
        let tree = &t.nodes;
        assert_eq!(t.boards.len(), 48);
        assert_eq!(labels(tree, 0), ["check", "bet 50", "allin 200"]);

        // check-check -> 48 枚のリバー。ポット 100・スタック 200 のリバーが始まる
        let chance = follow(tree, &["check", "check"]);
        match &tree[chance] {
            Node::Chance { cards, children, iso, end, prob } => {
                assert_eq!(cards.len(), 48);
                assert!(iso.is_empty());
                assert!(!cards.contains(&parse_cards("Ks").unwrap()[0]));
                assert_eq!(*prob, 1.0 / 44.0);
                assert!(*end > *children.last().unwrap());
            }
            other => panic!("chance expected: {other:?}"),
        }
        let river_root = child(tree, chance, "9s");
        assert!(matches!(tree[river_root], Node::Action { player: 0, .. }));
        assert_eq!(labels(tree, river_root), ["check", "bet 50", "allin 200"]);

        // ターンで 50 ベット -> コール: ポット 200・残りスタック 150 のリバー
        let r = follow(tree, &["bet 50", "call", "9s"]);
        assert_eq!(labels(tree, r), ["check", "bet 100", "allin 150"]);
        // リバーで降りると、ターンで出した 50 も失う
        let f = follow(tree, &["bet 50", "call", "9s", "bet 100", "fold"]);
        assert!(matches!(tree[f], Node::Fold { folder: 1, payoff } if payoff == 100.0));
        let f = follow(tree, &["bet 50", "call", "9s", "check", "bet 100", "fold"]);
        assert!(matches!(tree[f], Node::Fold { folder: 0, payoff } if payoff == 100.0));
        // リバーで 100 をコール: 出した額は 150 ずつ
        let s = follow(tree, &["bet 50", "call", "9s", "bet 100", "call"]);
        let board_9s = match tree[s] {
            Node::Showdown { payoff, board_id } => {
                assert_eq!(payoff, 200.0);
                board_id
            }
            _ => panic!(),
        };
        assert_eq!(t.boards[board_9s], parse_cards("Ks7h2d4c9s").unwrap());
        // 同じリバーカードなら、どの経路でも同じ board_id
        let s2 = follow(tree, &["check", "check", "9s", "check", "check"]);
        assert!(matches!(tree[s2], Node::Showdown { payoff, board_id } if payoff == 50.0 && board_id == board_9s));

        // ターンでオールイン -> コール: リバーはベッティングなしでショーダウン
        let chance = follow(tree, &["allin 200", "call"]);
        assert!(matches!(tree[child(tree, chance, "9s")], Node::Showdown { payoff, .. } if payoff == 250.0));
        assert_contiguous(tree);

        // ターンで降りる
        let f = follow(tree, &["allin 200", "fold"]);
        assert!(matches!(tree[f], Node::Fold { folder: 1, payoff } if payoff == 50.0));
    }

    /// どのノードでも、部分木は連続した範囲で、子は昇順に並ぶ
    fn assert_contiguous(tree: &[Node]) {
        for (i, node) in tree.iter().enumerate() {
            let (children, end) = match node {
                Node::Action { children, end, .. } | Node::Chance { children, end, .. } => (children, *end),
                _ => continue,
            };
            assert!(children[0] == i + 1 && children.windows(2).all(|w| w[0] < w[1]));
            assert!(end > *children.last().unwrap() && end <= tree.len());
        }
        assert!(matches!(tree[0], Node::Action { end, .. } if end == tree.len()));
    }

    #[test]
    fn flop_tree() {
        let mut c = cfg(&[0.5], &[1.0], 2, true);
        c.flop = street(&[0.25], &[]);
        c.turn = street(&[0.5], &[]);
        let t = build_tree(&c, &parse_cards("Ks7h2d").unwrap(), NO_SYMMETRY).unwrap();
        let tree = &t.nodes;
        // 最終ボードは、残り 49 枚から 2 枚を選ぶ組み合わせ (配られる順番は区別しない)
        assert_eq!(t.boards.len(), 49 * 48 / 2);
        assert_eq!(labels(tree, 0), ["check", "bet 25", "allin 200"]);

        // check-check -> 49 枚のターン (相手の手札 2 枚と自分の 2 枚を除く 45 枚から一様)
        let chance = follow(tree, &["check", "check"]);
        match &tree[chance] {
            Node::Chance { cards, iso, prob, .. } => {
                assert_eq!((cards.len(), iso.len()), (49, 0));
                assert_eq!(*prob, 1.0 / 45.0);
            }
            other => panic!("chance expected: {other:?}"),
        }
        // ターンはターン用のサイズ
        let turn_root = child(tree, chance, "4c");
        assert_eq!(labels(tree, turn_root), ["check", "bet 50", "allin 200"]);
        // その先のリバーは 48 枚 (1/44)。ターンカードは含まない
        match &tree[follow(tree, &["check", "check", "4c", "check", "check"])] {
            Node::Chance { cards, prob, .. } => {
                assert_eq!(cards.len(), 48);
                assert_eq!(*prob, 1.0 / 44.0);
                assert!(!cards.contains(&parse_cards("4c").unwrap()[0]));
            }
            other => panic!("chance expected: {other:?}"),
        }

        // フロップ 25 -> コール (ポット 150・残り 175)、ターン 75 -> コール (ポット 300・残り 100)
        let line = ["bet 25", "call", "4c", "bet 75", "call", "9s"];
        let river_root = follow(tree, &line);
        assert_eq!(labels(tree, river_root), ["check", "allin 100"]);
        // リバーで降りると、フロップとターンで出した 100 も失う
        let f = follow(tree, &[&line[..], &["allin 100", "fold"]].concat());
        assert!(matches!(tree[f], Node::Fold { folder: 1, payoff } if payoff == 150.0));
        let s1 = follow(tree, &[&line[..], &["check", "check"]].concat());
        let board = match tree[s1] {
            Node::Showdown { payoff, board_id } => {
                assert_eq!(payoff, 150.0);
                board_id
            }
            _ => panic!(),
        };
        // ターンとリバーが逆の順に出ても、同じ 5 枚なら同じ board_id
        let s2 = follow(tree, &["check", "check", "9s", "check", "check", "4c", "check", "check"]);
        assert!(matches!(tree[s2], Node::Showdown { payoff, board_id } if payoff == 50.0 && board_id == board));

        // フロップでオールイン -> コール: ターンもリバーもベッティングなしでショーダウン
        let chance = follow(tree, &["allin 200", "call"]);
        let river_chance = child(tree, chance, "4c");
        assert!(matches!(&tree[river_chance], Node::Chance { cards, .. } if cards.len() == 48));
        assert!(matches!(tree[child(tree, river_chance, "9s")], Node::Showdown { payoff, .. } if payoff == 250.0));
        // ターンでオールイン -> コール
        let chance = follow(tree, &["check", "check", "4c", "allin 200", "call"]);
        assert!(matches!(tree[child(tree, chance, "9s")], Node::Showdown { payoff, .. } if payoff == 250.0));

        assert_contiguous(tree);
    }

    /// force_cbet: フロップでチェックされた IP だけがチェックできなくなる
    #[test]
    fn force_cbet() {
        let flop = parse_cards("Ks7h2d").unwrap();
        let mut c = cfg(&[0.5], &[1.0], 2, false);
        c.flop = street(&[0.25, 0.75], &[1.0]);
        let plain = build_tree(&c, &flop, NO_SYMMETRY).unwrap().nodes.len();
        c.force_cbet = true;
        let t = build_tree(&c, &flop, NO_SYMMETRY).unwrap();
        let tree = &t.nodes;
        // OOP は今までどおり (ドンクもできる)
        assert_eq!(labels(tree, 0), ["check", "bet 25", "bet 75"]);
        // チェックされた IP は必ずベット。サイズは選べる
        let ip = child(tree, 0, "check");
        assert_eq!(labels(tree, ip), ["bet 25", "bet 75"]);
        // OOP はそのベットに、今までどおりフォールド・コール・レイズできる
        assert_eq!(labels(tree, child(tree, ip, "bet 25")), ["fold", "call", "raise 175"]);
        // ドンクベットを受けた IP は変わらない
        assert_eq!(labels(tree, child(tree, 0, "bet 25")), ["fold", "call", "raise 175"]);
        // ターン以降は IP もチェックできる
        let turn_root = follow(tree, &["check", "bet 25", "call", "4c"]);
        assert_eq!(labels(tree, turn_root), ["check", "bet 75"]);
        assert_eq!(labels(tree, child(tree, turn_root, "check")), ["check", "bet 75"]);
        // check-check の部分木 (ターン 49 枚ぶん) がなくなるので、木は小さくなる
        assert!(tree.len() < plain, "{} vs {plain}", tree.len());
        assert_contiguous(tree);

        // オールインが選択肢にあれば、それも「ベット」として残る
        c.add_allin = true;
        let t = build_tree(&c, &flop, NO_SYMMETRY).unwrap();
        assert_eq!(labels(&t.nodes, child(&t.nodes, 0, "check")), ["bet 25", "bet 75", "allin 200"]);
        // IP のフロップのサイズが空でも、オールインがあれば使える
        c.flop = street(&[], &[]);
        let t = build_tree(&c, &flop, NO_SYMMETRY).unwrap();
        assert_eq!(labels(&t.nodes, child(&t.nodes, 0, "check")), ["allin 200"]);
    }

    /// no_donk: フロップの OOP の最初の手番だけ、ベットできなくなる
    #[test]
    fn no_donk() {
        let flop = parse_cards("Ks7h2d").unwrap();
        let mut c = cfg(&[0.5], &[1.0], 2, true);
        c.no_donk = true;
        let t = build_tree(&c, &flop, NO_SYMMETRY).unwrap();
        let tree = &t.nodes;
        // オールインのドンクもできない
        assert_eq!(labels(tree, 0), ["check"]);
        // IP は今までどおりで、OOP はチェックレイズできる
        let ip = child(tree, 0, "check");
        assert_eq!(labels(tree, ip), ["check", "bet 50", "allin 200"]);
        assert_eq!(labels(tree, child(tree, ip, "bet 50")), ["fold", "call", "allin 200"]);
        // ターン以降は OOP からベットできる
        assert_eq!(labels(tree, follow(tree, &["check", "check", "4c"])), ["check", "bet 50", "allin 200"]);
        assert_eq!(labels(tree, follow(tree, &["check", "bet 50", "call", "4c"])), ["check", "bet 100", "allin 150"]);
        assert_contiguous(tree);

        // 両方: フロップは「OOP チェック → IP ベット」で始まる
        c.force_cbet = true;
        let t = build_tree(&c, &flop, NO_SYMMETRY).unwrap();
        assert_eq!(labels(&t.nodes, 0), ["check"]);
        assert_eq!(labels(&t.nodes, child(&t.nodes, 0, "check")), ["bet 50", "allin 200"]);
        assert_contiguous(&t.nodes);
    }

    #[test]
    fn forced_flop_options_need_a_flop_and_a_bet() {
        let flop = parse_cards("Ks7h2d").unwrap();
        let turn = parse_cards("Ks7h2d4c").unwrap();
        for (force_cbet, no_donk) in [(true, false), (false, true)] {
            let mut c = cfg(&[0.5], &[1.0], 2, true);
            (c.force_cbet, c.no_donk) = (force_cbet, no_donk);
            assert!(build_tree(&c, &flop, NO_SYMMETRY).is_ok());
            assert!(build_tree(&c, &turn, NO_SYMMETRY).err().unwrap().contains("フロップ"));
        }
        // IP がフロップで打てるベットがないと、必ずベットさせることはできない
        let mut c = cfg(&[0.5], &[1.0], 2, false);
        c.force_cbet = true;
        assert!(build_tree(&c, &flop, NO_SYMMETRY).is_ok());
        let mut no_size = c.clone();
        no_size.flop = street(&[], &[]);
        assert!(build_tree(&no_size, &flop, NO_SYMMETRY).is_err());
        let mut no_bets = c.clone();
        no_bets.max_bets = 0;
        assert!(build_tree(&no_bets, &flop, NO_SYMMETRY).is_err());
        let mut no_stack = c.clone();
        no_stack.stack = 0.0;
        assert!(build_tree(&no_stack, &flop, NO_SYMMETRY).is_err());
        // OOP のサイズだけ空なのはかまわない
        c.flop.bet_sizes[0].clear();
        assert!(build_tree(&c, &flop, NO_SYMMETRY).is_ok());
    }

    /// (代表カードの枚数, まとめられたカードの枚数)
    fn sizes_at(tree: &[Node], chance: usize) -> (usize, usize) {
        match &tree[chance] {
            Node::Chance { cards, iso, children, .. } => {
                assert_eq!(cards.len(), children.len());
                (cards.len(), iso.len())
            }
            other => panic!("chance expected: {other:?}"),
        }
    }

    #[test]
    fn flop_suit_isomorphism() {
        const ALL: [[bool; 4]; 4] = [[true; 4]; 4];
        let c = cfg(&[0.5], &[], 1, false);
        let build = |board: &str, sym| build_tree(&c, &parse_cards(board).unwrap(), sym).unwrap();
        // ターンカード -> その下のリバーの (代表, まとめ)
        let river_sizes = |t: &Tree, turn: &str| sizes_at(&t.nodes, follow(&t.nodes, &["check", "check", turn, "check", "check"]));

        // モノトーンのフロップ: クラブ・ダイヤ・ハートは同じ。ターンはスペード 10 枚 + クラブ 13 枚
        let t = build("Ks7s2s", ALL);
        assert_eq!(sizes_at(&t.nodes, follow(&t.nodes, &["check", "check"])), (23, 26));
        // ターンもスペード: 3 スートはまだ同じ (スペード 9 枚 + クラブ 13 枚)
        assert_eq!(river_sizes(&t, "9s"), (22, 26));
        // ターンがクラブ: クラブは別になるが、ダイヤとハートは同じまま (ハートの 13 枚をまとめる)
        assert_eq!(river_sizes(&t, "9c"), (35, 13));
        assert_contiguous(&t.nodes);

        // 2 トーンのフロップ: クラブとダイヤが同じ
        let t = build("Ks7s2h", ALL);
        assert_eq!(sizes_at(&t.nodes, follow(&t.nodes, &["check", "check"])), (36, 13));
        assert_eq!(river_sizes(&t, "9c"), (48, 0)); // クラブが出たので、もうダイヤと区別がつく
        assert_eq!(river_sizes(&t, "9h"), (35, 13));

        // 3 スートのフロップは、ターンもリバーもまとめられない
        let t = build("Ks7h2d", ALL);
        assert_eq!(sizes_at(&t.nodes, follow(&t.nodes, &["check", "check"])), (49, 0));
        assert_eq!(river_sizes(&t, "9c"), (48, 0));

        // フロップで区別がついていたスートは、ターンでボード上のランクがそろっても、まとめない。
        // (Ks7sKh のフロップではスペードだけフラッシュドローがあり、戦略がスートで違っている)
        let t = build("Ks7sKh", ALL);
        assert_eq!(sizes_at(&t.nodes, follow(&t.nodes, &["check", "check"])), (36, 13));
        assert_eq!(river_sizes(&t, "7h"), (35, 13)); // クラブとダイヤだけ
        // 同じ 4 枚でもターンから始めるなら、スペードとハートもまとめられる
        let t = build("Ks7sKh7h", ALL);
        assert_eq!(sizes_at(&t.nodes, follow(&t.nodes, &["check", "check"])), (24, 24));

        // レンジが対称でなければまとめない
        let t = build("Ks7s2s", NO_SYMMETRY);
        assert_eq!(sizes_at(&t.nodes, follow(&t.nodes, &["check", "check"])), (49, 0));
        assert_eq!(river_sizes(&t, "9c"), (48, 0));
    }

    /// チャンスノードごとの (代表カードの枚数, まとめられたカードの枚数)
    fn chance_sizes(board: &str, range_sym: [[bool; 4]; 4]) -> (usize, usize, Tree) {
        let c = cfg(&[0.5], &[], 1, false);
        let t = build_tree(&c, &parse_cards(board).unwrap(), range_sym).unwrap();
        let chance = follow(&t.nodes, &["check", "check"]);
        match &t.nodes[chance] {
            Node::Chance { cards, iso, children, .. } => {
                assert_eq!(cards.len(), children.len());
                (cards.len(), iso.len(), t)
            }
            other => panic!("chance expected: {other:?}"),
        }
    }

    #[test]
    fn suit_isomorphism() {
        const ALL: [[bool; 4]; 4] = [[true; 4]; 4];
        // スート: c = 0, d = 1, h = 2, s = 3

        // 4 スートすべてに違うカードがある: まとめられない
        assert_eq!(chance_sizes("Ks7h2d4c", ALL).0, 48);
        // スペード 2 枚 + ハート 2 枚: クラブとダイヤは区別がつかない (13 枚をまとめる)
        let (reps, iso, t) = chance_sizes("Ks7s2h4h", ALL);
        assert_eq!((reps, iso), (35, 13));
        assert_eq!(t.boards.len(), 35);
        // モノトーン: 残り 3 スートを 1 つにまとめる
        let (reps, iso, _) = chance_sizes("Ks7s2s4s", ALL);
        assert_eq!((reps, iso), (9 + 13, 26));
        // ペアボード: K を持つスペードとハートは同じ。クラブとダイヤは 7 と 2 が違うので別
        assert_eq!(chance_sizes("KsKh7d2c", ALL).0, 48 - 12);
        // レンジが対称でなければまとめない
        assert_eq!(chance_sizes("Ks7s2h4h", NO_SYMMETRY).0, 48);
        let mut only_hs = NO_SYMMETRY;
        only_hs[2][3] = true;
        only_hs[3][2] = true;
        assert_eq!(chance_sizes("Ks7s2h4h", only_hs).0, 48); // h と s はボードで区別がつく

        // まとめられたカードは、同じランクの代表カードを指す
        let chance = follow(&t.nodes, &["check", "check"]);
        if let Node::Chance { cards, iso, .. } = &t.nodes[chance] {
            for i in iso {
                assert_eq!(i.card & 3, 1, "ダイヤがクラブにまとめられる");
                assert_eq!(i.suits, (0, 1));
                assert_eq!(cards[i.rep], i.card - 1);
            }
        }
    }
}
