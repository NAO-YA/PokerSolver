//! リバーのベッティングツリー。
//!
//! プレイヤー 0 = OOP (先に行動), 1 = IP。
//! 利得はゼロサムに直してある: リバー開始時のポット P は両者が半分ずつ出したものとみなし、
//! 「勝者の利得 = P/2 + 敗者がリバーで出した額」「敗者の利得 = その符号反転」とする。

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Fold,
    Check,
    Call,
    /// ベット額
    Bet(f64),
    /// レイズ後の合計額 (raise to)
    Raise(f64),
    /// オールイン後の合計額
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
    Action { player: usize, actions: Vec<Action>, children: Vec<usize> },
    /// folder が降りた。相手の利得は +payoff
    Fold { folder: usize, payoff: f64 },
    /// ショーダウン。勝者の利得は +payoff、引き分けは 0
    Showdown { payoff: f64 },
}

#[derive(Clone, Debug)]
pub struct TreeConfig {
    /// リバー開始時のポット
    pub pot: f64,
    /// リバー開始時の有効スタック (両者共通)
    pub stack: f64,
    /// ベットサイズ (ポットに対する割合)。[OOP, IP]
    pub bet_sizes: [Vec<f64>; 2],
    /// レイズサイズ (コール後のポットに対する割合)。[OOP, IP]
    pub raise_sizes: [Vec<f64>; 2],
    /// ベット + レイズの回数の上限 (3 なら bet, raise, re-raise まで)
    pub max_bets: usize,
    /// ベット/レイズの選択肢に常にオールインを加える
    pub add_allin: bool,
}

const EPS: f64 = 1e-9;

struct Builder<'a> {
    cfg: &'a TreeConfig,
    nodes: Vec<Node>,
}

impl Builder<'_> {
    fn push(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// 候補額を「スタックで頭打ち・昇順・重複なし」に整える
    fn clean_sizes(&self, mut sizes: Vec<f64>, min: f64) -> Vec<f64> {
        let stack = self.cfg.stack;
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

    /// commit: 各プレイヤーがリバーで出した額 / last_raise: 直前のベット・レイズの上乗せ額
    fn build(&mut self, player: usize, commit: [f64; 2], num_bets: usize, last_raise: f64) -> usize {
        let cfg = self.cfg;
        let opp = 1 - player;
        let half_pot = cfg.pot / 2.0;
        let idx = self.push(Node::Showdown { payoff: 0.0 }); // 仮置き
        let mut actions = Vec::new();
        let mut children = Vec::new();

        if commit[opp] > commit[player] + EPS {
            // ベット/レイズを受けている
            actions.push(Action::Fold);
            children.push(self.push(Node::Fold { folder: player, payoff: half_pot + commit[player] }));
            actions.push(Action::Call);
            children.push(self.push(Node::Showdown { payoff: half_pot + commit[opp] }));

            if num_bets < cfg.max_bets && commit[opp] < cfg.stack - EPS {
                let pot_after_call = cfg.pot + 2.0 * commit[opp];
                let candidates =
                    cfg.raise_sizes[player].iter().map(|f| commit[opp] + f * pot_after_call).collect();
                // ミニマムレイズ: 直前の上乗せ額以上
                for to in self.clean_sizes(candidates, commit[opp] + last_raise) {
                    let mut next = commit;
                    next[player] = to;
                    actions.push(if to >= cfg.stack - EPS { Action::AllIn(to) } else { Action::Raise(to) });
                    children.push(self.build(opp, next, num_bets + 1, to - commit[opp]));
                }
            }
        } else {
            actions.push(Action::Check);
            if player == 0 {
                children.push(self.build(1, commit, num_bets, 0.0));
            } else {
                children.push(self.push(Node::Showdown { payoff: half_pot + commit[0] }));
            }
            if cfg.max_bets > 0 && cfg.stack > EPS {
                let candidates = cfg.bet_sizes[player].iter().map(|f| f * cfg.pot).collect();
                for amount in self.clean_sizes(candidates, 0.0) {
                    let mut next = commit;
                    next[player] = amount;
                    actions.push(if amount >= cfg.stack - EPS {
                        Action::AllIn(amount)
                    } else {
                        Action::Bet(amount)
                    });
                    children.push(self.build(opp, next, 1, amount));
                }
            }
        }
        self.nodes[idx] = Node::Action { player, actions, children };
        idx
    }
}

/// ツリーを作る。根はインデックス 0 (OOP の手番)。
pub fn build_tree(cfg: &TreeConfig) -> Result<Vec<Node>, String> {
    if !(cfg.pot > 0.0) {
        return Err("ポットは正の値にしてください".to_string());
    }
    if !(cfg.stack >= 0.0) {
        return Err("スタックは 0 以上にしてください".to_string());
    }
    for sizes in cfg.bet_sizes.iter().chain(cfg.raise_sizes.iter()) {
        if sizes.iter().any(|&s| !(s > 0.0)) {
            return Err("ベット/レイズサイズは正の値にしてください".to_string());
        }
    }
    let mut b = Builder { cfg, nodes: Vec::new() };
    b.build(0, [0.0, 0.0], 0, 0.0);
    Ok(b.nodes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(bets: &[f64], raises: &[f64], max_bets: usize, add_allin: bool) -> TreeConfig {
        TreeConfig {
            pot: 100.0,
            stack: 200.0,
            bet_sizes: [bets.to_vec(), bets.to_vec()],
            raise_sizes: [raises.to_vec(), raises.to_vec()],
            max_bets,
            add_allin,
        }
    }

    fn labels(tree: &[Node], idx: usize) -> Vec<String> {
        match &tree[idx] {
            Node::Action { actions, .. } => actions.iter().map(|a| a.label()).collect(),
            _ => panic!("action node expected"),
        }
    }

    fn child(tree: &[Node], idx: usize, label: &str) -> usize {
        match &tree[idx] {
            Node::Action { actions, children, .. } => {
                children[actions.iter().position(|a| a.label() == label).unwrap()]
            }
            _ => panic!("action node expected"),
        }
    }

    #[test]
    fn check_only() {
        let tree = build_tree(&cfg(&[], &[], 0, true)).unwrap();
        assert_eq!(labels(&tree, 0), ["check"]);
        let ip = child(&tree, 0, "check");
        assert_eq!(labels(&tree, ip), ["check"]);
        assert!(matches!(tree[child(&tree, ip, "check")], Node::Showdown { payoff } if payoff == 50.0));
    }

    #[test]
    fn bets_and_raises() {
        let tree = build_tree(&cfg(&[0.5, 1.0], &[1.0], 3, true)).unwrap();
        assert_eq!(labels(&tree, 0), ["check", "bet 50", "bet 100", "allin 200"]);

        // OOP が 50 ベット -> IP
        let ip = child(&tree, 0, "bet 50");
        assert!(matches!(tree[ip], Node::Action { player: 1, .. }));
        // ポットレイズ: コール後のポット 200 を上乗せ -> 合計 250 だがスタック 200 で頭打ち
        assert_eq!(labels(&tree, ip), ["fold", "call", "allin 200"]);
        assert!(matches!(tree[child(&tree, ip, "fold")], Node::Fold { folder: 1, payoff } if payoff == 50.0));
        assert!(matches!(tree[child(&tree, ip, "call")], Node::Showdown { payoff } if payoff == 100.0));

        // オールインを受けた OOP は fold / call のみ
        let oop = child(&tree, ip, "allin 200");
        assert_eq!(labels(&tree, oop), ["fold", "call"]);
        assert!(matches!(tree[child(&tree, oop, "fold")], Node::Fold { folder: 0, payoff } if payoff == 100.0));
        assert!(matches!(tree[child(&tree, oop, "call")], Node::Showdown { payoff } if payoff == 250.0));

        // check -> IP は同じベットの選択肢を持つ
        let ip = child(&tree, 0, "check");
        assert_eq!(labels(&tree, ip), ["check", "bet 50", "bet 100", "allin 200"]);
    }

    #[test]
    fn raise_sizing_and_cap() {
        let mut c = cfg(&[0.25], &[0.5], 2, false);
        c.stack = 1000.0;
        let tree = build_tree(&c).unwrap();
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
        let tree = build_tree(&c).unwrap();
        // 100 ベットに対する 10% レイズ (上乗せ 30) はミニマムレイズ (上乗せ 100) に切り上げ
        let ip = child(&tree, 0, "bet 100");
        assert_eq!(labels(&tree, ip), ["fold", "call", "raise 200"]);
    }

    #[test]
    fn invalid_config() {
        let mut c = cfg(&[0.5], &[1.0], 3, true);
        c.pot = 0.0;
        assert!(build_tree(&c).is_err());
        assert!(build_tree(&cfg(&[-0.5], &[1.0], 3, true)).is_err());
    }
}
