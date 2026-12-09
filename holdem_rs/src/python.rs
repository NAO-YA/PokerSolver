//! Python バインディング (maturin でビルドすると `import holdem_rs` で使える)

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::cards::{card_to_string, parse_cards};
use crate::range::Range;
use crate::solver::{Game, NODE_BYTES};
use crate::tree::{StreetConfig, TreeConfig};

fn value_error(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

/// 手番ノード 1 つ分の戦略と期待値
#[pyclass(get_all)]
struct NodeView {
    /// 0 = OOP, 1 = IP
    player: usize,
    actions: Vec<String>,
    hands: Vec<String>,
    /// [ハンド][行動] の確率
    strategy: Vec<Vec<f64>>,
    /// このノードにそのハンドで到達する確率
    weight: Vec<f64>,
    /// ハンドごとの期待値 (到達しないハンドは NaN)
    ev: Vec<f64>,
    /// [ハンド][行動] の期待値
    action_ev: Vec<Vec<f64>>,
    /// このノードに到達する確率
    reach_prob: f64,
}

#[pyclass]
struct Solver {
    solver: crate::solver::Solver,
    compress: bool,
}

#[pymethods]
impl Solver {
    /// board が 3 枚ならフロップから、4 枚ならターンから、5 枚ならリバーから解く。
    ///
    /// bet_sizes / raise_sizes はポットに対する割合 (0.5 = ハーフポット) で、リバー用。
    /// turn_* を省略するとリバーと同じサイズ、flop_* を省略するとターンと同じサイズ、
    /// ip_* を省略すると同じストリートの OOP と同じサイズを使う。
    /// max_memory_gb を指定すると、必要なメモリがそれを超えるときにエラーにする。
    /// compress = True で学習データを 16 bit に圧縮する (メモリ半分。精度は少し落ちる)。
    /// isomorphism = False にすると、スートが違うだけのカードをまとめない (検証用)。
    /// force_cbet = True で、フロップでチェックされた IP は必ずベットする (チェックを選択肢から外す)。
    /// no_donk = True で、OOP はフロップで自分からベットしない (チェックレイズはできる)。
    /// どちらもフロップから解くときだけ使える。
    #[new]
    #[pyo3(signature = (board, oop_range, ip_range, pot=100.0, stack=100.0, bet_sizes=vec![0.5, 1.0],
                        raise_sizes=vec![1.0], max_bets=3, add_allin=true,
                        ip_bet_sizes=None, ip_raise_sizes=None,
                        turn_bet_sizes=None, turn_raise_sizes=None,
                        ip_turn_bet_sizes=None, ip_turn_raise_sizes=None, max_memory_gb=None,
                        compress=false, isomorphism=true,
                        flop_bet_sizes=None, flop_raise_sizes=None,
                        ip_flop_bet_sizes=None, ip_flop_raise_sizes=None,
                        force_cbet=false, no_donk=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        board: &str,
        oop_range: &str,
        ip_range: &str,
        pot: f64,
        stack: f64,
        bet_sizes: Vec<f64>,
        raise_sizes: Vec<f64>,
        max_bets: usize,
        add_allin: bool,
        ip_bet_sizes: Option<Vec<f64>>,
        ip_raise_sizes: Option<Vec<f64>>,
        turn_bet_sizes: Option<Vec<f64>>,
        turn_raise_sizes: Option<Vec<f64>>,
        ip_turn_bet_sizes: Option<Vec<f64>>,
        ip_turn_raise_sizes: Option<Vec<f64>>,
        max_memory_gb: Option<f64>,
        compress: bool,
        isomorphism: bool,
        flop_bet_sizes: Option<Vec<f64>>,
        flop_raise_sizes: Option<Vec<f64>>,
        ip_flop_bet_sizes: Option<Vec<f64>>,
        ip_flop_raise_sizes: Option<Vec<f64>>,
        force_cbet: bool,
        no_donk: bool,
    ) -> PyResult<Self> {
        let board = parse_cards(board).map_err(value_error)?;
        let oop = Range::parse(oop_range).map_err(value_error)?;
        let ip = Range::parse(ip_range).map_err(value_error)?;
        let turn_bet = turn_bet_sizes.unwrap_or_else(|| bet_sizes.clone());
        let turn_raise = turn_raise_sizes.unwrap_or_else(|| raise_sizes.clone());
        let flop_bet = flop_bet_sizes.unwrap_or_else(|| turn_bet.clone());
        let flop_raise = flop_raise_sizes.unwrap_or_else(|| turn_raise.clone());
        // ツリーだけで上限を超えるほど大きいなら、作っている途中でやめる
        let max_bytes = max_memory_gb.map(|gb| gb * (1u64 << 30) as f64);
        let cfg = TreeConfig {
            pot,
            stack,
            flop: StreetConfig {
                bet_sizes: [flop_bet.clone(), ip_flop_bet_sizes.unwrap_or(flop_bet)],
                raise_sizes: [flop_raise.clone(), ip_flop_raise_sizes.unwrap_or(flop_raise)],
            },
            turn: StreetConfig {
                bet_sizes: [turn_bet.clone(), ip_turn_bet_sizes.unwrap_or(turn_bet)],
                raise_sizes: [turn_raise.clone(), ip_turn_raise_sizes.unwrap_or(turn_raise)],
            },
            river: StreetConfig {
                bet_sizes: [bet_sizes.clone(), ip_bet_sizes.unwrap_or(bet_sizes)],
                raise_sizes: [raise_sizes.clone(), ip_raise_sizes.unwrap_or(raise_sizes)],
            },
            max_bets,
            add_allin,
            force_cbet,
            no_donk,
            max_nodes: max_bytes.map_or(usize::MAX, |b| (b / NODE_BYTES as f64) as usize),
        };
        let game = Game::new(&board, [&oop, &ip], &cfg, isomorphism).map_err(value_error)?;
        let gb = game.memory_bytes(compress) as f64 / (1u64 << 30) as f64;
        if let Some(limit) = max_memory_gb {
            if gb > limit {
                let hint = if compress { "" } else { "圧縮を有効にするか、" };
                return Err(value_error(format!(
                    "メモリが約 {gb:.1} GB 必要で、上限 {limit} GB を超えます。\
                     {hint}ベット/レイズサイズの数を減らすか、レンジを狭くしてください"
                )));
            }
        }
        Ok(Solver { solver: crate::solver::Solver::new(game, compress), compress })
    }

    /// 最大 iterations 回まわす。target (ポットに対する %) を指定すると、
    /// check_every 回ごとにエクスプロイタビリティを調べて target 以下で止める。
    /// 戻り値は最後のエクスプロイタビリティ (ポットに対する %)。続けて呼ぶと続きから学習する。
    #[pyo3(signature = (iterations, target=0.0, check_every=10))]
    fn solve(&mut self, py: Python<'_>, iterations: u32, target: f64, check_every: u32) -> f64 {
        let pot = self.solver.game.pot;
        let solver = &mut self.solver;
        py.detach(|| solver.solve(iterations, target * pot / 100.0, check_every) / pot * 100.0)
    }

    /// エクスプロイタビリティ (ポットに対する %)
    fn exploitability(&self, py: Python<'_>) -> f64 {
        let solver = &self.solver;
        py.detach(|| solver.exploitability() / solver.game.pot * 100.0)
    }

    /// 平均戦略同士の期待値 (OOP, IP)。合計はポットになる
    fn ev(&self) -> (f64, f64) {
        let ev = self.solver.ev();
        (ev[0], ev[1])
    }

    #[getter]
    fn iterations(&self) -> u32 {
        self.solver.iterations
    }

    #[getter]
    fn pot(&self) -> f64 {
        self.solver.game.pot
    }

    #[getter]
    fn board(&self) -> Vec<String> {
        self.solver.game.board.iter().map(|&c| card_to_string(c)).collect()
    }

    /// 手番ノードの総数
    #[getter]
    fn num_action_nodes(&self) -> usize {
        self.solver.game.num_action_nodes()
    }

    /// 必要なメモリの見積もり (学習用データ + ツリー、MB)
    #[getter]
    fn memory_mb(&self) -> f64 {
        self.solver.game.memory_bytes(self.compress) as f64 / (1u64 << 20) as f64
    }

    /// 学習データを 16 bit に圧縮しているか
    #[getter]
    fn compressed(&self) -> bool {
        self.compress
    }

    /// スートの対称性でどれだけ計算が減ったか: [(ストリート, 実際に計算する数, まとめない場合の数)]。
    ///   フロップから: [("turn", ターンカードの枚数, 49), ("river", ターンとリバーのカードの組の数, 2352)]
    ///   ターンから  : [("river", リバーカードの枚数, 48)]
    ///   リバーから  : []
    #[getter]
    fn runouts(&self) -> Vec<(&'static str, usize, usize)> {
        self.solver.game.runout_summary()
    }

    /// player (0 = OOP, 1 = IP) のハンド一覧
    fn hands(&self, player: usize) -> PyResult<Vec<String>> {
        if player > 1 {
            return Err(value_error("player は 0 (OOP) か 1 (IP)".to_string()));
        }
        Ok(self.solver.game.hand_strings(player))
    }

    /// 経路の先のノードの種類: "action" (手番) / "chance" (次のカードが配られる) / "terminal" (終了)。
    /// 経路は行動ラベルまたはカード名のリスト (例: ["check", "check", "9s", "bet 50"])
    #[pyo3(signature = (path=vec![]))]
    fn node_kind(&self, path: Vec<String>) -> PyResult<&'static str> {
        self.solver.node_kind(&path).map_err(value_error)
    }

    /// 経路の先で選べるラベル (行動、またはカード)
    #[pyo3(signature = (path=vec![]))]
    fn children(&self, path: Vec<String>) -> PyResult<Vec<String>> {
        self.solver.children(&path).map_err(value_error)
    }

    /// 経路の先にある手番ノードへの経路の一覧 (同じストリートのみ)
    #[pyo3(signature = (path=vec![]))]
    fn action_paths(&self, path: Vec<String>) -> PyResult<Vec<Vec<String>>> {
        self.solver.action_paths(&path).map_err(value_error)
    }

    /// 経路で指定した手番ノードの戦略・期待値。省略するとルート
    #[pyo3(signature = (path=vec![]))]
    fn node(&self, py: Python<'_>, path: Vec<String>) -> PyResult<NodeView> {
        let solver = &self.solver;
        let v = py.detach(|| solver.node_view(&path)).map_err(value_error)?;
        Ok(NodeView {
            player: v.player,
            actions: v.actions,
            hands: v.hands,
            strategy: v.strategy,
            weight: v.weight,
            ev: v.ev,
            action_ev: v.action_ev,
            reach_prob: v.reach_prob,
        })
    }
}

#[pymodule]
fn holdem_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Solver>()?;
    m.add_class::<NodeView>()?;
    m.add("RiverSolver", m.getattr("Solver")?)?; // 以前の名前でも使えるようにする
    Ok(())
}
