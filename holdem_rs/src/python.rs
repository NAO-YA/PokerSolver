//! Python バインディング (maturin でビルドすると `import holdem_rs` で使える)

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::cards::{card_to_string, parse_cards};
use crate::range::Range;
use crate::solver::{Game, Solver};
use crate::tree::TreeConfig;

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
struct RiverSolver {
    solver: Solver,
}

#[pymethods]
impl RiverSolver {
    /// bet_sizes / raise_sizes はポットに対する割合 (0.5 = ハーフポット)。
    /// ip_* を省略すると OOP と同じサイズを使う。
    #[new]
    #[pyo3(signature = (board, oop_range, ip_range, pot=100.0, stack=100.0, bet_sizes=vec![0.5, 1.0],
                        raise_sizes=vec![1.0], max_bets=3, add_allin=true,
                        ip_bet_sizes=None, ip_raise_sizes=None))]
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
    ) -> PyResult<Self> {
        let board = parse_cards(board).map_err(value_error)?;
        let oop = Range::parse(oop_range).map_err(value_error)?;
        let ip = Range::parse(ip_range).map_err(value_error)?;
        let cfg = TreeConfig {
            pot,
            stack,
            bet_sizes: [bet_sizes.clone(), ip_bet_sizes.unwrap_or(bet_sizes)],
            raise_sizes: [raise_sizes.clone(), ip_raise_sizes.unwrap_or(raise_sizes)],
            max_bets,
            add_allin,
        };
        let game = Game::new(&board, [&oop, &ip], &cfg).map_err(value_error)?;
        Ok(RiverSolver { solver: Solver::new(game) })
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
    fn exploitability(&self) -> f64 {
        self.solver.exploitability() / self.solver.game.pot * 100.0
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

    /// player (0 = OOP, 1 = IP) のハンド一覧
    fn hands(&self, player: usize) -> PyResult<Vec<String>> {
        if player > 1 {
            return Err(value_error("player は 0 (OOP) か 1 (IP)".to_string()));
        }
        Ok(self.solver.game.hand_strings(player))
    }

    /// すべての手番ノードへの経路 (行動ラベルのリスト) の一覧
    fn action_paths(&self) -> Vec<Vec<String>> {
        self.solver.action_paths()
    }

    /// 経路 (例: ["check", "bet 50"]) で指定したノードの戦略・期待値。省略するとルート
    #[pyo3(signature = (path=vec![]))]
    fn node(&self, path: Vec<String>) -> PyResult<NodeView> {
        let v = self.solver.node_view(&path).map_err(value_error)?;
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
    m.add_class::<RiverSolver>()?;
    m.add_class::<NodeView>()?;
    Ok(())
}
