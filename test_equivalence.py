"""Python 版と Rust 版 (akq_rs) が同じ配牌列で同じ数値を出すことを確かめるテスト

  python3 test_equivalence.py
"""
import math
import random

import akq_rs
from akq_cfr import CARDS, AKQGame


def check(pot: float, bet: float, n: int = 20000, seed: int = 1) -> None:
    rng = random.Random(seed)
    deals = []
    for _ in range(n):
        cards = CARDS[:]
        rng.shuffle(cards)
        deals.append((cards[0], cards[1]))

    py = AKQGame(pot=pot, bet=bet)
    py_util = sum(py.cfr(list(d), "", 1.0, 1.0) for d in deals) / n

    rs = akq_rs.AKQGame(pot=pot, bet=bet)
    rs_util = rs.train_deals(deals)

    assert math.isclose(py_util, rs_util, rel_tol=1e-12, abs_tol=1e-12), (py_util, rs_util)
    rs_sums = rs.node_sums()
    assert set(rs_sums) == set(py.nodes), (set(rs_sums), set(py.nodes))
    for key, node in py.nodes.items():
        regret, strat = rs_sums[key]
        for a, b in zip(node.regret_sum + node.strategy_sum, regret + strat):
            assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9), (key, a, b)
    assert math.isclose(py.expected_value(), rs.expected_value(), rel_tol=1e-9, abs_tol=1e-12)
    print(f"OK pot={pot} bet={bet}: util={rs_util:+.6f} ev={rs.expected_value():+.6f}")


if __name__ == "__main__":
    for pot, bet in [(2.0, 1.0), (3.0, 1.0), (1.0, 2.0), (5.0, 0.5)]:
        check(pot, bet)
