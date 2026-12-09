"""
AKQ ゲームの CFR (Counterfactual Regret Minimization) 実装

ルール (The Mathematics of Poker の AKQ ゲーム):
  - デッキは A, K, Q の 3 枚。各プレイヤーに 1 枚ずつ配る (A > K > Q)。
  - 両者がアンティを出し、ポットは POT 単位。ベット額は 1 単位。
  - P1 が先に行動: check か bet。
      check -> 即ショーダウン。強いカードがポットを取る。
      bet   -> P2 が fold か call。
                 fold -> P1 がポットを取る。
                 call -> ショーダウン。勝者がポット + ベットを取る。

理論解 (ポット = P、ベット = 1 のとき):
  - P1: A は常に bet、K は常に check、Q は確率 1/(P+1) で bet (ブラフ)。
  - P2: A は常に call、Q は常に fold、K は確率 (P-1)/(P+1) で call。
  - ゲーム値 (P1 の期待利得) = (P-1) / (6(P+1))   (P=2 のとき 1/18)

使い方:
  python3 akq_cfr.py --iters 100000 --pot 2
"""
import argparse
import random
from typing import Dict, List

CARDS = ["A", "K", "Q"]
RANK = {"A": 2, "K": 1, "Q": 0}
ACTIONS_P1 = ["check", "bet"]
ACTIONS_P2 = ["fold", "call"]


class Node:
    """情報集合 1 つ分の累積リグレットと累積戦略を保持する"""

    def __init__(self, key: str, actions: List[str]):
        self.key = key
        self.actions = actions
        self.regret_sum = [0.0] * len(actions)
        self.strategy_sum = [0.0] * len(actions)

    def current_strategy(self, reach_weight: float) -> List[float]:
        """リグレットマッチングで現在の戦略を求め、到達確率で重み付けして累積する"""
        positive = [max(r, 0.0) for r in self.regret_sum]
        total = sum(positive)
        n = len(self.actions)
        strategy = [p / total for p in positive] if total > 0 else [1.0 / n] * n
        for i, p in enumerate(strategy):
            self.strategy_sum[i] += reach_weight * p
        return strategy

    def average_strategy(self) -> List[float]:
        total = sum(self.strategy_sum)
        n = len(self.actions)
        if total > 0:
            return [s / total for s in self.strategy_sum]
        return [1.0 / n] * n


class AKQGame:
    def __init__(self, pot: float = 2.0, bet: float = 1.0):
        self.pot = pot
        self.bet = bet
        self.nodes: Dict[str, Node] = {}

    # ---- ゲーム木 -------------------------------------------------------
    def terminal_payoff(self, cards: List[str], history: str) -> float:
        """履歴が終端のとき P1 の利得を返す。終端でなければ None"""
        p1_wins = RANK[cards[0]] > RANK[cards[1]]
        half_pot = self.pot / 2  # 各自が出したアンティ
        if history == "check":
            return half_pot if p1_wins else -half_pot
        if history == "bet,fold":
            return half_pot
        if history == "bet,call":
            return half_pot + self.bet if p1_wins else -(half_pot + self.bet)
        return None

    def get_node(self, card: str, history: str) -> Node:
        key = f"{card}:{history}"
        if key not in self.nodes:
            actions = ACTIONS_P1 if history == "" else ACTIONS_P2
            self.nodes[key] = Node(key, actions)
        return self.nodes[key]

    # ---- CFR ----------------------------------------------------------
    def cfr(self, cards: List[str], history: str, p1_reach: float, p2_reach: float) -> float:
        """P1 視点の反事実的効用を返す (vanilla CFR, chance sampling)"""
        payoff = self.terminal_payoff(cards, history)
        if payoff is not None:
            return payoff

        player = 0 if history == "" else 1
        node = self.get_node(cards[player], history)
        my_reach = p1_reach if player == 0 else p2_reach
        strategy = node.current_strategy(my_reach)

        action_utils = []
        node_util = 0.0
        for i, action in enumerate(node.actions):
            next_history = action if history == "" else f"{history},{action}"
            if player == 0:
                u = self.cfr(cards, next_history, p1_reach * strategy[i], p2_reach)
            else:
                u = self.cfr(cards, next_history, p1_reach, p2_reach * strategy[i])
            action_utils.append(u)
            node_util += strategy[i] * u

        # 相手の到達確率で重み付けした反事実リグレットを累積
        opp_reach = p2_reach if player == 0 else p1_reach
        for i in range(len(node.actions)):
            regret = action_utils[i] - node_util
            if player == 1:
                regret = -regret  # P2 の利得は P1 の符号反転
            node.regret_sum[i] += opp_reach * regret
        return node_util

    def train(self, iterations: int, seed: int = 0) -> float:
        rng = random.Random(seed)
        total_util = 0.0
        for _ in range(iterations):
            cards = CARDS[:]
            rng.shuffle(cards)
            total_util += self.cfr(cards, "", 1.0, 1.0)
        return total_util / iterations

    # ---- 評価 ----------------------------------------------------------
    def expected_value(self) -> float:
        """平均戦略同士で対戦したときの P1 の期待利得 (配牌は一様)"""
        total = 0.0
        deals = [(a, b) for a in CARDS for b in CARDS if a != b]
        for c1, c2 in deals:
            s1 = self.nodes[f"{c1}:"].average_strategy()
            s2 = self.nodes[f"{c2}:bet"].average_strategy()
            ev = s1[0] * self.terminal_payoff([c1, c2], "check")
            ev += s1[1] * (
                s2[0] * self.terminal_payoff([c1, c2], "bet,fold")
                + s2[1] * self.terminal_payoff([c1, c2], "bet,call")
            )
            total += ev
        return total / len(deals)

    def theoretical(self) -> Dict[str, float]:
        p = self.pot / self.bet
        return {
            "P1 Q bet (bluff)": 1 / (p + 1),
            "P2 K call": (p - 1) / (p + 1),
            "game value": self.bet * (p - 1) / (6 * (p + 1)),
        }


def main():
    parser = argparse.ArgumentParser(description="AKQ ゲームの CFR")
    parser.add_argument("--iters", type=int, default=100000, help="反復回数")
    parser.add_argument("--pot", type=float, default=2.0, help="初期ポット (アンティ合計)")
    parser.add_argument("--bet", type=float, default=1.0, help="ベット額")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    game = AKQGame(pot=args.pot, bet=args.bet)
    avg_util = game.train(args.iters, seed=args.seed)

    print(f"反復回数: {args.iters}  ポット: {args.pot}  ベット: {args.bet}")
    print(f"学習中の平均利得 (P1): {avg_util:+.4f}")
    print(f"平均戦略での期待利得 (P1): {game.expected_value():+.4f}\n")

    print("--- P1 の戦略 (先手) ---")
    for card in CARDS:
        s = game.nodes[f"{card}:"].average_strategy()
        print(f"  {card}: check={s[0]:.3f}  bet={s[1]:.3f}")

    print("--- P2 の戦略 (ベットに対して) ---")
    for card in CARDS:
        s = game.nodes[f"{card}:bet"].average_strategy()
        print(f"  {card}: fold={s[0]:.3f}  call={s[1]:.3f}")

    print("\n--- 理論解との比較 ---")
    th = game.theoretical()
    q_bet = game.nodes["Q:"].average_strategy()[1]
    k_call = game.nodes["K:bet"].average_strategy()[1]
    print(f"  P1 Q bet : CFR={q_bet:.3f}  理論={th['P1 Q bet (bluff)']:.3f}")
    print(f"  P2 K call: CFR={k_call:.3f}  理論={th['P2 K call']:.3f}")
    print(f"  ゲーム値 : CFR={game.expected_value():+.4f}  理論={th['game value']:+.4f}")


if __name__ == "__main__":
    main()
