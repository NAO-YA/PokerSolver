"""
ホールデムのポストフロップソルバー (ヘッズアップ・ノーリミット、フロップ・ターン・リバーのどこからでも)

ボード・両者のレンジ・ポット・スタック・ベットサイズを与えると、ナッシュ均衡戦略を CFR で求める。
ボードが 3 枚ならフロップから、4 枚ならターンから、5 枚ならリバーから解く。
計算は Rust 製の holdem_rs が行う (ビルド方法は README.md)。

使い方:
  python3 holdem_solver.py                         # サンプルのリバーを解く
  python3 holdem_solver.py --board "Qs Jh 6d 3c"   # 同じ状況をターンから解く
  python3 holdem_solver.py --board "Qs Jh 6d" --compress   # フロップから解く (40 秒〜1 分。メモリ約 0.5 GB)
  python3 holdem_solver.py --board "Ks7h2d4c" --oop "QQ-88,AKs,AQs" --ip "AA-TT,KQs" \\
      --pot 100 --stack 200 --bet-sizes 33,75 --raise-sizes 100 --turn-bet-sizes 50

ベットサイズはストリートごとに変えられる (省略すると、フロップはターンと、ターンはリバーと同じ):
  --flop-bet-sizes 33 --turn-bet-sizes 66 --bet-sizes 50,100

フロップの簡易化戦略 (フロップから解くときだけ。選択肢を外すので木も小さくなる):
  --force-cbet                     # チェックされた IP は必ずベットする (レンジ全体で CB)
  --no-donk                        # OOP はフロップで自分からベットしない (チェックレイズはできる)

結果の見方 (--path で見る場所を指定。行動とカードをカンマで区切る):
  --path "check,bet 50"            # check -> bet 50 を受けた OOP の戦略
  --path "check,check"             # (フロップ/ターンから解いたとき) 次のカードごとのまとめ
  --path "check,check,9s"          # 次のカードが 9s のときの OOP の戦略
  --path "bet 50,call,9s,check"    # その先の IP の戦略
  --path "check,check,9s,check,check,2d"   # (フロップから) ターン 9s、リバー 2d
  --combos                         # 169 分類でまとめず、コンボ単位で表示

レンジの書式 (カンマ区切り、":重み" を付けられる):
  AA, AKs, AKo, AK, AhKh, TT+, ATs+, QQ-99, A5s-A2s, T9s-76s, AQs:0.5

期待値 (EV) は「開始時点からのチップの増減」で、ポットを取ると +ポット。
フロップからの計算は重い (ターンからの約 100 倍)。レンジを狭く、ベットサイズを少なくし、--compress を付けるとよい。
Ctrl-C で止めると、そこまでの結果を表示する。
"""
import argparse
import math
import sys
import time

import holdem_rs

RANKS = "23456789TJQKA"
SUITS = "cdhs"
PLAYERS = ["OOP", "IP"]
# ハンド別の表で、ノードのレンジに占める割合がこれ未満の行は表示しない
MIN_SHARE = 0.0005

DEFAULT_BOARD = "Qs Jh 6d 3c 2s"
DEFAULT_OOP = "QQ-22,AQs-A2s,KQs-K9s,QJs-Q9s,JTs-J9s,T9s-T8s,98s-97s,87s,76s,65s,AQo-ATo,KQo-KJo,QJo"
DEFAULT_IP = "AA-22,AKs-A2s,KQs-K8s,QJs-Q9s,JTs-J9s,T9s,98s,87s,76s,AKo-ATo,KQo-KJo,QJo"


def hand_class(combo: str) -> str:
    """"AhKh" -> "AKs", "AhKd" -> "AKo", "AhAd" -> "AA" """
    r1, s1, r2, s2 = combo
    if r1 == r2:
        return r1 + r2
    return r1 + r2 + ("s" if s1 == s2 else "o")


def percent_list(text):
    """"33,75" -> [0.33, 0.75] (None はそのまま)"""
    if text is None:
        return None
    return [float(x) / 100 for x in text.split(",") if x.strip()]


def overall_frequencies(node):
    """ノード全体での各行動の頻度 (到達確率で重み付け)"""
    total = sum(node.weight)
    if total <= 0:
        return [math.nan] * len(node.actions)
    return [
        sum(w * s[a] for w, s in zip(node.weight, node.strategy)) / total
        for a in range(len(node.actions))
    ]


def overall_ev(node) -> float:
    """手番プレイヤーの、このノードでの平均期待値"""
    total = sum(node.weight)
    if total <= 0:
        return math.nan
    return sum(w * e for w, e in zip(node.weight, node.ev) if w > 0) / total


def path_name(path) -> str:
    return " > ".join(path) if path else "(root)"


def street_root(solver, path):
    """path が属するストリートの最初のノードへの経路 (最後に配られたカードまで)"""
    for i in range(len(path), 0, -1):
        if solver.node_kind(path[: i - 1]) == "chance":
            return path[:i]
    return []


def print_overview(solver, root):
    title = "ツリー全体" if not root else f"{path_name(root)} 以降"
    print(f"=== {title} (到達率と行動の頻度) ===")
    rows = []
    for path in solver.action_paths(root):
        node = solver.node(path)
        freqs = overall_frequencies(node)
        if node.reach_prob > 0:
            actions = " | ".join(f"{a} {f:5.1%}" for a, f in zip(node.actions, freqs))
        else:
            actions = "(到達しない)"
        rows.append((node.reach_prob, PLAYERS[node.player], path_name(path), actions))
    width = max(len(r[2]) for r in rows)
    for reach, player, name, actions in rows:
        print(f"{reach:6.1%}  {player:<3}  {name:<{width}}  {actions}")
    if root:
        print("(到達率は、経路上のカードが配られたという条件付き)")
    print()


def print_node(solver, path, per_combo: bool):
    node = solver.node(path)
    freqs = overall_frequencies(node)
    print(f"=== {path_name(path)}: {PLAYERS[node.player]} の手番 (到達率 {node.reach_prob:.1%}) ===")
    if node.reach_prob <= 0:
        print("このノードには到達しません。\n")
        return
    print("全体: " + " | ".join(f"{a} {f:.1%}" for a, f in zip(node.actions, freqs)))

    # 行 = (名前, 重み, EV, 行動ごとの頻度)。169 分類でまとめるときは到達確率で加重平均する
    groups = {}
    for hand, w, ev, strat in zip(node.hands, node.weight, node.ev, node.strategy):
        if w <= 0:
            continue
        name = hand if per_combo else hand_class(hand)
        g = groups.setdefault(name, [0.0, 0.0, [0.0] * len(node.actions)])
        g[0] += w
        g[1] += w * ev
        for a, p in enumerate(strat):
            g[2][a] += w * p
    rows = [(name, w, ev / w, [p / w for p in strat]) for name, (w, ev, strat) in groups.items()]
    # ほとんど到達しないハンドは戦略が収束していないので省く
    shown = [r for r in rows if r[1] / node.reach_prob >= MIN_SHARE]
    hidden = len(rows) - len(shown)
    rows = sorted(shown, key=lambda r: (-r[2], r[0]))

    widths = [max(7, len(a)) for a in node.actions]
    header = f"{'hand':<5} {'range%':>6} {'EV':>8}  " + "  ".join(
        f"{a:>{w}}" for a, w in zip(node.actions, widths)
    )
    print(header)
    print("-" * len(header))
    for name, w, ev, strat in rows:
        cells = "  ".join(f"{p:>{wd}.1%}" for p, wd in zip(strat, widths))
        print(f"{name:<5} {w / node.reach_prob:>6.1%} {ev:>8.2f}  {cells}")
    if hidden:
        print(f"(このノードのレンジに占める割合が {MIN_SHARE:.2%} 未満の {hidden} 行は省略)")
    print()


def print_runouts(solver, path):
    """次のカードごとに、OOP の期待値と最初の行動の頻度をまとめる"""
    print(f"=== {path_name(path)} のあと: 次のカードごとのまとめ ===")
    cards = sorted(solver.children(path), key=lambda c: (-RANKS.index(c[0]), -SUITS.index(c[1])))
    nodes = [(card, solver.node(path + [card])) for card in cards]
    actions = nodes[0][1].actions
    widths = [max(7, len(a)) for a in actions]
    header = f"{'card':<4} {'reach':>6} {'OOP EV':>8}  " + "  ".join(
        f"{a:>{w}}" for a, w in zip(actions, widths)
    )
    print(header)
    print("-" * len(header))
    for card, node in nodes:
        if node.reach_prob <= 0:
            print(f"{card:<4} {node.reach_prob:>6.1%}  (到達しない)")
            continue
        cells = "  ".join(f"{f:>{w}.1%}" for f, w in zip(overall_frequencies(node), widths))
        print(f"{card:<4} {node.reach_prob:>6.1%} {overall_ev(node):>8.2f}  {cells}")
    print("(reach = そのカードが出た条件での、ここまでの経路の確率。行動は OOP の最初の行動)")
    print(f'カードを指定すると詳しく見られます: --path "{",".join(path + [cards[0]])}"\n')


def print_runouts_summary(runouts, isomorphism: bool):
    """スートの対称性で、配られるカードの場合分けがどれだけ減ったかを表示する"""
    if not runouts or not isomorphism:
        return
    names = {"turn": "ターンカード", "river": "リバーカード"}
    if len(runouts) == 2:
        names["river"] = "ターンとリバーの組"
    if all(used == total for _, used, total in runouts):
        print("スートの入れ替えで同じになるカードがないので、すべての場合を計算")
        return
    parts = [f"{names[street]} {total} 通り → {used} 通り" for street, used, total in runouts]
    print("スートが違うだけの場合をまとめて計算: " + "、".join(parts))


def main():
    parser = argparse.ArgumentParser(
        description="ホールデムのポストフロップソルバー (フロップ/ターン/リバー)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--board", default=DEFAULT_BOARD, help="ボード。3 枚ならフロップ、4 枚ならターン、5 枚ならリバーから解く")
    parser.add_argument("--oop", default=DEFAULT_OOP, help="OOP (先に行動する側) のレンジ")
    parser.add_argument("--ip", default=DEFAULT_IP, help="IP (後に行動する側) のレンジ")
    parser.add_argument("--pot", type=float, default=100.0, help="開始時のポット")
    parser.add_argument("--stack", type=float, default=200.0, help="開始時の有効スタック")
    parser.add_argument("--bet-sizes", default="50,100", help="リバーのベットサイズ (ポットに対する %%、カンマ区切り)")
    parser.add_argument("--raise-sizes", default="100", help="リバーのレイズサイズ (コール後のポットに対する %%)")
    parser.add_argument("--turn-bet-sizes", default=None, help="ターンのベットサイズ (省略時はリバーと同じ)")
    parser.add_argument("--turn-raise-sizes", default=None, help="ターンのレイズサイズ (省略時はリバーと同じ)")
    parser.add_argument("--ip-bet-sizes", default=None, help="IP だけ別のサイズにする場合 (リバーのベット)")
    parser.add_argument("--ip-raise-sizes", default=None, help="IP だけ別のサイズにする場合 (リバーのレイズ)")
    parser.add_argument("--ip-turn-bet-sizes", default=None, help="IP だけ別のサイズにする場合 (ターンのベット)")
    parser.add_argument("--ip-turn-raise-sizes", default=None, help="IP だけ別のサイズにする場合 (ターンのレイズ)")
    parser.add_argument("--flop-bet-sizes", default=None, help="フロップのベットサイズ (省略時はターンと同じ)")
    parser.add_argument("--flop-raise-sizes", default=None, help="フロップのレイズサイズ (省略時はターンと同じ)")
    parser.add_argument("--ip-flop-bet-sizes", default=None, help="IP だけ別のサイズにする場合 (フロップのベット)")
    parser.add_argument("--ip-flop-raise-sizes", default=None, help="IP だけ別のサイズにする場合 (フロップのレイズ)")
    parser.add_argument("--force-cbet", action="store_true",
                        help="フロップでチェックされた IP は必ずベットする (チェックを選択肢から外す。フロップから解くときだけ)")
    parser.add_argument("--no-donk", action="store_true",
                        help="OOP はフロップで自分からベットしない (チェックレイズはできる。フロップから解くときだけ)")
    parser.add_argument("--max-bets", type=int, default=3, help="1 ストリートあたりのベット + レイズの回数の上限")
    parser.add_argument("--no-allin", action="store_true", help="オールインを選択肢に自動で加えない")
    parser.add_argument("--iters", type=int, default=5000, help="反復回数の上限")
    parser.add_argument("--target", type=float, default=None,
                        help="ここまで下がったら止める (ポットに対する %%)。既定はリバー 0.02、ターン 0.1、フロップ 0.3")
    parser.add_argument("--max-memory-gb", type=float, default=8.0, help="これより多くのメモリが必要ならやめる")
    parser.add_argument("--compress", action="store_true",
                        help="学習データを 16 bit に圧縮する (メモリ半分。1 反復は 1〜3 割遅くなる)")
    parser.add_argument("--no-isomorphism", action="store_true",
                        help="スートが違うだけのカードをまとめない (検証用。遅くなる)")
    parser.add_argument("--path", default="", help='詳しく見る場所 (例: "check,bet 50" / "check,check,9s")')
    parser.add_argument("--combos", action="store_true", help="コンボ単位で表示する")
    args = parser.parse_args()

    try:
        solver = holdem_rs.Solver(
            board=args.board,
            oop_range=args.oop,
            ip_range=args.ip,
            pot=args.pot,
            stack=args.stack,
            bet_sizes=percent_list(args.bet_sizes),
            raise_sizes=percent_list(args.raise_sizes),
            max_bets=args.max_bets,
            add_allin=not args.no_allin,
            ip_bet_sizes=percent_list(args.ip_bet_sizes),
            ip_raise_sizes=percent_list(args.ip_raise_sizes),
            turn_bet_sizes=percent_list(args.turn_bet_sizes),
            turn_raise_sizes=percent_list(args.turn_raise_sizes),
            ip_turn_bet_sizes=percent_list(args.ip_turn_bet_sizes),
            ip_turn_raise_sizes=percent_list(args.ip_turn_raise_sizes),
            flop_bet_sizes=percent_list(args.flop_bet_sizes),
            flop_raise_sizes=percent_list(args.flop_raise_sizes),
            ip_flop_bet_sizes=percent_list(args.ip_flop_bet_sizes),
            ip_flop_raise_sizes=percent_list(args.ip_flop_raise_sizes),
            max_memory_gb=args.max_memory_gb,
            compress=args.compress,
            isomorphism=not args.no_isomorphism,
            force_cbet=args.force_cbet,
            no_donk=args.no_donk,
        )
        path = [p.strip() for p in args.path.split(",") if p.strip()]
        if not path:
            # --force-cbet / --no-donk などで選択肢が 1 つしかない手番は飛ばして、最初に選べる場所を見せる
            while solver.node_kind(path) == "action" and len(solver.children(path)) == 1:
                path.append(solver.children(path)[0])
        kind = solver.node_kind(path)  # 経路の間違いは解く前に知らせる
        if kind == "terminal":
            raise ValueError("--path の先でゲームが終わっています (手番か、カードが配られる場所を指定してください)")
    except ValueError as e:
        raise SystemExit(f"エラー: {e}")

    street = {3: "フロップ", 4: "ターン", 5: "リバー"}[len(solver.board)]
    target = args.target if args.target is not None else {3: 0.3, 4: 0.1, 5: 0.02}[len(solver.board)]
    print(f"ボード: {' '.join(solver.board)} ({street}から)   ポット: {args.pot:g}   スタック: {args.stack:g}")
    memory = f"{solver.memory_mb / 1024:.2f} GB" if solver.memory_mb >= 1024 else f"{solver.memory_mb:.1f} MB"
    print(
        f"OOP {len(solver.hands(0))} コンボ / IP {len(solver.hands(1))} コンボ / "
        f"手番ノード {solver.num_action_nodes} 個 / メモリ 約 {memory}"
        + (" (16 bit 圧縮)" if solver.compressed else "")
    )
    print_runouts_summary(solver.runouts, not args.no_isomorphism)
    forced = [text for on, text in [(args.force_cbet, "チェックされた IP は必ずベット (--force-cbet)"),
                                    (args.no_donk, "OOP はドンクベットしない (--no-donk)")] if on]
    if forced:
        print("フロップの制約: " + " / ".join(forced))

    # 少しずつ解いて、時間がかかるときは途中経過を表示する
    start = last_report = time.perf_counter()
    exploitability = math.inf
    interrupted = False
    try:
        while solver.iterations < args.iters and exploitability > target:
            exploitability = solver.solve(min(10, args.iters - solver.iterations))
            now = time.perf_counter()
            if now - last_report > 2.0:
                print(f"  反復 {solver.iterations} 回: {exploitability:.3f}% ({now - start:.0f} 秒)", file=sys.stderr)
                last_report = now
    except KeyboardInterrupt:
        interrupted = True
        print("  中断しました。ここまでの結果を表示します", file=sys.stderr)
        exploitability = solver.exploitability()
    elapsed = time.perf_counter() - start
    oop_ev, ip_ev = solver.ev()

    print(f"反復 {solver.iterations} 回 ({elapsed:.2f} 秒)   エクスプロイタビリティ: ポットの {exploitability:.3f}%")
    if exploitability > target:
        hint = "途中で止めたため" if interrupted else "--iters を増やしてください"
        print(f"  (目標 {target}% に届いていません。{hint})")
    print(f"期待値: OOP {oop_ev:.2f} / IP {ip_ev:.2f}\n")

    if kind == "chance":
        print_overview(solver, street_root(solver, path))
        print_runouts(solver, path)
    else:
        print_overview(solver, street_root(solver, path))
        print_node(solver, path, args.combos)


if __name__ == "__main__":
    main()
