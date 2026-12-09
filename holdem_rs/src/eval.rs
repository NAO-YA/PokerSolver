//! 役判定。5〜7 枚のカードから「強いほど大きい」整数を返す。
//!
//! 値 = 役カテゴリ << 20 | タイブレーク用のランク列 (4 bit ずつ)
//! カテゴリ: 0 ハイカード, 1 ワンペア, 2 ツーペア, 3 スリーカード, 4 ストレート,
//!           5 フラッシュ, 6 フルハウス, 7 フォーカード, 8 ストレートフラッシュ

use crate::cards::Card;

pub const CATEGORY_SHIFT: u32 = 20;

#[inline]
fn hi(mask: u16) -> u32 {
    debug_assert!(mask != 0);
    15 - mask.leading_zeros()
}

/// ランクのビット集合から、ストレートの一番上のランクを返す (A-5 は 5 がトップ = 3)
#[inline]
fn straight_high(mask: u16) -> Option<u32> {
    let mut high = 12;
    while high >= 4 {
        if (mask >> (high - 4)) & 0x1F == 0x1F {
            return Some(high);
        }
        high -= 1;
    }
    const WHEEL: u16 = 0b1_0000_0000_1111; // A, 5, 4, 3, 2
    if mask & WHEEL == WHEEL {
        return Some(3);
    }
    None
}

/// ビット集合の上位 n 個のランクを 4 bit ずつ詰める (足りない分は 0)
#[inline]
fn top_ranks(mut mask: u16, n: usize) -> u32 {
    let mut out = 0;
    for _ in 0..n {
        out <<= 4;
        if mask != 0 {
            let r = hi(mask);
            out |= r;
            mask &= !(1 << r);
        }
    }
    out
}

pub fn evaluate(cards: &[Card]) -> u32 {
    debug_assert!(cards.len() >= 5 && cards.len() <= 7);
    let mut count = [0u8; 13];
    let mut suit_mask = [0u16; 4];
    for &c in cards {
        count[(c >> 2) as usize] += 1;
        suit_mask[(c & 3) as usize] |= 1 << (c >> 2);
    }
    let all = suit_mask[0] | suit_mask[1] | suit_mask[2] | suit_mask[3];

    // 7 枚以下では、フラッシュとフォーカード/フルハウスは同時に成立しない
    for &m in &suit_mask {
        if m.count_ones() >= 5 {
            return match straight_high(m) {
                Some(h) => (8 << CATEGORY_SHIFT) | h,
                None => (5 << CATEGORY_SHIFT) | top_ranks(m, 5),
            };
        }
    }

    let (mut quads, mut trips, mut pairs) = (0u16, 0u16, 0u16);
    for r in 0..13 {
        match count[r] {
            4 => quads |= 1 << r,
            3 => trips |= 1 << r,
            2 => pairs |= 1 << r,
            _ => {}
        }
    }

    if quads != 0 {
        let q = hi(quads);
        return (7 << CATEGORY_SHIFT) | (q << 4) | top_ranks(all & !(1 << q), 1);
    }
    if trips != 0 {
        let t = hi(trips);
        let rest = (trips & !(1 << t)) | pairs; // 2 組目のスリーカードはペアとして使える
        if rest != 0 {
            return (6 << CATEGORY_SHIFT) | (t << 4) | hi(rest);
        }
    }
    if let Some(h) = straight_high(all) {
        return (4 << CATEGORY_SHIFT) | h;
    }
    if trips != 0 {
        let t = hi(trips);
        return (3 << CATEGORY_SHIFT) | (t << 8) | top_ranks(all & !(1 << t), 2);
    }
    if pairs.count_ones() >= 2 {
        let p1 = hi(pairs);
        let p2 = hi(pairs & !(1 << p1));
        // キッカーは残り全部から選ぶ (3 組目のペアのランクも候補)
        let kicker = top_ranks(all & !(1 << p1) & !(1 << p2), 1);
        return (2 << CATEGORY_SHIFT) | (p1 << 8) | (p2 << 4) | kicker;
    }
    if pairs != 0 {
        let p = hi(pairs);
        return (1 << CATEGORY_SHIFT) | (p << 12) | top_ranks(all & !(1 << p), 3);
    }
    top_ranks(all, 5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::parse_cards;
    use std::collections::HashSet;

    fn ev(s: &str) -> u32 {
        evaluate(&parse_cards(s).unwrap())
    }

    #[test]
    fn ordering_examples() {
        // カテゴリの順序
        let ladder = [
            "AhKd9c7s3h", // ハイカード
            "2h2d3c4s6h", // ワンペア
            "2h2d3c3s4h", // ツーペア
            "2h2d2c3s4h", // スリーカード
            "Ah2d3c4s5h", // ストレート (A-5)
            "2h4h6h8hTh", // フラッシュ
            "2h2d2c3s3h", // フルハウス
            "2h2d2c2s3h", // フォーカード
            "Ah2h3h4h5h", // ストレートフラッシュ
        ];
        for w in ladder.windows(2) {
            assert!(ev(w[0]) < ev(w[1]), "{} < {}", w[0], w[1]);
        }
        for (i, h) in ladder.iter().enumerate() {
            assert_eq!(ev(h) >> CATEGORY_SHIFT, i as u32, "{h}");
        }
        // 同カテゴリ内のタイブレーク
        assert!(ev("Ah2d3c4s5h") < ev("2h3d4c5s6h")); // A-5 は一番弱いストレート
        assert!(ev("AhAdKcQsJh") > ev("AhAdKcQsTh")); // キッカー
        assert!(ev("KhKd2c2sAh") < ev("AhAd2c2s3h")); // 上のペアが優先
        assert!(ev("3h3d3c2s2h") < ev("4h4d4c2s2h"));
        assert_eq!(ev("AhKdQcJsTh"), ev("AdKcQsJhTc")); // スートは無関係
        // 7 枚: 3 組目のペアのランクがキッカーになる
        assert_eq!(ev("KhKdQcQs7h7d3c"), ev("KhKdQcQs7h"));
        // 7 枚: スリーカード 2 組はフルハウス
        assert_eq!(ev("KhKdKc7s7h7d3c"), ev("KhKdKc7s7h"));
        // 7 枚: ボードのストレートより手札のフラッシュ
        assert_eq!(ev("5h6h7h8d9cAhKh") >> CATEGORY_SHIFT, 5);
    }

    /// 5 枚の全 2,598,960 通りについて、役ごとの数と値の種類数 (7462) が既知の値と一致する
    #[test]
    fn five_card_counts() {
        let mut counts = [0u32; 9];
        let mut distinct = HashSet::new();
        for a in 0..52u8 {
            for b in a + 1..52 {
                for c in b + 1..52 {
                    for d in c + 1..52 {
                        for e in d + 1..52 {
                            let v = evaluate(&[a, b, c, d, e]);
                            counts[(v >> CATEGORY_SHIFT) as usize] += 1;
                            distinct.insert(v);
                        }
                    }
                }
            }
        }
        assert_eq!(counts, [1302540, 1098240, 123552, 54912, 10200, 5108, 3744, 624, 40]);
        assert_eq!(distinct.len(), 7462);
    }

    /// 7 枚の評価が「21 通りの 5 枚の組の最大値」と一致する (乱択 30 万手)
    #[test]
    fn seven_card_is_best_of_five() {
        let mut state = 12345u64;
        let mut next = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for _ in 0..300_000 {
            let mut deck: Vec<u8> = (0..52).collect();
            for i in 0..7 {
                let j = i + (next() % (52 - i as u64)) as usize;
                deck.swap(i, j);
            }
            let hand = &deck[..7];
            let mut best = 0;
            for i in 0..7 {
                for j in i + 1..7 {
                    let five: Vec<u8> =
                        (0..7).filter(|&k| k != i && k != j).map(|k| hand[k]).collect();
                    best = best.max(evaluate(&five));
                }
            }
            assert_eq!(evaluate(hand), best, "{hand:?}");
        }
    }

    /// 7 枚の全 133,784,560 通りの役ごとの数が既知の値と一致する (重いので --ignored で実行)
    #[test]
    #[ignore]
    fn seven_card_counts() {
        let mut counts = [0u64; 9];
        let mut h = [0u8; 7];
        fn rec(start: u8, depth: usize, h: &mut [u8; 7], counts: &mut [u64; 9]) {
            if depth == 7 {
                counts[(evaluate(h) >> CATEGORY_SHIFT) as usize] += 1;
                return;
            }
            for c in start..52 {
                h[depth] = c;
                rec(c + 1, depth + 1, h, counts);
            }
        }
        rec(0, 0, &mut h, &mut counts);
        assert_eq!(
            counts,
            [23294460, 58627800, 31433400, 6461620, 6180020, 4047644, 3473184, 224848, 41584]
        );
    }
}
