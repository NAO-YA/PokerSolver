//! レンジ文字列の解析。
//!
//! 書式 (カンマ区切り、各項目に ":重み" を付けられる):
//!   AA, AKs, AKo, AK (スーテッド + オフスート), AhKh (特定のコンボ)
//!   TT+ (TT 以上のペア), ATs+ (ATs, AJs, AQs, AKs)
//!   QQ-99, A5s-A2s (同じ上のランク), T9s-76s (同じギャップ)
//!   例: "QQ-99,AKs,AQs:0.5,AhKh"

use crate::cards::{rank_of_char, suit_of_char, Card};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Pair,
    Suited,
    Offsuit,
    Any,
}

#[derive(Clone, Copy, Debug)]
struct Class {
    hi: u8,
    lo: u8,
    kind: Kind,
}

#[derive(Clone)]
pub struct Range {
    w: Vec<f32>, // 52 * 52, c1 < c2 の位置だけ使う
}

fn parse_class(s: &str) -> Result<Class, String> {
    let err = || format!("ハンドを解釈できません: '{s}' (例: AA, AKs, T9o, AhKh)");
    let ch: Vec<char> = s.chars().collect();
    if ch.len() < 2 || ch.len() > 3 {
        return Err(err());
    }
    let r1 = rank_of_char(ch[0]).ok_or_else(err)?;
    let r2 = rank_of_char(ch[1]).ok_or_else(err)?;
    let (hi, lo) = (r1.max(r2), r1.min(r2));
    let kind = match ch.get(2) {
        None => {
            if hi == lo {
                Kind::Pair
            } else {
                Kind::Any
            }
        }
        Some('s') | Some('S') if hi != lo => Kind::Suited,
        Some('o') | Some('O') if hi != lo => Kind::Offsuit,
        _ => return Err(err()),
    };
    Ok(Class { hi, lo, kind })
}

impl Range {
    pub fn empty() -> Range {
        Range { w: vec![0.0; 52 * 52] }
    }

    pub fn get(&self, c1: Card, c2: Card) -> f32 {
        let (a, b) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
        self.w[a as usize * 52 + b as usize]
    }

    pub fn set(&mut self, c1: Card, c2: Card, weight: f32) {
        let (a, b) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
        self.w[a as usize * 52 + b as usize] = weight;
    }

    /// 重みが正のコンボ (c1 < c2, 重み) を列挙する
    pub fn combos(&self) -> Vec<(Card, Card, f32)> {
        let mut out = Vec::new();
        for c1 in 0..52u8 {
            for c2 in c1 + 1..52 {
                let w = self.get(c1, c2);
                if w > 0.0 {
                    out.push((c1, c2, w));
                }
            }
        }
        out
    }

    fn add_class(&mut self, hi: u8, lo: u8, kind: Kind, weight: f32) {
        for s1 in 0..4u8 {
            for s2 in 0..4u8 {
                let include = match kind {
                    Kind::Pair => s1 < s2,
                    Kind::Suited => s1 == s2,
                    Kind::Offsuit => s1 != s2,
                    Kind::Any => true,
                };
                if include {
                    self.set(hi * 4 + s1, lo * 4 + s2, weight);
                }
            }
        }
    }

    pub fn parse(s: &str) -> Result<Range, String> {
        let mut range = Range::empty();
        for token in s.split(',') {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            let (body, weight) = match token.split_once(':') {
                Some((b, w)) => {
                    let w: f32 = w
                        .trim()
                        .parse()
                        .map_err(|_| format!("重みを解釈できません: '{token}'"))?;
                    if !(0.0..=1.0).contains(&w) {
                        return Err(format!("重みは 0〜1 で指定してください: '{token}'"));
                    }
                    (b.trim(), w)
                }
                None => (token, 1.0),
            };

            if let Some((a, b)) = body.split_once('-') {
                let (a, b) = (parse_class(a.trim())?, parse_class(b.trim())?);
                if a.kind != b.kind {
                    return Err(format!("範囲の両端の種類が違います: '{body}'"));
                }
                if a.kind == Kind::Pair {
                    for r in a.hi.min(b.hi)..=a.hi.max(b.hi) {
                        range.add_class(r, r, Kind::Pair, weight);
                    }
                } else if a.hi == b.hi {
                    for lo in a.lo.min(b.lo)..=a.lo.max(b.lo) {
                        range.add_class(a.hi, lo, a.kind, weight);
                    }
                } else if a.hi - a.lo == b.hi - b.lo {
                    let gap = a.hi - a.lo;
                    for hi in a.hi.min(b.hi)..=a.hi.max(b.hi) {
                        range.add_class(hi, hi - gap, a.kind, weight);
                    }
                } else {
                    return Err(format!("範囲を解釈できません: '{body}'"));
                }
            } else if let Some(base) = body.strip_suffix('+') {
                let c = parse_class(base.trim())?;
                if c.kind == Kind::Pair {
                    for r in c.hi..=12 {
                        range.add_class(r, r, Kind::Pair, weight);
                    }
                } else {
                    for lo in c.lo..c.hi {
                        range.add_class(c.hi, lo, c.kind, weight);
                    }
                }
            } else if body.chars().count() == 4 {
                let ch: Vec<char> = body.chars().collect();
                let err = || format!("コンボを解釈できません: '{body}' (例: AhKh)");
                let c1 = rank_of_char(ch[0]).ok_or_else(err)? * 4 + suit_of_char(ch[1]).ok_or_else(err)?;
                let c2 = rank_of_char(ch[2]).ok_or_else(err)? * 4 + suit_of_char(ch[3]).ok_or_else(err)?;
                if c1 == c2 {
                    return Err(err());
                }
                range.set(c1, c2, weight);
            } else {
                let c = parse_class(body)?;
                range.add_class(c.hi, c.lo, c.kind, weight);
            }
        }
        Ok(range)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::parse_card;

    fn n(s: &str) -> usize {
        Range::parse(s).unwrap().combos().len()
    }

    #[test]
    fn combo_counts() {
        assert_eq!(n("AA"), 6);
        assert_eq!(n("AKs"), 4);
        assert_eq!(n("AKo"), 12);
        assert_eq!(n("AK"), 16);
        assert_eq!(n("KA"), 16);
        assert_eq!(n("22+"), 13 * 6);
        assert_eq!(n("A2s+"), 12 * 4);
        assert_eq!(n("ATo+"), 4 * 12);
        assert_eq!(n("QQ-99"), 4 * 6);
        assert_eq!(n("99-QQ"), 4 * 6);
        assert_eq!(n("A5s-A2s"), 4 * 4);
        assert_eq!(n("T9s-76s"), 4 * 4);
        assert_eq!(n("AhKh"), 1);
        assert_eq!(n("AA, KK ,AKs"), 16);
        assert_eq!(n("AA,AA"), 6);
        assert_eq!(n("22+,A2+,K2+,Q2+,J2+,T2+,92+,82+,72+,62+,52+,42+,32"), 1326);
        assert_eq!(n(""), 0);
    }

    #[test]
    fn weights() {
        let r = Range::parse("AA:0.5,AKs,AhKh:0.25").unwrap();
        let c = |s| parse_card(s).unwrap();
        assert_eq!(r.get(c("Ah"), c("Ad")), 0.5);
        assert_eq!(r.get(c("Ks"), c("As")), 1.0);
        assert_eq!(r.get(c("Ah"), c("Kh")), 0.25); // 後に書いた方で上書き
        assert_eq!(r.get(c("Ah"), c("Kd")), 0.0);
    }

    #[test]
    fn errors() {
        for bad in ["AAs", "AX", "A", "AKs-QQ", "AKs-T8s", "AA:2", "AA:x", "AhAh", "AhKx"] {
            assert!(Range::parse(bad).is_err(), "{bad}");
        }
    }
}
