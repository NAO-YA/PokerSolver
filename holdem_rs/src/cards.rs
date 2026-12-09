//! カードの表現。カード = ランク * 4 + スート (0..52)。
//! ランク: 0 = 2, ..., 8 = T, 9 = J, 10 = Q, 11 = K, 12 = A / スート: 0 = c, 1 = d, 2 = h, 3 = s

pub type Card = u8;

pub const RANKS: &str = "23456789TJQKA";
pub const SUITS: &str = "cdhs";

pub fn rank_of_char(ch: char) -> Option<u8> {
    RANKS.find(ch.to_ascii_uppercase()).map(|i| i as u8)
}

pub fn suit_of_char(ch: char) -> Option<u8> {
    SUITS.find(ch.to_ascii_lowercase()).map(|i| i as u8)
}

pub fn parse_card(s: &str) -> Result<Card, String> {
    let ch: Vec<char> = s.chars().collect();
    if ch.len() == 2 {
        if let (Some(r), Some(su)) = (rank_of_char(ch[0]), suit_of_char(ch[1])) {
            return Ok(r * 4 + su);
        }
    }
    Err(format!("カードを解釈できません: '{s}' (例: As, Td, 7h)"))
}

pub fn card_to_string(c: Card) -> String {
    let r = RANKS.as_bytes()[(c >> 2) as usize] as char;
    let s = SUITS.as_bytes()[(c & 3) as usize] as char;
    format!("{r}{s}")
}

/// "Ks7h2d4c9s" や "Ks 7h 2d 4c 9s" を解釈する。重複カードはエラー。
pub fn parse_cards(s: &str) -> Result<Vec<Card>, String> {
    let ch: Vec<char> = s.chars().filter(|c| !c.is_whitespace() && *c != ',').collect();
    if ch.len() % 2 != 0 {
        return Err(format!("カード列を解釈できません: '{s}'"));
    }
    let mut cards = Vec::new();
    for pair in ch.chunks(2) {
        let c = parse_card(&pair.iter().collect::<String>())?;
        if cards.contains(&c) {
            return Err(format!("カードが重複しています: {}", card_to_string(c)));
        }
        cards.push(c);
    }
    Ok(cards)
}

/// 2 枚の手札を "AhKd" のように強いカードを先にして表示する
pub fn hand_to_string(c1: Card, c2: Card) -> String {
    let (hi, lo) = if c1 > c2 { (c1, c2) } else { (c2, c1) };
    format!("{}{}", card_to_string(hi), card_to_string(lo))
}
