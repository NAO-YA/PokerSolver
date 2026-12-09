//! テキサスホールデムのポストフロップソルバー (ターン開始またはリバー開始)。
//!
//! - cards : カードの表現と文字列変換
//! - eval  : 役判定
//! - range : レンジ文字列の解析
//! - tree  : ベッティングツリー (ターン -> リバーのチャンスノードを含む)
//! - solver: ベクトル化 CFR と最適反応 (リバーカードごとに並列)

pub mod cards;
pub mod eval;
pub mod range;
pub mod solver;
pub mod tree;

#[cfg(feature = "python")]
mod python;
