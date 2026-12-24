//! Renderer-owned text selection over the retained page scene.
//!
//! Selection is stored as two logical anchors in page reading order. Each
//! anchor names a text node by its reading-order rank and a UTF-8 byte offset
//! in that node's displayed text. Anchors do not depend on zoom, panning, or
//! the current viewport, so highlights stay aligned when those change.

use onenote_core::Rect;
use onenote_render::{PageScene, ScenePrimitive};
use std::collections::HashMap;
use std::ops::Range;

/// Object replacement character used by the text layout for shaped math.
pub(crate) const OBJECT_REPLACEMENT: char = '\u{fffc}';
/// Replacement character used by the text layout for unsupported controls.
const REPLACEMENT: char = '\u{fffd}';

/// Caret position inside one displayed text node.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct TextPosition {
    /// Rank of the text node in [`ReadingOrder`].
    pub(crate) node: usize,
    /// UTF-8 byte offset in the node's displayed text.
    pub(crate) byte: usize,
}

/// Selection anchors. The anchor stays fixed while the focus moves.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct TextSelection {
    pub(crate) anchor: TextPosition,
    pub(crate) focus: TextPosition,
}

impl TextSelection {
    pub(crate) fn collapsed(position: TextPosition) -> Self {
        Self {
            anchor: position,
            focus: position,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.anchor == self.focus
    }

    /// Start and end positions in reading order.
    pub(crate) fn ordered(&self) -> (TextPosition, TextPosition) {
        if self.anchor <= self.focus {
            (self.anchor, self.focus)
        } else {
            (self.focus, self.anchor)
        }
    }

    /// Selected byte range inside one node whose displayed text is `text`.
    ///
    /// Offsets are clamped to the text and to UTF-8 character boundaries so a
    /// stale anchor can never split a multibyte character.
    pub(crate) fn node_range(&self, node: usize, text: &str) -> Option<Range<usize>> {
        let (start, end) = self.ordered();
        if node < start.node || node > end.node {
            return None;
        }
        let from = if node == start.node {
            floor_boundary(text, start.byte)
        } else {
            0
        };
        let to = if node == end.node {
            floor_boundary(text, end.byte)
        } else {
            text.len()
        };
        Some(from..to.max(from))
    }
}

/// Deterministic reading order of the text nodes in one scene.
///
/// Text nodes are grouped by their top-level source object (an outline or
/// other freeform container). Groups are ordered top-to-bottom, then
/// left-to-right, by their authored bounds. Inside a group, nodes keep the
/// scene builder's authored order. Authored bounds are used so the order does
/// not change when measured text heights change with zoom.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReadingOrder {
    /// Scene node indices in reading order.
    nodes: Vec<usize>,
    /// Reading-order rank indexed by scene node index (`None` for non-text
    /// nodes). Scene indices are dense, so a vector gives a direct lookup on
    /// every pointer event instead of hashing.
    rank: Vec<Option<usize>>,
}

impl ReadingOrder {
    pub(crate) fn new(scene: &PageScene) -> Self {
        let mut groups: Vec<(Rect, usize, Vec<usize>)> = Vec::new();
        let mut group_index = HashMap::new();
        for (index, node) in scene.nodes.iter().enumerate() {
            if !matches!(node.primitive, ScenePrimitive::Text { .. }) {
                continue;
            }
            let slot = *group_index
                .entry(node.source_object_id.clone())
                .or_insert_with(|| {
                    groups.push((node.bounds, index, Vec::new()));
                    groups.len() - 1
                });
            let group = &mut groups[slot];
            group.0 = group.0.union(node.bounds);
            group.2.push(index);
        }
        groups.sort_by(|left, right| {
            left.0
                .y
                .total_cmp(&right.0.y)
                .then(left.0.x.total_cmp(&right.0.x))
                .then(left.1.cmp(&right.1))
        });
        let nodes: Vec<usize> = groups.into_iter().flat_map(|group| group.2).collect();
        let mut rank = vec![None; scene.nodes.len()];
        for (position, index) in nodes.iter().enumerate() {
            rank[*index] = Some(position);
        }
        Self { nodes, rank }
    }

    pub(crate) fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Scene node index for a reading-order rank.
    pub(crate) fn scene_index(&self, rank: usize) -> Option<usize> {
        self.nodes.get(rank).copied()
    }

    /// Reading-order rank for a scene node index.
    pub(crate) fn rank(&self, scene_index: usize) -> Option<usize> {
        self.rank.get(scene_index).copied().flatten()
    }
}

/// Clean plain text for a displayed byte range.
///
/// Shaped math placeholders are replaced with the equation's linear Unicode
/// text, keyed by the placeholder's byte offset. Unsupported control markers
/// that the layout replaced with U+FFFD are omitted.
pub(crate) fn clean_text(display: &str, range: Range<usize>, math: &[(usize, &str)]) -> String {
    let start = floor_boundary(display, range.start);
    let end = floor_boundary(display, range.end).max(start);
    let mut output = String::with_capacity(end - start);
    for (offset, character) in display[start..end].char_indices() {
        match character {
            OBJECT_REPLACEMENT => {
                let byte = start + offset;
                if let Some((_, fallback)) = math.iter().find(|(at, _)| *at == byte) {
                    output.push_str(fallback);
                }
            }
            REPLACEMENT => {}
            _ => output.push(character),
        }
    }
    output
}

/// Join per-node selections in reading order, one paragraph per line.
pub(crate) fn join_paragraphs(parts: impl IntoIterator<Item = String>) -> String {
    parts.into_iter().collect::<Vec<_>>().join("\n")
}

/// Largest UTF-8 character boundary at or before `byte`, clamped to the text.
pub(crate) fn floor_boundary(text: &str, byte: usize) -> usize {
    let mut byte = byte.min(text.len());
    while !text.is_char_boundary(byte) {
        byte -= 1;
    }
    byte
}

#[cfg(test)]
mod tests {
    use super::{
        clean_text, floor_boundary, join_paragraphs, ReadingOrder, TextPosition, TextSelection,
    };
    use onenote_core::{Color, ObjectId, PageId, Rect, TextAlignment, TextBlock, TextStyle};
    use onenote_render::{
        AccessibilityRole, AccessibilitySemantics, PageScene, SceneNode, SceneNodeId,
        ScenePrimitive,
    };
    use std::sync::Arc;

    fn position(node: usize, byte: usize) -> TextPosition {
        TextPosition { node, byte }
    }

    #[test]
    fn backwards_selection_orders_its_anchors() {
        let selection = TextSelection {
            anchor: position(2, 4),
            focus: position(0, 1),
        };
        assert_eq!(selection.ordered(), (position(0, 1), position(2, 4)));
        assert!(!selection.is_empty());
        assert!(TextSelection::collapsed(position(1, 3)).is_empty());
    }

    #[test]
    fn node_ranges_cover_partial_ends_and_full_middles() {
        let selection = TextSelection {
            anchor: position(0, 2),
            focus: position(2, 3),
        };
        assert_eq!(selection.node_range(0, "first"), Some(2..5));
        assert_eq!(selection.node_range(1, "middle"), Some(0..6));
        assert_eq!(selection.node_range(2, "last line"), Some(0..3));
        assert_eq!(selection.node_range(3, "after"), None);
    }

    #[test]
    fn node_ranges_never_split_multibyte_characters() {
        // "é" is two bytes and "😀" is four bytes in UTF-8.
        let text = "é😀x";
        let selection = TextSelection {
            anchor: position(0, 1),
            focus: position(0, 4),
        };
        assert_eq!(selection.node_range(0, text), Some(0..2));
        assert_eq!(floor_boundary(text, 99), text.len());
        assert_eq!(floor_boundary(text, 5), 2);
    }

    #[test]
    fn clean_text_substitutes_math_and_drops_control_markers() {
        let display = "1. a\u{fffc}b\u{fffd}c";
        let math_at = display.find('\u{fffc}').unwrap();
        let copied = clean_text(display, 0..display.len(), &[(math_at, "x² + 1")]);
        assert_eq!(copied, "1. ax² + 1bc");
    }

    #[test]
    fn clean_text_omits_unmatched_object_placeholders() {
        assert_eq!(clean_text("a\u{fffc}b", 0..5, &[]), "ab");
    }

    #[test]
    fn paragraphs_join_with_line_breaks() {
        assert_eq!(
            join_paragraphs(["one".to_owned(), "two".to_owned()]),
            "one\ntwo"
        );
    }

    #[test]
    fn reading_order_groups_containers_and_orders_them_spatially() {
        // Two side-by-side outlines at the same height plus one lower outline.
        // Scene order (stacking) deliberately differs from reading order.
        let scene = scene(vec![
            text_node("low", "c", 0.0, 100.0),
            text_node("right", "b", 200.0, 0.0),
            text_node("left", "a", 0.0, 0.0),
            text_node("left", "a", 0.0, 20.0),
            fill_node(),
        ]);
        let order = ReadingOrder::new(&scene);
        assert_eq!(order.len(), 4);
        let ranks: Vec<_> = (0..order.len())
            .map(|rank| order.scene_index(rank).unwrap())
            .collect();
        assert_eq!(ranks, vec![2, 3, 1, 0]);
        assert_eq!(order.rank(1), Some(2));
        assert_eq!(order.rank(4), None);
    }

    fn scene(nodes: Vec<SceneNode>) -> PageScene {
        PageScene {
            page_id: PageId::new("page"),
            bounds: Rect::default(),
            nodes,
            hit_regions: Vec::new(),
            diagnostics: Vec::new(),
        }
    }

    fn text_node(object: &str, text: &str, x: f32, y: f32) -> SceneNode {
        SceneNode {
            id: SceneNodeId(format!("{object}-{y}")),
            source_object_id: ObjectId::new(object),
            bounds: Rect {
                x,
                y,
                width: 100.0,
                height: 10.0,
            },
            flow_path: Vec::new(),
            z_index: 0,
            primitive: ScenePrimitive::Text {
                block: Arc::new(TextBlock {
                    text: text.to_owned(),
                    base_style: TextStyle::default(),
                    runs: Vec::new(),
                    math: Vec::new(),
                    links: Vec::new(),
                    alignment: TextAlignment::Left,
                    space_before: 0.0,
                    space_after: 0.0,
                    line_spacing: None,
                }),
                marker: None,
            },
            accessibility: accessibility(),
        }
    }

    fn fill_node() -> SceneNode {
        SceneNode {
            id: SceneNodeId("fill".to_owned()),
            source_object_id: ObjectId::new("fill"),
            bounds: Rect::default(),
            flow_path: Vec::new(),
            z_index: 0,
            primitive: ScenePrimitive::Fill {
                color: Color {
                    red: 0,
                    green: 0,
                    blue: 0,
                    alpha: 0,
                },
                corner_radius: 0.0,
            },
            accessibility: accessibility(),
        }
    }

    fn accessibility() -> AccessibilitySemantics {
        AccessibilitySemantics {
            role: AccessibilityRole::Decoration,
            label: String::new(),
            description: None,
        }
    }
}
