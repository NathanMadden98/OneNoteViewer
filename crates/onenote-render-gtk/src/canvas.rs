use crate::image_cache::{self, DecodedImage, ImageDecodeFailure, MAX_TEXTURE_CACHE_BYTES};
use crate::math_cache::{self, MathKey, MathSize, TypstMathBackend};
use crate::resolved_layout::ResolvedLayout;
use crate::selection::{ReadingOrder, TextPosition, TextSelection};
use crate::text;
use crate::worker_pool::Generation;
use crate::{FindMatch, FindOptions, FindTextRange};
use gtk::gdk;
use gtk::glib;
use gtk::graphene;
use gtk::prelude::*;
use gtk::subclass::prelude::*;
use num_traits::ToPrimitive;
use onenote_core::{Color, MathSpan, Rect, ResourceId, ResourceStatus, ResourceStore, TextStyle};
use onenote_render::{
    HitAction, MathLayoutBackend, PageScene, SceneNode, SceneNodeId, ScenePrimitive,
};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::OnceLock;

const CANVAS_MARGIN: f32 = 32.0;
const VIEWPORT_OVERSCAN: f32 = 256.0;
/// Pointer travel, in widget pixels, before a press becomes a drag selection.
///
/// Small hand jitter during an ordinary click must not start a selection or
/// suppress link activation, so movement below this distance is ignored.
const SELECTION_DRAG_THRESHOLD: f64 = 4.0;
/// Width, in widget pixels, of the band inside each viewport edge where a
/// selection drag starts scrolling. A band inside the edge (rather than only
/// past it) matters when the window is maximized and the pointer cannot leave.
const AUTOSCROLL_EDGE: f64 = 24.0;
/// Scroll distance per tick for each pixel the pointer is into the edge band
/// or beyond it, so pushing further scrolls faster.
const AUTOSCROLL_SPEED: f64 = 0.5;
/// Upper bound on scroll distance per tick, keeping fast drags controllable.
const AUTOSCROLL_MAX_STEP: f64 = 48.0;
/// Frame duration, in microseconds, that the auto-scroll speeds are tuned for
/// (60 Hz). Steps scale by the real frame time so the scroll rate is the same
/// on 60 Hz and high-refresh displays.
const AUTOSCROLL_REFERENCE_FRAME_US: f64 = 16_667.0;
/// Default page zoom scale (100%).
pub const DEFAULT_ZOOM: f32 = 1.0;
/// Smallest supported page zoom scale (25%).
pub const MIN_ZOOM: f32 = 0.25;
/// Largest supported page zoom scale (400%).
pub const MAX_ZOOM: f32 = 4.0;
type ActionHandler = Rc<dyn Fn(HitAction)>;

#[derive(Default)]
struct FindHighlights {
    matches: Vec<FindMatch>,
    active: Option<usize>,
    highlight_all: bool,
}

mod imp {
    use super::{
        gdk, glib, ActionHandler, Arc, AtomicU64, Cell, FindHighlights, HashMap, HashSet,
        ImageDecodeFailure, MathKey, MathLayoutBackend, OnceLock, PageScene, Rc, ReadingOrder,
        RefCell, ResolvedLayout, ResourceId, ResourceStore, SceneNodeId, TextSelection,
        TypstMathBackend, CANVAS_MARGIN, DEFAULT_ZOOM, MAX_ZOOM, MIN_ZOOM,
        SELECTION_DRAG_THRESHOLD,
    };
    use gtk::prelude::*;
    use gtk::subclass::prelude::ObjectSubclassIsExt;
    use gtk::subclass::prelude::*;

    pub struct PageCanvas {
        pub(super) scene: RefCell<Option<Arc<PageScene>>>,
        pub(super) resources: RefCell<Option<Arc<ResourceStore>>>,
        pub(super) zoom: Cell<f32>,
        pub(super) default_text_color: RefCell<gdk::RGBA>,
        pub(super) action_handler: RefCell<Option<ActionHandler>>,
        pub(super) hovered_attachment: RefCell<Option<ResourceId>>,
        pub(super) focused_attachment: Cell<Option<usize>>,
        pub(super) text_layouts: RefCell<HashMap<SceneNodeId, Rc<crate::text::TextLayout>>>,
        pub(super) resolved_layout: RefCell<Option<CachedResolvedLayout>>,
        pub(super) layout_generation: Cell<u64>,
        pub(super) textures: RefCell<HashMap<ResourceId, CachedTexture>>,
        pub(super) pending: RefCell<HashSet<ResourceId>>,
        pub(super) failed: RefCell<HashMap<ResourceId, ImageDecodeFailure>>,
        pub(super) texture_bytes: Cell<usize>,
        /// Shared with queued background jobs, which skip themselves once
        /// this changes (see `worker_pool::Generation`).
        pub(super) texture_generation: Arc<AtomicU64>,
        pub(super) math_textures: RefCell<HashMap<MathKey, CachedMathTexture>>,
        pub(super) math_pending: RefCell<HashSet<MathKey>>,
        pub(super) math_errors: RefCell<HashMap<MathKey, String>>,
        pub(super) math_texture_bytes: Cell<usize>,
        pub(super) math_backend: RefCell<Arc<dyn MathLayoutBackend>>,
        /// Shared with queued background jobs, which skip themselves once
        /// this changes (see `worker_pool::Generation`).
        pub(super) math_generation: Arc<AtomicU64>,
        pub(super) find_highlights: RefCell<FindHighlights>,
        /// Current selection anchors. `Some` with equal anchors is a caret:
        /// it remembers where a later Shift+click extends from, but selects
        /// nothing and draws no highlight.
        pub(super) selection: Cell<Option<TextSelection>>,
        /// Reading order for the current scene. It depends only on authored
        /// scene geometry, so it is built once per scene, not per zoom level.
        pub(super) reading_order: RefCell<Option<Rc<ReadingOrder>>>,
        /// Whether the current primary-button press turned into a drag. The
        /// click release checks it so finishing a drag over a link does not
        /// also open that link.
        pub(super) selection_dragged: Cell<bool>,
        /// Last drag pointer position relative to the visible viewport, or
        /// `None` when no selection drag is active. Viewport-relative storage
        /// lets the auto-scroll timer keep extending the selection while the
        /// pointer is held still and the page moves underneath it.
        pub(super) autoscroll_pointer: Cell<Option<(f64, f64)>>,
        /// Whether the auto-scroll timer is installed, so motion events do not
        /// stack duplicate timers.
        pub(super) autoscroll_running: Cell<bool>,
        /// Frame-clock time of the previous auto-scroll tick, in microseconds.
        pub(super) autoscroll_last_frame: Cell<Option<i64>>,
        #[cfg(test)]
        pub(super) viewport_redraw_requests: Cell<u64>,
    }

    impl Default for PageCanvas {
        fn default() -> Self {
            Self {
                scene: RefCell::default(),
                resources: RefCell::default(),
                zoom: Cell::new(DEFAULT_ZOOM),
                default_text_color: RefCell::new(gdk::RGBA::BLACK),
                action_handler: RefCell::default(),
                hovered_attachment: RefCell::default(),
                focused_attachment: Cell::default(),
                text_layouts: RefCell::default(),
                resolved_layout: RefCell::default(),
                layout_generation: Cell::default(),
                textures: RefCell::default(),
                pending: RefCell::default(),
                failed: RefCell::default(),
                texture_bytes: Cell::default(),
                texture_generation: Arc::default(),
                math_textures: RefCell::default(),
                math_pending: RefCell::default(),
                math_errors: RefCell::default(),
                math_texture_bytes: Cell::default(),
                math_backend: RefCell::new(Arc::new(TypstMathBackend::new())),
                math_generation: Arc::default(),
                find_highlights: RefCell::default(),
                selection: Cell::default(),
                reading_order: RefCell::default(),
                selection_dragged: Cell::default(),
                autoscroll_pointer: Cell::default(),
                autoscroll_running: Cell::default(),
                autoscroll_last_frame: Cell::default(),
                #[cfg(test)]
                viewport_redraw_requests: Cell::default(),
            }
        }
    }

    #[glib::object_subclass]
    impl ObjectSubclass for PageCanvas {
        const NAME: &'static str = "OneNotePageCanvas";
        type Type = super::PageCanvas;
        type ParentType = gtk::Widget;
    }

    impl ObjectImpl for PageCanvas {
        fn properties() -> &'static [glib::ParamSpec] {
            static PROPERTIES: OnceLock<Vec<glib::ParamSpec>> = OnceLock::new();
            PROPERTIES.get_or_init(|| {
                vec![glib::ParamSpecFloat::builder("zoom")
                    .minimum(MIN_ZOOM)
                    .maximum(MAX_ZOOM)
                    .default_value(DEFAULT_ZOOM)
                    .read_only()
                    .explicit_notify()
                    .build()]
            })
        }

        /// `selection-changed` lets hosts enable or disable copy commands
        /// without polling. It fires only when the selected range changes,
        /// not when a click merely moves the caret.
        fn signals() -> &'static [glib::subclass::Signal] {
            static SIGNALS: OnceLock<Vec<glib::subclass::Signal>> = OnceLock::new();
            SIGNALS
                .get_or_init(|| vec![glib::subclass::Signal::builder("selection-changed").build()])
        }

        /// Unparent child widgets, which are host popovers such as a context
        /// menu (see `size_allocate`). GTK requires custom widgets to release
        /// their children explicitly.
        fn dispose(&self) {
            while let Some(child) = self.obj().first_child() {
                child.unparent();
            }
        }

        fn property(&self, _id: usize, spec: &glib::ParamSpec) -> glib::Value {
            match spec.name() {
                "zoom" => self.zoom.get().to_value(),
                _ => unimplemented!(),
            }
        }

        fn constructed(&self) {
            self.parent_constructed();
            let object = self.obj();
            object.set_focusable(true);
            object.set_overflow(gtk::Overflow::Hidden);
            let click = gtk::GestureClick::new();
            click.set_button(gdk::BUTTON_PRIMARY);
            // Selection starts on press so double- and triple-click word and
            // paragraph selection appear immediately. GTK counts consecutive
            // presses for us. Focus moves to the canvas so its Ctrl+C/Ctrl+A
            // shortcuts and Escape apply to the page.
            let weak = object.downgrade();
            click.connect_pressed(move |gesture, presses, x, y| {
                if let Some(object) = weak.upgrade() {
                    let extend = gesture
                        .current_event_state()
                        .contains(gdk::ModifierType::SHIFT_MASK);
                    object.grab_focus();
                    object.press_selection_at(x, y, presses, extend);
                }
            });
            // Links and attachments still activate on release, as before,
            // unless this press was used to drag out a selection.
            let weak = object.downgrade();
            click.connect_released(move |_, _, x, y| {
                if let Some(object) = weak.upgrade() {
                    if !object.imp().selection_dragged.get() {
                        object.activate_at(x, y);
                    }
                }
            });
            object.add_controller(click);
            // A separate primary-button drag gesture moves the selection
            // focus. Panning stays on the middle button (see `PageView`), so
            // the two never compete for the same button.
            let drag = gtk::GestureDrag::new();
            drag.set_button(gdk::BUTTON_PRIMARY);
            let weak = object.downgrade();
            drag.connect_drag_update(move |gesture, offset_x, offset_y| {
                let Some(object) = weak.upgrade() else {
                    return;
                };
                if !object.imp().selection_dragged.get()
                    && offset_x.hypot(offset_y) < SELECTION_DRAG_THRESHOLD
                {
                    return;
                }
                if let Some((start_x, start_y)) = gesture.start_point() {
                    object.drag_selection_to(start_x + offset_x, start_y + offset_y);
                    object.track_autoscroll_pointer(start_x + offset_x, start_y + offset_y);
                }
            });
            // Releasing or cancelling the drag stops auto-scroll on the next
            // tick by clearing the pointer the timer reads.
            let weak = object.downgrade();
            drag.connect_drag_end(move |_, _, _| {
                if let Some(object) = weak.upgrade() {
                    object.imp().autoscroll_pointer.set(None);
                }
            });
            let weak = object.downgrade();
            drag.connect_cancel(move |_, _| {
                if let Some(object) = weak.upgrade() {
                    object.imp().autoscroll_pointer.set(None);
                }
            });
            object.add_controller(drag);
            let motion = gtk::EventControllerMotion::new();
            let weak = object.downgrade();
            motion.connect_motion(move |_, x, y| {
                if let Some(object) = weak.upgrade() {
                    object.update_pointer_at(x, y);
                }
            });
            let weak = object.downgrade();
            motion.connect_leave(move |_| {
                if let Some(object) = weak.upgrade() {
                    object.set_cursor_from_name(None);
                    object.set_tooltip_text(None);
                    object.set_hovered_attachment(None);
                }
            });
            object.add_controller(motion);
            let keys = gtk::EventControllerKey::new();
            let weak = object.downgrade();
            keys.connect_key_pressed(move |_, key, _, _| {
                let Some(object) = weak.upgrade() else {
                    return glib::Propagation::Proceed;
                };
                if matches!(key, gdk::Key::Return | gdk::Key::KP_Enter | gdk::Key::space) {
                    if object.activate_focused_attachment() {
                        return glib::Propagation::Stop;
                    }
                } else if key == gdk::Key::Escape {
                    object.imp().focused_attachment.set(None);
                    // Escape dismisses the selection, matching text widgets.
                    object.clear_selection();
                    object.queue_draw();
                }
                glib::Propagation::Proceed
            });
            object.add_controller(keys);
        }
    }

    impl WidgetImpl for PageCanvas {
        fn focus(&self, direction: gtk::DirectionType) -> bool {
            if matches!(
                direction,
                gtk::DirectionType::TabForward | gtk::DirectionType::TabBackward
            ) && self.obj().move_attachment_focus(direction)
            {
                return true;
            }
            self.parent_focus(direction)
        }

        fn measure(&self, orientation: gtk::Orientation, _for_size: i32) -> (i32, i32, i32, i32) {
            let Some(scene) = self.scene.borrow().clone() else {
                return (1, 1, -1, -1);
            };
            let resolved = self.obj().resolved_layout(&scene);
            let logical = match orientation {
                gtk::Orientation::Horizontal => resolved.bounds.width + CANVAS_MARGIN * 2.0,
                gtk::Orientation::Vertical => resolved.bounds.height + CANVAS_MARGIN * 2.0,
                _ => 1.0,
            };
            let size = logical * self.zoom.get();
            let size = super::finite_f32_to_i32(size.ceil()).max(1);
            (size, size, -1, -1)
        }

        fn snapshot(&self, snapshot: &gtk::Snapshot) {
            let object = self.obj();
            object.snapshot_scene(snapshot);
        }

        /// Position any popover a host parented to the canvas.
        ///
        /// GTK popovers are separate surfaces that their parent must
        /// `present` after each allocation. Supporting this lets hosts attach
        /// a context menu at the pointer without the renderer owning any menu
        /// or clipboard policy. The canvas has no other children.
        fn size_allocate(&self, width: i32, height: i32, baseline: i32) {
            self.parent_size_allocate(width, height, baseline);
            let mut child = self.obj().first_child();
            while let Some(widget) = child {
                if let Some(popover) = widget.downcast_ref::<gtk::Popover>() {
                    popover.present();
                }
                child = widget.next_sibling();
            }
        }
    }

    pub(super) struct CachedTexture {
        pub(super) texture: gdk::Texture,
        pub(super) bytes: usize,
    }

    pub(super) struct CachedMathTexture {
        pub(super) texture: gdk::Texture,
        pub(super) size: super::MathSize,
        pub(super) bytes: usize,
    }

    pub(super) struct CachedResolvedLayout {
        pub(super) generation: u64,
        pub(super) layout: Rc<ResolvedLayout>,
    }
}

glib::wrapper! {
    /// Embeddable snapshot-based page canvas.
    pub struct PageCanvas(ObjectSubclass<imp::PageCanvas>)
        @extends gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl PageCanvas {
    /// Construct an empty canvas. GTK must already be initialized.
    pub fn new() -> Self {
        glib::Object::builder().build()
    }

    /// Replace the current immutable scene and clear per-page texture state.
    pub fn set_scene(&self, scene: Option<Arc<PageScene>>) {
        let imp = self.imp();
        *imp.scene.borrow_mut() = scene;
        imp.hovered_attachment.borrow_mut().take();
        imp.focused_attachment.set(None);
        *imp.find_highlights.borrow_mut() = FindHighlights::default();
        // Reading order belongs to the previous scene's nodes.
        imp.reading_order.borrow_mut().take();
        self.invalidate_text_geometry();
        imp.textures.borrow_mut().clear();
        imp.pending.borrow_mut().clear();
        imp.failed.borrow_mut().clear();
        imp.texture_bytes.set(0);
        imp.texture_generation.fetch_add(1, Ordering::Relaxed);
        imp.math_textures.borrow_mut().clear();
        imp.math_pending.borrow_mut().clear();
        imp.math_errors.borrow_mut().clear();
        imp.math_texture_bytes.set(0);
        imp.math_generation.fetch_add(1, Ordering::Relaxed);
        // Anchors index the previous scene's text nodes and would point at
        // unrelated text on a new page, so a scene change always clears them.
        self.set_selection(None);
        self.queue_resize();
        self.queue_draw();
    }

    /// Current scene.
    pub fn scene(&self) -> Option<Arc<PageScene>> {
        self.imp().scene.borrow().clone()
    }

    /// Find literal occurrences in displayed text and searchable page metadata.
    pub fn find(&self, query: &str, options: FindOptions, limit: usize) -> Vec<FindMatch> {
        let Some(scene) = self.scene() else {
            return Vec::new();
        };
        let resolved = self.resolved_layout(&scene);
        let mut matches = Vec::new();
        for node in &scene.nodes {
            if matches.len() >= limit {
                break;
            }
            let node_bounds = resolved.node_bounds(node);
            matches.extend(self.find_in_node(
                node,
                node_bounds,
                query,
                options,
                limit - matches.len(),
            ));
        }
        matches
    }

    fn find_in_node(
        &self,
        node: &SceneNode,
        node_bounds: Rect,
        query: &str,
        options: FindOptions,
        limit: usize,
    ) -> Vec<FindMatch> {
        let mut matches = Vec::new();
        match &node.primitive {
            ScenePrimitive::Text { block, marker } => {
                let layout = self.text_layout(node, block, marker.as_deref());
                for range in
                    crate::find_text_ranges(layout.layout.text().as_str(), query, options, limit)
                {
                    let bounds = layout
                        .match_rectangles(range)
                        .into_iter()
                        .map(|bounds| translate_rect(bounds, node_bounds.x, node_bounds.y))
                        .collect();
                    if let Some(found) = FindMatch::new(bounds) {
                        matches.push(found);
                    }
                }
                for math in &layout.math {
                    if matches.len() >= limit {
                        break;
                    }
                    if !crate::find_text_ranges(&math.fallback, query, options, 1).is_empty() {
                        matches.push(FindMatch {
                            bounds: vec![Rect {
                                x: node_bounds.x + math.x,
                                y: node_bounds.y + math.y,
                                width: math.width,
                                height: math.height,
                            }],
                        });
                    }
                }
                for link in &block.links {
                    if matches.len() >= limit {
                        break;
                    }
                    if !crate::find_text_ranges(&link.target, query, options, 1).is_empty() {
                        matches.push(FindMatch {
                            bounds: vec![node_bounds],
                        });
                    }
                }
            }
            ScenePrimitive::Image(image) => {
                append_metadata_match(
                    &mut matches,
                    limit,
                    node_bounds,
                    [
                        image.alt_text.as_deref(),
                        image.search_text.as_deref(),
                        image.hyperlink.as_deref(),
                        Some(image.resource.name.as_str()),
                    ],
                    query,
                    options,
                );
            }
            ScenePrimitive::Attachment(attachment) => {
                append_metadata_match(
                    &mut matches,
                    limit,
                    node_bounds,
                    [
                        Some(attachment.resource.name.as_str()),
                        Some(attachment.resource.media_type.as_str()),
                        None,
                        None,
                    ],
                    query,
                    options,
                );
            }
            ScenePrimitive::Ink { .. } | ScenePrimitive::Placeholder { .. } => {
                append_metadata_match(
                    &mut matches,
                    limit,
                    node_bounds,
                    [
                        Some(node.accessibility.label.as_str()),
                        node.accessibility.description.as_deref(),
                        None,
                        None,
                    ],
                    query,
                    options,
                );
            }
            ScenePrimitive::Fill { .. } | ScenePrimitive::Line { .. } => {}
        }
        matches
    }

    /// Replace the page highlights without changing the scene or viewport.
    pub fn set_find_highlights(
        &self,
        matches: Vec<FindMatch>,
        active: Option<usize>,
        highlight_all: bool,
    ) {
        *self.imp().find_highlights.borrow_mut() = FindHighlights {
            matches,
            active,
            highlight_all,
        };
        self.queue_draw();
    }

    /// Supply the lazy resources belonging to the scene's loaded notebook.
    pub fn set_resources(&self, resources: Option<Arc<ResourceStore>>) {
        *self.imp().resources.borrow_mut() = resources;
        self.imp().textures.borrow_mut().clear();
        self.imp().pending.borrow_mut().clear();
        self.imp().failed.borrow_mut().clear();
        self.imp().texture_bytes.set(0);
        self.imp()
            .texture_generation
            .fetch_add(1, Ordering::Relaxed);
        self.queue_draw();
    }

    /// Set canvas zoom, clamped to 25%-400%.
    pub fn set_zoom(&self, zoom: f32) {
        let zoom = normalize_zoom(zoom);
        if (self.imp().zoom.get() - zoom).abs() > f32::EPSILON {
            self.imp().zoom.set(zoom);
            self.invalidate_text_geometry();
            self.imp().math_textures.borrow_mut().clear();
            self.imp().math_pending.borrow_mut().clear();
            self.imp().math_errors.borrow_mut().clear();
            self.imp().math_texture_bytes.set(0);
            self.imp().math_generation.fetch_add(1, Ordering::Relaxed);
            self.queue_resize();
            self.queue_draw();
            self.notify("zoom");
        }
    }

    /// Current zoom scale.
    pub fn zoom(&self) -> f32 {
        self.imp().zoom.get()
    }

    /// Set the fallback for text whose `OneNote` style uses automatic color.
    ///
    /// Explicit foreground colors stored in the page continue to override this
    /// host-provided value.
    pub fn set_default_text_color(&self, color: &gdk::RGBA) {
        *self.imp().default_text_color.borrow_mut() = *color;
        self.invalidate_text_geometry();
        self.imp().math_textures.borrow_mut().clear();
        self.imp().math_pending.borrow_mut().clear();
        self.imp().math_errors.borrow_mut().clear();
        self.imp().math_texture_bytes.set(0);
        self.imp().math_generation.fetch_add(1, Ordering::Relaxed);
        self.queue_resize();
        self.queue_draw();
    }

    /// Current fallback for text whose `OneNote` style uses automatic color.
    pub fn default_text_color(&self) -> gdk::RGBA {
        *self.imp().default_text_color.borrow()
    }

    pub(crate) fn queue_viewport_redraw(&self) {
        #[cfg(test)]
        self.imp()
            .viewport_redraw_requests
            .set(self.imp().viewport_redraw_requests.get().wrapping_add(1));
        self.queue_draw();
    }

    #[cfg(test)]
    pub(crate) fn viewport_redraw_requests(&self) -> u64 {
        self.imp().viewport_redraw_requests.get()
    }

    /// Replace the native math backend used for future equations.
    ///
    /// Existing equation textures are discarded so the new backend takes
    /// effect on the next snapshot. Rendering still occurs off the GTK thread.
    pub fn set_math_backend(&self, backend: Arc<dyn MathLayoutBackend>) {
        let imp = self.imp();
        *imp.math_backend.borrow_mut() = backend;
        self.invalidate_text_geometry();
        imp.math_textures.borrow_mut().clear();
        imp.math_pending.borrow_mut().clear();
        imp.math_errors.borrow_mut().clear();
        imp.math_texture_bytes.set(0);
        imp.math_generation.fetch_add(1, Ordering::Relaxed);
        self.queue_resize();
        self.queue_draw();
    }

    /// Whether a non-empty text range is selected.
    pub fn has_selection(&self) -> bool {
        self.imp()
            .selection
            .get()
            .is_some_and(|selection| !selection.is_empty())
    }

    /// Selected text as clean plain Unicode in reading order.
    ///
    /// Hidden runs and private control markers are omitted, rendered list
    /// markers are included, equations use their linear Unicode text,
    /// hyperlinks contribute their display text, and paragraphs are separated
    /// by line breaks. Returns `None` when nothing is selected.
    pub fn selected_text(&self) -> Option<String> {
        let selection = self
            .imp()
            .selection
            .get()
            .filter(|value| !value.is_empty())?;
        let scene = self.scene()?;
        let order = self.reading_order(&scene);
        let (start, end) = selection.ordered();
        // Walk every text node between the anchors in reading order: the
        // first and last contribute partial ranges, the rest their full text.
        let last = end.node.min(order.len().checked_sub(1)?);
        let parts = (start.node..=last).filter_map(|rank| {
            let (_, layout) = self.rank_layout(&scene, &order, rank)?;
            let range = selection.node_range(rank, layout.layout.text().as_str())?;
            Some(layout.plain_text(range))
        });
        let text = crate::selection::join_paragraphs(parts);
        (!text.is_empty()).then_some(text)
    }

    /// Select all page text in deterministic reading order.
    ///
    /// Text nodes are grouped by their top-level container, containers are
    /// ordered top-to-bottom then left-to-right, and paragraphs keep their
    /// authored order inside each container.
    pub fn select_all(&self) {
        let Some(scene) = self.scene() else {
            return;
        };
        let order = self.reading_order(&scene);
        let Some(last) = order.len().checked_sub(1) else {
            return;
        };
        let end = self
            .rank_layout(&scene, &order, last)
            .map_or(0, |(_, layout)| layout.layout.text().len());
        self.set_selection(Some(TextSelection {
            anchor: TextPosition::default(),
            focus: TextPosition {
                node: last,
                byte: end,
            },
        }));
    }

    /// Remove the current selection.
    pub fn clear_selection(&self) {
        self.set_selection(None);
    }

    /// Call `callback` whenever the selected range changes.
    ///
    /// The signal is also emitted when the selection is cleared, including
    /// when a new scene replaces the page.
    pub fn connect_selection_changed<F: Fn(&Self) + 'static>(
        &self,
        callback: F,
    ) -> glib::SignalHandlerId {
        self.connect_local("selection-changed", false, move |values| {
            if let Some(canvas) = values.first().and_then(|value| value.get::<Self>().ok()) {
                callback(&canvas);
            }
            None
        })
    }

    /// Store new anchors, redrawing and notifying only on a visible change.
    ///
    /// A collapsed selection (caret) and no selection look identical to the
    /// user and to hosts, so moving the caret alone emits nothing.
    fn set_selection(&self, selection: Option<TextSelection>) {
        let previous = self.imp().selection.replace(selection);
        let visible = |value: Option<TextSelection>| {
            value
                .filter(|value| !value.is_empty())
                .map(|value| value.ordered())
        };
        if visible(previous) != visible(selection) {
            self.queue_draw();
            self.emit_by_name::<()>("selection-changed", &[]);
        }
    }

    /// Apply a primary-button press at a widget point.
    ///
    /// One press places a caret (or extends with Shift), two select the word
    /// under the pointer, and three or more select the whole paragraph.
    /// Pressing on empty canvas clears the selection unless Shift is held.
    pub(crate) fn press_selection_at(&self, x: f64, y: f64, presses: i32, extend: bool) {
        // Every press starts a new gesture; any earlier drag is finished.
        self.imp().selection_dragged.set(false);
        let Some(position) = self.text_position_at(x, y, false) else {
            if !extend {
                self.set_selection(None);
            }
            return;
        };
        let selection = match presses {
            2 => self.node_layout(position.node).map_or(
                TextSelection::collapsed(position),
                |layout| {
                    let word = layout.word_range(position.byte);
                    TextSelection {
                        anchor: TextPosition {
                            node: position.node,
                            byte: word.start,
                        },
                        focus: TextPosition {
                            node: position.node,
                            byte: word.end,
                        },
                    }
                },
            ),
            presses if presses >= 3 => TextSelection {
                anchor: TextPosition {
                    node: position.node,
                    byte: 0,
                },
                focus: TextPosition {
                    node: position.node,
                    byte: self
                        .node_layout(position.node)
                        .map_or(0, |layout| layout.layout.text().len()),
                },
            },
            _ if extend => TextSelection {
                anchor: self
                    .imp()
                    .selection
                    .get()
                    .map_or(position, |selection| selection.anchor),
                focus: position,
            },
            _ => TextSelection::collapsed(position),
        };
        self.set_selection(Some(selection));
    }

    /// Move the selection focus to a widget point during a drag.
    ///
    /// The anchor stays where the press placed it. Points between or beside
    /// paragraphs snap to the nearest text node so the selection does not
    /// flicker off while the pointer crosses whitespace.
    pub(crate) fn drag_selection_to(&self, x: f64, y: f64) {
        let Some(position) = self.text_position_at(x, y, true) else {
            return;
        };
        self.imp().selection_dragged.set(true);
        let anchor = self
            .imp()
            .selection
            .get()
            .map_or(position, |selection| selection.anchor);
        self.set_selection(Some(TextSelection {
            anchor,
            focus: position,
        }));
    }

    /// Whether a widget point lies inside any text node.
    ///
    /// Hover runs on every pointer motion and only needs a yes/no answer for
    /// the cursor shape, so it checks node bounds and skips the glyph-level
    /// hit test that `text_position_at` performs.
    fn is_over_text(&self, x: f64, y: f64) -> bool {
        let Some(scene) = self.scene() else {
            return false;
        };
        let resolved = self.resolved_layout(&scene);
        let (logical_x, logical_y) = self.logical_point(&resolved, x, y);
        scene.nodes.iter().any(|node| {
            matches!(node.primitive, ScenePrimitive::Text { .. })
                && contains(resolved.node_bounds(node), logical_x, logical_y)
        })
    }

    /// Record the drag pointer for auto-scroll and start the timer if needed.
    ///
    /// `x` and `y` are canvas coordinates, which include the scrolled-away
    /// part of the page; subtracting the adjustment values gives the pointer
    /// position inside the visible viewport.
    fn track_autoscroll_pointer(&self, x: f64, y: f64) {
        let Some(root) = self.scrolled_window() else {
            return;
        };
        let viewport_x = x - root.hadjustment().value();
        let viewport_y = y - root.vadjustment().value();
        self.imp()
            .autoscroll_pointer
            .set(Some((viewport_x, viewport_y)));
        if self.imp().autoscroll_running.get() {
            return;
        }
        self.imp().autoscroll_running.set(true);
        self.imp().autoscroll_last_frame.set(None);
        // A frame-clock tick callback runs once per displayed frame, in step
        // with redraws, and GTK pauses it while the window is not drawing. A
        // fixed timer would fire between frames and keep running when hidden.
        self.add_tick_callback(|canvas, clock| {
            let now = clock.frame_time();
            let scale = canvas
                .imp()
                .autoscroll_last_frame
                .replace(Some(now))
                .map_or(1.0, |previous| frame_scale(now - previous));
            if canvas.autoscroll_tick(scale) {
                glib::ControlFlow::Continue
            } else {
                canvas.imp().autoscroll_running.set(false);
                glib::ControlFlow::Break
            }
        });
    }

    /// Scroll one step toward the drag pointer and extend the selection.
    ///
    /// Returns `false` to stop the timer: when the drag ended, when the
    /// pointer is away from every edge, or when the page cannot scroll any
    /// further in that direction. The next drag motion restarts it. `scale`
    /// is the elapsed time as a multiple of a 60 Hz frame.
    pub(crate) fn autoscroll_tick(&self, scale: f64) -> bool {
        let Some((viewport_x, viewport_y)) = self.imp().autoscroll_pointer.get() else {
            return false;
        };
        let Some(root) = self.scrolled_window() else {
            return false;
        };
        let horizontal = root.hadjustment();
        let vertical = root.vadjustment();
        let before = (horizontal.value(), vertical.value());
        horizontal
            .set_value(before.0 + autoscroll_step(viewport_x, horizontal.page_size()) * scale);
        vertical.set_value(before.1 + autoscroll_step(viewport_y, vertical.page_size()) * scale);
        let after = (horizontal.value(), vertical.value());
        let moved =
            (after.0 - before.0).abs() > f64::EPSILON || (after.1 - before.1).abs() > f64::EPSILON;
        if moved {
            // The pointer has not moved on screen, but different page content
            // is now under it, so the selection focus follows that content.
            self.drag_selection_to(viewport_x + after.0, viewport_y + after.1);
        }
        moved
    }

    fn scrolled_window(&self) -> Option<gtk::ScrolledWindow> {
        self.ancestor(gtk::ScrolledWindow::static_type())
            .and_then(|widget| widget.downcast::<gtk::ScrolledWindow>().ok())
    }

    /// Caret position under a widget point.
    ///
    /// The highest visible text node containing the point wins, matching the
    /// stacking order used for drawing and link hit testing. With `nearest`,
    /// a point outside every text node resolves to the closest one, which
    /// keeps drag selection continuous across gaps between paragraphs.
    fn text_position_at(&self, x: f64, y: f64, nearest: bool) -> Option<TextPosition> {
        let scene = self.scene()?;
        let resolved = self.resolved_layout(&scene);
        let order = self.reading_order(&scene);
        let (logical_x, logical_y) = self.logical_point(&resolved, x, y);
        let is_text = |node: &&SceneNode| matches!(node.primitive, ScenePrimitive::Text { .. });
        let mut hit = scene
            .nodes
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, node)| is_text(node))
            .find(|(_, node)| contains(resolved.node_bounds(node), logical_x, logical_y))
            .map(|(index, _)| index);
        if hit.is_none() && nearest {
            hit = scene
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| is_text(node))
                .min_by(|left, right| {
                    let distance = |node: &SceneNode| {
                        distance(resolved.node_bounds(node), logical_x, logical_y)
                    };
                    distance(left.1).total_cmp(&distance(right.1))
                })
                .map(|(index, _)| index);
        }
        let index = hit?;
        let node = &scene.nodes[index];
        let ScenePrimitive::Text { block, marker } = &node.primitive else {
            return None;
        };
        let layout = self.text_layout(node, block, marker.as_deref());
        let bounds = resolved.node_bounds(node);
        Some(TextPosition {
            node: order.rank(index)?,
            byte: layout.cursor_byte_at(logical_x - bounds.x, logical_y - bounds.y),
        })
    }

    /// Cached reading order for `scene`, built on first use.
    fn reading_order(&self, scene: &PageScene) -> Rc<ReadingOrder> {
        if let Some(order) = self.imp().reading_order.borrow().as_ref() {
            return Rc::clone(order);
        }
        let order = Rc::new(ReadingOrder::new(scene));
        *self.imp().reading_order.borrow_mut() = Some(Rc::clone(&order));
        order
    }

    /// Scene index and cached text layout for a reading-order rank.
    fn rank_layout(
        &self,
        scene: &PageScene,
        order: &ReadingOrder,
        rank: usize,
    ) -> Option<(usize, Rc<text::TextLayout>)> {
        let index = order.scene_index(rank)?;
        let node = scene.nodes.get(index)?;
        let ScenePrimitive::Text { block, marker } = &node.primitive else {
            return None;
        };
        Some((index, self.text_layout(node, block, marker.as_deref())))
    }

    /// Cached text layout for a reading-order rank in the current scene.
    fn node_layout(&self, rank: usize) -> Option<Rc<text::TextLayout>> {
        let scene = self.scene()?;
        let order = self.reading_order(&scene);
        self.rank_layout(&scene, &order, rank)
            .map(|(_, layout)| layout)
    }

    /// Convert widget pixels to logical page coordinates.
    ///
    /// Undoes zoom and the canvas margin. Link hit testing and selection share
    /// this so both agree on what lies under the pointer at every zoom level.
    fn logical_point(&self, resolved: &ResolvedLayout, x: f64, y: f64) -> (f32, f32) {
        let zoom = f64::from(self.zoom());
        (
            f64_to_f32(x / zoom) + resolved.bounds.x - CANVAS_MARGIN,
            f64_to_f32(y / zoom) + resolved.bounds.y - CANVAS_MARGIN,
        )
    }

    /// Set the host callback for link, attachment, and selection actions.
    pub fn set_action_handler(&self, handler: Option<impl Fn(HitAction) + 'static>) {
        *self.imp().action_handler.borrow_mut() =
            handler.map(|handler| Rc::new(handler) as ActionHandler);
    }

    fn activate_at(&self, x: f64, y: f64) {
        let action = self.action_at(x, y);
        if let Some(HitAction::OpenAttachment(resource_id)) = &action {
            self.focus_attachment(resource_id);
            self.grab_focus();
        }
        if let (Some(action), Some(handler)) = (action, self.imp().action_handler.borrow().as_ref())
        {
            handler(action);
        }
    }

    fn update_pointer_at(&self, x: f64, y: f64) {
        match self.action_at(x, y) {
            Some(HitAction::OpenLink(target)) => {
                self.set_cursor_from_name(Some("pointer"));
                self.set_tooltip_text(Some(&target));
                self.set_hovered_attachment(None);
            }
            Some(HitAction::OpenAttachment(resource_id)) => {
                self.set_cursor_from_name(Some("pointer"));
                let name = self.attachment_name(&resource_id);
                let tooltip = name.as_deref().map(text::glib_text);
                self.set_tooltip_text(tooltip.as_deref());
                self.set_hovered_attachment(Some(resource_id));
            }
            Some(HitAction::SelectObject(_)) | None => {
                // An I-beam over selectable text tells users the page body
                // can now be selected; elsewhere the default pointer remains.
                let over_text = self.is_over_text(x, y);
                self.set_cursor_from_name(over_text.then_some("text"));
                self.set_tooltip_text(None);
                self.set_hovered_attachment(None);
            }
        }
    }

    fn set_hovered_attachment(&self, resource_id: Option<ResourceId>) {
        if *self.imp().hovered_attachment.borrow() == resource_id {
            return;
        }
        *self.imp().hovered_attachment.borrow_mut() = resource_id;
        self.queue_draw();
    }

    fn attachment_name(&self, resource_id: &ResourceId) -> Option<String> {
        self.scene()?
            .nodes
            .iter()
            .find_map(|node| match &node.primitive {
                ScenePrimitive::Attachment(attachment)
                    if attachment.resource.id == *resource_id =>
                {
                    Some(attachment.resource.name.clone())
                }
                _ => None,
            })
    }

    fn attachment_actions(&self) -> Vec<(ResourceId, HitAction, Rect)> {
        let Some(scene) = self.scene() else {
            return Vec::new();
        };
        let resolved = self.resolved_layout(&scene);
        scene
            .hit_regions
            .iter()
            .filter_map(|region| {
                let HitAction::OpenAttachment(resource_id) = &region.action else {
                    return None;
                };
                let node = scene.nodes.iter().find(|node| node.id == region.node_id)?;
                Some((
                    resource_id.clone(),
                    region.action.clone(),
                    resolved.hit_region_bounds(node, region),
                ))
            })
            .collect()
    }

    fn focus_attachment(&self, resource_id: &ResourceId) {
        if let Some(index) = self
            .attachment_actions()
            .iter()
            .position(|(candidate, _, _)| candidate == resource_id)
        {
            self.imp().focused_attachment.set(Some(index));
            self.reveal_attachment(index);
            self.queue_draw();
        }
    }

    fn move_attachment_focus(&self, direction: gtk::DirectionType) -> bool {
        let targets = self.attachment_actions();
        if targets.is_empty() {
            return false;
        }
        let backwards = direction == gtk::DirectionType::TabBackward;
        let next = next_attachment_index(
            self.imp().focused_attachment.get(),
            targets.len(),
            backwards,
        );
        let Some(next) = next else {
            self.imp().focused_attachment.set(None);
            self.queue_draw();
            return false;
        };
        if !self.has_focus() && !self.grab_focus() {
            return false;
        }
        self.imp().focused_attachment.set(Some(next));
        self.reveal_attachment(next);
        self.queue_draw();
        true
    }

    fn activate_focused_attachment(&self) -> bool {
        let Some(index) = self.imp().focused_attachment.get() else {
            return false;
        };
        let Some((_, action, _)) = self.attachment_actions().get(index).cloned() else {
            self.imp().focused_attachment.set(None);
            return false;
        };
        let Some(handler) = self.imp().action_handler.borrow().as_ref().cloned() else {
            return false;
        };
        handler(action);
        true
    }

    fn reveal_attachment(&self, index: usize) {
        let Some((_, _, bounds)) = self.attachment_actions().get(index).cloned() else {
            return;
        };
        let Some(scene) = self.scene() else {
            return;
        };
        let Some(root) = self
            .ancestor(gtk::ScrolledWindow::static_type())
            .and_then(|widget| widget.downcast::<gtk::ScrolledWindow>().ok())
        else {
            return;
        };
        let resolved = self.resolved_layout(&scene);
        let zoom = f64::from(self.zoom());
        let x = f64::from(bounds.x - resolved.bounds.x + CANVAS_MARGIN) * zoom;
        let y = f64::from(bounds.y - resolved.bounds.y + CANVAS_MARGIN) * zoom;
        reveal_adjustment(&root.hadjustment(), x, f64::from(bounds.width) * zoom);
        reveal_adjustment(&root.vadjustment(), y, f64::from(bounds.height) * zoom);
    }

    fn action_at(&self, x: f64, y: f64) -> Option<HitAction> {
        let scene = self.scene()?;
        let resolved = self.resolved_layout(&scene);
        let (logical_x, logical_y) = self.logical_point(&resolved, x, y);
        for node in scene.nodes.iter().rev() {
            let node_bounds = resolved.node_bounds(node);
            if !contains(node_bounds, logical_x, logical_y) {
                continue;
            }
            if let ScenePrimitive::Text { block, marker } = &node.primitive {
                let layout = self.text_layout(node, block, marker.as_deref());
                if let Some(target) =
                    layout.link_at(logical_x - node_bounds.x, logical_y - node_bounds.y)
                {
                    return Some(HitAction::OpenLink(target.to_owned()));
                }
            }
            if let Some(region) = scene.hit_regions.iter().rev().find(|region| {
                region.node_id == node.id
                    && contains(
                        resolved.hit_region_bounds(node, region),
                        logical_x,
                        logical_y,
                    )
            }) {
                return Some(region.action.clone());
            }
        }
        None
    }

    fn text_layout(
        &self,
        node: &SceneNode,
        block: &onenote_core::TextBlock,
        marker: Option<&str>,
    ) -> Rc<text::TextLayout> {
        if let Some(layout) = self.imp().text_layouts.borrow().get(&node.id).cloned() {
            return layout;
        }
        let layout = Rc::new(text::layout_with_math(
            &self.pango_context(),
            block,
            marker,
            node.bounds.width,
            |span, style| self.math_shape(span, style),
        ));
        self.imp()
            .text_layouts
            .borrow_mut()
            .insert(node.id.clone(), Rc::clone(&layout));
        layout
    }

    fn resolved_layout(&self, scene: &PageScene) -> Rc<ResolvedLayout> {
        let generation = self.imp().layout_generation.get();
        if let Some(cached) = self.imp().resolved_layout.borrow().as_ref() {
            if cached.generation == generation {
                return Rc::clone(&cached.layout);
            }
        }

        let measured_heights = scene
            .nodes
            .iter()
            .filter_map(|node| match &node.primitive {
                ScenePrimitive::Text { block, marker } => Some((
                    node.id.clone(),
                    self.text_layout(node, block, marker.as_deref())
                        .measured_height(),
                )),
                _ => None,
            })
            .collect::<HashMap<_, _>>();
        let layout = Rc::new(ResolvedLayout::new(scene, &measured_heights));
        *self.imp().resolved_layout.borrow_mut() = Some(imp::CachedResolvedLayout {
            generation,
            layout: Rc::clone(&layout),
        });
        layout
    }

    fn invalidate_text_geometry(&self) {
        let imp = self.imp();
        imp.text_layouts.borrow_mut().clear();
        imp.resolved_layout.borrow_mut().take();
        imp.layout_generation
            .set(imp.layout_generation.get().wrapping_add(1));
    }

    pub(crate) fn resolved_scene_bounds(&self) -> Option<Rect> {
        let scene = self.scene()?;
        Some(self.resolved_layout(&scene).bounds)
    }

    pub(crate) fn resolved_source_bounds(&self, source: &onenote_core::ObjectId) -> Option<Rect> {
        let scene = self.scene()?;
        self.resolved_layout(&scene).source_bounds(&scene, source)
    }

    fn snapshot_scene(&self, snapshot: &gtk::Snapshot) {
        let Some(scene) = self.scene() else {
            return;
        };
        let resolved = self.resolved_layout(&scene);
        let viewport = self.logical_viewport(resolved.bounds);
        snapshot.save();
        snapshot.scale(self.zoom(), self.zoom());
        snapshot.translate(&graphene::Point::new(
            CANVAS_MARGIN - resolved.bounds.x,
            CANVAS_MARGIN - resolved.bounds.y,
        ));
        for node in resolved.visible_nodes(&scene, viewport, VIEWPORT_OVERSCAN) {
            self.snapshot_node(snapshot, node, resolved.node_bounds(node));
        }
        // Selection is drawn over page content as a translucent fill so table
        // cell backgrounds cannot hide it, then find highlights go on top so
        // the active search match stays visible inside a selection.
        self.snapshot_selection(snapshot, &scene, &resolved, viewport);
        self.snapshot_find_highlights(snapshot, viewport);
        snapshot.restore();
    }

    fn snapshot_selection(
        &self,
        snapshot: &gtk::Snapshot,
        scene: &PageScene,
        resolved: &ResolvedLayout,
        viewport: Rect,
    ) {
        let color = selection_color(self.default_text_color());
        for bounds in self.selection_rectangles(scene, resolved, Some(viewport)) {
            if rects_intersect(bounds, viewport) {
                snapshot.append_color(&color, &graphene_rect(bounds));
            }
        }
    }

    /// Logical page rectangles covering the selected glyphs.
    ///
    /// Geometry is recomputed from the anchors and current layouts on every
    /// draw rather than cached, which is what keeps highlights aligned after
    /// zoom changes or late math measurements reflow the text. With a
    /// `viewport`, paragraphs outside it are skipped before any glyph geometry
    /// is computed, so a page-wide selection costs only what is on screen.
    fn selection_rectangles(
        &self,
        scene: &PageScene,
        resolved: &ResolvedLayout,
        viewport: Option<Rect>,
    ) -> Vec<Rect> {
        let Some(selection) = self.imp().selection.get().filter(|value| !value.is_empty()) else {
            return Vec::new();
        };
        let order = self.reading_order(scene);
        let (start, end) = selection.ordered();
        let mut rectangles = Vec::new();
        for rank in start.node..=end.node {
            let visible = order.scene_index(rank).is_some_and(|index| {
                viewport.is_none_or(|viewport| {
                    rects_intersect(resolved.node_bounds(&scene.nodes[index]), viewport)
                })
            });
            if !visible {
                continue;
            }
            let Some((index, layout)) = self.rank_layout(scene, &order, rank) else {
                continue;
            };
            let Some(range) = selection.node_range(rank, layout.layout.text().as_str()) else {
                continue;
            };
            if range.is_empty() {
                continue;
            }
            let bounds = resolved.node_bounds(&scene.nodes[index]);
            rectangles.extend(
                layout
                    .match_rectangles(FindTextRange {
                        start_byte: range.start,
                        end_byte: range.end,
                    })
                    .into_iter()
                    .map(|rect| translate_rect(rect, bounds.x, bounds.y)),
            );
        }
        rectangles
    }

    fn snapshot_find_highlights(&self, snapshot: &gtk::Snapshot, viewport: Rect) {
        let highlights = self.imp().find_highlights.borrow();
        for (index, found) in highlights.matches.iter().enumerate() {
            if !highlights.highlight_all && Some(index) != highlights.active {
                continue;
            }
            let color = if Some(index) == highlights.active {
                gdk::RGBA::new(1.0, 0.55, 0.05, 0.58)
            } else {
                gdk::RGBA::new(1.0, 0.82, 0.10, 0.34)
            };
            for bounds in &found.bounds {
                if rects_intersect(*bounds, viewport) {
                    snapshot.append_color(&color, &graphene_rect(*bounds));
                }
            }
        }
    }

    fn logical_viewport(&self, scene_bounds: Rect) -> Rect {
        let Some(scrolled) = self
            .ancestor(gtk::ScrolledWindow::static_type())
            .and_then(|widget| widget.downcast::<gtk::ScrolledWindow>().ok())
        else {
            return scene_bounds;
        };
        let zoom = f64::from(self.zoom());
        Rect {
            x: f64_to_f32(scrolled.hadjustment().value() / zoom) + scene_bounds.x - CANVAS_MARGIN,
            y: f64_to_f32(scrolled.vadjustment().value() / zoom) + scene_bounds.y - CANVAS_MARGIN,
            width: scrolled.width().to_f32().unwrap_or(0.0) / self.zoom(),
            height: scrolled.height().to_f32().unwrap_or(0.0) / self.zoom(),
        }
    }

    fn snapshot_node(&self, snapshot: &gtk::Snapshot, node: &SceneNode, node_bounds: Rect) {
        match &node.primitive {
            ScenePrimitive::Fill {
                color,
                corner_radius: _,
            } => snapshot.append_color(&rgba(*color), &graphene_rect(node_bounds)),
            ScenePrimitive::Text { block, marker } => {
                let layout = self.text_layout(node, block, marker.as_deref());
                snapshot.save();
                snapshot.translate(&graphene::Point::new(node_bounds.x, node_bounds.y));
                snapshot.append_layout(&layout.layout, &self.default_text_color());
                for math in &layout.math {
                    let bounds = Rect {
                        x: math.x,
                        y: math.y,
                        width: math.width,
                        height: math.height,
                    };
                    if let Some(texture) = self.math_texture(&math.key) {
                        snapshot.append_texture(&texture, &graphene_rect(bounds));
                    } else if self.imp().math_errors.borrow().contains_key(&math.key) {
                        snapshot.append_color(
                            &gdk::RGBA::new(1.0, 0.92, 0.92, 0.72),
                            &graphene_rect(bounds),
                        );
                        self.snapshot_label(
                            snapshot,
                            bounds,
                            &format!("⚠ {}", math.fallback),
                            gdk::RGBA::new(0.55, 0.08, 0.08, 1.0),
                        );
                    } else {
                        self.snapshot_label(
                            snapshot,
                            bounds,
                            &math.fallback,
                            self.default_text_color(),
                        );
                    }
                }
                snapshot.restore();
            }
            ScenePrimitive::Image(image) => self.snapshot_image(snapshot, node_bounds, image),
            ScenePrimitive::Attachment(attachment) => {
                let hovered = self.imp().hovered_attachment.borrow().as_ref()
                    == Some(&attachment.resource.id);
                let focused = self.has_focus()
                    && self
                        .imp()
                        .focused_attachment
                        .get()
                        .and_then(|index| self.attachment_actions().get(index).cloned())
                        .is_some_and(|(resource_id, _, _)| resource_id == attachment.resource.id);
                self.snapshot_attachment(snapshot, node_bounds, attachment, hovered, focused);
            }
            ScenePrimitive::Ink { strokes } => snapshot_ink(snapshot, node_bounds, strokes),
            ScenePrimitive::Line {
                color,
                width,
                to_x,
                to_y,
            } => snapshot_line(
                snapshot,
                node.bounds,
                node_bounds,
                *to_x,
                *to_y,
                *color,
                *width,
            ),
            ScenePrimitive::Placeholder { label } => {
                self.snapshot_label(snapshot, node_bounds, label, self.default_text_color());
            }
        }
    }

    fn snapshot_image(&self, snapshot: &gtk::Snapshot, bounds: Rect, image: &onenote_core::Image) {
        if let Some(texture) = self.texture(&image.resource.id) {
            snapshot.append_texture(&texture, &graphene_rect(bounds));
            return;
        }
        let Some(primary_failure) = self.image_failure(&image.resource.id) else {
            Self::snapshot_image_loading(snapshot, bounds);
            self.request_texture(image.resource.id.clone());
            return;
        };
        let Some(fallback) = &image.web_fallback else {
            self.snapshot_image_failure(
                snapshot,
                bounds,
                image_failure_label(primary_failure, None),
            );
            return;
        };
        if let Some(texture) = self.texture(&fallback.id) {
            snapshot.append_texture(&texture, &graphene_rect(bounds));
        } else if let Some(fallback_failure) = self.image_failure(&fallback.id) {
            self.snapshot_image_failure(
                snapshot,
                bounds,
                image_failure_label(primary_failure, Some(fallback_failure)),
            );
        } else {
            Self::snapshot_image_loading(snapshot, bounds);
            self.request_texture(fallback.id.clone());
        }
    }

    fn snapshot_attachment(
        &self,
        snapshot: &gtk::Snapshot,
        bounds: Rect,
        attachment: &onenote_core::Attachment,
        hovered: bool,
        focused: bool,
    ) {
        let text_color = self.default_text_color();
        let dark_surface = perceived_lightness(text_color) > 0.55;
        let background = if dark_surface {
            if hovered {
                gdk::RGBA::new(0.20, 0.21, 0.23, 1.0)
            } else {
                gdk::RGBA::new(0.14, 0.15, 0.17, 1.0)
            }
        } else if hovered {
            gdk::RGBA::new(0.91, 0.93, 0.96, 1.0)
        } else {
            gdk::RGBA::new(0.96, 0.97, 0.98, 1.0)
        };
        let border = if dark_surface {
            gdk::RGBA::new(0.42, 0.44, 0.48, 1.0)
        } else {
            gdk::RGBA::new(0.65, 0.68, 0.73, 1.0)
        };
        let accent = if attachment.resource.status == ResourceStatus::Available {
            if dark_surface {
                gdk::RGBA::new(0.55, 0.75, 0.98, 1.0)
            } else {
                gdk::RGBA::new(0.12, 0.36, 0.64, 1.0)
            }
        } else {
            gdk::RGBA::new(0.78, 0.22, 0.24, 1.0)
        };
        snapshot.append_color(&background, &graphene_rect(bounds));
        snapshot_attachment_border(snapshot, bounds, border, 1.0);
        let icon_bounds = Rect {
            x: bounds.x + 4.0,
            y: bounds.y + (bounds.height - 24.0).max(0.0) / 2.0,
            width: bounds.width.clamp(1.0, 24.0),
            height: bounds.height.clamp(1.0, 24.0),
        };
        if let Some(icon) = &attachment.icon {
            if let Some(texture) = self.texture(&icon.id) {
                snapshot.append_texture(&texture, &graphene_rect(icon_bounds));
            } else {
                snapshot_file_icon(snapshot, bounds, accent);
                if self.image_failure(&icon.id).is_none() {
                    self.request_texture(icon.id.clone());
                }
            }
        } else {
            snapshot_file_icon(snapshot, bounds, accent);
        }

        let label_bounds = Rect {
            x: bounds.x + 32.0,
            y: bounds.y,
            width: (bounds.width - 32.0).max(1.0),
            height: bounds.height,
        };
        self.snapshot_label(
            snapshot,
            label_bounds,
            &attachment.resource.name,
            text_color,
        );
        if focused {
            snapshot_attachment_border(
                snapshot,
                Rect {
                    x: bounds.x + 2.0,
                    y: bounds.y + 2.0,
                    width: (bounds.width - 4.0).max(1.0),
                    height: (bounds.height - 4.0).max(1.0),
                },
                accent,
                2.0,
            );
        }
    }

    fn snapshot_label(
        &self,
        snapshot: &gtk::Snapshot,
        bounds: Rect,
        label: &str,
        color: gdk::RGBA,
    ) {
        let layout = gtk::pango::Layout::new(&self.pango_context());
        let label = text::glib_text(label);
        layout.set_text(&label);
        layout.set_width(to_pango_units((bounds.width - 16.0).max(1.0)));
        layout.set_ellipsize(gtk::pango::EllipsizeMode::End);
        snapshot.save();
        snapshot.translate(&graphene::Point::new(bounds.x + 8.0, bounds.y + 8.0));
        snapshot.append_layout(&layout, &color);
        snapshot.restore();
    }

    fn texture(&self, id: &ResourceId) -> Option<gdk::Texture> {
        self.imp()
            .textures
            .borrow()
            .get(id)
            .map(|entry| entry.texture.clone())
    }

    fn image_failure(&self, id: &ResourceId) -> Option<ImageDecodeFailure> {
        self.imp().failed.borrow().get(id).copied()
    }

    fn snapshot_image_loading(snapshot: &gtk::Snapshot, bounds: Rect) {
        snapshot.append_color(
            &gdk::RGBA::new(0.94, 0.94, 0.94, 1.0),
            &graphene_rect(bounds),
        );
    }

    fn snapshot_image_failure(&self, snapshot: &gtk::Snapshot, bounds: Rect, label: &str) {
        snapshot.append_color(
            &gdk::RGBA::new(1.0, 0.92, 0.92, 1.0),
            &graphene_rect(bounds),
        );
        self.snapshot_label(
            snapshot,
            bounds,
            label,
            gdk::RGBA::new(0.55, 0.08, 0.08, 1.0),
        );
    }

    fn request_texture(&self, id: ResourceId) {
        let imp = self.imp();
        if imp.failed.borrow().contains_key(&id)
            || imp.pending.borrow().contains(&id)
            || imp.textures.borrow().contains_key(&id)
        {
            return;
        }
        let Some(resources) = imp.resources.borrow().clone() else {
            return;
        };
        imp.pending.borrow_mut().insert(id.clone());
        let token = Generation::new(&imp.texture_generation);
        let generation = token.value();
        let weak: glib::SendWeakRef<Self> = self.downgrade().into();
        image_cache::spawn_decode(resources, id, token, move |id, decoded| {
            glib::MainContext::default().invoke(move || {
                if let Some(canvas) = weak.upgrade() {
                    canvas.finish_texture(generation, id, decoded);
                }
            });
        });
    }

    fn math_shape(&self, span: &MathSpan, style: &TextStyle) -> Option<(MathKey, MathSize)> {
        if span.diagnostic.is_some() {
            return None;
        }
        let default_color = color_from_rgba(self.default_text_color());
        let key = MathKey::new(span, style, default_color, self.zoom())?;
        if let Some(entry) = self.imp().math_textures.borrow().get(&key) {
            return Some((key, entry.size));
        }
        let estimate = key.estimated_size();
        if !self.imp().math_errors.borrow().contains_key(&key) {
            self.request_math(key.clone(), span.expression.as_ref()?.clone());
        }
        Some((key, estimate))
    }

    fn math_texture(&self, key: &MathKey) -> Option<gdk::Texture> {
        self.imp()
            .math_textures
            .borrow()
            .get(key)
            .map(|entry| entry.texture.clone())
    }

    fn request_math(&self, key: MathKey, expression: onenote_core::MathExpression) {
        let imp = self.imp();
        if imp.math_pending.borrow().contains(&key)
            || imp.math_textures.borrow().contains_key(&key)
            || imp.math_errors.borrow().contains_key(&key)
        {
            return;
        }
        imp.math_pending.borrow_mut().insert(key.clone());
        let weak: glib::SendWeakRef<Self> = self.downgrade().into();
        let backend = imp.math_backend.borrow().clone();
        let token = Generation::new(&imp.math_generation);
        let generation = token.value();
        math_cache::spawn_render(backend, key, expression, token, move |key, rendered| {
            glib::MainContext::default().invoke(move || {
                if let Some(canvas) = weak.upgrade() {
                    canvas.finish_math(generation, key, rendered);
                }
            });
        });
    }

    fn finish_math(
        &self,
        generation: u64,
        key: MathKey,
        rendered: Result<onenote_render::MathRaster, String>,
    ) {
        const MAX_MATH_TEXTURE_CACHE_BYTES: usize = 128 * 1024 * 1024;

        let imp = self.imp();
        if generation != imp.math_generation.load(Ordering::Relaxed) {
            return;
        }
        imp.math_pending.borrow_mut().remove(&key);
        let raster = match rendered {
            Ok(raster) => raster,
            Err(error) => {
                imp.math_errors.borrow_mut().insert(key, error);
                self.invalidate_text_geometry();
                self.queue_resize();
                self.queue_draw();
                return;
            }
        };
        let bytes = raster.rgba.len();
        if bytes > MAX_MATH_TEXTURE_CACHE_BYTES {
            imp.math_errors
                .borrow_mut()
                .insert(key, "math texture exceeds cache limit".to_owned());
            self.invalidate_text_geometry();
            self.queue_resize();
            self.queue_draw();
            return;
        }
        if imp.math_texture_bytes.get().saturating_add(bytes) > MAX_MATH_TEXTURE_CACHE_BYTES {
            imp.math_textures.borrow_mut().clear();
            imp.math_texture_bytes.set(0);
        }
        let width = i32::try_from(raster.width).unwrap_or(i32::MAX);
        let height = i32::try_from(raster.height).unwrap_or(i32::MAX);
        let stride = usize::try_from(width).unwrap_or(0) * 4;
        let owned = glib::Bytes::from_owned(raster.rgba);
        let texture =
            gdk::MemoryTexture::new(width, height, gdk::MemoryFormat::R8g8b8a8, &owned, stride)
                .upcast();
        let size = MathSize {
            width: raster.logical_width,
            height: raster.logical_height,
            baseline: raster.baseline,
        };
        imp.math_textures.borrow_mut().insert(
            key,
            imp::CachedMathTexture {
                texture,
                size,
                bytes,
            },
        );
        self.invalidate_text_geometry();
        imp.math_texture_bytes.set(
            imp.math_textures
                .borrow()
                .values()
                .map(|entry| entry.bytes)
                .sum(),
        );
        self.queue_resize();
        self.queue_draw();
    }

    fn finish_texture(
        &self,
        generation: u64,
        id: ResourceId,
        decoded: Result<DecodedImage, ImageDecodeFailure>,
    ) {
        let imp = self.imp();
        if generation != imp.texture_generation.load(Ordering::Relaxed) {
            return;
        }
        imp.pending.borrow_mut().remove(&id);
        let decoded = match decoded {
            Ok(decoded) => decoded,
            Err(failure) => {
                imp.failed.borrow_mut().insert(id, failure);
                self.queue_draw();
                return;
            }
        };
        let (id, texture, bytes) = image_cache::texture(decoded);
        if bytes > MAX_TEXTURE_CACHE_BYTES {
            imp.failed
                .borrow_mut()
                .insert(id, ImageDecodeFailure::CannotDisplay);
            self.queue_draw();
            return;
        }
        if imp.texture_bytes.get().saturating_add(bytes) > MAX_TEXTURE_CACHE_BYTES {
            imp.textures.borrow_mut().clear();
            imp.texture_bytes.set(0);
        }
        imp.textures
            .borrow_mut()
            .insert(id, imp::CachedTexture { texture, bytes });
        imp.texture_bytes.set(
            imp.textures
                .borrow()
                .values()
                .map(|entry| entry.bytes)
                .sum(),
        );
        self.queue_draw();
    }
}

/// Return a finite zoom scale within the renderer's supported bounds.
pub fn normalize_zoom(zoom: f32) -> f32 {
    if zoom.is_finite() {
        zoom.clamp(MIN_ZOOM, MAX_ZOOM)
    } else {
        DEFAULT_ZOOM
    }
}

impl Default for PageCanvas {
    fn default() -> Self {
        Self::new()
    }
}

fn snapshot_ink(snapshot: &gtk::Snapshot, bounds: Rect, strokes: &[onenote_core::InkStroke]) {
    let cairo = snapshot.append_cairo(&graphene_rect(bounds));
    let Some(source_bounds) = ink_bounds(strokes) else {
        return;
    };
    let scale_x = f64::from(bounds.width / source_bounds.width.max(1.0));
    let scale_y = f64::from(bounds.height / source_bounds.height.max(1.0));
    for stroke in strokes {
        let Some(first) = stroke.points.first() else {
            continue;
        };
        let color = stroke.color.unwrap_or(Color {
            red: 32,
            green: 31,
            blue: 30,
            alpha: 255,
        });
        cairo.set_source_rgba(
            f64::from(color.red) / 255.0,
            f64::from(color.green) / 255.0,
            f64::from(color.blue) / 255.0,
            f64::from(stroke.opacity) / 255.0,
        );
        cairo.set_line_width(f64::from(stroke.width.max(1.0)));
        cairo.set_line_cap(gtk::cairo::LineCap::Round);
        cairo.set_line_join(gtk::cairo::LineJoin::Round);
        cairo.move_to(
            f64::from(first.x - source_bounds.x) * scale_x,
            f64::from(first.y - source_bounds.y) * scale_y,
        );
        for point in &stroke.points[1..] {
            cairo.line_to(
                f64::from(point.x - source_bounds.x) * scale_x,
                f64::from(point.y - source_bounds.y) * scale_y,
            );
        }
        let _ignored = cairo.stroke();
    }
}

fn snapshot_line(
    snapshot: &gtk::Snapshot,
    authored_bounds: Rect,
    resolved_bounds: Rect,
    to_x: f32,
    to_y: f32,
    color: Color,
    width: f32,
) {
    let cairo = snapshot.append_cairo(&graphene_rect(resolved_bounds));
    cairo.set_source_rgba(
        f64::from(color.red) / 255.0,
        f64::from(color.green) / 255.0,
        f64::from(color.blue) / 255.0,
        f64::from(color.alpha) / 255.0,
    );
    cairo.set_line_width(f64::from(width.max(1.0)));
    cairo.move_to(0.0, 0.0);
    cairo.line_to(
        f64::from(to_x - authored_bounds.x),
        f64::from(to_y - authored_bounds.y),
    );
    let _ignored = cairo.stroke();
}

fn snapshot_attachment_border(
    snapshot: &gtk::Snapshot,
    bounds: Rect,
    color: gdk::RGBA,
    width: f64,
) {
    let cairo = snapshot.append_cairo(&graphene_rect(bounds));
    cairo.set_source_rgba(
        f64::from(color.red()),
        f64::from(color.green()),
        f64::from(color.blue()),
        f64::from(color.alpha()),
    );
    cairo.set_line_width(width);
    let inset = width / 2.0;
    cairo.rectangle(
        inset,
        inset,
        (f64::from(bounds.width) - width).max(0.0),
        (f64::from(bounds.height) - width).max(0.0),
    );
    let _ignored = cairo.stroke();
}

fn snapshot_file_icon(snapshot: &gtk::Snapshot, bounds: Rect, color: gdk::RGBA) {
    let icon_size = bounds.height.min(24.0).min(bounds.width).max(1.0);
    let scale = f64::from(icon_size / 24.0);
    let cairo = snapshot.append_cairo(&graphene_rect(bounds));
    cairo.translate(4.0, f64::from((bounds.height - icon_size) / 2.0));
    cairo.scale(scale, scale);
    cairo.set_source_rgba(
        f64::from(color.red()),
        f64::from(color.green()),
        f64::from(color.blue()),
        f64::from(color.alpha()),
    );
    cairo.set_line_width(2.0);
    cairo.set_line_cap(gtk::cairo::LineCap::Round);
    cairo.set_line_join(gtk::cairo::LineJoin::Round);
    // Lucide "file" icon geometry, rendered directly by the snapshot canvas.
    cairo.move_to(14.0, 2.0);
    cairo.line_to(6.0, 2.0);
    cairo.curve_to(4.9, 2.0, 4.0, 2.9, 4.0, 4.0);
    cairo.line_to(4.0, 20.0);
    cairo.curve_to(4.0, 21.1, 4.9, 22.0, 6.0, 22.0);
    cairo.line_to(18.0, 22.0);
    cairo.curve_to(19.1, 22.0, 20.0, 21.1, 20.0, 20.0);
    cairo.line_to(20.0, 8.0);
    cairo.close_path();
    let _ignored = cairo.stroke();
    cairo.move_to(14.0, 2.0);
    cairo.line_to(14.0, 8.0);
    cairo.line_to(20.0, 8.0);
    let _ignored = cairo.stroke();
}

/// Translucent selection fill chosen for the host's text color.
///
/// Light text implies a dark surface, which needs a brighter, more opaque
/// fill to stay visible while keeping the glyphs readable.
fn selection_color(text_color: gdk::RGBA) -> gdk::RGBA {
    if perceived_lightness(text_color) > 0.55 {
        gdk::RGBA::new(0.38, 0.60, 1.0, 0.45)
    } else {
        gdk::RGBA::new(0.16, 0.42, 0.86, 0.30)
    }
}

/// Signed scroll distance for one auto-scroll tick along one axis.
///
/// `position` is the pointer offset from the viewport's leading edge and
/// `extent` is the viewport size. Inside the middle of the viewport the step is
/// zero; within `AUTOSCROLL_EDGE` of an edge, or beyond it, the step grows with
/// the distance into that band, capped at `AUTOSCROLL_MAX_STEP`.
fn autoscroll_step(position: f64, extent: f64) -> f64 {
    if !position.is_finite() || !extent.is_finite() || extent <= AUTOSCROLL_EDGE * 2.0 {
        return 0.0;
    }
    let overshoot = if position < AUTOSCROLL_EDGE {
        position - AUTOSCROLL_EDGE
    } else if position > extent - AUTOSCROLL_EDGE {
        position - (extent - AUTOSCROLL_EDGE)
    } else {
        0.0
    };
    (overshoot * AUTOSCROLL_SPEED).clamp(-AUTOSCROLL_MAX_STEP, AUTOSCROLL_MAX_STEP)
}

/// Elapsed frame time as a multiple of the 60 Hz reference frame.
///
/// Clamped so a stalled frame (for example after the window was hidden)
/// cannot produce one huge jump, and a duplicate timestamp still moves.
fn frame_scale(elapsed_us: i64) -> f64 {
    let elapsed = f64::from(i32::try_from(elapsed_us).unwrap_or(i32::MAX));
    (elapsed / AUTOSCROLL_REFERENCE_FRAME_US).clamp(0.25, 4.0)
}

/// Distance from a point to the nearest edge of a rectangle (zero inside).
fn distance(rect: Rect, x: f32, y: f32) -> f32 {
    let dx = (rect.x - x).max(0.0).max(x - (rect.x + rect.width));
    let dy = (rect.y - y).max(0.0).max(y - (rect.y + rect.height));
    dx.hypot(dy)
}

fn perceived_lightness(color: gdk::RGBA) -> f32 {
    color.red() * 0.2126 + color.green() * 0.7152 + color.blue() * 0.0722
}

fn image_failure_label(
    primary: ImageDecodeFailure,
    fallback: Option<ImageDecodeFailure>,
) -> &'static str {
    if primary == ImageDecodeFailure::Unavailable
        && fallback.is_none_or(|failure| failure == ImageDecodeFailure::Unavailable)
    {
        "Image unavailable"
    } else {
        "Image cannot be displayed"
    }
}

fn ink_bounds(strokes: &[onenote_core::InkStroke]) -> Option<Rect> {
    strokes
        .iter()
        .flat_map(|stroke| stroke.points.iter())
        .map(|point| Rect {
            x: point.x,
            y: point.y,
            width: 0.0,
            height: 0.0,
        })
        .reduce(Rect::union)
}

fn rgba(color: Color) -> gdk::RGBA {
    gdk::RGBA::new(
        f32::from(color.red) / 255.0,
        f32::from(color.green) / 255.0,
        f32::from(color.blue) / 255.0,
        f32::from(color.alpha) / 255.0,
    )
}

fn color_from_rgba(color: gdk::RGBA) -> Color {
    let channel = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round().to_u8().unwrap_or(0);
    Color {
        red: channel(color.red()),
        green: channel(color.green()),
        blue: channel(color.blue()),
        alpha: channel(color.alpha()),
    }
}

fn graphene_rect(rect: Rect) -> graphene::Rect {
    graphene::Rect::new(rect.x, rect.y, rect.width, rect.height)
}

fn translate_rect(rect: Rect, x: f32, y: f32) -> Rect {
    Rect {
        x: rect.x + x,
        y: rect.y + y,
        ..rect
    }
}

fn append_metadata_match(
    matches: &mut Vec<FindMatch>,
    limit: usize,
    bounds: Rect,
    values: [Option<&str>; 4],
    query: &str,
    options: FindOptions,
) {
    if matches.len() < limit
        && values
            .into_iter()
            .flatten()
            .any(|value| !crate::find_text_ranges(value, query, options, 1).is_empty())
    {
        matches.push(FindMatch {
            bounds: vec![bounds],
        });
    }
}

fn rects_intersect(left: Rect, right: Rect) -> bool {
    left.x < right.x + right.width
        && left.x + left.width > right.x
        && left.y < right.y + right.height
        && left.y + left.height > right.y
}

fn contains(rect: Rect, x: f32, y: f32) -> bool {
    x >= rect.x && x <= rect.x + rect.width && y >= rect.y && y <= rect.y + rect.height
}

fn next_attachment_index(current: Option<usize>, len: usize, backwards: bool) -> Option<usize> {
    if len == 0 {
        return None;
    }
    match current {
        None => Some(if backwards { len - 1 } else { 0 }),
        Some(0) if backwards => None,
        Some(index) if !backwards && index + 1 >= len => None,
        Some(index) if backwards => Some(index - 1),
        Some(index) => Some(index + 1),
    }
}

fn reveal_adjustment(adjustment: &gtk::Adjustment, start: f64, extent: f64) {
    let end = start + extent;
    let visible_start = adjustment.value();
    let visible_end = visible_start + adjustment.page_size();
    if start < visible_start {
        adjustment.set_value(start);
    } else if end > visible_end {
        adjustment.set_value(end - adjustment.page_size());
    }
}

fn to_pango_units(value: f32) -> i32 {
    finite_f32_to_i32(value * 1_024.0)
}

fn finite_f32_to_i32(value: f32) -> i32 {
    if value.is_nan() {
        0
    } else if value.is_sign_negative() {
        value.to_i32().unwrap_or(i32::MIN)
    } else {
        value.to_i32().unwrap_or(i32::MAX)
    }
}

fn f64_to_f32(value: f64) -> f32 {
    if value.is_nan() {
        0.0
    } else if value.is_sign_negative() {
        value.to_f32().unwrap_or(f32::MIN)
    } else {
        value.to_f32().unwrap_or(f32::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        autoscroll_step, frame_scale, image_failure_label, next_attachment_index, normalize_zoom,
        selection_color, ImageDecodeFailure, PageCanvas, AUTOSCROLL_MAX_STEP, CANVAS_MARGIN,
        DEFAULT_ZOOM, MAX_ZOOM, MIN_ZOOM,
    };
    use crate::FindOptions;
    use crate::PageView;
    use gtk::prelude::*;
    use gtk::subclass::prelude::ObjectSubclassIsExt;
    use onenote_core::{
        Attachment, ObjectId, PageId, Rect, ResourceId, ResourceRef, ResourceStatus, TextAlignment,
        TextBlock, TextStyle,
    };
    use onenote_render::{
        AccessibilityRole, AccessibilitySemantics, HitAction, HitRegion, PageScene, SceneNode,
        SceneNodeId, ScenePrimitive,
    };
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::Arc;

    #[test]
    fn zoom_normalization_is_finite_and_bounded() {
        assert_zoom_eq(normalize_zoom(0.1), MIN_ZOOM);
        assert_zoom_eq(normalize_zoom(10.0), MAX_ZOOM);
        assert_zoom_eq(normalize_zoom(f32::NAN), DEFAULT_ZOOM);
        assert_zoom_eq(normalize_zoom(f32::INFINITY), DEFAULT_ZOOM);
        assert_zoom_eq(normalize_zoom(1.21), 1.21);
    }

    #[test]
    fn attachment_focus_enters_moves_and_leaves_at_boundaries() {
        assert_eq!(next_attachment_index(None, 3, false), Some(0));
        assert_eq!(next_attachment_index(Some(0), 3, false), Some(1));
        assert_eq!(next_attachment_index(Some(2), 3, false), None);
        assert_eq!(next_attachment_index(None, 3, true), Some(2));
        assert_eq!(next_attachment_index(Some(2), 3, true), Some(1));
        assert_eq!(next_attachment_index(Some(0), 3, true), None);
        assert_eq!(next_attachment_index(None, 0, false), None);
    }

    #[test]
    fn image_failure_labels_distinguish_missing_and_undecodable_data() {
        assert_eq!(
            image_failure_label(ImageDecodeFailure::Unavailable, None),
            "Image unavailable"
        );
        assert_eq!(
            image_failure_label(
                ImageDecodeFailure::Unavailable,
                Some(ImageDecodeFailure::Unavailable)
            ),
            "Image unavailable"
        );
        assert_eq!(
            image_failure_label(
                ImageDecodeFailure::CannotDisplay,
                Some(ImageDecodeFailure::Unavailable)
            ),
            "Image cannot be displayed"
        );
    }

    #[test]
    fn attachment_pointer_and_click_dispatch_the_resource_action() {
        if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
            return;
        }
        if gtk::init().is_err() {
            return;
        }
        let resource_id = ResourceId::new("attachment");
        let node_id = SceneNodeId("node".to_owned());
        let object_id = ObjectId::new("object");
        let bounds = Rect {
            x: 0.0,
            y: 0.0,
            width: 180.0,
            height: 44.0,
        };
        let scene = PageScene {
            page_id: PageId::new("page"),
            bounds,
            nodes: vec![SceneNode {
                id: node_id.clone(),
                source_object_id: object_id.clone(),
                bounds,
                flow_path: Vec::new(),
                z_index: 0,
                primitive: ScenePrimitive::Attachment(Attachment {
                    resource: ResourceRef {
                        id: resource_id.clone(),
                        name: "manual\0.pdf".to_owned(),
                        media_type: "application/pdf".to_owned(),
                        size: 12,
                        status: ResourceStatus::Available,
                    },
                    icon: None,
                    width: None,
                    height: None,
                }),
                accessibility: AccessibilitySemantics {
                    role: AccessibilityRole::Attachment,
                    label: "manual.pdf".to_owned(),
                    description: None,
                },
            }],
            hit_regions: vec![HitRegion {
                node_id,
                source_object_id: object_id,
                bounds,
                action: HitAction::OpenAttachment(resource_id.clone()),
            }],
            diagnostics: Vec::new(),
        };
        let canvas = PageCanvas::new();
        canvas.set_scene(Some(Arc::new(scene)));
        let attachment_matches = canvas.find("MANUAL", FindOptions::default(), 10);
        assert_eq!(attachment_matches.len(), 1);
        assert_eq!(attachment_matches[0].bounds, vec![bounds]);
        canvas.set_find_highlights(attachment_matches, Some(0), true);
        for color in [gtk::gdk::RGBA::BLACK, gtk::gdk::RGBA::WHITE] {
            canvas.set_default_text_color(&color);
            let snapshot = gtk::Snapshot::new();
            canvas.snapshot_scene(&snapshot);
            assert!(snapshot.to_node().is_some());
        }
        let dispatched = Rc::new(RefCell::new(Vec::new()));
        let dispatched_from_handler = Rc::clone(&dispatched);
        canvas.set_action_handler(Some(move |action| {
            dispatched_from_handler.borrow_mut().push(action);
        }));

        canvas.update_pointer_at(40.0, 40.0);
        assert_eq!(canvas.tooltip_text().as_deref(), Some("manual�.pdf"));
        canvas.activate_at(40.0, 40.0);

        assert_eq!(
            dispatched.borrow().as_slice(),
            &[HitAction::OpenAttachment(resource_id)]
        );
        assert_eq!(canvas.imp().focused_attachment.get(), Some(0));
        assert!(canvas.activate_focused_attachment());
        assert_eq!(dispatched.borrow().len(), 2);
    }

    #[test]
    fn text_selection_highlight_is_readable_in_light_and_dark_themes() {
        // Composite the translucent fill over each theme surface, then require
        // WCAG AA contrast for the text and a visible change from the surface.
        let cases = [
            (gtk::gdk::RGBA::BLACK, [1.0, 1.0, 1.0]),
            (gtk::gdk::RGBA::WHITE, [0.118, 0.118, 0.118]),
        ];
        for (text, surface) in cases {
            let fill = selection_color(text);
            let alpha = fill.alpha();
            let composite = [
                surface[0] * (1.0 - alpha) + fill.red() * alpha,
                surface[1] * (1.0 - alpha) + fill.green() * alpha,
                surface[2] * (1.0 - alpha) + fill.blue() * alpha,
            ];
            let text_rgb = [text.red(), text.green(), text.blue()];
            assert!(contrast(text_rgb, composite) >= 4.5);
            assert!(contrast(surface, composite) >= 1.2);
        }
    }

    #[test]
    fn text_selection_drag_copies_unicode_in_reading_order_across_zoom() {
        if !display_available() {
            return;
        }
        let first = "Héllo wörld";
        let second = "second 😀 line";
        let canvas = PageCanvas::new();
        canvas.set_scene(Some(Arc::new(text_scene(vec![
            text_node("b", "o2", second, 0.0, 30.0),
            text_node("a", "o1", first, 0.0, 0.0),
        ]))));
        let changes = Rc::new(Cell::new(0_u32));
        let counter = Rc::clone(&changes);
        canvas.connect_selection_changed(move |_| counter.set(counter.get() + 1));

        // Scene order is stacking order; reading order is top-to-bottom.
        let (x, y) = widget_point(&canvas, 0.1, 5.0);
        canvas.press_selection_at(x, y, 1, false);
        assert!(!canvas.has_selection());
        let (x, y) = widget_point(&canvas, 299.0, 35.0);
        canvas.drag_selection_to(x, y);
        assert!(canvas.has_selection());
        assert_eq!(
            canvas.selected_text().as_deref(),
            Some("Héllo wörld\nsecond 😀 line")
        );
        let before = selection_rectangles(&canvas);
        assert!(!before.is_empty());

        canvas.set_zoom(2.0);
        assert_eq!(
            canvas.selected_text().as_deref(),
            Some("Héllo wörld\nsecond 😀 line")
        );
        let after = selection_rectangles(&canvas);
        assert_eq!(before.len(), after.len());
        for (left, right) in before.iter().zip(&after) {
            assert!((left.x - right.x).abs() < 0.5 && (left.y - right.y).abs() < 0.5);
        }

        // The same logical point resolves to the same caret at any zoom, and
        // the caret never lands inside a multibyte character.
        let caret_at = |canvas: &PageCanvas| {
            let (x, y) = widget_point(canvas, 30.0, 35.0);
            canvas.text_position_at(x, y, false).unwrap()
        };
        let zoomed = caret_at(&canvas);
        canvas.set_zoom(1.0);
        assert_eq!(caret_at(&canvas), zoomed);
        assert!(second.is_char_boundary(zoomed.byte));
        // The collapsed press is a caret, not a selection; only the drag emits.
        assert_eq!(changes.get(), 1);
    }

    #[test]
    fn text_selection_word_paragraph_shift_and_select_all() {
        if !display_available() {
            return;
        }
        let canvas = PageCanvas::new();
        canvas.set_scene(Some(Arc::new(text_scene(vec![
            text_node("a", "o1", "Héllo wörld", 0.0, 0.0),
            text_node("b", "o2", "next", 0.0, 30.0),
        ]))));
        let layout = canvas.node_layout(0).unwrap();
        let byte = "Héllo wörld".find('ö').unwrap();
        let position = layout.layout.index_to_pos(i32::try_from(byte).unwrap());
        let logical_x = f32::from(u16::try_from(position.x() / 1_024).unwrap()) + 1.0;
        let (x, y) = widget_point(&canvas, logical_x, 5.0);

        canvas.press_selection_at(x, y, 2, false);
        assert_eq!(canvas.selected_text().as_deref(), Some("wörld"));
        canvas.press_selection_at(x, y, 3, false);
        assert_eq!(canvas.selected_text().as_deref(), Some("Héllo wörld"));

        canvas.press_selection_at(x, y, 1, false);
        let (end_x, end_y) = widget_point(&canvas, 299.0, 35.0);
        canvas.press_selection_at(end_x, end_y, 1, true);
        assert_eq!(canvas.selected_text().as_deref(), Some("örld\nnext"));

        canvas.select_all();
        assert_eq!(canvas.selected_text().as_deref(), Some("Héllo wörld\nnext"));
        for color in [gtk::gdk::RGBA::BLACK, gtk::gdk::RGBA::WHITE] {
            canvas.set_default_text_color(&color);
            let snapshot = gtk::Snapshot::new();
            canvas.snapshot_scene(&snapshot);
            assert!(snapshot.to_node().is_some());
        }

        // Clicking empty canvas and replacing the scene both clear selection.
        let (x, y) = widget_point(&canvas, 150.0, 200.0);
        canvas.press_selection_at(x, y, 1, false);
        assert!(!canvas.has_selection());
        canvas.select_all();
        canvas.set_scene(None);
        assert!(!canvas.has_selection());
        assert_eq!(canvas.selected_text(), None);
    }

    #[test]
    fn text_selection_prefers_highest_overlapping_node() {
        if !display_available() {
            return;
        }
        let canvas = PageCanvas::new();
        canvas.set_scene(Some(Arc::new(text_scene(vec![
            text_node("under", "o1", "under", 0.0, 0.0),
            text_node("over", "o2", "over", 0.0, 0.0),
        ]))));
        let (x, y) = widget_point(&canvas, 2.0, 5.0);
        canvas.press_selection_at(x, y, 2, false);
        assert_eq!(canvas.selected_text().as_deref(), Some("over"));
    }

    #[test]
    fn text_selection_autoscroll_steps_grow_toward_edges_and_stay_bounded() {
        assert!(autoscroll_step(300.0, 600.0).abs() < f64::EPSILON);
        assert!(autoscroll_step(10.0, 600.0) < 0.0);
        assert!(autoscroll_step(590.0, 600.0) > 0.0);
        assert!(autoscroll_step(-200.0, 600.0) < autoscroll_step(0.0, 600.0));
        assert!(autoscroll_step(800.0, 600.0) > autoscroll_step(600.0, 600.0));
        assert!((autoscroll_step(10_000.0, 600.0) - AUTOSCROLL_MAX_STEP).abs() < f64::EPSILON);
        assert!(autoscroll_step(10.0, 20.0).abs() < f64::EPSILON);
        assert!(autoscroll_step(f64::NAN, 600.0).abs() < f64::EPSILON);
    }

    #[test]
    fn text_selection_autoscroll_frame_scale_is_time_based_and_bounded() {
        assert!((frame_scale(16_667) - 1.0).abs() < 0.001);
        // A 144 Hz frame moves less per tick so the rate per second matches.
        assert!((frame_scale(6_944) - 0.4166).abs() < 0.001);
        assert!((frame_scale(0) - 0.25).abs() < f64::EPSILON);
        assert!((frame_scale(5_000_000) - 4.0).abs() < f64::EPSILON);
        assert!((frame_scale(-10) - 0.25).abs() < f64::EPSILON);
    }

    #[test]
    fn text_selection_highlight_skips_paragraphs_outside_the_viewport() {
        if !display_available() {
            return;
        }
        let canvas = PageCanvas::new();
        canvas.set_scene(Some(Arc::new(text_scene(vec![
            text_node("a", "o1", "first", 0.0, 0.0),
            text_node("b", "o2", "second", 0.0, 1_000.0),
        ]))));
        canvas.select_all();
        let scene = canvas.scene().unwrap();
        let resolved = canvas.resolved_layout(&scene);
        let everything = canvas.selection_rectangles(&scene, &resolved, None);
        let top = Rect {
            x: 0.0,
            y: 0.0,
            width: 300.0,
            height: 100.0,
        };
        let visible = canvas.selection_rectangles(&scene, &resolved, Some(top));
        assert!(everything.len() > visible.len());
        assert!(!visible.is_empty());
        assert!(visible.iter().all(|rect| rect.y < 100.0));
    }

    #[test]
    fn text_selection_autoscroll_scrolls_and_extends_the_drag() {
        if !display_available() {
            return;
        }
        let view = PageView::new();
        let nodes = (0..40_u8)
            .map(|index| {
                let y = f32::from(index) * 30.0;
                text_node(&format!("n{index}"), "o1", &format!("line {index}"), 0.0, y)
            })
            .collect();
        view.set_scene(Some(Arc::new(text_scene(nodes))));
        let canvas = view.canvas();
        let vertical = view.widget().vadjustment();
        vertical.configure(0.0, 0.0, 1_400.0, 1.0, 100.0, 200.0);
        view.widget()
            .hadjustment()
            .configure(0.0, 0.0, 400.0, 1.0, 100.0, 400.0);

        let (x, y) = widget_point(canvas, 1.0, 5.0);
        canvas.press_selection_at(x, y, 1, false);
        // Hold the pointer below the viewport's bottom edge.
        canvas.imp().autoscroll_pointer.set(Some((x, 260.0)));
        assert!(canvas.autoscroll_tick(1.0));
        assert!(vertical.value() > 0.0);
        let first = canvas.selected_text().unwrap();
        for _ in 0..10 {
            canvas.autoscroll_tick(1.0);
        }
        let later = canvas.selected_text().unwrap();
        assert!(later.len() > first.len());
        assert!(later.starts_with("line 0\n"));

        // Ending the drag stops the timer on its next tick.
        canvas.imp().autoscroll_pointer.set(None);
        assert!(!canvas.autoscroll_tick(1.0));
    }

    #[test]
    fn text_selection_canvas_hosts_and_releases_a_context_popover() {
        if !display_available() {
            return;
        }
        let canvas = PageCanvas::new();
        let popover = gtk::PopoverMenu::from_model(None::<&gtk::gio::MenuModel>);
        popover.set_parent(&canvas);
        canvas.allocate(200, 200, -1, None);
        assert_eq!(popover.parent().as_ref(), Some(canvas.upcast_ref()));
        // Dropping the last canvas reference runs dispose, which must unparent.
        drop(canvas);
        assert!(popover.parent().is_none());
    }

    fn display_available() -> bool {
        (std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some())
            && gtk::init().is_ok()
    }

    fn widget_point(canvas: &PageCanvas, x: f32, y: f32) -> (f64, f64) {
        let bounds = canvas.resolved_scene_bounds().unwrap();
        let zoom = canvas.zoom();
        (
            f64::from((x - bounds.x + CANVAS_MARGIN) * zoom),
            f64::from((y - bounds.y + CANVAS_MARGIN) * zoom),
        )
    }

    fn selection_rectangles(canvas: &PageCanvas) -> Vec<Rect> {
        let scene = canvas.scene().unwrap();
        let resolved = canvas.resolved_layout(&scene);
        canvas.selection_rectangles(&scene, &resolved, None)
    }

    fn text_scene(nodes: Vec<SceneNode>) -> PageScene {
        PageScene {
            page_id: PageId::new("page"),
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 300.0,
                height: 300.0,
            },
            nodes,
            hit_regions: Vec::new(),
            diagnostics: Vec::new(),
        }
    }

    fn text_node(id: &str, object: &str, text: &str, x: f32, y: f32) -> SceneNode {
        SceneNode {
            id: SceneNodeId(id.to_owned()),
            source_object_id: ObjectId::new(object),
            bounds: Rect {
                x,
                y,
                width: 300.0,
                height: 20.0,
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
            accessibility: AccessibilitySemantics {
                role: AccessibilityRole::Decoration,
                label: String::new(),
                description: None,
            },
        }
    }

    fn contrast(left: [f32; 3], right: [f32; 3]) -> f32 {
        let luminance = |rgb: [f32; 3]| {
            let channel = |value: f32| {
                if value <= 0.039_28 {
                    value / 12.92
                } else {
                    ((value + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * channel(rgb[0]) + 0.7152 * channel(rgb[1]) + 0.0722 * channel(rgb[2])
        };
        let (left, right) = (luminance(left), luminance(right));
        (left.max(right) + 0.05) / (left.min(right) + 0.05)
    }

    fn assert_zoom_eq(actual: f32, expected: f32) {
        assert!((actual - expected).abs() <= f32::EPSILON);
    }
}
