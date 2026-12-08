//! Layout that leaves out what lies far outside a scroll view.
//!
//! A scroll view marked with [`crate::Div::cull_offscreen`] remembers where
//! every element inside it was in the last frame, keyed by its path of child
//! indices from the view. In the next frame a [`crate::Div`] inside it lays
//! out a child that was wholly outside the view and a margin around it as an
//! empty box of the same size and margins, and neither prepaints nor paints
//! it. A long page then costs what its visible part does.
//!
//! A child that turns out inside the view after all, because something above
//! it changed size, is laid out on its own in its box's place in the same
//! frame, so nothing is ever missing on screen. A child out of the flow
//! (absolutely positioned, not displayed), one holding the focus or a tab
//! stop, and one whose path another element shares are always laid out.
//!
//! What a left-out child loses is its element state, as any element that
//! is not drawn does: animations keyed on ids restart when it comes back.

use crate::{Bounds, Edges, Pixels, Point, point, px};
use gpui_util::collections::FxHashMap;
use std::{cell::RefCell, rc::Rc};

/// How much of the view's height is kept laid out above and below it, for
/// what moves between frames other than the scroll.
const MARGIN: f32 = 0.1;

/// The same for a view that replays its scrolls, which shows that margin
/// moved for as long as it covers the view.
const REPLAY_MARGIN: f32 = 1.0;

/// The key of the view's own children's paths.
pub(crate) const ROOT_KEY: u64 = 0x6a09_e667_f3bc_c908;

/// The key of child `index` of the element keyed `parent`.
pub(crate) fn child_key(parent: u64, index: usize) -> u64 {
    let mut x = parent ^ (index as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Where an element was, as its parent laid it out.
#[derive(Clone, Copy)]
pub(crate) enum Slot {
    /// Its border box in window coordinates, and its margins.
    Placed {
        bounds: Bounds<Pixels>,
        margin: Edges<Pixels>,
    },
    /// Never left out.
    Kept,
}

/// A scroll view's memory of the elements inside it.
#[derive(Default)]
pub(crate) struct CullState {
    last: FxHashMap<u64, Slot>,
    next: FxHashMap<u64, Slot>,
    /// The view's bounds in the last frame.
    view: Option<Bounds<Pixels>>,
    /// Its scroll offset then.
    offset: Point<Pixels>,
    /// Whether it replays its scrolls.
    replaying: bool,
}

impl CullState {
    pub(crate) fn set_replaying(&mut self, replaying: bool) {
        self.replaying = replaying;
    }

    /// Where, top and bottom, the view at `view` keeps its children.
    pub(crate) fn band(&self, view: Bounds<Pixels>) -> (Pixels, Pixels) {
        let margin = if self.replaying {
            REPLAY_MARGIN
        } else {
            MARGIN
        };
        let margin = view.size.height * margin;
        (view.top() - margin, view.bottom() + margin)
    }

    /// Keeps the element keyed `key` laid out from the next frame on: it
    /// holds a tab stop, which Tab must find even out of view.
    pub(crate) fn keep(&mut self, key: u64) {
        self.next.insert(key, Slot::Kept);
    }
}

/// A scroll view being laid out or prepainted.
pub(crate) struct Scope {
    pub(crate) state: Rc<RefCell<CullState>>,
    /// The band, top and bottom, outside which a child is left out.
    band: Option<(Pixels, Pixels)>,
    /// How far the view scrolled since the places were taken.
    shift: Pixels,
}

/// The window's culling context: the views it is inside of, innermost
/// last, and the key of the element being laid out or prepainted.
pub(crate) struct Cull {
    pub(crate) scopes: Vec<Scope>,
    pub(crate) key: u64,
}

impl Default for Cull {
    fn default() -> Self {
        Self {
            scopes: Vec::new(),
            key: ROOT_KEY,
        }
    }
}

fn outside(bounds: Bounds<Pixels>, (top, bottom): (Pixels, Pixels)) -> bool {
    bounds.bottom() < top || bounds.top() > bottom
}

impl Cull {
    /// Starts laying out the view `state` belongs to, scrolled to
    /// `offset` if it is known yet: last frame's places become the ones to
    /// go by.
    pub(crate) fn enter_layout(
        &mut self,
        state: Rc<RefCell<CullState>>,
        offset: Option<Point<Pixels>>,
    ) {
        let (band, shift) = {
            let mut inner = state.borrow_mut();
            // Last frame's places become the ones to go by; the old map is
            // cleared for this frame's, keeping its room.
            let inner = &mut *inner;
            std::mem::swap(&mut inner.last, &mut inner.next);
            inner.next.clear();
            let shift = offset.map_or(px(0.), |offset| offset.y - inner.offset.y);
            (inner.view.map(|view| inner.band(view)), shift)
        };
        self.scopes.push(Scope { state, band, shift });
    }

    /// Starts prepainting the view `state` belongs to, at `view`, scrolled
    /// to `offset`.
    pub(crate) fn enter_prepaint(
        &mut self,
        state: Rc<RefCell<CullState>>,
        view: Bounds<Pixels>,
        offset: Point<Pixels>,
    ) {
        let band = {
            let mut inner = state.borrow_mut();
            inner.view = Some(view);
            inner.offset = offset;
            inner.band(view)
        };
        self.scopes.push(Scope {
            state,
            band: Some(band),
            shift: px(0.),
        });
    }

    pub(crate) fn leave(&mut self) {
        self.scopes.pop();
    }

    pub(crate) fn active(&self) -> bool {
        !self.scopes.is_empty()
    }

    /// The memory of the view being laid out, innermost.
    pub(crate) fn current(&self) -> Option<Rc<RefCell<CullState>>> {
        self.scopes.last().map(|scope| scope.state.clone())
    }

    /// The box the child keyed `key` is laid out as instead of itself, when
    /// it was wholly outside the view's band last frame.
    pub(crate) fn left_out(&self, key: u64) -> Option<(Bounds<Pixels>, Edges<Pixels>)> {
        let scope = self.scopes.last()?;
        let band = scope.band?;
        match scope.state.borrow().last.get(&key) {
            Some(Slot::Placed { bounds, margin }) => {
                let moved = Bounds::new(
                    point(bounds.origin.x, bounds.origin.y + scope.shift),
                    bounds.size,
                );
                outside(moved, band).then_some((*bounds, *margin))
            }
            _ => None,
        }
    }

    /// Whether `bounds`, where a left-out child's box landed this frame,
    /// is still outside the band.
    pub(crate) fn still_outside(&self, bounds: Bounds<Pixels>) -> bool {
        self.scopes
            .last()
            .and_then(|scope| scope.band)
            .is_some_and(|band| outside(bounds, band))
    }

    /// Remembers where the child keyed `key` is this frame. Two elements
    /// on one path are both kept from then on.
    pub(crate) fn record(&self, key: u64, slot: Slot) {
        let Some(scope) = self.scopes.last() else {
            return;
        };
        let mut state = scope.state.borrow_mut();
        let slot = match slot {
            Slot::Placed { bounds, .. } if bounds.size.height <= px(0.) => Slot::Kept,
            slot => slot,
        };
        state
            .next
            .entry(key)
            .and_modify(|taken| *taken = Slot::Kept)
            .or_insert(slot);
    }
}
