//! Frames in which only a scroll view moved.
//!
//! A scroll view that culls ([`crate::Div::cull_offscreen`]) and replays
//! ([`crate::Div::replay_scroll`]) paints its content and a band around
//! it, and the frame keeps what it painted unclipped by the view: its
//! primitives, and the hitboxes its content inserted. When a scroll moves
//! nothing but that view's offset, the next frame is not drawn: the last
//! one is shown with the content moved and clipped to the view again, as
//! long as the band covers the view. Its view does not render, lay out or
//! paint, and the moved hitboxes take the scroll that follows.
//!
//! What the content registered with the bounds it had, such as mouse
//! listeners, is not moved. So before any mouse event but a scroll reaches
//! a frame that was shown moved, the window draws it for real; it also does
//! so shortly after the scrolling stops, and whenever anything else asks
//! for a frame.

use crate::{
    App, Bounds, ContentMask, EntityId, Pixels, Point, Window,
    scene::{RegionMove, SceneRegion},
};
use std::{cell::RefCell, ops::Range, rc::Rc, time::Duration};

/// How long after the last moved frame the window draws one for real.
const SETTLE: Duration = Duration::from_millis(150);

/// Half-height of the unclipped vertical mask used for non-culled replay
/// regions (such as [`crate::Div::replay_offset`]).
const UNBOUNDED_VERTICAL_EXTENT: Pixels = Pixels(16_384.);

/// A scroll view's content, as a frame recorded it.
pub(crate) struct ScrollRegion {
    /// The view's scroll offset.
    offset: Rc<RefCell<Point<Pixels>>>,
    /// The view the scroll view was rendered by.
    view: EntityId,
    /// The offset the content was painted at.
    painted: Point<Pixels>,
    /// How far down the content is shown moved from there.
    shown: Pixels,
    /// The scroll view's own clip.
    clip: ContentMask<Pixels>,
    /// From where to where, in the window, the content is painted all;
    /// `None` when the region is not culled and can move to any vertical offset.
    band: Option<(Pixels, Pixels)>,
    /// The hitboxes its content inserted, clipped, in the frame's hitboxes.
    hitboxes: Range<usize>,
    /// The same, unclipped, in the frame's region hitboxes.
    hitbox_store: Range<usize>,
    scene: Option<SceneRegion>,
    movable: bool,
}

impl ScrollRegion {
    /// How far down to move the content for the view to be at `offset`,
    /// in whole device pixels: none when the band does not cover the view
    /// there.
    fn delta(&self, offset: Point<Pixels>, scale_factor: f32) -> Option<Pixels> {
        if offset.x != self.painted.x {
            return None;
        }
        let delta = Pixels(f32::from(offset.y - self.painted.y) * scale_factor).round();
        let delta = Pixels(f32::from(delta) / scale_factor);
        if let Some((top, bottom)) = self.band {
            let view = self.clip.bounds;
            if view.top() - delta < top || view.bottom() - delta > bottom {
                return None;
            }
        }
        Some(delta)
    }

    fn replayable(&self) -> bool {
        self.movable && self.scene.as_ref().is_some_and(|scene| scene.movable)
    }
}

/// Unclipped hitbox bounds and mask, as inserted.
pub(crate) type RegionHitbox = (Bounds<Pixels>, ContentMask<Pixels>);

impl Window {
    /// Prepaints a replaying scroll view's children in `f`, scrolled to
    /// `offset`, as a region painted all within `band` (or unculled when `None`).
    pub(crate) fn prepaint_scroll_region<R>(
        &mut self,
        offset: &Rc<RefCell<Point<Pixels>>>,
        painted: Point<Pixels>,
        band: Option<(Pixels, Pixels)>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        if self.recording_region.is_some() {
            return f(self);
        }
        let clip = self.content_mask();
        let hitboxes = self.next_frame.hitboxes.len();
        let hitbox_store = self.next_frame.region_hitboxes.len();
        let index = self.next_frame.scroll_regions.len();
        self.next_frame.scroll_regions.push(ScrollRegion {
            offset: offset.clone(),
            view: self.current_view(),
            painted,
            shown: Pixels(0.),
            clip,
            band,
            hitboxes: hitboxes..hitboxes,
            hitbox_store: hitbox_store..hitbox_store,
            scene: None,
            movable: true,
        });
        self.recording_region = Some(index);
        let result = self.with_replaced_content_mask(region_mask(clip, band), f);
        self.recording_region = None;
        let region = &mut self.next_frame.scroll_regions[index];
        region.hitboxes.end = self.next_frame.hitboxes.len();
        region.hitbox_store.end = self.next_frame.region_hitboxes.len();
        if region.hitboxes.len() != region.hitbox_store.len() {
            region.movable = false;
        }
        result
    }

    /// Paints the children of the scroll view `offset` belongs to in `f`:
    /// into its region, when its prepaint recorded one.
    pub(crate) fn paint_scroll_region(
        &mut self,
        offset: &Rc<RefCell<Point<Pixels>>>,
        f: impl FnOnce(&mut Self),
    ) {
        let index = self
            .next_frame
            .scroll_regions
            .iter()
            .rposition(|region| Rc::ptr_eq(&region.offset, offset) && region.scene.is_none());
        let Some(index) = index.filter(|_| !self.next_frame.scene.in_region()) else {
            return f(self);
        };
        let region = &self.next_frame.scroll_regions[index];
        let (clip, band) = (region.clip, region.band);
        self.next_frame
            .scene
            .begin_region(clip.scale(self.scale_factor()));
        self.with_replaced_content_mask(region_mask(clip, band), f);
        self.next_frame.scroll_regions[index].scene = self.next_frame.scene.end_region();
    }

    /// Notes that what is being prepainted can't be moved later, when a
    /// region is being recorded.
    pub(crate) fn pin_scroll_region(&mut self) {
        if let Some(index) = self.recording_region {
            self.next_frame.scroll_regions[index].movable = false;
        }
    }

    /// The bounds and mask to give a hitbox inserted with `mask`: clipped
    /// to the region being recorded, if any, which keeps them unclipped.
    pub(crate) fn region_hitbox_mask(
        &mut self,
        bounds: Bounds<Pixels>,
        mask: ContentMask<Pixels>,
    ) -> ContentMask<Pixels> {
        let Some(index) = self.recording_region else {
            return mask;
        };
        self.next_frame.region_hitboxes.push((bounds, mask));
        mask.intersect(&self.next_frame.scroll_regions[index].clip)
    }

    /// Asks for the scroll view `offset` belongs to, which just moved, to
    /// be shown moved in the next frame instead of drawn. False when it
    /// can't be, and its view has to render.
    pub(crate) fn request_scroll_replay(&mut self, offset: &Rc<RefCell<Point<Pixels>>>) -> bool {
        let scale_factor = self.scale_factor();
        let to = *offset.borrow();
        let replayable = self.rendered_frame.scroll_regions.iter().any(|region| {
            Rc::ptr_eq(&region.offset, offset)
                && region.replayable()
                && region.delta(to, scale_factor).is_some()
        });
        if replayable && self.invalidator.not_drawing() {
            self.scroll_replay_pending = true;
            self.invalidator.set_dirty(true);
            return true;
        }
        false
    }

    /// Shows the rendered frame with its scroll views moved to their
    /// offsets, if it can be; false when it has to be drawn.
    pub(crate) fn replay_scroll(&mut self, cx: &mut App) -> bool {
        let scale_factor = self.scale_factor();
        let frame = &mut self.rendered_frame;
        // Every region shown moved, as each is shown from where it was
        // painted; none when none moved since the last frame.
        let mut changed = false;
        let mut moves = Vec::new();
        for (index, region) in frame.scroll_regions.iter().enumerate() {
            let offset = *region.offset.borrow();
            let delta = region.delta(offset, scale_factor);
            changed |= delta != Some(region.shown);
            if delta == Some(Pixels(0.)) && region.shown == Pixels(0.) {
                continue;
            }
            let (Some(delta), Some(scene)) = (delta, region.scene.clone()) else {
                return false;
            };
            if !region.replayable() {
                return false;
            }
            moves.push((index, delta, scene));
        }
        if !changed {
            return true;
        }
        if !frame.scene.can_move_regions() {
            return false;
        }
        let mut scene_moves = Vec::with_capacity(moves.len());
        for (index, delta, scene) in moves {
            let region = &mut frame.scroll_regions[index];
            region.shown = delta;
            let clip = region.clip;
            for (hitbox, &(bounds, mask)) in frame.hitboxes[region.hitboxes.clone()]
                .iter_mut()
                .zip(&frame.region_hitboxes[region.hitbox_store.clone()])
            {
                hitbox.bounds = moved(bounds, delta);
                hitbox.content_mask = ContentMask {
                    bounds: moved(mask.bounds, delta),
                }
                .intersect(&clip);
            }
            scene_moves.push(RegionMove {
                region: scene,
                delta: Point::new(Pixels(0.), delta).scale(scale_factor),
                clip: clip.scale(scale_factor),
            });
        }
        frame.scene.move_regions(&scene_moves);
        self.scroll_replayed = true;
        self.settle_scroll_replay(cx);
        true
    }

    /// Before a frame is drawn for real over one shown moved: the views
    /// whose content moved render again, cached or not.
    pub(crate) fn redraw_scroll_regions(&mut self) {
        if !std::mem::take(&mut self.scroll_replayed) {
            return;
        }
        let views: Vec<EntityId> = self
            .rendered_frame
            .scroll_regions
            .iter()
            .map(|region| region.view)
            .collect();
        for view in views {
            self.mark_view_dirty(view);
        }
    }

    /// Draws the frame for real once no scroll has moved it for a while.
    fn settle_scroll_replay(&mut self, cx: &mut App) {
        let executor = cx.background_executor().clone();
        self.scroll_replayed_at = executor.now();
        if self.scroll_settle.is_some() {
            return;
        }
        self.scroll_settle = Some(self.spawn(cx, async move |cx| {
            loop {
                let Ok(wait) = cx.update(|window, _| {
                    SETTLE.saturating_sub(executor.now() - window.scroll_replayed_at)
                }) else {
                    return;
                };
                if wait.is_zero() {
                    break;
                }
                executor.timer(wait).await;
            }
            cx.update(|window, _| {
                window.scroll_settle = None;
                if window.scroll_replayed {
                    window.invalidator.set_dirty(true);
                }
            })
            .ok();
        }));
    }
}

fn moved(bounds: Bounds<Pixels>, delta: Pixels) -> Bounds<Pixels> {
    Bounds::new(
        Point::new(bounds.origin.x, bounds.origin.y + delta),
        bounds.size,
    )
}

/// The view's clip, stretched over `band` (or wide vertically when unculled).
fn region_mask(
    clip: ContentMask<Pixels>,
    band: Option<(Pixels, Pixels)>,
) -> ContentMask<Pixels> {
    let (top, bottom) = band.unwrap_or((
        clip.bounds.top() - UNBOUNDED_VERTICAL_EXTENT,
        clip.bounds.bottom() + UNBOUNDED_VERTICAL_EXTENT,
    ));
    ContentMask {
        bounds: Bounds::from_corners(
            Point::new(clip.bounds.left(), top),
            Point::new(clip.bounds.right(), bottom),
        ),
    }
}
