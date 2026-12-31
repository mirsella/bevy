use core::fmt;
use core::ops::{Deref, DerefMut};

use bevy_platform::collections::hash_map::Entry;
use taffy::{TaffyTree, TraversePartialTree};

use bevy_ecs::{
    change_detection::Mut,
    entity::{Entity, EntityHashMap},
    prelude::Resource,
};
use bevy_math::{UVec2, Vec2};
use bevy_utils::default;

use crate::{
    layout::convert, widget::TextMeasure, FixedMeasure, LayoutContext, LayoutError, Measure,
    MeasureArgs, Node, NodeMeasure,
};
use bevy_text::FontCx;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct LayoutNode {
    // Implicit "viewport" node if this `LayoutNode` corresponds to a root UI node entity
    pub(super) viewport: Option<ViewportNode>,
    // The root of its own tree that holds the children of a `LayoutBoundary`
    contents: Option<taffy::NodeId>,
    // The id of the node in the taffy tree
    pub(super) id: taffy::NodeId,
}

impl LayoutNode {
    /// The node that has the children.
    pub(super) fn parent_of_children(&self) -> taffy::NodeId {
        self.contents.unwrap_or(self.id)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(super) struct ViewportNode {
    pub id: taffy::NodeId,
    // The last successful solve belongs to this viewport's lifetime.
    computed_resolution: Option<UVec2>,
}

impl From<taffy::NodeId> for LayoutNode {
    fn from(value: taffy::NodeId) -> Self {
        LayoutNode {
            viewport: None,
            contents: None,
            id: value,
        }
    }
}

pub(crate) struct UiTree<T>(TaffyTree<T>);

#[expect(unsafe_code, reason = "TaffyTree is safe as long as calc is not used")]
// SAFETY: Taffy Tree becomes thread unsafe when you use the calc feature, which we do not implement
unsafe impl Send for UiTree<NodeMeasure> {}

#[expect(unsafe_code, reason = "TaffyTree is safe as long as calc is not used")]
// SAFETY: Taffy Tree becomes thread unsafe when you use the calc feature, which we do not implement
unsafe impl Sync for UiTree<NodeMeasure> {}

impl<T> Deref for UiTree<T> {
    type Target = TaffyTree<T>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for UiTree<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[derive(Resource)]
pub struct UiSurface {
    pub(super) entity_to_taffy: EntityHashMap<LayoutNode>,
    pub(super) taffy: UiTree<NodeMeasure>,
    /// The width the contents of each boundary were last solved at, and the height they gave it.
    boundaries: EntityHashMap<Vec2>,
    taffy_children_scratch: Vec<taffy::NodeId>,
}

fn _assert_send_sync_ui_surface_impl_safe() {
    fn _assert_send_sync<T: Send + Sync>() {}
    _assert_send_sync::<EntityHashMap<taffy::NodeId>>();
    _assert_send_sync::<UiTree<NodeMeasure>>();
    _assert_send_sync::<UiSurface>();
}

impl fmt::Debug for UiSurface {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("UiSurface")
            .field("entity_to_taffy", &self.entity_to_taffy)
            .field("taffy_children_scratch", &self.taffy_children_scratch)
            .finish()
    }
}

impl Default for UiSurface {
    fn default() -> Self {
        let mut taffy: UiTree<NodeMeasure> = UiTree(TaffyTree::new());
        // Rounding goes by the position in the whole tree, which the contents of a boundary do
        // not know. `get_layout` does it, for the nodes whose geometry is updated.
        taffy.disable_rounding();
        Self {
            entity_to_taffy: Default::default(),
            taffy,
            boundaries: Default::default(),
            taffy_children_scratch: Vec::new(),
        }
    }
}

impl UiSurface {
    /// Retrieves the Taffy node associated with the given UI node entity and updates its style.
    /// If no associated Taffy node exists a new Taffy node is inserted into the Taffy layout.
    pub fn upsert_node(
        &mut self,
        layout_context: &LayoutContext,
        entity: Entity,
        node: &Node,
        new_node_context: Option<NodeMeasure>,
    ) {
        let style = convert::from_node(node, layout_context);
        self.upsert_style(entity, style, new_node_context);
    }

    fn upsert_style(
        &mut self,
        entity: Entity,
        style: taffy::Style,
        new_node_context: Option<NodeMeasure>,
    ) {
        let taffy = &mut self.taffy;
        match self.entity_to_taffy.entry(entity) {
            Entry::Occupied(entry) => {
                let taffy_node = *entry.get();
                if new_node_context.is_some() {
                    taffy
                        .set_node_context(taffy_node.id, new_node_context)
                        .unwrap();
                }

                if taffy.style(taffy_node.id).unwrap() != &style {
                    taffy.set_style(taffy_node.id, style).unwrap();
                }
            }
            Entry::Vacant(entry) => {
                let taffy_node = if let Some(measure) = new_node_context {
                    taffy.new_leaf_with_context(style, measure)
                } else {
                    taffy.new_leaf(style)
                };
                entry.insert(taffy_node.unwrap().into());
            }
        }
    }

    /// Like [`Self::upsert_node`], for a node with a [`LayoutBoundary`](crate::LayoutBoundary).
    /// Around it stands a leaf as tall as its contents came out.
    pub fn upsert_boundary(&mut self, layout_context: &LayoutContext, entity: Entity, node: &Node) {
        let style = convert::from_node(node, layout_context);
        let auto = taffy::style_helpers::auto;
        let contents_style = taffy::Style {
            position: taffy::Position::Relative,
            inset: taffy::Rect::auto(),
            margin: taffy::Rect::zero(),
            size: taffy::Size {
                width: taffy::style_helpers::percent(1.0_f32),
                height: style.size.height,
            },
            min_size: taffy::Size {
                width: auto(),
                height: style.min_size.height,
            },
            max_size: taffy::Size {
                width: auto(),
                height: style.max_size.height,
            },
            ..style.clone()
        };
        let expected_height = style.min_size.height.into_option().unwrap_or(0.);
        let mut leaf_style = style;
        leaf_style.min_size.height = auto();
        leaf_style.max_size.height = auto();
        self.upsert_style(entity, leaf_style, None);

        let taffy_node = self.entity_to_taffy.get_mut(&entity).unwrap();
        if let Some(contents) = taffy_node.contents {
            if self.taffy.style(contents).unwrap() != &contents_style {
                self.taffy.set_style(contents, contents_style).unwrap();
            }
            return;
        }
        let children = self.taffy.children(taffy_node.id).unwrap();
        let contents = self.taffy.new_leaf(contents_style).unwrap();
        self.taffy.set_children(contents, &children).unwrap();
        taffy_node.contents = Some(contents);
        let (id, size) = (taffy_node.id, Vec2::new(0., expected_height));
        self.boundaries.insert(entity, size);
        self.set_boundary_height(id, expected_height);
    }

    fn set_boundary_height(&mut self, id: taffy::NodeId, height: f32) {
        let size = Vec2::new(0., height);
        self.taffy
            .set_node_context(id, Some(NodeMeasure::Fixed(FixedMeasure { size })))
            .unwrap();
    }

    /// Makes a boundary an ordinary node again, whose style the caller has yet to update.
    pub fn remove_boundary(&mut self, entity: Entity) {
        let Some(taffy_node) = self.entity_to_taffy.get_mut(&entity) else {
            return;
        };
        if let Some(contents) = taffy_node.contents.take() {
            let children = self.taffy.children(contents).unwrap();
            self.taffy.set_children(taffy_node.id, &children).unwrap();
            self.taffy.set_node_context(taffy_node.id, None).unwrap();
            self.taffy.remove(contents).unwrap();
            self.boundaries.remove(&entity);
        }
    }

    /// Update the `MeasureFunc` of the taffy node corresponding to the given [`Entity`] if the node exists.
    pub fn update_node_context(&mut self, entity: Entity, context: NodeMeasure) -> Option<()> {
        let taffy_node = self.entity_to_taffy.get(&entity)?;
        self.taffy
            .set_node_context(taffy_node.id, Some(context))
            .ok()
    }

    /// Update the children of the taffy node corresponding to the given [`Entity`].
    pub fn update_children(&mut self, entity: Entity, children: impl Iterator<Item = Entity>) {
        self.taffy_children_scratch.clear();

        for child in children {
            if let Some(taffy_node) = self.entity_to_taffy.get_mut(&child) {
                self.taffy_children_scratch.push(taffy_node.id);
                if let Some(viewport) = taffy_node.viewport.take() {
                    self.taffy.remove(viewport.id).unwrap();
                }
            }
        }

        let parent = self.entity_to_taffy[&entity].parent_of_children();
        // Keep root demotion bookkeeping above, even when the child list matches.
        if self
            .taffy
            .child_ids(parent)
            .eq(self.taffy_children_scratch.iter().copied())
        {
            return;
        }
        self.taffy
            .set_children(parent, &self.taffy_children_scratch)
            .unwrap();
    }

    /// Removes children from the entity's taffy node if it exists. Does nothing otherwise.
    pub fn try_remove_children(&mut self, entity: Entity) {
        if let Some(taffy_node) = self.entity_to_taffy.get(&entity) {
            self.taffy
                .set_children(taffy_node.parent_of_children(), &[])
                .unwrap();
        }
    }

    /// Removes the measure from the entity's taffy node if it exists. Does nothing otherwise.
    pub fn try_remove_node_context(&mut self, entity: Entity) {
        if let Some(taffy_node) = self.entity_to_taffy.get(&entity) {
            self.taffy.set_node_context(taffy_node.id, None).unwrap();
        }
    }

    /// Gets or inserts an implicit taffy viewport node corresponding to the given UI root entity
    pub fn get_or_insert_taffy_viewport_node(&mut self, ui_root_entity: Entity) -> taffy::NodeId {
        let root_node = self.entity_to_taffy.get_mut(&ui_root_entity).unwrap();
        root_node
            .viewport
            .get_or_insert_with(|| {
                let implicit_root = self
                    .taffy
                    .new_leaf(taffy::style::Style {
                        display: taffy::style::Display::Grid,
                        // Note: Taffy percentages are floats ranging from 0.0 to 1.0.
                        // So this is setting width:100% and height:100%
                        size: taffy::geometry::Size {
                            width: taffy::style_helpers::percent(1.0_f32),
                            height: taffy::style_helpers::percent(1.0_f32),
                        },
                        align_items: Some(taffy::style::AlignItems::Start),
                        justify_items: Some(taffy::style::JustifyItems::Start),
                        ..default()
                    })
                    .unwrap();
                // Unlike add_child, set_children detaches a promoted root from its
                // previous parent and invalidates that parent's layout cache.
                self.taffy
                    .set_children(implicit_root, &[root_node.id])
                    .unwrap();
                ViewportNode {
                    id: implicit_root,
                    computed_resolution: None,
                }
            })
            .id
    }

    /// Compute the layout for the given implicit taffy viewport node.
    /// Reuses the rounded layout when both the tree and viewport are unchanged.
    /// Changes to a measurement must be submitted through `update_node_context`
    /// or `upsert_node`, as required by Taffy's layout cache.
    /// Returns whether the layout was recomputed.
    pub fn compute_layout(
        &mut self,
        ui_root_entity: Entity,
        render_target_resolution: UVec2,
        buffer_query: &mut bevy_ecs::prelude::Query<&mut bevy_text::ComputedTextBlock>,
        font_system: &mut FontCx,
    ) -> bool {
        let implicit_viewport_node = self.get_or_insert_taffy_viewport_node(ui_root_entity);
        let viewport = self
            .entity_to_taffy
            .get_mut(&ui_root_entity)
            .unwrap()
            .viewport
            .as_mut()
            .unwrap();
        if viewport.computed_resolution == Some(render_target_resolution)
            && !self.taffy.dirty(implicit_viewport_node).unwrap()
        {
            // Taffy caches the solve, but still traverses the entire tree to round
            // it on every compute_layout_with_measure call.
            return false;
        }

        #[cfg(test)]
        super::LAYOUT_SOLVES.with(|solves| solves.set(solves.get() + 1));

        let available_space = taffy::geometry::Size {
            width: taffy::style::AvailableSpace::Definite(render_target_resolution.x as f32),
            height: taffy::style::AvailableSpace::Definite(render_target_resolution.y as f32),
        };

        viewport.computed_resolution = Some(render_target_resolution);
        self.solve(
            implicit_viewport_node,
            available_space,
            buffer_query,
            font_system,
        );
        true
    }

    /// Solves the contents of the boundaries where something changed, or where the layout around
    /// a boundary gave it another width. A new height needs that layout solved again.
    /// Adds the solved boundaries to `solved`, and returns whether there were any.
    pub(super) fn compute_boundaries(
        &mut self,
        buffer_query: &mut bevy_ecs::prelude::Query<&mut bevy_text::ComputedTextBlock>,
        font_system: &mut FontCx,
        solved: &mut Vec<Entity>,
    ) -> bool {
        let first = solved.len();
        solved.extend(self.boundaries.iter().filter_map(|(entity, last)| {
            let taffy_node = &self.entity_to_taffy[entity];
            let width = self.taffy.unrounded_layout(taffy_node.id).size.width;
            let changed =
                last.x != width || self.taffy.dirty(taffy_node.parent_of_children()).unwrap();
            // It has no width while it is hidden, or where nothing lays it out.
            (changed && width > 0.).then_some(*entity)
        }));
        for entity in &solved[first..] {
            let taffy_node = self.entity_to_taffy[entity];
            let contents = taffy_node.parent_of_children();
            let width = self.taffy.unrounded_layout(taffy_node.id).size.width;
            let available_space = taffy::Size {
                width: taffy::AvailableSpace::Definite(width),
                height: taffy::AvailableSpace::MaxContent,
            };
            self.solve(contents, available_space, buffer_query, font_system);
            let layout = self.taffy.unrounded_layout(contents);
            let height = layout.size.height
                - layout.padding.vertical_axis_sum()
                - layout.border.vertical_axis_sum();
            let last = self.boundaries.get_mut(entity).unwrap();
            last.x = width;
            // Heights converted to logical pixels and back are off by a rounding error.
            if (height - last.y).abs() > 0.01 {
                last.y = height;
                self.set_boundary_height(taffy_node.id, height);
            }
        }
        solved.len() > first
    }

    fn solve(
        &mut self,
        root: taffy::NodeId,
        available_space: taffy::Size<taffy::AvailableSpace>,
        buffer_query: &mut bevy_ecs::prelude::Query<&mut bevy_text::ComputedTextBlock>,
        font_system: &mut FontCx,
    ) {
        self.taffy
            .compute_layout_with_measure(
                root,
                available_space,
                |known_dimensions: taffy::Size<Option<f32>>,
                 available_space: taffy::Size<taffy::AvailableSpace>,
                 _node_id: taffy::NodeId,
                 context: Option<&mut NodeMeasure>,
                 style: &taffy::Style|
                 -> taffy::Size<f32> {
                    context
                        .map(|ctx| {
                            let buffer = if let NodeMeasure::Text(text) = ctx
                                && TextMeasure::needs_buffer(
                                    known_dimensions.height,
                                    available_space.width,
                                ) {
                                buffer_query
                                    .get_mut(text.info.entity)
                                    .ok()
                                    .map(Mut::into_inner)
                            } else {
                                None
                            };
                            let size = ctx.measure(MeasureArgs {
                                known_width: known_dimensions.width,
                                known_height: known_dimensions.height,
                                available_width: available_space.width,
                                available_height: available_space.height,
                                font_system,
                                buffer,
                                style,
                            });
                            taffy::Size {
                                width: size.x,
                                height: size.y,
                            }
                        })
                        .unwrap_or(taffy::Size::ZERO)
                },
            )
            .unwrap();
    }

    /// Removes each entity from the internal map and then removes their associated nodes from taffy
    pub fn remove_entities(&mut self, entities: impl IntoIterator<Item = Entity>) {
        for entity in entities {
            if let Some(node) = self.entity_to_taffy.remove(&entity) {
                // Taffy 0.10's remove does not invalidate the former parent.
                if let Some(parent) = self.taffy.parent(node.id) {
                    self.taffy.mark_dirty(parent).unwrap();
                }
                self.taffy.remove(node.id).unwrap();
                if let Some(contents) = node.contents {
                    self.taffy.remove(contents).unwrap();
                    self.boundaries.remove(&entity);
                }
                if let Some(viewport) = node.viewport {
                    self.taffy.remove(viewport.id).unwrap();
                }
            }
        }
    }

    /// Get the layout geometry for the taffy node corresponding to the ui node [`Entity`].
    /// Does not compute the layout geometry, `compute_window_layouts` should be run before using this function.
    ///
    /// On success returns the layout twice, the second time as it was before rounding. It is
    /// rounded if `parent_position` tells where the parent is, see [`Self::unrounded_location`].
    pub fn get_layout(
        &self,
        entity: Entity,
        parent_position: Option<Vec2>,
    ) -> Result<(taffy::Layout, taffy::Layout), LayoutError> {
        let Some(taffy_node) = self.entity_to_taffy.get(&entity) else {
            return Err(LayoutError::InvalidHierarchy);
        };
        let mut unrounded = *self.taffy.unrounded_layout(taffy_node.id);
        if let Some(contents) = taffy_node.contents {
            unrounded.content_size = self.taffy.unrounded_layout(contents).content_size;
        }
        let layout = match parent_position {
            Some(position) => round_layout(unrounded, position),
            None => unrounded,
        };
        Ok((layout, unrounded))
    }

    /// Where a node is in its parent, before rounding. The sum from the root down is the
    /// position that rounding goes by.
    pub(super) fn unrounded_location(&self, entity: Entity) -> Vec2 {
        self.entity_to_taffy
            .get(&entity)
            .map_or(Vec2::ZERO, |taffy_node| {
                let location = self.taffy.unrounded_layout(taffy_node.id).location;
                Vec2::new(location.x, location.y)
            })
    }
}

/// Rounds a layout to whole pixels like taffy does for a whole tree, by where its edges are from
/// the root, so that neighbors still meet.
fn round_layout(unrounded: taffy::Layout, parent_position: Vec2) -> taffy::Layout {
    fn round(value: f32) -> f32 {
        (value + 0.5).floor()
    }
    let left = parent_position.x + unrounded.location.x;
    let top = parent_position.y + unrounded.location.y;
    let right = left + unrounded.size.width;
    let bottom = top + unrounded.size.height;
    let inset = |inset: taffy::Rect<f32>| taffy::Rect {
        left: round(left + inset.left) - round(left),
        right: round(right) - round(right - inset.right),
        top: round(top + inset.top) - round(top),
        bottom: round(bottom) - round(bottom - inset.bottom),
    };
    taffy::Layout {
        location: unrounded.location.map(round),
        size: taffy::Size {
            width: round(right) - round(left),
            height: round(bottom) - round(top),
        },
        content_size: taffy::Size {
            width: round(left + unrounded.content_size.width) - round(left),
            height: round(top + unrounded.content_size.height) - round(top),
        },
        scrollbar_size: unrounded.scrollbar_size.map(round),
        border: inset(unrounded.border),
        padding: inset(unrounded.padding),
        ..unrounded
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ContentSize, FixedMeasure};
    use bevy_math::Vec2;
    use taffy::TraversePartialTree;

    fn compute(surface: &mut UiSurface, root: Entity, resolution: UVec2) {
        let mut world = bevy_ecs::world::World::new();
        let mut query = world.query::<&mut bevy_text::ComputedTextBlock>();
        surface.compute_layout(
            root,
            resolution,
            &mut query.query_mut(&mut world),
            &mut FontCx::default(),
        );
    }

    fn assert_matches_fresh_layout(surface: &mut UiSurface, root: Entity, resolution: UVec2) {
        let entities: Vec<_> = surface.entity_to_taffy.keys().copied().collect();
        let layouts: Vec<_> = entities
            .iter()
            .map(|entity| {
                (
                    surface.get_layout(*entity, Some(Vec2::ZERO)).unwrap(),
                    surface.get_layout(*entity, None).unwrap(),
                )
            })
            .collect();
        // Clear descendant caches too: dirtying only the viewport would let a
        // stale child cache pass this comparison against a supposedly fresh solve.
        for entity in &entities {
            surface
                .taffy
                .mark_dirty(surface.entity_to_taffy[entity].id)
                .unwrap();
        }
        let viewport = surface.get_or_insert_taffy_viewport_node(root);
        surface.taffy.mark_dirty(viewport).unwrap();
        compute(surface, root, resolution);
        for (entity, (rounded, unrounded)) in entities.into_iter().zip(layouts) {
            assert_eq!(
                surface.get_layout(entity, Some(Vec2::ZERO)).unwrap(),
                rounded
            );
            assert_eq!(surface.get_layout(entity, None).unwrap(), unrounded);
        }
    }

    #[test]
    fn cached_layout_preserves_rounding_and_invalidates_on_resize_and_style() {
        let mut surface = UiSurface::default();
        let root = Entity::from_raw_u32(1).unwrap();
        let mut node = Node {
            width: crate::Val::Percent(33.3),
            height: crate::Val::Px(10.25),
            ..default()
        };
        surface.upsert_node(&LayoutContext::TEST_CONTEXT, root, &node, None);
        let resolution = UVec2::new(100, 100);
        compute(&mut surface, root, resolution);
        let first = surface.get_layout(root, Some(Vec2::ZERO)).unwrap();
        assert_eq!(first.0.size.width, 33.0);
        assert_ne!(first.0.size.width, first.1.size.width);
        let viewport = surface.get_or_insert_taffy_viewport_node(root);
        assert!(!surface.taffy.dirty(viewport).unwrap());

        surface.upsert_node(&LayoutContext::TEST_CONTEXT, root, &node, None);
        assert!(!surface.taffy.dirty(viewport).unwrap());
        // A changed Bevy Node can still convert to the same Taffy style.
        node.border_radius = crate::BorderRadius::all(crate::Val::Px(5.0));
        surface.upsert_node(&LayoutContext::TEST_CONTEXT, root, &node, None);
        assert!(!surface.taffy.dirty(viewport).unwrap());
        let unrounded = surface.get_layout(root, None).unwrap();
        compute(&mut surface, root, resolution);
        assert_eq!(surface.get_layout(root, Some(Vec2::ZERO)).unwrap(), first);
        assert_eq!(surface.get_layout(root, None).unwrap(), unrounded);
        assert_matches_fresh_layout(&mut surface, root, resolution);

        let resized = UVec2::new(200, 100);
        compute(&mut surface, root, resized);
        assert_eq!(
            surface
                .get_layout(root, Some(Vec2::ZERO))
                .unwrap()
                .0
                .size
                .width,
            67.0
        );
        assert_matches_fresh_layout(&mut surface, root, resized);

        node.width = crate::Val::Px(40.25);
        surface.upsert_node(&LayoutContext::TEST_CONTEXT, root, &node, None);
        assert!(surface.taffy.dirty(viewport).unwrap());
        compute(&mut surface, root, resized);
        assert_eq!(surface.get_layout(root, None).unwrap().0.size.width, 40.25);
        assert_matches_fresh_layout(&mut surface, root, resized);

        let scaled_context = LayoutContext {
            scale_factor: 2.0,
            ..LayoutContext::TEST_CONTEXT
        };
        surface.upsert_node(&scaled_context, root, &node, None);
        compute(&mut surface, root, resized);
        assert_eq!(surface.get_layout(root, None).unwrap().0.size.width, 80.5);
        assert_matches_fresh_layout(&mut surface, root, resized);
    }

    #[test]
    fn cached_layout_does_not_reuse_a_recreated_clean_viewport() {
        let mut surface = UiSurface::default();
        let root = Entity::from_raw_u32(1).unwrap();
        let resolution = UVec2::splat(100);
        let node = Node {
            width: crate::Val::Percent(50.0),
            ..default()
        };
        surface.upsert_node(&LayoutContext::TEST_CONTEXT, root, &node, None);
        compute(&mut surface, root, resolution);

        // A recreated viewport has no previous solve, even if Taffy is clean.
        let old_viewport = surface
            .entity_to_taffy
            .get_mut(&root)
            .unwrap()
            .viewport
            .take()
            .unwrap()
            .id;
        surface.taffy.remove(old_viewport).unwrap();
        let viewport = surface.get_or_insert_taffy_viewport_node(root);
        assert_ne!(viewport, old_viewport);
        surface
            .taffy
            .compute_layout(
                viewport,
                taffy::Size {
                    width: taffy::AvailableSpace::Definite(200.0),
                    height: taffy::AvailableSpace::Definite(200.0),
                },
            )
            .unwrap();
        assert!(!surface.taffy.dirty(viewport).unwrap());
        assert_eq!(surface.get_layout(root, None).unwrap().0.size.width, 100.0);

        compute(&mut surface, root, resolution);
        assert_eq!(surface.get_layout(root, None).unwrap().0.size.width, 50.0);
        assert_matches_fresh_layout(&mut surface, root, resolution);
    }

    #[test]
    fn cached_layout_invalidates_on_measure_changes_and_removal() {
        let mut surface = UiSurface::default();
        let root = Entity::from_raw_u32(1).unwrap();
        let child = Entity::from_raw_u32(2).unwrap();
        let resolution = UVec2::splat(100);
        surface.upsert_node(&LayoutContext::TEST_CONTEXT, root, &Node::default(), None);
        surface.upsert_node(
            &LayoutContext::TEST_CONTEXT,
            child,
            &Node::default(),
            Some(NodeMeasure::Fixed(FixedMeasure {
                size: Vec2::splat(10.25),
            })),
        );
        surface.update_children(root, [child].into_iter());
        compute(&mut surface, root, resolution);
        assert_eq!(surface.get_layout(root, None).unwrap().0.size.width, 10.25);

        surface
            .update_node_context(
                child,
                NodeMeasure::Fixed(FixedMeasure {
                    size: Vec2::splat(20.25),
                }),
            )
            .unwrap();
        compute(&mut surface, root, resolution);
        assert_eq!(surface.get_layout(root, None).unwrap().0.size.width, 20.25);
        assert_matches_fresh_layout(&mut surface, root, resolution);

        surface.try_remove_node_context(child);
        compute(&mut surface, root, resolution);
        assert_eq!(surface.get_layout(root, None).unwrap().0.size.width, 0.0);

        surface.upsert_node(
            &LayoutContext::TEST_CONTEXT,
            child,
            &Node::default(),
            Some(NodeMeasure::Fixed(FixedMeasure {
                size: Vec2::splat(30.25),
            })),
        );
        compute(&mut surface, root, resolution);
        assert_eq!(surface.get_layout(root, None).unwrap().0.size.width, 30.25);
        // Exercise removal without a preceding update_children call.
        surface.remove_entities([child]);
        compute(&mut surface, root, resolution);
        assert_eq!(surface.get_layout(root, None).unwrap().0.size.width, 0.0);
        assert_matches_fresh_layout(&mut surface, root, resolution);
    }

    #[test]
    fn cached_layout_invalidates_on_text_measure_changes() {
        let mut surface = UiSurface::default();
        let root = Entity::from_raw_u32(1).unwrap();
        let resolution = UVec2::splat(100);
        // Definite height exercises text intrinsic widths without requiring fonts
        // or a shaped buffer, which are independent of layout invalidation.
        let node = Node {
            height: crate::Val::Px(10.0),
            ..default()
        };
        let measure = |width| {
            NodeMeasure::Text(TextMeasure {
                info: bevy_text::TextMeasureInfo {
                    min: Vec2::new(width, 10.0),
                    max: Vec2::new(width, 10.0),
                    entity: root,
                },
            })
        };
        surface.upsert_node(
            &LayoutContext::TEST_CONTEXT,
            root,
            &node,
            Some(measure(20.0)),
        );
        compute(&mut surface, root, resolution);
        assert_eq!(
            surface
                .get_layout(root, Some(Vec2::ZERO))
                .unwrap()
                .0
                .size
                .width,
            20.0
        );
        surface.upsert_node(
            &LayoutContext::TEST_CONTEXT,
            root,
            &node,
            Some(measure(40.0)),
        );
        compute(&mut surface, root, resolution);
        assert_eq!(
            surface
                .get_layout(root, Some(Vec2::ZERO))
                .unwrap()
                .0
                .size
                .width,
            40.0
        );
        assert_matches_fresh_layout(&mut surface, root, resolution);
    }

    #[test]
    fn cached_layout_handles_reparenting_and_root_role_changes() {
        let mut surface = UiSurface::default();
        let a = Entity::from_raw_u32(1).unwrap();
        let b = Entity::from_raw_u32(2).unwrap();
        let child = Entity::from_raw_u32(3).unwrap();
        let resolution = UVec2::splat(100);
        for entity in [a, b] {
            surface.upsert_node(&LayoutContext::TEST_CONTEXT, entity, &Node::default(), None);
        }
        surface.upsert_node(
            &LayoutContext::TEST_CONTEXT,
            child,
            &Node {
                width: crate::Val::Px(10.25),
                height: crate::Val::Px(10.25),
                ..default()
            },
            None,
        );
        surface.update_children(a, [child].into_iter());
        compute(&mut surface, a, resolution);
        compute(&mut surface, b, resolution);

        surface.update_children(b, [child].into_iter());
        compute(&mut surface, a, resolution);
        compute(&mut surface, b, resolution);
        assert_eq!(surface.get_layout(a, None).unwrap().0.size.width, 0.0);
        assert_eq!(surface.get_layout(b, None).unwrap().0.size.width, 10.25);
        assert_matches_fresh_layout(&mut surface, b, resolution);

        // Promotion must detach the child from b and invalidate b too.
        compute(&mut surface, child, resolution);
        compute(&mut surface, b, resolution);
        assert_eq!(surface.get_layout(b, None).unwrap().0.size.width, 0.0);
        assert_matches_fresh_layout(&mut surface, child, resolution);
        let old_viewport = surface.get_or_insert_taffy_viewport_node(child);

        // Demotion removes its viewport and cached resolution.
        surface.update_children(a, [child].into_iter());
        assert!(surface.entity_to_taffy[&child].viewport.is_none());
        compute(&mut surface, a, resolution);
        surface.try_remove_children(a);
        compute(&mut surface, a, resolution);
        compute(&mut surface, child, resolution);
        assert_ne!(
            surface.get_or_insert_taffy_viewport_node(child),
            old_viewport
        );
        assert_eq!(surface.get_layout(a, None).unwrap().0.size.width, 0.0);
        assert_matches_fresh_layout(&mut surface, child, resolution);

        surface.remove_entities([child]);
        assert!(!surface.entity_to_taffy.contains_key(&child));
        surface.upsert_node(
            &LayoutContext::TEST_CONTEXT,
            child,
            &Node {
                width: crate::Val::Px(50.25),
                ..default()
            },
            None,
        );
        compute(&mut surface, child, resolution);
        assert_eq!(surface.get_layout(child, None).unwrap().0.size.width, 50.25);
        assert_matches_fresh_layout(&mut surface, child, resolution);
    }

    #[test]
    fn test_initialization() {
        let ui_surface = UiSurface::default();
        assert!(ui_surface.entity_to_taffy.is_empty());
        assert_eq!(ui_surface.taffy.total_node_count(), 0);
    }

    #[test]
    fn test_upsert() {
        let mut ui_surface = UiSurface::default();
        let root_node_entity = Entity::from_raw_u32(1).unwrap();
        let node = Node::default();

        // standard upsert
        ui_surface.upsert_node(&LayoutContext::TEST_CONTEXT, root_node_entity, &node, None);

        // should be inserted into taffy
        assert_eq!(ui_surface.taffy.total_node_count(), 1);
        assert!(ui_surface.entity_to_taffy.contains_key(&root_node_entity));

        // test duplicate insert 1
        ui_surface.upsert_node(&LayoutContext::TEST_CONTEXT, root_node_entity, &node, None);

        // node count should not have increased
        assert_eq!(ui_surface.taffy.total_node_count(), 1);

        // assign root node to camera
        ui_surface.get_or_insert_taffy_viewport_node(root_node_entity);

        // each root node will create 2 taffy nodes
        assert_eq!(ui_surface.taffy.total_node_count(), 2);

        // test duplicate insert 2
        ui_surface.upsert_node(&LayoutContext::TEST_CONTEXT, root_node_entity, &node, None);

        // node count should not have increased
        assert_eq!(ui_surface.taffy.total_node_count(), 2);
    }

    #[test]
    fn test_remove_entities() {
        let mut ui_surface = UiSurface::default();
        let root_node_entity = Entity::from_raw_u32(1).unwrap();
        let node = Node::default();

        ui_surface.upsert_node(&LayoutContext::TEST_CONTEXT, root_node_entity, &node, None);

        ui_surface.get_or_insert_taffy_viewport_node(root_node_entity);

        assert!(ui_surface.entity_to_taffy.contains_key(&root_node_entity));

        ui_surface.remove_entities([root_node_entity]);
        assert!(!ui_surface.entity_to_taffy.contains_key(&root_node_entity));
    }

    #[test]
    fn test_try_update_measure() {
        let mut ui_surface = UiSurface::default();
        let root_node_entity = Entity::from_raw_u32(1).unwrap();
        let node = Node::default();

        ui_surface.upsert_node(&LayoutContext::TEST_CONTEXT, root_node_entity, &node, None);
        let mut content_size = ContentSize::default();
        content_size.set(NodeMeasure::Fixed(FixedMeasure { size: Vec2::ONE }));
        let measure_func = content_size.measure.take().unwrap();
        assert!(ui_surface
            .update_node_context(root_node_entity, measure_func)
            .is_some());
    }

    #[test]
    fn test_update_children() {
        let mut ui_surface = UiSurface::default();
        let root_node_entity = Entity::from_raw_u32(1).unwrap();
        let child_entity = Entity::from_raw_u32(2).unwrap();
        let node = Node::default();

        ui_surface.upsert_node(&LayoutContext::TEST_CONTEXT, root_node_entity, &node, None);
        ui_surface.upsert_node(&LayoutContext::TEST_CONTEXT, child_entity, &node, None);

        ui_surface.update_children(root_node_entity, vec![child_entity].into_iter());

        let parent_node = *ui_surface.entity_to_taffy.get(&root_node_entity).unwrap();
        let child_node = *ui_surface.entity_to_taffy.get(&child_entity).unwrap();
        assert_eq!(ui_surface.taffy.parent(child_node.id), Some(parent_node.id));
    }

    #[expect(
        unreachable_code,
        reason = "Certain pieces of code tested here cause the test to fail if made reachable; see #16362 for progress on fixing this"
    )]
    #[test]
    fn test_set_camera_children() {
        let mut ui_surface = UiSurface::default();
        let root_node_entity = Entity::from_raw_u32(1).unwrap();
        let child_entity = Entity::from_raw_u32(2).unwrap();
        let node = Node::default();

        ui_surface.upsert_node(&LayoutContext::TEST_CONTEXT, root_node_entity, &node, None);
        ui_surface.upsert_node(&LayoutContext::TEST_CONTEXT, child_entity, &node, None);

        let root_taffy_node = *ui_surface.entity_to_taffy.get(&root_node_entity).unwrap();
        let child_taffy = *ui_surface.entity_to_taffy.get(&child_entity).unwrap();

        // set up the relationship manually
        ui_surface
            .taffy
            .add_child(root_taffy_node.id, child_taffy.id)
            .unwrap();

        ui_surface.get_or_insert_taffy_viewport_node(root_node_entity);

        assert_eq!(
            ui_surface.taffy.parent(child_taffy.id),
            Some(root_taffy_node.id)
        );
        let root_taffy_children = ui_surface.taffy.children(root_taffy_node.id).unwrap();
        assert!(
            root_taffy_children.contains(&child_taffy.id),
            "root node is not a parent of child node"
        );
        assert_eq!(
            ui_surface.taffy.child_count(root_taffy_node.id),
            1,
            "expected root node child count to be 1"
        );

        // clear camera's root nodes
        ui_surface.get_or_insert_taffy_viewport_node(root_node_entity);

        return; // TODO: can't pass the test if we continue - not implemented (remove allow(unreachable_code))

        let root_taffy_children = ui_surface.taffy.children(root_taffy_node.id).unwrap();
        assert!(
            root_taffy_children.contains(&child_taffy.id),
            "root node is not a parent of child node"
        );
        assert_eq!(
            ui_surface.taffy.child_count(root_taffy_node.id),
            1,
            "expected root node child count to be 1"
        );

        // re-associate root node with viewport node
        ui_surface.get_or_insert_taffy_viewport_node(root_node_entity);

        let child_taffy = ui_surface.entity_to_taffy.get(&child_entity).unwrap();
        let root_taffy_children = ui_surface.taffy.children(root_taffy_node.id).unwrap();
        assert!(
            root_taffy_children.contains(&child_taffy.id),
            "root node is not a parent of child node"
        );
        assert_eq!(
            ui_surface.taffy.child_count(root_taffy_node.id),
            1,
            "expected root node child count to be 1"
        );
    }
}
