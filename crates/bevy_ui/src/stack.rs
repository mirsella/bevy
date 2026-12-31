//! This module contains the systems that update the stored UI nodes stack

#[cfg(feature = "ghost_nodes")]
use crate::experimental::GhostNode;
use crate::{
    experimental::{UiChildren, UiRootNodes},
    GlobalZIndex, Node, ZIndex,
};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{
    entity::EntityHashSet, entity_disabling::Disabled, prelude::*, system::SystemParam,
};
use bevy_reflect::std_traits::ReflectDefault;
use bevy_reflect::Reflect;
use core::ops::Range;

/// The order of the node in the UI layout.
/// Nodes with a higher stack index are drawn on top of and receive interactions before nodes with lower stack indices.
///
/// Automatically calculated in [`UiSystems::Stack`](`super::UiSystems::Stack`).
#[derive(Component, Default, PartialEq, Eq, Deref, DerefMut, Reflect)]
#[reflect(Component, Default)]
pub struct ComputedStackIndex(pub u32);

/// The current UI stack, which contains all UI nodes ordered by their depth (back-to-front).
///
/// The first entry is the furthest node from the camera and is the first one to get rendered
/// while the last entry is the first node to receive interactions.
#[derive(Debug, Resource, Default, Reflect)]
#[reflect(Resource, Default)]
pub struct UiStack {
    /// Partition of the `uinodes` list into disjoint slices of nodes that all share the same camera target.
    pub partition: Vec<Range<usize>>,
    /// List of UI nodes ordered from back-to-front
    pub uinodes: Vec<Entity>,
}

#[derive(Default)]
pub(crate) struct ChildBufferCache {
    pub inner: Vec<Vec<(Entity, i32)>>,
}

impl ChildBufferCache {
    fn pop(&mut self) -> Vec<(Entity, i32)> {
        self.inner.pop().unwrap_or_default()
    }

    fn push(&mut self, vec: Vec<(Entity, i32)>) {
        self.inner.push(vec);
    }
}

#[doc(hidden)]
#[derive(SystemParam)]
pub struct UiStackChanges<'w, 's> {
    // Nodes that may be new to their parent or have another place among its children.
    moved: Query<'w, 's, Entity, Or<(Added<Node>, Changed<ZIndex>)>>,
    disabled: Query<'w, 's, (), (With<Node>, Added<Disabled>)>,
    enabled: RemovedComponents<'w, 's, Disabled>,
    removed_nodes: RemovedComponents<'w, 's, Node>,
    removed_index: RemovedComponents<'w, 's, ComputedStackIndex>,
    removed_children: RemovedComponents<'w, 's, Children>,
    removed_z: RemovedComponents<'w, 's, ZIndex>,
    #[cfg(feature = "ghost_nodes")]
    added_ghosts: Query<'w, 's, (), Added<GhostNode>>,
    #[cfg(feature = "ghost_nodes")]
    removed_ghosts: RemovedComponents<'w, 's, GhostNode>,
    roots: Local<'s, Vec<(Entity, (i32, i32))>>,
    /// The last stack, with the depth of each node below its root.
    nodes: Local<'s, Vec<(Entity, u32)>>,
}

/// Generates the render stack for UI nodes.
///
/// Create a list of root nodes from parentless entities and entities with a `GlobalZIndex` component.
/// Then build the `UiStack` from a walk of the existing layout trees starting from each root node,
/// filtering branches by `Without<GlobalZIndex>`so that we don't revisit nodes.
/// While the roots stay the same, only the branches below a changed child list are walked again.
pub fn ui_stack_system(
    mut cache: Local<ChildBufferCache>,
    mut root_nodes: Local<Vec<(Entity, (i32, i32))>>,
    mut visited_root_nodes: Local<EntityHashSet>,
    mut ui_stack: ResMut<UiStack>,
    ui_root_nodes: UiRootNodes,
    root_node_query: Query<(Entity, Option<&GlobalZIndex>, Option<&ZIndex>)>,
    zindex_global_node_query: Query<
        (Entity, &GlobalZIndex, Option<&ZIndex>),
        With<ComputedStackIndex>,
    >,
    ui_children: UiChildren,
    zindex_query: Query<Option<&ZIndex>, (With<ComputedStackIndex>, Without<GlobalZIndex>)>,
    mut stack_indices: ParamSet<(
        Query<(Entity, Ref<ComputedStackIndex>), Changed<ComputedStackIndex>>,
        Query<&mut ComputedStackIndex>,
    )>,
    mut changes: UiStackChanges,
) {
    visited_root_nodes.clear();

    for (id, maybe_global_zindex, maybe_zindex) in root_node_query.iter_many(ui_root_nodes.iter()) {
        root_nodes.push((
            id,
            (
                maybe_global_zindex.map(|zindex| zindex.0).unwrap_or(0),
                maybe_zindex.map(|zindex| zindex.0).unwrap_or(0),
            ),
        ));
        visited_root_nodes.insert(id);
    }

    for (id, global_zindex, maybe_zindex) in zindex_global_node_query.iter() {
        if visited_root_nodes.contains(&id) {
            continue;
        }

        root_nodes.push((
            id,
            (
                global_zindex.0,
                maybe_zindex.map(|zindex| zindex.0).unwrap_or(0),
            ),
        ));
    }

    // Query iteration order breaks equal-z root ties, and can change when an
    // unrelated component moves a root between archetypes. Compare the unsorted
    // candidates, rather than silently retaining a different paint/hit order.
    let mut everything = *changes.roots != *root_nodes
        || ui_stack.is_changed()
        || !changes.disabled.is_empty()
        || !changes.enabled.is_empty();
    changes.enabled.clear();
    let mut unplaced = Vec::new();
    for (entity, index) in &stack_indices.p0() {
        // Any other change was not made here.
        everything |= !index.is_added();
        unplaced.push(entity);
    }
    #[cfg(feature = "ghost_nodes")]
    let everything = {
        let changed = !changes.added_ghosts.is_empty() || !changes.removed_ghosts.is_empty();
        changes.removed_ghosts.clear();
        everything || changed
    };

    // Where in the last stack the nodes are whose children may have changed. A node that is not
    // in there yet is below one that is, which has it as a new child.
    let index_query = stack_indices.p1();
    let removed_index: Vec<_> = changes.removed_index.read().collect();
    // One that is back already lost its place.
    let everything = everything
        || removed_index
            .iter()
            .any(|&entity| index_query.contains(entity));
    let mut stale: Vec<_> = changes
        .moved
        .iter()
        .chain(changes.removed_nodes.read())
        .chain(removed_index)
        .chain(unplaced)
        .chain(changes.removed_z.read())
        .filter_map(|entity| ui_children.get_parent(entity))
        .chain(changes.removed_children.read())
        .chain(ui_children.iter_changed())
        .filter_map(|entity| {
            let index = index_query.get(entity).ok()?.0 as usize;
            (changes.nodes.get(index)?.0 == entity).then_some(index)
        })
        .collect();
    if !everything && stale.is_empty() {
        root_nodes.clear();
        return;
    }

    if everything {
        changes.roots.clone_from(&root_nodes);
        changes.nodes.clear();
    }
    let last = core::mem::take(&mut *changes.nodes);
    let nodes = &mut *changes.nodes;
    let mut walk = |entity, depth, nodes: &mut _| {
        update_uistack_recursive(
            &mut cache,
            entity,
            depth,
            &ui_children,
            &zindex_query,
            nodes,
        );
    };
    if everything {
        root_nodes.sort_by_key(|(_, z)| *z);
        for (root_entity, _) in root_nodes.iter() {
            walk(*root_entity, 0, nodes);
        }
    } else {
        stale.sort_unstable();
        let mut kept_from = 0;
        for index in stale {
            // Not if it is below the previous one, whose branch is already walked.
            if index < kept_from {
                continue;
            }
            nodes.extend_from_slice(&last[kept_from..index]);
            let (entity, depth) = last[index];
            walk(entity, depth, nodes);
            let below = last[index + 1..].iter().take_while(|node| node.1 > depth);
            kept_from = index + 1 + below.count();
        }
        nodes.extend_from_slice(&last[kept_from..]);
    }
    root_nodes.clear();

    let mut update_query = stack_indices.p1();
    for (i, (entity, _)) in nodes.iter().enumerate() {
        // A node in its last place still has the index of that place.
        if last.get(i).is_some_and(|node| node.0 == *entity) {
            continue;
        }
        if let Ok(mut stack_index) = update_query.get_mut(*entity) {
            stack_index.set_if_neq(ComputedStackIndex(i as u32));
        }
    }

    let ui_stack = &mut *ui_stack;
    ui_stack.uinodes.clear();
    ui_stack
        .uinodes
        .extend(nodes.iter().map(|(entity, _)| *entity));
    ui_stack.partition.clear();
    let mut start = 0;
    for tree in nodes.chunk_by(|_, node| node.1 > 0) {
        ui_stack.partition.push(start..start + tree.len());
        start += tree.len();
    }
}

fn update_uistack_recursive(
    cache: &mut ChildBufferCache,
    node_entity: Entity,
    depth: u32,
    ui_children: &UiChildren,
    zindex_query: &Query<Option<&ZIndex>, (With<ComputedStackIndex>, Without<GlobalZIndex>)>,
    nodes: &mut Vec<(Entity, u32)>,
) {
    nodes.push((node_entity, depth));

    let mut child_buffer = cache.pop();
    child_buffer.extend(
        ui_children
            .iter_ui_children(node_entity)
            .filter_map(|child_entity| {
                zindex_query
                    .get(child_entity)
                    .ok()
                    .map(|zindex| (child_entity, zindex.map(|zindex| zindex.0).unwrap_or(0)))
            }),
    );
    child_buffer.sort_by_key(|k| k.1);
    for (child_entity, _) in child_buffer.drain(..) {
        update_uistack_recursive(
            cache,
            child_entity,
            depth + 1,
            ui_children,
            zindex_query,
            nodes,
        );
    }
    cache.push(child_buffer);
}

#[cfg(test)]
mod tests {
    use bevy_ecs::{
        component::Component,
        schedule::Schedule,
        system::Commands,
        world::{CommandQueue, World},
    };

    use crate::{GlobalZIndex, Node, UiStack, ZIndex};

    use super::ui_stack_system;

    #[derive(Component, PartialEq, Debug, Clone)]
    struct Label(&'static str);

    #[test]
    fn cached_stack_tracks_order_membership_and_removals() {
        use crate::{ComputedStackIndex, UiTransform, Val2};
        use bevy_ecs::{entity_disabling::Disabled, prelude::*};
        let mut world = World::new();
        world.init_resource::<UiStack>();
        let root = world.spawn(Node::default()).id();
        let a = world.spawn(Node::default()).id();
        let b = world.spawn(Node::default()).id();
        world.entity_mut(root).add_children(&[a, b]);
        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, a, b]);
        let tick = world.get_resource_ref::<UiStack>().unwrap().last_changed();
        world.get_mut::<UiTransform>(a).unwrap().translation = Val2::px(5., 2.);
        schedule.run(&mut world);
        assert_eq!(
            world.get_resource_ref::<UiStack>().unwrap().last_changed(),
            tick
        );

        world.entity_mut(a).insert(ZIndex(1));
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, b, a]);
        world.get_mut::<ZIndex>(a).unwrap().0 = -1;
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, a, b]);
        world.entity_mut(a).remove::<ZIndex>();
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, a, b]);
        world.entity_mut(root).replace_children(&[b, a]);
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, b, a]);
        world.entity_mut(a).insert(GlobalZIndex(-1));
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [a, root, b]);
        assert_eq!(world.resource::<UiStack>().partition, [0..1, 1..3]);
        world.get_mut::<GlobalZIndex>(a).unwrap().0 = 1;
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, b, a]);
        assert_eq!(world.resource::<UiStack>().partition, [0..2, 2..3]);
        world.entity_mut(a).remove::<GlobalZIndex>();
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, b, a]);
        world.entity_mut(a).remove::<ComputedStackIndex>();
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, b]);
        world.entity_mut(a).insert(ComputedStackIndex::default());
        schedule.run(&mut world);
        world
            .entity_mut(a)
            .remove::<ComputedStackIndex>()
            .insert(ComputedStackIndex::default());
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, b, a]);
        assert_eq!(world.get::<ComputedStackIndex>(a).unwrap().0, 2);
        world.entity_mut(b).insert(Disabled);
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, a]);
        world.entity_mut(b).remove::<Disabled>();
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, b, a]);
        world.entity_mut(b).despawn();
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, a]);
    }

    #[test]
    fn a_stack_changed_in_parts_equals_a_fresh_one() {
        use crate::{ComputedStackIndex, UiScale};
        use bevy_ecs::{prelude::*, system::RunSystemOnce};
        let mut world = World::new();
        world.init_resource::<UiStack>();
        world.init_resource::<UiScale>();
        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        let mut nodes: Vec<_> = (0..4).map(|_| world.spawn(Node::default()).id()).collect();
        // A small linear congruential generator, so that a failure repeats.
        let mut seed = 7_u32;
        let mut random = |below: usize| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) as usize % below
        };
        for step in 0..2_000 {
            for _ in 0..=random(3) {
                let node = nodes[random(nodes.len())];
                match random(8) {
                    0..=2 => nodes.push(world.spawn((Node::default(), ChildOf(node))).id()),
                    3 => drop(world.entity_mut(node).insert(ZIndex(random(3) as i32 - 1))),
                    4 => drop(world.entity_mut(node).remove::<ZIndex>()),
                    5 if nodes.len() > 40 => drop(world.despawn(node)),
                    6 => {
                        // Not below itself.
                        let parent = nodes[random(nodes.len())];
                        let mut above = Some(parent);
                        while above.is_some_and(|above| above != node) {
                            above = world.get::<ChildOf>(above.unwrap()).map(ChildOf::parent);
                        }
                        if above.is_none() {
                            world.entity_mut(node).insert(ChildOf(parent));
                        }
                    }
                    7 if random(8) == 0 => {
                        world
                            .entity_mut(node)
                            .insert(GlobalZIndex(random(3) as i32));
                    }
                    _ => drop(world.entity_mut(node).despawn_children()),
                }
                nodes.retain(|&node| world.get_entity(node).is_ok());
                if nodes.is_empty() {
                    nodes.push(world.spawn(Node::default()).id());
                }
            }
            schedule.run(&mut world);
            let stack = world.resource::<UiStack>();
            let (uinodes, partition) = (stack.uinodes.clone(), stack.partition.clone());
            for (i, &node) in uinodes.iter().enumerate() {
                let index = world.get::<ComputedStackIndex>(node).unwrap().0;
                assert_eq!(index as usize, i, "step {step}");
            }
            world.run_system_once(ui_stack_system).unwrap();
            let fresh = world.resource::<UiStack>();
            assert_eq!(fresh.uinodes, uinodes, "step {step}");
            assert_eq!(fresh.partition, partition, "step {step}");
            world.clear_trackers();
        }
    }

    #[test]
    fn cached_stack_preserves_query_order_ties_and_root_promotion() {
        use bevy_ecs::{prelude::*, system::RunSystemOnce};
        let mut world = World::new();
        world.init_resource::<UiStack>();
        let a = world.spawn(Node::default()).id();
        let b = world.spawn(Node::default()).id();
        let c = world.spawn(Node::default()).id();
        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);
        // Moving an equal-z root to another archetype must match a fresh build.
        world.entity_mut(a).insert(Label("moved"));
        schedule.run(&mut world);
        let cached = world.resource::<UiStack>().uinodes.clone();
        world.run_system_once(ui_stack_system).unwrap();
        assert_eq!(world.resource::<UiStack>().uinodes, cached);
        world.entity_mut(a).add_children(&[b, c]);
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [a, b, c]);
        world.entity_mut(b).remove::<ChildOf>();
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().partition.len(), 2);
        assert!(world.resource::<UiStack>().uinodes.contains(&b));
        world.entity_mut(c).insert(GlobalZIndex(3));
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes.last(), Some(&c));
    }

    #[cfg(feature = "ghost_nodes")]
    #[test]
    fn cached_stack_tracks_ghost_root_changes() {
        use crate::experimental::GhostNode;
        let mut world = World::new();
        world.init_resource::<UiStack>();
        let child = world.spawn(Node::default()).id();
        let ghost = world.spawn(GhostNode).add_child(child).id();
        let root = world.spawn(Node::default()).id();
        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().partition.len(), 2);
        world.entity_mut(root).add_child(ghost);
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, child]);
        world.entity_mut(ghost).remove::<GhostNode>();
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root]);
        world.entity_mut(ghost).insert(GhostNode);
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, [root, child]);
    }

    fn node_with_global_and_local_zindex(
        name: &'static str,
        global_zindex: i32,
        local_zindex: i32,
    ) -> (Label, Node, GlobalZIndex, ZIndex) {
        (
            Label(name),
            Node::default(),
            GlobalZIndex(global_zindex),
            ZIndex(local_zindex),
        )
    }

    fn node_with_global_zindex(
        name: &'static str,
        global_zindex: i32,
    ) -> (Label, Node, GlobalZIndex) {
        (Label(name), Node::default(), GlobalZIndex(global_zindex))
    }

    fn node_with_zindex(name: &'static str, zindex: i32) -> (Label, Node, ZIndex) {
        (Label(name), Node::default(), ZIndex(zindex))
    }

    fn node_without_zindex(name: &'static str) -> (Label, Node) {
        (Label(name), Node::default())
    }

    /// Tests the UI Stack system.
    ///
    /// This tests for siblings default ordering according to their insertion order, but it
    /// can't test the same thing for UI roots. UI roots having no parents, they do not have
    /// a stable ordering that we can test against. If we test it, it may pass now and start
    /// failing randomly in the future because of some unrelated `bevy_ecs` change.
    #[test]
    fn test_ui_stack_system() {
        let mut world = World::default();
        world.init_resource::<UiStack>();

        let mut queue = CommandQueue::default();
        let mut commands = Commands::new(&mut queue, &world);
        commands.spawn(node_with_global_zindex("0", 2));

        commands
            .spawn(node_with_zindex("1", 1))
            .with_children(|parent| {
                parent
                    .spawn(node_without_zindex("1-0"))
                    .with_children(|parent| {
                        parent.spawn(node_without_zindex("1-0-0"));
                        parent.spawn(node_without_zindex("1-0-1"));
                        parent.spawn(node_with_zindex("1-0-2", -1));
                    });
                parent.spawn(node_without_zindex("1-1"));
                parent
                    .spawn(node_with_global_zindex("1-2", -1))
                    .with_children(|parent| {
                        parent.spawn(node_without_zindex("1-2-0"));
                        parent.spawn(node_with_global_zindex("1-2-1", -3));
                        parent
                            .spawn(node_without_zindex("1-2-2"))
                            .with_children(|_| ());
                        parent.spawn(node_without_zindex("1-2-3"));
                    });
                parent.spawn(node_without_zindex("1-3"));
            });

        commands
            .spawn(node_without_zindex("2"))
            .with_children(|parent| {
                parent
                    .spawn(node_without_zindex("2-0"))
                    .with_children(|_parent| ());
                parent
                    .spawn(node_without_zindex("2-1"))
                    .with_children(|parent| {
                        parent.spawn(node_without_zindex("2-1-0"));
                    });
            });

        commands.spawn(node_with_global_zindex("3", -2));

        queue.apply(&mut world);

        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);

        let mut query = world.query::<&Label>();
        let ui_stack = world.resource::<UiStack>();
        let actual_result = ui_stack
            .uinodes
            .iter()
            .map(|entity| query.get(&world, *entity).unwrap().clone())
            .collect::<Vec<_>>();
        let expected_result = vec![
            (Label("1-2-1")), // GlobalZIndex(-3)
            (Label("3")),     // GlobalZIndex(-2)
            (Label("1-2")),   // GlobalZIndex(-1)
            (Label("1-2-0")),
            (Label("1-2-2")),
            (Label("1-2-3")),
            (Label("2")),
            (Label("2-0")),
            (Label("2-1")),
            (Label("2-1-0")),
            (Label("1")), // ZIndex(1)
            (Label("1-0")),
            (Label("1-0-2")), // ZIndex(-1)
            (Label("1-0-0")),
            (Label("1-0-1")),
            (Label("1-1")),
            (Label("1-3")),
            (Label("0")), // GlobalZIndex(2)
        ];
        assert_eq!(actual_result, expected_result);

        // Test partitioning
        let last_part = ui_stack.partition.last().unwrap();
        assert_eq!(last_part.len(), 1);
        let last_entity = ui_stack.uinodes[last_part.start];
        assert_eq!(*query.get(&world, last_entity).unwrap(), Label("0"));

        let actual_result = ui_stack.uinodes[ui_stack.partition[4].clone()]
            .iter()
            .map(|entity| query.get(&world, *entity).unwrap().clone())
            .collect::<Vec<_>>();
        let expected_result = vec![
            (Label("1")), // ZIndex(1)
            (Label("1-0")),
            (Label("1-0-2")), // ZIndex(-1)
            (Label("1-0-0")),
            (Label("1-0-1")),
            (Label("1-1")),
            (Label("1-3")),
        ];
        assert_eq!(actual_result, expected_result);
    }

    #[test]
    fn test_with_equal_global_zindex_zindex_decides_order() {
        let mut world = World::default();
        world.init_resource::<UiStack>();

        let mut queue = CommandQueue::default();
        let mut commands = Commands::new(&mut queue, &world);
        commands.spawn(node_with_global_and_local_zindex("0", -1, 1));
        commands.spawn(node_with_global_and_local_zindex("1", -1, 2));
        commands.spawn(node_with_global_and_local_zindex("2", 1, 3));
        commands.spawn(node_with_global_and_local_zindex("3", 1, -3));
        commands
            .spawn(node_without_zindex("4"))
            .with_children(|builder| {
                builder.spawn(node_with_global_and_local_zindex("5", 0, -1));
                builder.spawn(node_with_global_and_local_zindex("6", 0, 1));
                builder.spawn(node_with_global_and_local_zindex("7", -1, -1));
                builder.spawn(node_with_global_zindex("8", 1));
            });

        queue.apply(&mut world);

        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);

        let mut query = world.query::<&Label>();
        let ui_stack = world.resource::<UiStack>();
        let actual_result = ui_stack
            .uinodes
            .iter()
            .map(|entity| query.get(&world, *entity).unwrap().clone())
            .collect::<Vec<_>>();

        let expected_result = vec![
            (Label("7")),
            (Label("0")),
            (Label("1")),
            (Label("5")),
            (Label("4")),
            (Label("6")),
            (Label("3")),
            (Label("8")),
            (Label("2")),
        ];

        assert_eq!(actual_result, expected_result);

        assert_eq!(ui_stack.partition.len(), expected_result.len());
        for (i, part) in ui_stack.partition.iter().enumerate() {
            assert_eq!(*part, i..i + 1);
        }
    }
}
