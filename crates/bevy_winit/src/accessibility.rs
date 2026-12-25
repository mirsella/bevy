//! Helpers for mapping window entities to accessibility types

use alloc::{collections::VecDeque, sync::Arc};
use bevy_input_focus::{tab_navigation::TabGroup, InputFocus};
use core::{
    cell::RefCell,
    sync::atomic::{AtomicBool, Ordering},
};
use std::sync::Mutex;
use winit::event_loop::ActiveEventLoop;

use accesskit::{
    ActionHandler, ActionRequest, ActivationHandler, DeactivationHandler, Node, NodeId, Rect, Role,
    Tree, TreeId, TreeUpdate,
};
use accesskit_winit::Adapter;
use bevy_a11y::{
    AccessibilityNode, AccessibilityRequested, AccessibilitySystems,
    ActionRequest as ActionRequestWrapper, ManageAccessibilityUpdates,
};
use bevy_app::{App, Plugin, PostUpdate};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{
    entity::EntityHashMap,
    entity_disabling::Disabled,
    prelude::*,
    system::{NonSendMarker, SystemParam},
};
use bevy_window::{PrimaryWindow, Window, WindowClosed};

thread_local! {
    /// Temporary storage of access kit adapter data to replace usage of `!Send` resources. This will be replaced with proper
    /// storage of `!Send` data after issue #17667 is complete.
    pub static ACCESS_KIT_ADAPTERS: RefCell<AccessKitAdapters> = const { RefCell::new(AccessKitAdapters::new()) };
}

/// Maps window entities to their `AccessKit` [`Adapter`]s.
#[derive(Default, Deref, DerefMut)]
pub struct AccessKitAdapters(pub EntityHashMap<Adapter>);

impl AccessKitAdapters {
    /// Creates a new empty `AccessKitAdapters`.
    pub const fn new() -> Self {
        Self(EntityHashMap::new())
    }

    /// Replaces the adapter's current tree with the root for `window`.
    pub fn reset_window_tree(&mut self, entity: Entity, window: &Window) -> bool {
        let Some(adapter) = self.get_mut(&entity) else {
            return false;
        };
        adapter
            .update_if_active(|| window_tree_update(entity, &window.title, window_bounds(window)));
        true
    }
}

/// Maps window entities to their respective [`ActionRequest`]s.
#[derive(Resource, Default, Deref, DerefMut)]
pub struct WinitActionRequestHandlers(pub EntityHashMap<Arc<Mutex<WinitActionRequestHandler>>>);

/// Forwards `AccessKit` [`ActionRequest`]s from winit to an event channel.
#[derive(Clone, Default, Deref, DerefMut)]
pub struct WinitActionRequestHandler(pub VecDeque<ActionRequest>);

impl WinitActionRequestHandler {
    fn new() -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self(VecDeque::new())))
    }
}

struct AccessKitState {
    name: String,
    entity: Entity,
    requested: AccessibilityRequested,
    root_bounds: Rect,
}

impl AccessKitState {
    fn new(
        name: impl Into<String>,
        entity: Entity,
        requested: AccessibilityRequested,
        root_bounds: Rect,
    ) -> Arc<Mutex<Self>> {
        let name = name.into();

        Arc::new(Mutex::new(Self {
            name,
            entity,
            requested,
            root_bounds,
        }))
    }

    fn build_initial_tree(&mut self) -> TreeUpdate {
        self.requested.set(true);
        INITIAL_TREE_SENT.store(true, Ordering::Relaxed);
        window_tree_update(self.entity, &self.name, self.root_bounds)
    }
}

struct WinitActivationHandler(Arc<Mutex<AccessKitState>>);

impl ActivationHandler for WinitActivationHandler {
    fn request_initial_tree(&mut self) -> Option<TreeUpdate> {
        Some(self.0.lock().unwrap().build_initial_tree())
    }
}

impl WinitActivationHandler {
    pub fn new(state: Arc<Mutex<AccessKitState>>) -> Self {
        Self(state)
    }
}

#[derive(Clone, Default)]
struct WinitActionHandler(Arc<Mutex<WinitActionRequestHandler>>);

impl ActionHandler for WinitActionHandler {
    fn do_action(&mut self, request: ActionRequest) {
        let mut requests = self.0.lock().unwrap();
        requests.push_back(request);
    }
}

impl WinitActionHandler {
    pub fn new(handler: Arc<Mutex<WinitActionRequestHandler>>) -> Self {
        Self(handler)
    }
}

struct WinitDeactivationHandler;

impl DeactivationHandler for WinitDeactivationHandler {
    fn deactivate_accessibility(&mut self) {}
}

/// Prepares accessibility for a winit window.
pub(crate) fn prepare_accessibility_for_window(
    event_loop: &ActiveEventLoop,
    winit_window: &winit::window::Window,
    entity: Entity,
    name: String,
    accessibility_requested: AccessibilityRequested,
    adapters: &mut AccessKitAdapters,
    handlers: &mut WinitActionRequestHandlers,
) {
    let size = winit_window.inner_size();
    let root_bounds = Rect::new(0.0, 0.0, f64::from(size.width), f64::from(size.height));
    let state = AccessKitState::new(name, entity, accessibility_requested, root_bounds);
    let activation_handler = WinitActivationHandler::new(Arc::clone(&state));

    let action_request_handler = WinitActionRequestHandler::new();
    let action_handler = WinitActionHandler::new(Arc::clone(&action_request_handler));
    let deactivation_handler = WinitDeactivationHandler;

    let adapter = Adapter::with_direct_handlers(
        event_loop,
        winit_window,
        activation_handler,
        action_handler,
        deactivation_handler,
    );

    adapters.insert(entity, adapter);
    handlers.insert(entity, action_request_handler);
}

fn window_closed(
    mut handlers: ResMut<WinitActionRequestHandlers>,
    mut window_closed_reader: MessageReader<WindowClosed>,
    _non_send_marker: NonSendMarker,
) {
    ACCESS_KIT_ADAPTERS.with_borrow_mut(|adapters| {
        for WindowClosed { window, .. } in window_closed_reader.read() {
            adapters.remove(window);
            handlers.remove(window);
        }
    });
}

fn poll_receivers(
    handlers: Res<WinitActionRequestHandlers>,
    mut actions: MessageWriter<ActionRequestWrapper>,
) {
    for (_id, handler) in handlers.iter() {
        let mut handler = handler.lock().unwrap();
        while let Some(event) = handler.pop_front() {
            actions.write(ActionRequestWrapper(event));
        }
    }
}

/// Inputs of the window node, compared each frame because unrelated `Window`
/// fields such as the cursor position change constantly.
#[derive(Default)]
struct WindowSemantics {
    focused: bool,
    size: bevy_math::UVec2,
    title: String,
}

/// Tracks whether the published tree may differ from the ECS state.
#[derive(Default)]
struct TreeSync {
    stale: bool,
    window: WindowSemantics,
}

/// Set when an adapter publishes its window-only initial tree, for example after the window is
/// recreated, so the nodes must be sent again.
static INITIAL_TREE_SENT: AtomicBool = AtomicBool::new(false);

/// Everything except the window that the published tree is built from or reset by.
#[derive(SystemParam)]
struct TreeChanges<'w, 's> {
    focus: Option<Res<'w, InputFocus>>,
    nodes: Query<'w, 's, (), With<AccessibilityNode>>,
    changed_nodes:
        Query<'w, 's, (Entity, Ref<'static, AccessibilityNode>), Changed<AccessibilityNode>>,
    changed_hierarchy: Query<'w, 's, Entity, Changed<Children>>,
    parents: Query<'w, 's, &'static ChildOf>,
    removed_nodes: RemovedComponents<'w, 's, AccessibilityNode>,
    removed_hierarchy: RemovedComponents<'w, 's, Children>,
    // Disabling hides an entity from the tree queries without a change tick, and a layout-only
    // entity still links the nodes around it. Custom disabling components are not tracked.
    disabled: Query<'w, 's, (), Added<Disabled>>,
    enabled: RemovedComponents<'w, 's, Disabled>,
    actions: MessageReader<'w, 's, ActionRequestWrapper>,
}

impl TreeChanges<'_, '_> {
    /// Whether anything but the content of already published nodes changed since the last call.
    fn structural(&mut self) -> bool {
        // Only children of semantic nodes, or of layout entities below one, shape the tree.
        let in_tree = |entity: Entity| {
            self.nodes.contains(entity)
                || self
                    .parents
                    .iter_ancestors(entity)
                    .any(|parent| self.nodes.contains(parent))
        };
        // `count` drains the removals and messages on every call so old ones never trigger
        // later updates.
        let removed = self.removed_nodes.read().count()
            + self.enabled.read().count()
            + self
                .removed_hierarchy
                .read()
                .filter(|&e| in_tree(e))
                .count();
        // The app may reject an action, such as an edit, without changing the tree, so the
        // adapter must restore the DOM the action came from.
        let acted = self.actions.read().count();
        INITIAL_TREE_SENT.swap(false, Ordering::Relaxed)
            || removed + acted > 0
            || self.focus.as_ref().is_some_and(DetectChanges::is_changed)
            // A new node below a layout-only root changes the window's children.
            || self.changed_nodes.iter().any(|(_, node)| node.is_added())
            || !self.disabled.is_empty()
            || self.changed_hierarchy.iter().any(in_tree)
    }
}

fn update_accessibility_nodes(
    accessibility_requested: Res<AccessibilityRequested>,
    manage_accessibility_updates: Res<ManageAccessibilityUpdates>,
    primary_window: Query<(Entity, &Window), With<PrimaryWindow>>,
    nodes: Query<(Entity, &AccessibilityNode)>,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    tab_groups: Query<&TabGroup>,
    mut changes: TreeChanges,
    mut sync: Local<TreeSync>,
    _non_send_marker: NonSendMarker,
) {
    if !(accessibility_requested.get() && manage_accessibility_updates.get()) {
        // Another owner or a fresh activation may replace the published tree.
        sync.stale = true;
        return;
    }
    // Rebuilding clones every node and makes the platform adapter diff the
    // whole tree, so only do it when its structure changed; nodes that only
    // changed content, such as animated bounds, are sent on their own.
    let full = sync.stale | changes.structural();
    // Changed nodes are only known now, so an update that the early returns
    // below defer must send the whole tree.
    sync.stale = full || !changes.changed_nodes.is_empty();
    ACCESS_KIT_ADAPTERS.with_borrow_mut(|adapters| {
        let Ok((primary_window_id, primary_window)) = primary_window.single() else {
            return;
        };
        let Some(adapter) = adapters.get_mut(&primary_window_id) else {
            return;
        };
        let Some(focus) = changes.focus else {
            return;
        };
        let window_changed = sync.window.focused != primary_window.focused
            || sync.window.size != primary_window.physical_size()
            || sync.window.title != primary_window.title;
        if window_changed {
            sync.window = WindowSemantics {
                focused: primary_window.focused,
                size: primary_window.physical_size(),
                title: primary_window.title.clone(),
            };
        }
        let full = full | window_changed;
        sync.stale |= window_changed;
        if !sync.stale {
            return;
        }
        // Don't panic if the focused entity does not currently exist
        // It's probably waiting to be spawned
        if let Some(focused_entity) = focus.get()
            && focused_entity != primary_window_id
            && !nodes.contains(focused_entity)
        {
            return;
        }

        sync.stale = false;
        adapter.update_if_active(|| {
            if full {
                return update_adapter(
                    nodes,
                    parents,
                    children,
                    tab_groups,
                    primary_window,
                    primary_window_id,
                    focus,
                );
            }
            TreeUpdate {
                nodes: changes
                    .changed_nodes
                    .iter()
                    .map(|(entity, node)| tree_node(entity, &node, &children, &nodes))
                    .collect(),
                tree: None,
                tree_id: TreeId::ROOT,
                focus: NodeId(focus.get().unwrap_or(primary_window_id).to_bits()),
            }
        });
    });
}

fn update_adapter(
    nodes: Query<(Entity, &AccessibilityNode)>,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    tab_groups: Query<&TabGroup>,
    primary_window: &Window,
    primary_window_id: Entity,
    focus: Res<InputFocus>,
) -> TreeUpdate {
    let mut to_update = vec![];
    let mut window_children = vec![];
    for (entity, node) in &nodes {
        if !parents
            .iter_ancestors(entity)
            .any(|parent| nodes.contains(parent))
        {
            let order = core::iter::once(entity)
                .chain(parents.iter_ancestors(entity))
                .find_map(|entity| tab_groups.get(entity).ok())
                .map_or(0, |group| group.order);
            window_children.push((order, NodeId(entity.to_bits())));
        }
        to_update.push(tree_node(entity, node, &children, &nodes));
    }
    // Screen readers and the browser's Tab key follow the tree, and the ECS keeps roots in no
    // meaningful order, so list them as `TabNavigation` visits them.
    window_children.sort_by_key(|(order, _)| *order);
    let mut window_node = window_node(
        primary_window
            .focused
            .then_some(primary_window.title.as_str()),
        window_bounds(primary_window),
    );
    window_node.set_children(
        window_children
            .into_iter()
            .map(|(_, id)| id)
            .collect::<Vec<_>>(),
    );
    let node_id = NodeId(primary_window_id.to_bits());
    let window_update = (node_id, window_node);
    to_update.insert(0, window_update);
    TreeUpdate {
        nodes: to_update,
        tree: None,
        tree_id: TreeId::ROOT,
        focus: NodeId(focus.get().unwrap_or(primary_window_id).to_bits()),
    }
}

/// The node as published: its children are the nearest semantic descendants.
fn tree_node(
    entity: Entity,
    node: &AccessibilityNode,
    children: &Query<&Children>,
    nodes: &Query<(Entity, &AccessibilityNode)>,
) -> (NodeId, Node) {
    let mut node = (**node).clone();
    node.clear_children();
    add_children_nodes(entity, children, nodes, &mut node);
    (NodeId(entity.to_bits()), node)
}

fn window_bounds(window: &Window) -> Rect {
    let size = window.physical_size();
    Rect::new(0.0, 0.0, f64::from(size.x), f64::from(size.y))
}

fn window_tree_update(entity: Entity, label: &str, bounds: Rect) -> TreeUpdate {
    let root = NodeId(entity.to_bits());
    TreeUpdate {
        nodes: vec![(root, window_node(Some(label), bounds))],
        tree: Some(Tree::new(root)),
        tree_id: TreeId::ROOT,
        focus: root,
    }
}

fn window_node(label: Option<&str>, bounds: Rect) -> Node {
    let mut node = Node::new(Role::Window);
    if let Some(label) = label {
        node.set_label(label);
    }
    node.set_bounds(bounds);
    node
}

fn add_children_nodes(
    entity: Entity,
    hierarchy: &Query<&Children>,
    nodes: &Query<(Entity, &AccessibilityNode)>,
    node: &mut Node,
) {
    let Ok(children) = hierarchy.get(entity) else {
        return;
    };
    for child in children {
        if nodes.contains(*child) {
            node.push_child(NodeId(child.to_bits()));
        } else {
            // Layout-only entities must not split the semantic hierarchy or
            // promote their descendants to the window in ECS iteration order.
            add_children_nodes(*child, hierarchy, nodes, node);
        }
    }
}

/// Implements winit-specific `AccessKit` functionality.
pub struct AccessKitPlugin;

impl Plugin for AccessKitPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<WinitActionRequestHandlers>()
            .add_message::<ActionRequestWrapper>()
            .add_systems(
                PostUpdate,
                (
                    poll_receivers,
                    update_accessibility_nodes
                        // This is unlikely to result in real conflicts,
                        // as FocusChangeEvents only mutates internal state of InputFocus,
                        // and update_accessibility_nodes only reads from it.
                        // However, in case this changes in the future, this is a safer choice,
                        // as accessibility updates could conceivably want to read focus change events.
                        .after(bevy_input_focus::InputFocusSystems::FocusChangeEvents),
                    window_closed
                        .before(poll_receivers)
                        .before(update_accessibility_nodes),
                )
                    .in_set(AccessibilitySystems::Update),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::system::RunSystemOnce;

    #[test]
    fn semantic_children_bridge_layout_entities_in_scene_order() {
        let mut world = World::new();
        let root = world.spawn(AccessibilityNode(Node::new(Role::Group))).id();
        let layout = world.spawn(ChildOf(root)).id();
        let list = world
            .spawn((AccessibilityNode(Node::new(Role::TabList)), ChildOf(layout)))
            .id();
        let row = world.spawn(ChildOf(list)).id();
        let first = world
            .spawn((AccessibilityNode(Node::new(Role::Tab)), ChildOf(row)))
            .id();
        let spacer = world.spawn(ChildOf(row)).id();
        let second = world
            .spawn((AccessibilityNode(Node::new(Role::Tab)), ChildOf(spacer)))
            .id();
        let panel = world
            .spawn((
                AccessibilityNode(Node::new(Role::TabPanel)),
                ChildOf(layout),
            ))
            .id();
        let layout = world.spawn(ChildOf(panel)).id();
        let button = world
            .spawn((AccessibilityNode(Node::new(Role::Button)), ChildOf(layout)))
            .id();
        // Drawn after the root, but reached first.
        let bar_layout = world.spawn(TabGroup::new(-1)).id();
        let bar = world
            .spawn((
                AccessibilityNode(Node::new(Role::TabList)),
                ChildOf(bar_layout),
            ))
            .id();
        let window = world.spawn(Window::default()).id();
        world.insert_resource(InputFocus::default());
        world
            .resource_mut::<InputFocus>()
            .set(window, bevy_input_focus::FocusCause::Navigated);
        let update = world
            .run_system_once(
                move |nodes: Query<(Entity, &AccessibilityNode)>,
                      parents: Query<&ChildOf>,
                      children: Query<&Children>,
                      tab_groups: Query<&TabGroup>,
                      focus: Res<InputFocus>| {
                    update_adapter(
                        nodes,
                        parents,
                        children,
                        tab_groups,
                        &Window::default(),
                        window,
                        focus,
                    )
                },
            )
            .unwrap();
        let children = |entity: Entity| {
            update
                .nodes
                .iter()
                .find(|(id, _)| *id == NodeId(entity.to_bits()))
                .unwrap()
                .1
                .children()
        };
        let ids = |entities: &[Entity]| {
            entities
                .iter()
                .map(|entity| NodeId(entity.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(children(window), ids(&[bar, root]));
        assert_eq!(update.focus, NodeId(window.to_bits()));
        assert_eq!(children(root), ids(&[list, panel]));
        assert_eq!(children(list), ids(&[first, second]));
        assert_eq!(children(panel), ids(&[button]));
    }

    #[derive(Resource, Default)]
    struct Structural(bool);

    #[test]
    fn only_structural_changes_invalidate_the_tree() {
        let mut world = World::new();
        world.init_resource::<Messages<ActionRequestWrapper>>();
        world.init_resource::<Structural>();
        let root = world.spawn(AccessibilityNode(Node::new(Role::Group))).id();
        let layout = world.spawn(ChildOf(root)).id();
        let button = world
            .spawn((AccessibilityNode(Node::new(Role::Button)), ChildOf(layout)))
            .id();
        let mut schedule = Schedule::default();
        schedule.add_systems(
            |mut changes: TreeChanges, mut structural: ResMut<Structural>| {
                structural.0 = changes.structural();
            },
        );
        let mut stale = |world: &mut World| {
            schedule.run(world);
            world.resource::<Structural>().0
        };
        assert!(stale(&mut world));
        assert!(!stale(&mut world));
        world.entity_mut(layout).insert(Disabled);
        assert!(stale(&mut world));
        assert!(!stale(&mut world));
        world.entity_mut(layout).remove::<Disabled>();
        assert!(stale(&mut world));
        assert!(!stale(&mut world));
        // Content is sent for the changed node alone.
        world
            .get_mut::<AccessibilityNode>(button)
            .unwrap()
            .set_bounds(Rect::new(0., 0., 1., 1.));
        assert!(!stale(&mut world));
        // A node without a semantic ancestor becomes a child of the window.
        world.spawn(AccessibilityNode(Node::new(Role::Button)));
        assert!(stale(&mut world));
    }
}
