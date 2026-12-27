//! Resources are unique, singleton-like data types that can be accessed from systems and stored in the [`World`](crate::world::World).

use log::warn;

use crate::{
    component::{Component, ComponentId, RequiredComponentsRegistrator},
    entity::Entity,
    lifecycle::HookContext,
    storage::SparseArray,
    world::DeferredWorld,
};
#[cfg(feature = "bevy_reflect")]
use {crate::reflect::ReflectComponent, bevy_reflect::Reflect};
// The derive macro for the `Resource` trait
pub use bevy_ecs_macros::Resource;
use bevy_platform::cell::SyncUnsafeCell;

/// A type that can be inserted into a [`World`] as a singleton.
///
/// You can access resource data in systems using the [`Res`] and [`ResMut`] system parameters
///
/// Only one resource of each type can be stored in a [`World`] at any given time.
///
/// # Examples
///
/// ```
/// # let mut world = World::default();
/// # let mut schedule = Schedule::default();
/// # use bevy_ecs::prelude::*;
/// #[derive(Resource)]
/// struct MyResource { value: u32 }
///
/// world.insert_resource(MyResource { value: 42 });
///
/// fn read_resource_system(resource: Res<MyResource>) {
///     assert_eq!(resource.value, 42);
/// }
///
/// fn write_resource_system(mut resource: ResMut<MyResource>) {
///     assert_eq!(resource.value, 42);
///     resource.value = 0;
///     assert_eq!(resource.value, 0);
/// }
/// # schedule.add_systems((read_resource_system, write_resource_system).chain());
/// # schedule.run(&mut world);
/// ```
///
/// # `!Sync` Resources
/// A `!Sync` type cannot implement `Resource`. However, it is possible to wrap a `Send` but not `Sync`
/// type in [`SyncCell`] or the currently unstable [`Exclusive`] to make it `Sync`. This forces only
/// having mutable access (`&mut T` only, never `&T`), but makes it safe to reference across multiple
/// threads.
///
/// This will fail to compile since `RefCell` is `!Sync`.
/// ```compile_fail
/// # use std::cell::RefCell;
/// # use bevy_ecs::resource::Resource;
///
/// #[derive(Resource)]
/// struct NotSync {
///    counter: RefCell<usize>,
/// }
/// ```
///
/// This will compile since the `RefCell` is wrapped with `SyncCell`.
/// ```
/// # use std::cell::RefCell;
/// # use bevy_ecs::resource::Resource;
/// use bevy_platform::cell::SyncCell;
///
/// #[derive(Resource)]
/// struct ActuallySync {
///    counter: SyncCell<RefCell<usize>>,
/// }
/// ```
///
/// [`Exclusive`]: https://doc.rust-lang.org/nightly/std/sync/struct.Exclusive.html
/// [`World`]: crate::world::World
/// [`Res`]: crate::system::Res
/// [`ResMut`]: crate::system::ResMut
/// [`SyncCell`]: bevy_platform::cell::SyncCell
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a `Resource`",
    label = "invalid `Resource`",
    note = "consider annotating `{Self}` with `#[derive(Resource)]`"
)]
pub trait Resource: Component {}

/// A cache that links each `ComponentId` from a resource to the corresponding entity.
#[derive(Default)]
pub struct ResourceEntities(SyncUnsafeCell<SparseArray<ComponentId, Entity>>);

impl ResourceEntities {
    /// Returns an iterator over all registered resource components and their corresponding entity.
    ///
    /// This must scan the entire array of components to find non-empty values,
    /// which may be slow even if there are few resources.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (ComponentId, Entity)> {
        self.deref().iter().map(|(id, entity)| (id, *entity))
    }

    /// Returns the entity for the given resource component, or `None` if there is no entity.
    #[inline]
    pub fn get(&self, id: ComponentId) -> Option<Entity> {
        self.deref().get(id).copied()
    }

    /// Sets the entity holding the resource `id`.
    ///
    /// # Safety
    /// No reference into the map may exist.
    pub(crate) unsafe fn set(&self, id: ComponentId, entity: Option<Entity>) {
        // SAFETY: The caller ensures that there are no other references. We only expose
        // `&ResourceEntities` to code with access to a resource (such as `&World`), and that would
        // conflict with the `DeferredWorld` passed to the resource hooks.
        let entities = unsafe { &mut *self.0.get() };
        match entity {
            Some(entity) => entities.insert(id, entity),
            None => _ = entities.remove(id),
        }
    }

    #[inline]
    fn deref(&self) -> &SparseArray<ComponentId, Entity> {
        // SAFETY: There are no other mutable references to the map.
        // The underlying `SyncUnsafeCell` is never exposed outside this module,
        // so mutable references are only created by the resource hooks.
        // We only expose `&ResourceCache` to code with access to a resource (such as `&World`),
        // and that would conflict with the `DeferredWorld` passed to the resource hook.
        unsafe { &*self.0.get() }
    }
}

/// A marker component for entities that have a Resource component.
#[cfg_attr(feature = "bevy_reflect", derive(Reflect), reflect(Component, Debug))]
#[derive(Component, Debug)]
#[component(on_insert, on_discard, on_despawn)]
pub struct IsResource(ComponentId);

impl IsResource {
    /// Creates a new instance with the given `component_id`
    pub fn new(component_id: ComponentId) -> Self {
        Self(component_id)
    }

    /// Requires [`IsResource`] for the resource component with the given `component_id`.
    ///
    /// The [`Resource`] derive calls this from [`Component::register_required_components`]. It is not generic,
    /// so its code exists once instead of once per resource.
    pub fn register_required_for(
        component_id: ComponentId,
        required_components: &mut RequiredComponentsRegistrator,
    ) {
        required_components.register_required::<Self>(move || Self::new(component_id));
    }

    /// The [`ComponentId`] of the resource component (the _actual_ resource value component, not the [`IsResource`] component).
    pub fn resource_component_id(&self) -> ComponentId {
        self.0
    }

    pub(crate) fn on_insert(mut world: DeferredWorld, context: HookContext) {
        let resource_component_id = world
            .entity(context.entity)
            .get::<Self>()
            .unwrap()
            .resource_component_id();

        if let Some(original_entity) = world.resource_entities.get(resource_component_id) {
            if !world.entities().contains(original_entity) {
                let name = world
                    .components()
                    .get_name(resource_component_id)
                    .expect("resource is registered");
                panic!(
                    "Resource entity {} of {} has been despawned, when it's not supposed to be.",
                    original_entity, name
                );
            }

            if original_entity != context.entity {
                // the resource already exists and the new one should be removed
                world
                    .commands()
                    .entity(context.entity)
                    .remove_by_id(resource_component_id);
                world
                    .commands()
                    .entity(context.entity)
                    .remove_by_id(context.component_id);
                let name = world
                    .components()
                    .get_name(resource_component_id)
                    .expect("resource is registered");
                warn!("Tried inserting the resource {} while one already exists. \
                Resources are unique components stored on a single entity. \
                Inserting on a different entity, when one already exists, causes the new value to be removed.", name);
            }
        } else {
            // SAFETY: We have exclusive world access (as long as we don't make structural changes),
            // and no reference into the sparse sets is alive.
            unsafe {
                world
                    .as_unsafe_world_cell()
                    .set_resource_entity(resource_component_id, Some(context.entity));
            }
        }
    }

    pub(crate) fn on_discard(mut world: DeferredWorld, context: HookContext) {
        let resource_component_id = world
            .entity(context.entity)
            .get::<Self>()
            .unwrap()
            .resource_component_id();

        if let Some(resource_entity) = world.resource_entities.get(resource_component_id)
            && resource_entity == context.entity
        {
            // SAFETY: We have exclusive world access (as long as we don't make structural changes),
            // and no reference into the sparse sets is alive.
            unsafe {
                world
                    .as_unsafe_world_cell()
                    .set_resource_entity(resource_component_id, None);
            }

            world
                .commands()
                .entity(context.entity)
                .remove_by_id(resource_component_id);
        }
    }

    pub(crate) fn on_despawn(_world: DeferredWorld, _context: HookContext) {
        warn!("Resource entities are not supposed to be despawned.");
    }
}

/// [`ComponentId`] of the [`IsResource`] component.
pub const IS_RESOURCE: ComponentId = ComponentId::new(crate::component::IS_RESOURCE);

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicBool, Ordering::Relaxed};

    use crate::{
        change_detection::{MaybeLocation, Mut},
        component::ComponentId,
        entity::Entity,
        error::{ignore, FallbackErrorHandler},
        lifecycle::HookContext,
        ptr::{OwningPtr, UnsafeCellDeref},
        resource::{IsResource, Resource},
        world::{DeferredWorld, World},
    };
    use alloc::vec::Vec;
    use bevy_ecs_macros::Component;
    use bevy_platform::prelude::String;
    use rand::{rngs::StdRng, RngExt, SeedableRng};

    #[test]
    fn unique_resource_entities() {
        #[derive(Default, Resource)]
        struct TestResource1;

        #[derive(Resource)]
        #[expect(dead_code, reason = "field needed for testing")]
        struct TestResource2(String);

        #[derive(Resource)]
        #[expect(dead_code, reason = "field needed for testing")]
        struct TestResource3(u8);

        let mut world = World::new();
        let start = world.entities().count_spawned();
        let id1 = world.init_resource::<TestResource1>();
        assert_eq!(world.entities().count_spawned(), start + 1);
        world.insert_resource(TestResource2(String::from("Foo")));
        assert_eq!(world.entities().count_spawned(), start + 2);
        // like component registration, which just makes it known to the world that a component exists,
        // registering a resource should not spawn an entity.
        let id3 = world.register_component::<TestResource3>();
        assert_eq!(world.entities().count_spawned(), start + 2);
        OwningPtr::make(20_u8, |ptr| {
            // SAFETY: id was just initialized and corresponds to a resource.
            unsafe {
                world.insert_resource_by_id(id3, ptr, MaybeLocation::caller());
            }
        });
        assert_eq!(world.entities().count_spawned(), start + 3);
        let e3 = world.resource_entities().get(id3).unwrap();
        assert!(world.remove_resource_by_id(id3));
        // the entity is stable: removing the resource should only remove the component from the entity, not despawn the entity
        assert_eq!(world.entities().count_spawned(), start + 3);
        OwningPtr::make(20_u8, |ptr| {
            // SAFETY: id was just initialized and corresponds to a resource.
            unsafe {
                world.insert_resource_by_id(id3, ptr, MaybeLocation::caller());
            }
        });
        assert_eq!(e3, world.resource_entities().get(id3).unwrap());
        // again, the entity is stable: see previous explanation
        let e1 = world.resource_entities().get(id1).unwrap();
        world.remove_resource::<TestResource1>();
        assert_eq!(world.entities().count_spawned(), start + 3);
        world.init_resource::<TestResource1>();
        assert_eq!(e1, world.resource_entities().get(id1).unwrap());
        // make sure that trying to add a resource twice results, doesn't change the entity count
        world.insert_resource(TestResource2(String::from("Bar")));
        assert_eq!(world.entities().count_spawned(), start + 3);
    }

    #[test]
    fn is_resource_presence() {
        #[derive(Default, Resource)]
        struct TestResource;

        let mut world = World::new();
        let id = world.init_resource::<TestResource>();

        assert!(world.get_resource::<TestResource>().is_some());

        let mut query = world.query::<(Entity, &TestResource, &IsResource)>();
        let first_entity = {
            let resources = query.iter(&world).collect::<Vec<_>>();
            assert_eq!(resources.len(), 1);
            let (entity, _test_resource, is_resource) = resources[0];
            assert_eq!(is_resource.resource_component_id(), id);
            entity
        };

        // Removing IsResource should invalidate the current TestResource entity
        // This uses commands because IsResource's despawn-on-removal invalidates the EntityWorldMut and panics
        world.entity_mut(first_entity).remove::<IsResource>();
        assert!(world.get_resource::<TestResource>().is_none());

        assert!(
            !world.entity(first_entity).contains::<TestResource>(),
            "Removing IsResource should also remove the Resource component it corresponds to"
        );

        world.init_resource::<TestResource>();
        let second_entity = {
            let resources = query.iter(&world).collect::<Vec<_>>();
            assert_eq!(resources.len(), 1);
            let (entity, _test_resource, is_resource) = resources[0];
            assert_eq!(is_resource.resource_component_id(), id);
            entity
        };

        assert_ne!(
            first_entity, second_entity,
            "The first resource entity was invalidated, so the second initialization should be new"
        );

        let id = world.spawn(TestResource).id();
        // This spawned resource conflicts with the canonical resource, so it was cleaned up.
        assert!(world.entity(id).get::<TestResource>().is_none());
        assert!(world.entity(id).get::<IsResource>().is_none());
        assert!(world.entity(second_entity).get::<TestResource>().is_some());
        assert!(world.entity(second_entity).get::<IsResource>().is_some());
    }

    #[test]
    fn lookups_follow_the_resource_through_random_edits() {
        #[derive(Resource)]
        struct Value(u32);

        #[derive(Resource)]
        struct Other;

        /// A component in table storage, made a resource by hand.
        #[derive(Component)]
        struct InTable;

        /// Compares a lookup with the value and ticks found on the resource's entity.
        fn check(world: &World, id: ComponentId) {
            let expected = world.resource_entities().get(id).and_then(|entity| {
                let entity = world.get_entity(entity).ok()?;
                let ticks = entity.get_change_ticks_by_id(id)?;
                Some((
                    entity.get_by_id(id).ok()?.as_ptr(),
                    ticks.added,
                    ticks.changed,
                ))
            });
            let cell = world.as_unsafe_world_cell_readonly();
            // SAFETY: Nothing else accesses the world.
            let found = unsafe {
                cell.get_resource_with_ticks(id).map(|(value, ticks)| {
                    (value.as_ptr(), ticks.added.read(), ticks.changed.read())
                })
            };
            assert_eq!(found, expected);
        }

        let mut rng = StdRng::seed_from_u64(1);
        let mut world = World::new();
        // A despawned resource entity asks to have its value removed, too late.
        world.insert_resource(FallbackErrorHandler(ignore));
        let value = world.register_component::<Value>();
        let in_table = world.register_component::<InTable>();
        let mut spawned = Vec::new();
        for i in 0..if cfg!(miri) { 100 } else { 5000 } {
            world.increment_change_tick();
            match rng.random_range(0..12) {
                0 | 1 => world.insert_resource(Value(i)),
                2 => drop(world.remove_resource::<Value>()),
                // The values on these entities are not the resource, unless there was none.
                3 => spawned.push(world.spawn(Value(i)).id()),
                4 | 5 => spawned.push(world.spawn((Other, Value(i))).id()),
                6 | 7 if !spawned.is_empty() => {
                    let entity = spawned.swap_remove(rng.random_range(0..spawned.len()));
                    world.despawn(entity);
                }
                8 => {
                    if let Some(entity) = world.resource_entities().get(value) {
                        world.entity_mut(entity).remove::<IsResource>();
                    }
                }
                // Names the resource entity before it has a value.
                9 => spawned.push(world.spawn(IsResource::new(value)).id()),
                10 => {
                    world.try_resource_scope(|world, mut resource: Mut<Value>| {
                        resource.0 += 1;
                        assert!(!world.contains_resource::<Value>());
                        check(world, value);
                    });
                }
                _ => {
                    let entity = world.spawn((IsResource::new(in_table), InTable)).id();
                    check(&world, in_table);
                    assert!(world.get_resource_by_id(in_table).is_some());
                    world.despawn(entity);
                }
            }
            world.flush();
            check(&world, value);
            check(&world, in_table);
        }

        world.insert_resource(Value(0));
        world.clear_entities();
        assert!(world.get_resource::<Value>().is_none());
    }

    #[test]
    fn derive_resource_component_features() {
        static ON_ADD_CALLED: AtomicBool = AtomicBool::new(false);

        #[derive(Resource)]
        #[component(immutable, on_add)]
        struct TestResource;
        impl TestResource {
            fn on_add(_: DeferredWorld, _: HookContext) {
                ON_ADD_CALLED.store(true, Relaxed);
            }
        }

        let mut world = World::new();
        world.insert_resource(TestResource);

        assert!(ON_ADD_CALLED.load(Relaxed));
        assert!(world.get_resource::<TestResource>().is_some());
    }

    #[test]
    fn derive_resource_require_features() {
        #[derive(Component, Default)]
        struct RequiredComponent;

        #[derive(Resource)]
        #[require(RequiredComponent)]
        struct TestResource;

        let mut world = World::new();
        world.insert_resource(TestResource);

        assert_eq!(
            world
                .query::<(&TestResource, &RequiredComponent)>()
                .iter(&world)
                .count(),
            1
        );
    }
}
