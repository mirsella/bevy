//! One initialized system for all observers that run the same function.

use alloc::{boxed::Box, vec::Vec};
use core::any::{Any, TypeId};

use bevy_platform::sync::{Arc, Mutex, MutexGuard};
use bevy_utils::prelude::DebugName;

use crate::{
    change_detection::{CheckChangeTicks, Tick},
    event::Event,
    prelude::*,
    query::FilteredAccessSet,
    schedule::InternedSystemSet,
    system::{IntoObserverSystem, RunSystemError, System, SystemIn, SystemStateFlags},
    world::{unsafe_world_cell::UnsafeWorldCell, DeferredWorld},
};

impl Observer {
    /// Like [`Observer::new`], but all observers a [`World`] gets from the same function share one
    /// system. Only the first of them pays for its state, such as matching every query against
    /// every archetype. Use it for a function that is observed again and again, once for each of
    /// many short-lived entities.
    ///
    /// Not for a function with a [`Local`] or a change filter such as [`Changed`]. The observers
    /// share the local, and every new one resets the time of the last run for all of them, so they
    /// see old changes again.
    ///
    /// # Panics
    ///
    /// Panics if the function is an exclusive system. Its observers panic when one of them runs
    /// while the function is still running. That takes an event that is not triggered through
    /// commands, such as with [`DeferredWorld::trigger_raw`].
    pub fn shared<E: Event, B: Bundle, M, I: IntoObserverSystem<E, B, M>>(system: I) -> Self {
        const {
            assert!(
                size_of::<I>() == 0,
                "a shared observer must not capture anything: the first one runs for all"
            );
        }
        Self::new::<E, B, (), _>(SharedSystem(Arc::new(Mutex::new(
            IntoObserverSystem::into_system(system),
        ))))
    }
}

/// The system of an [`Observer::shared`]. Initializing it swaps in the one its [`World`] already
/// has for `S`, if any.
struct SharedSystem<S>(Arc<Mutex<S>>);

impl<S: System> SharedSystem<S> {
    #[inline]
    fn system(&self) -> MutexGuard<'_, S> {
        self.0
            .try_lock()
            .expect("a shared observer ran while its system was still running")
    }
}

impl<S: System> System for SharedSystem<S> {
    type In = S::In;
    type Out = S::Out;

    fn name(&self) -> DebugName {
        self.system().name()
    }

    fn flags(&self) -> SystemStateFlags {
        self.system().flags()
    }

    #[inline]
    unsafe fn run_unsafe(
        &mut self,
        input: SystemIn<'_, Self>,
        world: UnsafeWorldCell,
    ) -> Result<Self::Out, RunSystemError> {
        // SAFETY: Upheld by the caller. `initialize` returned the access of this very system.
        unsafe { self.system().run_unsafe(input, world) }
    }

    #[cfg(feature = "hotpatching")]
    fn refresh_hotpatch(&mut self) {
        self.system().refresh_hotpatch();
    }

    fn apply_deferred(&mut self, world: &mut World) {
        self.system().apply_deferred(world);
    }

    fn queue_deferred(&mut self, world: DeferredWorld) {
        self.system().queue_deferred(world);
    }

    fn initialize(&mut self, world: &mut World) -> FilteredAccessSet {
        let shared = world
            .observers
            .shared_systems
            .entry(TypeId::of::<S>())
            .or_insert_with(|| Box::new(self.0.clone()));
        let shared: &dyn Any = shared.as_ref();
        self.0 = shared.downcast_ref::<Arc<Mutex<S>>>().unwrap().clone();
        self.system().initialize(world)
    }

    fn check_change_tick(&mut self, check: CheckChangeTicks) {
        self.system().check_change_tick(check);
    }

    fn default_system_sets(&self) -> Vec<InternedSystemSet> {
        self.system().default_system_sets()
    }

    fn get_last_run(&self) -> Tick {
        self.system().get_last_run()
    }

    fn set_last_run(&mut self, last_run: Tick) {
        self.system().set_last_run(last_run);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relationship::RelationshipHookMode;

    #[derive(EntityEvent)]
    struct Hit(Entity);

    #[derive(Component)]
    struct Health(u32);

    #[derive(Component)]
    struct Marker;

    #[derive(Resource, Default)]
    struct Runs(Vec<(Entity, u32, usize)>);

    fn on_hit(
        hit: On<Hit>,
        mut runs_of_all: Local<u32>,
        mut healths: Query<&mut Health>,
        mut runs: ResMut<Runs>,
        mut commands: Commands,
    ) {
        *runs_of_all += 1;
        runs.0.push((hit.0, *runs_of_all, healths.iter().count()));
        let mut health = healths.get_mut(hit.0).unwrap();
        health.0 -= 1;
        // Runs the same function again, once this run is over.
        if health.0 > 0 {
            commands.trigger(Hit(hit.0));
        }
    }

    #[test]
    fn observers_of_a_function_share_its_state() {
        let mut world = World::new();
        world.init_resource::<Runs>();
        let first = world.spawn(Health(2)).id();
        let second = world.spawn(Health(1)).id();
        let of_first = world
            .spawn(Observer::shared(on_hit).with_entity(first))
            .id();
        world.spawn(Observer::shared(on_hit).with_entity(second));
        assert_eq!(world.observers.shared_systems.len(), 1);

        world.trigger(Hit(first));
        world.flush();
        world.trigger(Hit(second));

        // An archetype made after the state was built, watched by an observer made even later.
        world.despawn(of_first);
        world.trigger(Hit(first));
        let third = world.spawn((Health(1), Marker)).id();
        world.spawn(Observer::shared(on_hit).with_entity(third));
        world.trigger(Hit(third));

        assert_eq!(
            world.resource::<Runs>().0,
            [(first, 1, 2), (first, 2, 2), (second, 3, 2), (third, 4, 3)]
        );
    }

    #[test]
    #[should_panic(expected = "still running")]
    fn observers_of_a_function_do_not_run_inside_each_other() {
        #[derive(Component)]
        struct Next(Entity);

        fn on_insert(insert: On<Insert, Health>, mut world: DeferredWorld) {
            let Some(&Next(next)) = world.get(insert.entity) else {
                return;
            };
            world
                .modify_component_with_relationship_hook_mode(
                    next,
                    RelationshipHookMode::Run,
                    |health: &mut Health| health.0 -= 1,
                )
                .unwrap();
        }

        let mut world = World::new();
        let last = world.spawn(Health(1)).id();
        let first = world.spawn(Next(last)).id();
        for entity in [first, last] {
            world.spawn(Observer::shared(on_insert).with_entity(entity));
        }
        world.entity_mut(first).insert(Health(1));
    }
}
