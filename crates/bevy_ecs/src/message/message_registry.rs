use crate::{
    change_detection::Tick,
    component::ComponentId,
    message::{Message, Messages},
    resource::Resource,
    world::{unsafe_world_cell::UnsafeWorldCell, World, WorldId},
};
use alloc::vec::Vec;
use bevy_ptr::{PtrMut, UnsafeCellDeref};

#[doc(hidden)]
struct RegisteredMessage {
    messages_component: ComponentId,
    // A write needs two rotations, even if the second update sees no new messages.
    needs_flush: bool,
    // SAFETY: The function must be called with the Messages<T> resource of the type it was
    // registered with, in the world whose component ID this is, or improper type casts will occur.
    update: unsafe fn(PtrMut),
}

/// A registry of all of the [`Messages`] in the [`World`], used by [`message_update_system`](crate::message::message_update_system)
/// to update all of the messages.
#[derive(Resource, Default)]
pub struct MessageRegistry {
    /// Should the messages be updated?
    ///
    /// This field is generally automatically updated by the [`signal_message_update_system`](crate::message::signal_message_update_system).
    pub should_update: ShouldUpdateMessages,
    message_updates: Vec<RegisteredMessage>,
    /// Component IDs are local to the world that registered them.
    world_id: Option<WorldId>,
}

/// Controls whether or not the messages in an [`MessageRegistry`] should be updated.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShouldUpdateMessages {
    /// Without any fixed timestep, messages should always be updated each frame.
    #[default]
    Always,
    /// We need to wait until at least one pass of the fixed update schedules to update the messages.
    Waiting,
    /// At least one pass of the fixed update schedules has occurred, and the messages are ready to be updated.
    Ready,
}

impl MessageRegistry {
    /// Registers a message type to be updated in a given [`World`]
    ///
    /// If no instance of the [`MessageRegistry`] exists in the world, this will add one - otherwise it will use
    /// the existing instance.
    pub fn register_message<T: Message>(world: &mut World) {
        // By initializing the resource here, we can be sure that it is present,
        // and receive the correct, up-to-date `ComponentId` even if it was previously removed.
        let component_id = world.init_resource::<Messages<T>>();
        let world_id = world.id();
        let mut registry = world.get_resource_or_init::<Self>();
        registry.assert_belongs_to(world_id);
        registry.world_id = Some(world_id);
        registry.message_updates.push(RegisteredMessage {
            messages_component: component_id,
            needs_flush: false,
            update: |messages| {
                // SAFETY: `run_updates` passes the Messages<T> resource this function was registered
                // with, borrowed uniquely. Updating it leaves its change ticks alone, as
                // `bypass_change_detection` did.
                unsafe { messages.deref_mut::<Messages<T>>() }.update();
            },
        });
    }

    /// Panics unless the registry's component IDs belong to `world`. A registry without messages
    /// holds no IDs and works with any world.
    fn assert_belongs_to(&self, world: WorldId) {
        assert!(
            self.message_updates.is_empty() || self.world_id == Some(world),
            "a MessageRegistry can only update messages in the World they were registered in"
        );
    }

    /// Updates all of the registered messages in the World.
    ///
    /// # Panics
    /// Panics if this registry holds message IDs from a different world.
    pub fn run_updates(&mut self, world: &mut World, last_change_tick: Tick) {
        // SAFETY: `&mut World` grants exclusive access to every resource, and this registry is not
        // one of them, or it could not be borrowed as well.
        unsafe { self.run_updates_in(world.as_unsafe_world_cell(), last_change_tick) }
    }

    /// Does the work of [`Self::run_updates`] for a registry that may be a resource of `world`.
    ///
    /// # Safety
    /// `world` must have exclusive access to every [`Messages`] resource, and no reference to one
    /// may exist.
    pub(super) unsafe fn run_updates_in(
        &mut self,
        world: UnsafeWorldCell<'_>,
        last_change_tick: Tick,
    ) {
        self.assert_belongs_to(world.id());
        let this_run = world.change_tick();
        for entry in &mut self.message_updates {
            // Most message types need only a tick read, not a mutable borrow of the buffer.
            // SAFETY: The entry stands for a Messages resource, which the caller lets us access.
            let Some((messages, ticks)) =
                (unsafe { world.get_resource_with_ticks(entry.messages_component) })
            else {
                continue;
            };
            // SAFETY: No reference to the tick exists while it is read.
            let has_changed =
                unsafe { ticks.changed.read() }.is_newer_than(last_change_tick, this_run);
            if entry.needs_flush || has_changed {
                // SAFETY: The component ID belongs to this world (asserted above), so this is the
                // Messages<T> resource registered with the function, and nothing else borrows it.
                unsafe { (entry.update)(messages.assert_unique()) };
                entry.needs_flush = has_changed;
            }
        }
    }

    /// Removes a message from the world and its associated [`MessageRegistry`].
    pub fn deregister_messages<T: Message>(world: &mut World) {
        let component_id = world.init_resource::<Messages<T>>();
        let world_id = world.id();
        let mut registry = world.get_resource_or_init::<Self>();
        registry.assert_belongs_to(world_id);
        registry
            .message_updates
            .retain(|e| e.messages_component != component_id);
        world.remove_resource::<Messages<T>>();
    }
}

#[cfg(test)]
mod tests {
    use super::MessageRegistry;
    use crate::{
        change_detection::Tick,
        message::{message_update_system, Message, Messages},
        prelude::*,
    };

    #[derive(Message)]
    struct Ping;

    fn registered() -> (World, Schedule) {
        let mut world = World::new();
        MessageRegistry::register_message::<Ping>(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(message_update_system);
        (world, schedule)
    }

    fn stored(world: &World) -> usize {
        world.resource::<Messages<Ping>>().len()
    }

    #[test]
    fn messages_stay_one_update_and_are_dropped_after_the_next_even_after_a_quiet_spell() {
        let (mut world, mut schedule) = registered();
        world.write_message(Ping);
        schedule.run(&mut world);
        assert_eq!(stored(&world), 1, "readable for one more update");
        schedule.run(&mut world);
        assert_eq!(stored(&world), 0, "dropped once no new message arrives");
        for _ in 0..3 {
            schedule.run(&mut world);
        }
        world.write_message(Ping);
        schedule.run(&mut world);
        assert_eq!(stored(&world), 1);
        schedule.run(&mut world);
        assert_eq!(
            stored(&world),
            0,
            "a message written after updates went quiet is still dropped"
        );
    }

    #[test]
    fn updating_messages_leaves_their_change_ticks_alone() {
        let (mut world, mut schedule) = registered();
        world.write_message(Ping);
        let written = world.get_resource_change_ticks::<Messages<Ping>>().unwrap();
        schedule.run(&mut world);
        schedule.run(&mut world);
        let updated = world.get_resource_change_ticks::<Messages<Ping>>().unwrap();
        assert_eq!(
            (updated.added, updated.changed),
            (written.added, written.changed)
        );
    }

    #[test]
    fn a_missing_buffer_does_not_block_other_messages_or_lose_its_registration() {
        #[derive(Message)]
        struct Pong;

        let (mut world, mut schedule) = registered();
        MessageRegistry::register_message::<Pong>(&mut world);
        world.remove_resource::<Messages<Ping>>().unwrap();
        world.write_message(Pong);
        schedule.run(&mut world);
        schedule.run(&mut world);
        assert!(world.resource::<Messages<Pong>>().is_empty());

        world.init_resource::<Messages<Ping>>();
        world.write_message(Ping);
        schedule.run(&mut world);
        assert_eq!(stored(&world), 1);
        schedule.run(&mut world);
        assert_eq!(stored(&world), 0);
    }

    #[test]
    fn a_buffer_replaced_in_place_is_still_updated() {
        fn filled() -> Messages<Ping> {
            let mut messages = Messages::default();
            messages.write(Ping);
            messages
        }
        let replacements: [fn(&mut World); 2] = [
            |world| world.insert_resource(filled()),
            |world| *world.resource_mut::<Messages<Ping>>() = filled(),
        ];

        let (mut world, mut schedule) = registered();
        for replace in replacements {
            for _ in 0..3 {
                schedule.run(&mut world);
            }
            replace(&mut world);
            schedule.run(&mut world);
            assert_eq!(stored(&world), 1);
            schedule.run(&mut world);
            assert_eq!(stored(&world), 0);
        }
    }

    #[test]
    fn messages_registered_again_after_removal_are_updated_once_per_update() {
        let (mut world, mut schedule) = registered();
        MessageRegistry::deregister_messages::<Ping>(&mut world);
        assert!(world.get_resource::<Messages<Ping>>().is_none());
        schedule.run(&mut world);
        MessageRegistry::register_message::<Ping>(&mut world);
        assert_eq!(world.resource::<MessageRegistry>().message_updates.len(), 1);
        world.write_message(Ping);
        schedule.run(&mut world);
        assert_eq!(stored(&world), 1, "one update, not two");
        schedule.run(&mut world);
        assert_eq!(stored(&world), 0);
    }

    #[test]
    #[should_panic(expected = "only update messages in the World they were registered in")]
    fn a_registry_moved_to_another_world_refuses_to_update_its_messages() {
        let (mut world, _) = registered();
        let mut registry = world.remove_resource::<MessageRegistry>().unwrap();
        let mut other = World::new();
        other.init_resource::<Messages<Ping>>();
        registry.run_updates(&mut other, Tick::new(0));
    }

    #[test]
    #[should_panic(expected = "only update messages in the World they were registered in")]
    fn a_registry_moved_to_another_world_refuses_new_messages_there() {
        let (mut world, _) = registered();
        let registry = world.remove_resource::<MessageRegistry>().unwrap();
        let mut other = World::new();
        other.insert_resource(registry);
        MessageRegistry::register_message::<Ping>(&mut other);
    }

    #[test]
    fn a_registry_without_messages_works_with_any_world() {
        let (mut world, _) = registered();
        MessageRegistry::deregister_messages::<Ping>(&mut world);
        let mut registry = world.remove_resource::<MessageRegistry>().unwrap();
        let mut other = World::new();
        registry.run_updates(&mut other, Tick::new(0));
        other.insert_resource(registry);
        MessageRegistry::register_message::<Ping>(&mut other);
        other.write_message(Ping);
        let mut schedule = Schedule::default();
        schedule.add_systems(message_update_system);
        schedule.run(&mut other);
        schedule.run(&mut other);
        assert_eq!(stored(&other), 0);
    }
}
