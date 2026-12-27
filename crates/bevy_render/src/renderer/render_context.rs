use crate::diagnostic::internal::DiagnosticsRecorder;
use crate::render_phase::TrackedRenderPass;
use crate::render_resource::{CommandEncoder, RenderPassDescriptor};
use crate::renderer::{wgpu_wrapper, RenderDevice};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::change_detection::Tick;
use bevy_ecs::component::ComponentId;
use bevy_ecs::prelude::*;
use bevy_ecs::query::{FilteredAccessSet, QueryData, QueryFilter, QueryState};
use bevy_ecs::system::{SystemMeta, SystemParam, SystemParamValidationError};
use bevy_ecs::world::unsafe_world_cell::UnsafeWorldCell;
use core::marker::PhantomData;
use std::sync::{Mutex, MutexGuard};
use wgpu::CommandBuffer;

#[derive(Default)]
struct FrameCommands {
    buffers: Vec<CommandBuffer>,
    /// Records what comes after `buffers`.
    encoder: Option<CommandEncoder>,
}

impl FrameCommands {
    fn finish_encoder(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            self.buffers.push(encoder.finish());
        }
    }

    fn push(&mut self, buffers: impl IntoIterator<Item = CommandBuffer>) {
        self.finish_encoder();
        self.buffers.extend(buffers);
    }

    fn take_encoder(&mut self, render_device: &RenderDevice) -> CommandEncoder {
        self.encoder.take().unwrap_or_else(|| {
            render_device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
        })
    }
}

wgpu_wrapper! {
    struct SharedFrameCommands(Mutex<FrameCommands>);
    struct HeldEncoder(Option<CommandEncoder>);
}

impl Default for HeldEncoder {
    fn default() -> Self {
        Self::new(None)
    }
}

/// A resource that holds the commands of this frame until they are submitted to the render queue.
///
/// All systems record into one encoder, one after the other, since every encoder has memory and
/// command buffers of its own that the driver has to set up for each frame.
#[derive(Resource)]
pub struct PendingCommandBuffers(SharedFrameCommands);

impl Default for PendingCommandBuffers {
    fn default() -> Self {
        Self(SharedFrameCommands::new(Mutex::default()))
    }
}

impl PendingCommandBuffers {
    fn lock(&self) -> MutexGuard<'_, FrameCommands> {
        self.0.lock().unwrap()
    }

    /// Adds finished command buffers, to run after everything recorded so far.
    pub fn push(&self, buffers: impl IntoIterator<Item = CommandBuffer>) {
        self.lock().push(buffers);
    }

    /// Returns the encoder that all systems of a frame share, creating it if there is none.
    pub fn encoder(&mut self, render_device: &RenderDevice) -> &mut CommandEncoder {
        let commands = self.0.get_mut().unwrap();
        let encoder = commands.take_encoder(render_device);
        commands.encoder.insert(encoder)
    }

    /// Finishes and returns everything recorded so far.
    pub fn take(&self) -> Vec<CommandBuffer> {
        let mut commands = self.lock();
        commands.finish_encoder();
        core::mem::take(&mut commands.buffers)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn len(&self) -> usize {
        let commands = self.lock();
        commands.buffers.len() + usize::from(commands.encoder.is_some())
    }
}

/// A system parameter that provides access to a command encoder and render device for issuing
/// rendering commands inside any system running beneath the root [`super::RenderGraph`] schedule in the
/// [`super::render_system`] system.
///
/// Commands run in the order in which the systems ran. That is a fixed order because schedules run
/// their systems one after the other by default in this fork: with a multithreaded executor, two
/// systems could record at the same time, each into an encoder of its own.
#[derive(SystemParam)]
pub struct RenderContext<'w, 's> {
    // Not `ResMut`: systems that draw also read the whole `World`.
    pending: Res<'w, PendingCommandBuffers>,
    /// The encoder of the frame, from the system's first command until the system ends.
    encoder: Local<'s, HeldEncoder>,
    render_device: Res<'w, RenderDevice>,
    diagnostics_recorder: Option<Res<'w, DiagnosticsRecorder>>,
}

impl Drop for RenderContext<'_, '_> {
    fn drop(&mut self) {
        self.return_encoder();
    }
}

impl<'w, 's> RenderContext<'w, 's> {
    fn return_encoder(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            let mut commands = self.pending.lock();
            debug_assert!(
                commands.encoder.is_none(),
                "systems that record commands ran at the same time, so their order is not known"
            );
            // Loses no commands even then.
            commands.finish_encoder();
            commands.encoder = Some(encoder);
        }
    }

    /// Returns the render device associated with this render context.
    pub fn render_device(&self) -> &RenderDevice {
        &self.render_device
    }

    /// Returns the diagnostics recorder, if available.
    pub fn diagnostic_recorder(&self) -> Option<Res<'w, DiagnosticsRecorder>> {
        self.diagnostics_recorder.as_ref().map(Res::clone)
    }

    /// Returns the current command encoder, creating one if it does not already exist.
    pub fn command_encoder(&mut self) -> &mut CommandEncoder {
        self.encoder
            .get_or_insert_with(|| self.pending.lock().take_encoder(&self.render_device))
    }

    /// Begins a tracked render pass with the given descriptor.
    pub fn begin_tracked_render_pass<'a>(
        &'a mut self,
        descriptor: RenderPassDescriptor<'_>,
    ) -> TrackedRenderPass<'a> {
        let render_device = Res::clone(&self.render_device);
        let render_pass = self.command_encoder().begin_render_pass(&descriptor);
        TrackedRenderPass::new(&render_device, render_pass)
    }

    /// Adds a finished command buffer to be submitted later.
    pub fn add_command_buffer(&mut self, command_buffer: CommandBuffer) {
        self.return_encoder();
        self.pending.push([command_buffer]);
    }
}

/// A system parameter that can be used to explicitly flush pending command buffers to the render queue.
/// This is typically not necessary, as they are submitted together after all cameras. However, in
/// some cases it may be useful to flush command buffers earlier.
///
/// Flush before the system records anything: from its first command on, its [`RenderContext`] holds
/// the encoder with what other systems recorded.
#[derive(SystemParam)]
pub struct FlushCommands<'w> {
    pending: Res<'w, PendingCommandBuffers>,
    queue: Res<'w, super::RenderQueue>,
}

impl<'w> FlushCommands<'w> {
    /// Flushes all pending command buffers to the render queue.
    pub fn flush(&mut self) {
        let buffers = self.pending.take();
        if !buffers.is_empty() {
            self.queue.submit(buffers);
        }
    }
}

/// The entity corresponding to the current view being rendered.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Deref, DerefMut)]
pub struct CurrentView(pub Entity);

/// A query that fetches components for the entity corresponding to the current view being rendered,
/// as defined by the [`CurrentView`] resource, equivalent to `query.get(current_view.entity())`.
pub struct ViewQuery<'w, 's, D: QueryData, F: QueryFilter = ()> {
    entity: Entity,
    item: D::Item<'w, 's>,
    _filter: PhantomData<F>,
}

impl<'w, 's, D: QueryData, F: QueryFilter> ViewQuery<'w, 's, D, F> {
    #[inline]
    pub fn entity(&self) -> Entity {
        self.entity
    }

    #[inline]
    pub fn into_inner(self) -> D::Item<'w, 's> {
        self.item
    }
}

pub struct ViewQueryState<D: QueryData, F: QueryFilter> {
    resource_id: ComponentId,
    query_state: QueryState<D, F>,
}

// SAFETY: ViewQuery accesses the CurrentView resource (read) and query components.
// Access is properly registered in init_access.
unsafe impl<'a, D: QueryData + 'static, F: QueryFilter + 'static> SystemParam
    for ViewQuery<'a, '_, D, F>
{
    type State = ViewQueryState<D, F>;
    type Item<'w, 's> = ViewQuery<'w, 's, D, F>;

    fn init_state(world: &mut World) -> Self::State {
        ViewQueryState {
            resource_id: world
                .components_registrator()
                .register_component::<CurrentView>(),
            query_state: QueryState::new(world),
        }
    }

    fn init_access(
        state: &Self::State,
        system_meta: &mut SystemMeta,
        component_access_set: &mut FilteredAccessSet,
        world: &mut World,
    ) {
        component_access_set.add_resource_read(state.resource_id);

        <Query<'_, '_, D, F> as SystemParam>::init_access(
            &state.query_state,
            system_meta,
            component_access_set,
            world,
        );
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        state: &'s mut Self::State,
        _system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        _change_tick: Tick,
    ) -> Result<Self::Item<'w, 's>, SystemParamValidationError> {
        // SAFETY: We have registered resource read access in init_access
        let current_view = unsafe { world.get_resource::<CurrentView>() };

        let Some(current_view) = current_view else {
            return Err(SystemParamValidationError::skipped::<Self>(
                "CurrentView resource not present",
            ));
        };

        let entity = current_view.entity();

        // SAFETY: Query state access is properly registered in init_access.
        // The caller ensures the world matches the one used in init_state.
        let item = unsafe { state.query_state.get_unchecked(world, entity) }.map_err(|_| {
            SystemParamValidationError::skipped::<Self>("Current view entity does not match query")
        })?;

        Ok(ViewQuery {
            entity,
            item,
            _filter: PhantomData,
        })
    }
}

// SAFETY: ViewQuery with ReadOnlyQueryData only reads from the world.
unsafe impl<'w, 's, D: bevy_ecs::query::ReadOnlyQueryData + 'static, F: QueryFilter + 'static>
    bevy_ecs::system::ReadOnlySystemParam for ViewQuery<'w, 's, D, F>
{
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_system_that_draws_can_read_the_world() {
        // Panics if the parameters conflict.
        IntoSystem::into_system(|_: &World, _: RenderContext, _: FlushCommands| {})
            .initialize(&mut World::new());
    }
}
