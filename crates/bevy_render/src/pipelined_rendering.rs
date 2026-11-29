use async_channel::{Receiver, Sender};

use bevy_app::{App, AppExit, AppLabel, Plugin, SubApp};
use bevy_ecs::{
    resource::Resource,
    schedule::{MainThreadExecutor, PreferSingleThreadedExecutor},
    world::{Mut, World},
};
use bevy_tasks::ComputeTaskPool;

use crate::RenderApp;

/// Omit empty Metal pre-passes and batch adjacent sRGB draw/composite passes
/// during an inline serial render update.
#[cfg(target_os = "ios")]
#[derive(Resource, Default, Debug, PartialEq, Eq)]
pub struct BatchMetalSrgbPasses(pub bool);

/// Whether sRGB draw and composite should use the same render encoder.
#[cfg(target_os = "ios")]
pub fn metal_srgb_pass_batching() -> bool {
    wgpu::wgc::command::metal_srgb_pass_batching()
}

/// A Label for the sub app that runs the parts of pipelined rendering that need to run on the main thread.
///
/// The Main schedule of this app can be used to run logic after the render schedule starts, but
/// before I/O processing. This can be useful for something like frame pacing.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, AppLabel)]
pub struct RenderExtractApp;

/// Render the next extracted frame on the main thread rather than the pipeline worker.
/// The same value is available to schedules in the render world.
#[derive(Resource, Default, Debug, PartialEq, Eq)]
pub struct RenderOnMainThread(pub bool);

/// Channels used by the main app to send and receive the render app.
#[derive(Resource)]
pub struct RenderAppChannels {
    // None parks the render worker without running other compute-pool tasks.
    app_to_render_sender: Sender<Option<SubApp>>,
    render_to_app_receiver: Receiver<SubApp>,
    render_app_in_render_thread: bool,
    // SubApp is Send but not Sync. Only renderer_extract accesses the slot.
    inline_app: std::sync::Mutex<Option<SubApp>>,
}

impl RenderAppChannels {
    /// Create a `RenderAppChannels` from a [`async_channel::Receiver`] and [`async_channel::Sender`]
    pub fn new(
        app_to_render_sender: Sender<Option<SubApp>>,
        render_to_app_receiver: Receiver<SubApp>,
    ) -> Self {
        Self {
            app_to_render_sender,
            render_to_app_receiver,
            render_app_in_render_thread: false,
            inline_app: std::sync::Mutex::new(None),
        }
    }

    /// Send the `render_app` to the rendering thread.
    pub fn send_blocking(&mut self, render_app: SubApp) {
        self.app_to_render_sender
            .send_blocking(Some(render_app))
            .unwrap();
        self.render_app_in_render_thread = true;
    }

    /// Receive the `render_app` from the rendering thread.
    /// Return `None` if the render thread has panicked.
    pub async fn recv(&mut self) -> Option<SubApp> {
        let render_app = self.render_to_app_receiver.recv().await.ok()?;
        self.render_app_in_render_thread = false;
        Some(render_app)
    }
}

impl Drop for RenderAppChannels {
    fn drop(&mut self) {
        if self.render_app_in_render_thread {
            // Any non-send data in the render world was initialized on the main thread.
            // So on dropping the main world and ending the app, we block and wait for
            // the render world to return to drop it. Which allows the non-send data
            // drop methods to run on the correct thread.
            self.render_to_app_receiver.recv_blocking().ok();
        }
    }
}

/// The [`PipelinedRenderingPlugin`] can be added to your application to enable pipelined rendering.
///
/// This moves rendering into a different thread, so that the Nth frame's rendering can
/// be run at the same time as the N + 1 frame's simulation.
///
/// ```text
/// |--------------------|--------------------|--------------------|--------------------|
/// | simulation thread  | frame 1 simulation | frame 2 simulation | frame 3 simulation |
/// |--------------------|--------------------|--------------------|--------------------|
/// | rendering thread   |                    | frame 1 rendering  | frame 2 rendering  |
/// |--------------------|--------------------|--------------------|--------------------|
/// ```
///
/// The plugin is dependent on the [`RenderApp`] added by [`crate::RenderPlugin`] and so must
/// be added after that plugin. If it is not added after, the plugin will do nothing.
///
/// A single frame of execution looks something like below
///
/// ```text
/// |---------------------------------------------------------------------------|
/// |      |         | RenderExtractApp schedule | winit events | main schedule |
/// | sync | extract |----------------------------------------------------------|
/// |      |         | extract commands | rendering schedule                    |
/// |---------------------------------------------------------------------------|
/// ```
///
/// - `sync` is the step where the entity-entity mapping between the main and render world is updated.
///   This is run on the main app's thread. For more information checkout [`SyncWorldPlugin`].
/// - `extract` is the step where data is copied from the main world to the render world.
///   This is run on the main app's thread.
/// - On the render thread, we first apply the `extract commands`. This is not run during extract, so the
///   main schedule can start sooner.
/// - Then the `rendering schedule` is run. See [`RenderSystems`](crate::RenderSystems) for the standard steps in this process.
/// - In parallel to the rendering thread the [`RenderExtractApp`] schedule runs. By
///   default, this schedule is empty. But it is useful if you need something to run before I/O processing.
/// - Next all the `winit events` are processed.
/// - And finally the `main app schedule` is run.
/// - Once both the `main app schedule` and the `render schedule` are finished running, `extract` is run again.
///
/// [`SyncWorldPlugin`]: crate::sync_world::SyncWorldPlugin
#[derive(Default)]
pub struct PipelinedRenderingPlugin;

impl Plugin for PipelinedRenderingPlugin {
    fn build(&self, app: &mut App) {
        // Don't add RenderExtractApp if RenderApp isn't initialized.
        if app.get_sub_app(RenderApp).is_none() {
            return;
        }
        app.insert_resource(MainThreadExecutor::new());

        let mut sub_app = SubApp::new();
        sub_app.set_extract(renderer_extract);
        app.insert_sub_app(RenderExtractApp, sub_app);
    }

    // Sets up the render thread and inserts resources into the main app used for controlling the render thread.
    fn cleanup(&self, app: &mut App) {
        // skip setting up when headless
        if app.get_sub_app(RenderExtractApp).is_none() {
            return;
        }

        let (app_to_render_sender, app_to_render_receiver) = async_channel::bounded(1);
        let (render_to_app_sender, render_to_app_receiver) = async_channel::bounded::<SubApp>(1);

        let mut render_app = app
            .remove_sub_app(RenderApp)
            .expect("Unable to get RenderApp. Another plugin may have removed the RenderApp before PipelinedRenderingPlugin");

        // clone main thread executor to render world
        let executor = app.world().get_resource::<MainThreadExecutor>().unwrap();
        render_app.world_mut().insert_resource(executor.clone());

        render_to_app_sender.send_blocking(render_app).unwrap();

        app.insert_resource(RenderAppChannels::new(
            app_to_render_sender,
            render_to_app_receiver,
        ));

        std::thread::spawn(move || {
            #[cfg(feature = "trace")]
            let _span = bevy_log::info_span!("render thread").entered();

            let compute_task_pool = ComputeTaskPool::get();
            loop {
                // run a scope here to allow main world to use this thread while it's waiting for the render app
                let sent_app = compute_task_pool
                    .scope(|s| {
                        s.spawn(async { app_to_render_receiver.recv().await });
                    })
                    .pop();
                let mut render_app = match sent_app {
                    Some(Ok(Some(render_app))) => render_app,
                    Some(Ok(None)) => match app_to_render_receiver.recv_blocking() {
                        Ok(Some(render_app)) => render_app,
                        Err(_) => break,
                        Ok(None) => panic!("render worker was already parked"),
                    },
                    Some(Err(_)) => break,
                    None => unreachable!("render worker always spawns one receive"),
                };

                {
                    #[cfg(feature = "trace")]
                    let _sub_app_span =
                        bevy_log::info_span!("sub app", name = ?RenderApp).entered();
                    render_app.update();
                }

                if render_to_app_sender.send_blocking(render_app).is_err() {
                    break;
                }
            }

            bevy_log::debug!("exiting pipelined rendering thread");
        });
    }
}

fn renderer_extract(app_world: &mut World, _world: &mut World) {
    let inline = app_world
        .get_resource::<RenderOnMainThread>()
        .is_some_and(|mode| mode.0);
    let inline_single = inline
        && app_world
            .get_resource::<PreferSingleThreadedExecutor>()
            .is_some_and(|mode| mode.0);
    app_world.resource_scope(|world, main_thread_executor: Mut<MainThreadExecutor>| {
        world.resource_scope(|world, mut render_channels: Mut<RenderAppChannels>| {
            let parked_app = render_channels.inline_app.get_mut().unwrap().take();
            let was_inline = parked_app.is_some();
            // we use a scope here to run any main thread tasks that the render world still needs to run
            // while we wait for the render world to be received.
            let mut render_app = match parked_app {
                Some(render_app) => render_app,
                None => {
                    let Some(render_app) = ComputeTaskPool::get()
                        .scope_with_executor(true, Some(&*main_thread_executor.0), |s| {
                            s.spawn(async { render_channels.recv().await });
                        })
                        .pop()
                        .unwrap()
                    else {
                        world.write_message(AppExit::error());
                        return;
                    };
                    render_app
                }
            };
            if inline != was_inline {
                if inline {
                    render_channels
                        .app_to_render_sender
                        .send_blocking(None)
                        .unwrap();
                }
                render_app
                    .world_mut()
                    .insert_resource(RenderOnMainThread(inline));
            }
            // Never run a single-threaded render schedule on the worker: its
            // world can have non-send resources owned by the main thread.
            let render_world = render_app.world_mut();
            if let Some(mut mode) = render_world.get_resource_mut::<PreferSingleThreadedExecutor>()
            {
                if mode.0 != inline_single {
                    mode.0 = inline_single;
                }
            } else if inline_single {
                render_world.insert_resource(PreferSingleThreadedExecutor(true));
            }
            #[cfg(target_os = "ios")]
            {
                use bevy_ecs::query::SerialQueryIteration;
                if let Some(mode) = world.get_resource::<SerialQueryIteration>() {
                    let serial_queries = inline_single && mode.0;
                    if let Some(mut render_mode) =
                        render_world.get_resource_mut::<SerialQueryIteration>()
                    {
                        if render_mode.0 != serial_queries {
                            render_mode.0 = serial_queries;
                        }
                    } else if serial_queries {
                        render_world.insert_resource(SerialQueryIteration(true));
                    }
                }
            }
            render_app.extract(world);
            if inline {
                #[cfg(target_os = "ios")]
                update_inline_ios(world, &mut render_app, inline_single);
                #[cfg(not(target_os = "ios"))]
                render_app.update();
                *render_channels.inline_app.get_mut().unwrap() = Some(render_app);
            } else {
                render_channels.send_blocking(render_app);
            }
        });
    });
}

#[cfg(target_os = "ios")]
fn update_inline_ios(world: &World, render_app: &mut SubApp, inline_single: bool) {
    let batch = inline_single
        && world
            .get_resource::<BatchMetalSrgbPasses>()
            .is_some_and(|mode| mode.0)
        && render_app
            .world()
            .get_resource::<crate::renderer::RenderAdapterInfo>()
            .is_some_and(|adapter| adapter.backend == wgpu::Backend::Metal);
    if batch {
        wgpu::wgc::command::with_metal_srgb_pass_batching(|| render_app.update());
    } else {
        render_app.update();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_app::Update;
    use bevy_ecs::schedule::ScheduleLabel;
    use bevy_tasks::TaskPoolBuilder;
    use std::{
        cell::Cell,
        rc::Rc,
        sync::{Arc, Mutex},
        thread,
    };

    #[derive(Resource, Default)]
    struct Frame(u32);

    struct RenderLocal(Rc<Cell<bool>>);

    impl Drop for RenderLocal {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }

    #[test]
    fn pipeline_switch_preserves_render_world_and_thread_affinity() {
        ComputeTaskPool::get_or_init(|| TaskPoolBuilder::new().num_threads(1).build());
        let main_thread = thread::current().id();
        let rendered = Arc::new(Mutex::new(Vec::new()));
        let dropped = Rc::new(Cell::new(false));
        let mut render_app = SubApp::new();
        render_app.update_schedule = Some(Update.intern());
        render_app
            .world_mut()
            .insert_non_send_resource(RenderLocal(dropped.clone()));
        render_app.init_resource::<Frame>();
        render_app.set_extract(|_, render_world| render_world.resource_mut::<Frame>().0 += 1);
        render_app.add_systems(Update, {
            let rendered = rendered.clone();
            move |world: &mut World| {
                let inline = world
                    .get_resource::<RenderOnMainThread>()
                    .is_some_and(|mode| mode.0);
                assert_eq!(
                    world
                        .get_resource::<PreferSingleThreadedExecutor>()
                        .is_some_and(|mode| mode.0),
                    inline
                );
                if inline {
                    assert!(!world.non_send_resource::<RenderLocal>().0.get());
                }
                rendered.lock().unwrap().push((
                    world.resource::<Frame>().0,
                    inline,
                    thread::current().id(),
                ));
            }
        });

        let mut app = App::new();
        app.insert_sub_app(RenderApp, render_app);
        app.add_plugins(PipelinedRenderingPlugin);
        app.finish();
        app.cleanup();
        for mode in [false, true, true, false, true, false] {
            app.insert_resource(RenderOnMainThread(mode));
            // Keep requesting single-threaded execution: the pipeline must not
            // forward that request to a render world running off the main thread.
            app.insert_resource(PreferSingleThreadedExecutor(true));
            app.update();
        }

        // The final update is handed to the worker. Dropping the app receives the
        // outstanding world and drops its non-send resource on this thread.
        drop(app);
        assert!(dropped.get());
        let frames = rendered.lock().unwrap();
        assert_eq!(
            frames
                .iter()
                .map(|&(frame, inline, id)| (frame, inline, id == main_thread))
                .collect::<Vec<_>>(),
            [
                (1, false, false),
                (2, true, true),
                (3, true, true),
                (4, false, false),
                (5, true, true),
                (6, false, false),
            ]
        );
        assert_eq!(frames[0].2, frames[3].2);
        assert_eq!(frames[0].2, frames[5].2);
    }
}
