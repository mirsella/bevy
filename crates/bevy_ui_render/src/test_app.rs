//! The real plugins and schedules on a device that draws nothing, for unit tests.

use crate::{UiCachedSurfaces, UiRenderPlugin};
use bevy_app::{App, PluginGroup, PluginsState};
use bevy_asset::Assets;
use bevy_camera::{Camera2d, RenderTarget};
use bevy_ecs::{
    message::{MessageRegistry, ShouldUpdateMessages},
    prelude::*,
};
use bevy_image::Image;
use bevy_internal::{
    window::{AppLifecycle, ExitCondition, WindowPlugin},
    DefaultPlugins,
};
use bevy_render::{
    error_handler::DrawnFramesLost,
    render_resource::TextureFormat,
    renderer::{RenderAdapter, RenderAdapterInfo, RenderDevice, RenderInstance, RenderQueue},
    settings::RenderCreation,
    view::Msaa,
    RenderApp, RenderPlugin,
};
use bevy_tasks::block_on;
use bevy_ui::IsDefaultUiCamera;
use core::time::Duration;
use std::time::Instant;

/// An app with a camera that draws UI into an image.
pub(crate) fn test_app() -> App {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions { enable: true },
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = block_on(instance.request_adapter(&Default::default()))
        .expect("the noop backend always has an adapter");
    // The adapter's own limits would let one buffer take all memory.
    let (device, queue) = block_on(adapter.request_device(&Default::default()))
        .expect("the noop backend always has a device");

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .build()
            // The same plugin, but from the crate that is not under test.
            .disable::<bevy_internal::ui_render::UiRenderPlugin>()
            .set(RenderPlugin {
                render_creation: RenderCreation::manual(
                    RenderDevice::from(device),
                    RenderQueue::new(queue),
                    RenderAdapterInfo::new(adapter.get_info()),
                    RenderAdapter::new(adapter),
                    RenderInstance::new(instance),
                ),
                synchronous_pipeline_compilation: true,
                ..Default::default()
            })
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..Default::default()
            }),
    )
    .add_plugins(UiRenderPlugin);
    app
}

/// Starts the app with a camera that draws `content` into an image.
pub(crate) fn show(app: &mut App, content: impl Bundle) {
    while app.plugins_state() == PluginsState::Adding {
        bevy_tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let world = app.world_mut();
    let target = Image::new_target_texture(64, 64, TextureFormat::Rgba8UnormSrgb, None);
    let target = world.resource_mut::<Assets<Image>>().add(target);
    world.spawn((
        Camera2d,
        Msaa::Off,
        UiCachedSurfaces,
        RenderTarget::from(target),
        IsDefaultUiCamera,
    ));
    world.spawn(content);
}

/// Longer than anything waits before it keeps what it drew.
pub(crate) const SETTLE: usize = 24;

/// `drew` tells whether the store drew something in the last frame.
pub(crate) fn assert_draws_again_after_a_resume(app: &mut App, drew: impl Fn(&World) -> bool) {
    let frame = |app: &mut App| {
        app.update();
        drew(app.sub_app(RenderApp).world())
    };
    let draws = |app: &mut App| (0..SETTLE).filter(|_| frame(app)).count();

    // Shaders and fonts load in the background.
    let start = Instant::now();
    while !frame(app) {
        assert!(start.elapsed() < Duration::from_secs(30), "nothing drawn");
    }
    draws(app);
    assert_eq!(draws(app), 0, "drawn again without a reason");

    app.world_mut().write_message(AppLifecycle::WillResume);
    assert_ne!(draws(app), 0, "not drawn again after a resume");
    assert_eq!(draws(app), 0, "still drawn long after a resume");
}

#[test]
fn a_resume_without_the_render_world_is_told_once_later() {
    #[derive(Resource, Default)]
    struct Told(usize);

    let mut app = test_app();
    show(&mut app, ());
    let render_world = app.sub_app_mut(RenderApp).world_mut();
    render_world.init_resource::<Told>();
    render_world.add_observer(|_: On<DrawnFramesLost>, mut told: ResMut<Told>| told.0 += 1);
    let told = |app: &App| app.sub_app(RenderApp).world().resource::<Told>().0;
    app.update();
    assert_eq!(told(&app), 0);

    // As `bevy_winit` updates an iOS app in the background.
    for lifecycle in [
        AppLifecycle::WillSuspend,
        AppLifecycle::Suspended,
        AppLifecycle::WillResume,
        AppLifecycle::Running,
    ] {
        let main = app.main_mut();
        main.world_mut().write_message(lifecycle);
        let should_update = main.world().resource::<MessageRegistry>().should_update;
        main.world_mut()
            .resource_mut::<MessageRegistry>()
            .should_update = ShouldUpdateMessages::Waiting;
        main.run_default_schedule();
        main.world_mut()
            .resource_mut::<MessageRegistry>()
            .should_update = should_update;
    }
    assert_eq!(told(&app), 0);

    for _ in 0..3 {
        app.update();
        assert_eq!(told(&app), 1);
    }
}
