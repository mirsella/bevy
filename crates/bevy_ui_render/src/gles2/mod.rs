//! What the UI needs on OpenGL ES 2.0 and on no other device. See [`bevy_render::gles2`].

mod merged_output;
mod shadows;
mod text;

use crate::kept::UiLayers;
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_render::{
    gles2::{edit_shader, on_gles2, replace_shader},
    init_gpu_resource, RenderApp, RenderStartup,
};

pub(crate) struct Gles2UiPlugin;

impl Plugin for Gles2UiPlugin {
    fn build(&self, app: &mut App) {
        for (path, source) in [
            (
                "embedded://bevy_core_pipeline/blit/blit.wgsl",
                include_str!("blit.wgsl"),
            ),
            ("embedded://bevy_ui_render/ui.wgsl", include_str!("ui.wgsl")),
        ] {
            replace_shader(app, path, source);
        }
        for (path, edits) in [
            (
                "embedded://bevy_render/view/window/screenshot.wgsl",
                include_str!("screenshot.edits"),
            ),
            (
                "embedded://bevy_ui_render/ui_texture_slice.wgsl",
                include_str!("ui_texture_slice.edits"),
            ),
            (
                "embedded://bevy_ui_render/ui_texture_slice_cpu.wgsl",
                include_str!("ui_texture_slice_cpu.edits"),
            ),
        ] {
            edit_shader(app, path, edits);
        }
        app.add_plugins((
            merged_output::MergedOutputPlugin,
            shadows::ShadowPicturesPlugin,
            text::PlainTextPlugin,
            crate::surface::gles2::Gles2SurfacePlugin,
        ));
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.add_systems(
                RenderStartup,
                keep_layers
                    .after(init_gpu_resource::<UiLayers>)
                    .run_if(on_gles2),
            );
        }
    }
}

fn keep_layers(mut layers: ResMut<UiLayers>) {
    layers.enabled = true;
}
