//! What the UI needs on OpenGL ES 2.0 and on no other device. See [`bevy_render::gles2`].

mod materials;
mod merged_output;
pub(crate) mod pictures;
mod shadows;
mod text;

pub use materials::RetainedUiMaterialPlugin;

use bevy_app::prelude::*;
use bevy_render::gles2::{edit_shader, replace_shader};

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
            pictures::PicturesPlugin,
            shadows::ShadowPicturesPlugin,
            text::PlainTextPlugin,
            crate::surface::gles2::Gles2SurfacePlugin,
        ));
    }
}
