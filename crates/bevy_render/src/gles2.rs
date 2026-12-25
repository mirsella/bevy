//! What rendering needs on OpenGL ES 2.0 and on no other device.
//!
//! The crates that draw have a module of the same name with their own part. Every part is added
//! behind the feature `gles2` and does nothing unless [`is_gles2`] holds.

use crate::renderer::RenderAdapter;
use alloc::borrow::Cow;
use bevy_app::{App, Update};
use bevy_asset::{AssetServer, Assets, Handle};
use bevy_ecs::prelude::*;
use bevy_shader::{load_shader_library, Shader};
use wgpu::{Backend, ShaderModel};

/// Whether `adapter` only offers OpenGL ES 2.0.
pub fn is_gles2(adapter: &RenderAdapter) -> bool {
    adapter.get_info().backend == Backend::Gl
        && adapter.get_downlevel_capabilities().shader_model == ShaderModel::Sm2
}

/// The run condition for systems that only OpenGL ES 2.0 needs.
pub fn on_gles2(adapter: Option<Res<RenderAdapter>>) -> bool {
    adapter.is_some_and(|adapter| is_gles2(&adapter))
}

struct Replacement {
    /// Loaded by the first [`replace_shaders`], when every plugin has registered its shaders.
    original: Option<Handle<Shader>>,
    path: &'static str,
    text: &'static str,
    /// Makes the shader to use from the original's source and `text`.
    make: fn(&str, &'static str) -> Cow<'static, str>,
}

#[derive(Resource, Default)]
struct Replacements(Vec<Replacement>);

/// Uses `source` instead of the shader at `path`, on OpenGL ES 2.0 only.
///
/// The replacement keeps the original's handle and path, so neither the pipelines nor the shaders
/// that import it know about it. It has to declare the same import path, bindings and entry points.
pub fn replace_shader(app: &mut App, path: &'static str, source: &'static str) {
    replace(app, path, source, |_, source| source.into());
}

/// Changes a few lines of the shader at `path`, on OpenGL ES 2.0 only. It follows the original in
/// everything else.
///
/// `edits` holds blocks of whole lines, which the original must hold once. Anything outside of
/// them is a comment.
///
/// ```text
/// --- replace
///     let color = textureSample(image, image_sampler, uv);
/// --- with
///     let color = vec4(1.0);
/// --- end
/// ```
pub fn edit_shader(app: &mut App, path: &'static str, edits: &'static str) {
    replace(app, path, edits, |original, edits| {
        let mut source = original.to_owned();
        for block in edits.split("--- replace\n").skip(1) {
            let (old, new) = block
                .split_once("--- end")
                .and_then(|(block, _)| block.split_once("--- with\n"))
                .expect("each edit has the markers replace, with and end");
            assert_eq!(source.matches(old).count(), 1, "not found once:\n{old}");
            source = source.replacen(old, new, 1);
        }
        source.into()
    });
}

fn replace(
    app: &mut App,
    path: &'static str,
    text: &'static str,
    make: fn(&str, &'static str) -> Cow<'static, str>,
) {
    if !app.world().contains_resource::<Replacements>() {
        load_shader_library!(app, "gles2.wgsl");
        app.init_resource::<Replacements>()
            .add_systems(Update, replace_shaders);
    }
    let mut replacements = app.world_mut().resource_mut::<Replacements>();
    replacements.0.push(Replacement {
        original: None,
        path,
        text,
        make,
    });
}

/// Swaps each shader in the frame it finishes loading. The render world copies shaders at the end
/// of the frame, so it never sees the original.
fn replace_shaders(
    mut replacements: ResMut<Replacements>,
    adapter: Option<Res<RenderAdapter>>,
    asset_server: Res<AssetServer>,
    mut shaders: ResMut<Assets<Shader>>,
) {
    if replacements.0.is_empty() {
        return;
    }
    let Some(adapter) = adapter else {
        return;
    };
    if !is_gles2(&adapter) {
        replacements.0.clear();
        return;
    }
    replacements.0.retain_mut(|replacement| {
        let path = replacement.path;
        let handle = &*replacement
            .original
            .get_or_insert_with(|| asset_server.load(path));
        let Some(original) = shaders.get(handle) else {
            return true;
        };
        let source = (replacement.make)(original.source.as_str(), replacement.text);
        shaders
            .insert(handle, Shader::from_wgsl(source, path))
            .expect("the original was just found under this handle");
        false
    });
}
