//! What sprites need on OpenGL ES 2.0 and on no other device. See [`bevy_render::gles2`].

use super::*;
use crate::ColorMaterial;
use bevy_app::prelude::*;
use bevy_math::Affine2;
use bevy_platform::collections::hash_map::Entry;
use bevy_render::{
    gles2::{on_gles2, replace_shader},
    ExtractSchedule, Render, RenderApp, RenderSystems,
};

pub(crate) struct Gles2SpritePlugin;

impl Plugin for Gles2SpritePlugin {
    fn build(&self, app: &mut App) {
        for (path, source) in [
            (
                "embedded://bevy_sprite_render/render/sprite.wgsl",
                include_str!("sprite.wgsl"),
            ),
            (
                "embedded://bevy_sprite_render/mesh2d/color_material.wgsl",
                include_str!("color_material.wgsl"),
            ),
            #[cfg(feature = "bevy_text")]
            (
                "embedded://bevy_sprite_render/text_group.wgsl",
                include_str!("text_group.wgsl"),
            ),
        ] {
            replace_shader(app, path, source);
        }
        app.add_systems(Update, refuse_uv_transforms.run_if(on_gles2));

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<AlphaPlanes>()
            .add_systems(ExtractSchedule, extract_alpha_planes.run_if(on_gles2))
            .add_systems(
                Render,
                draw_alpha_planes
                    .after(prepare_sprite_image_bind_groups)
                    .in_set(RenderSystems::PrepareBindGroups)
                    .run_if(on_gles2),
            );
    }
}

fn refuse_uv_transforms(materials: Res<Assets<ColorMaterial>>) {
    let moved = |(_, material): (_, &ColorMaterial)| material.uv_transform != Affine2::IDENTITY;
    if materials.is_changed() && materials.iter().any(moved) {
        bevy_utils::once!(tracing::error!(
            "OpenGL ES 2.0 draws a `ColorMaterial` without its `uv_transform`"
        ));
    }
}

/// The alpha of the [`StoredPixels`](bevy_image::StoredPixels) of each image that has one.
#[derive(Resource, Default)]
struct AlphaPlanes(HashMap<AssetId<Image>, AlphaPlane>);

struct AlphaPlane {
    image: AssetId<Image>,
    /// With the color and the alpha of these views.
    bind_group: Option<([TextureViewId; 2], BindGroup)>,
}

fn extract_alpha_planes(
    mut planes: ResMut<AlphaPlanes>,
    mut events: Extract<MessageReader<AssetEvent<Image>>>,
    images: Extract<Res<Assets<Image>>>,
) {
    for event in events.read() {
        match event {
            AssetEvent::Added { id } | AssetEvent::Modified { id } => {
                match images
                    .get(*id)
                    .and_then(|image| image.stored.alpha.as_ref())
                {
                    Some(alpha) => {
                        let (image, bind_group) = (alpha.id(), None);
                        planes.0.insert(*id, AlphaPlane { image, bind_group });
                    }
                    None => {
                        planes.0.remove(id);
                    }
                }
            }
            AssetEvent::Removed { id } => {
                planes.0.remove(id);
            }
            _ => {}
        }
    }
}

/// Gives the batches whose image has an alpha plane a pipeline and a bind group that read it.
fn draw_alpha_planes(
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    batches: Res<SpriteBatches>,
    mut planes: ResMut<AlphaPlanes>,
    mut bind_groups: ResMut<ImageBindGroups>,
    mut phases: ResMut<ViewSortedRenderPhases<SrgbTransparent2d>>,
    // By the pipeline without an alpha plane.
    mut pipelines: Local<HashMap<CachedRenderPipelineId, CachedRenderPipelineId>>,
) {
    if planes.0.is_empty() {
        return;
    }
    let texture = || texture_2d(TextureSampleType::Float { filterable: true });
    let layout = BindGroupLayoutDescriptor::new(
        "sprite_material_layout_with_alpha_plane",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (texture(), sampler(SamplerBindingType::Filtering), texture()),
        ),
    );
    for (view, phase) in phases.iter_mut() {
        for item in phase.items.iter_mut() {
            let Some(batch) = batches.get(&(*view, item.entity())) else {
                continue;
            };
            let Some(plane) = planes.0.get_mut(&batch.image_handle_id) else {
                continue;
            };
            let color = images.get(batch.image_handle_id);
            // The cache only knows the descriptors of the last frame's pipelines.
            let is_queued = matches!(
                cache.get_render_pipeline_state(item.pipeline),
                CachedPipelineState::Queued
            );
            let (Some(color), Some(alpha), false) = (color, images.get(plane.image), is_queued)
            else {
                // Without its alpha, the image would be a rectangle.
                *item.batch_range_mut() = 0..0;
                continue;
            };

            let views = [color.texture_view.id(), alpha.texture_view.id()];
            if plane.bind_group.as_ref().is_none_or(|(of, _)| *of != views) {
                let bind_group = device.create_bind_group(
                    "sprite_material_bind_group_with_alpha_plane",
                    &cache.get_bind_group_layout(&layout),
                    &BindGroupEntries::sequential((
                        &color.texture_view,
                        &color.sampler,
                        &alpha.texture_view,
                    )),
                );
                plane.bind_group = Some((views, bind_group));
            }
            let (_, bind_group) = plane.bind_group.as_ref().expect("it was just set");
            let id = batch.image_handle_id;
            bind_groups.values.insert(id, bind_group.clone());

            item.pipeline = match pipelines.entry(item.pipeline) {
                Entry::Occupied(pipeline) => *pipeline.get(),
                Entry::Vacant(entry) => {
                    let mut descriptor =
                        cache.get_render_pipeline_descriptor(item.pipeline).clone();
                    descriptor.layout[1] = layout.clone();
                    let fragment = descriptor.fragment.as_mut().expect("sprites have colors");
                    fragment.shader_defs.push("ALPHA_PLANE".into());
                    *entry.insert(cache.queue_render_pipeline(descriptor))
                }
            };
        }
    }
}

impl SrgbSpriteTexture {
    /// The result of [`srgb_sprite_pass`].
    pub fn view(&self) -> &TextureView {
        let resolved = self.resolve_texture.as_ref();
        &resolved.unwrap_or(&self.texture).default_view
    }
}
