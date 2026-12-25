//! Shows sprites and UI on the window in one pass.
//!
//! Normally each is composited into the linear main texture, which the upscaling pass then brings
//! to the window: three passes that decode and encode every pixel of the screen.

use crate::{srgb_ui_composite_pass, SrgbUiTexture, TransparentUi, UiCameraView};
use bevy_app::prelude::*;
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer, Handle};
use bevy_camera::{CameraOutputMode, NormalizedRenderTarget};
use bevy_color::LinearRgba;
use bevy_core_pipeline::{
    core_2d::{AlphaMask2d, Opaque2d, Transparent2d},
    schedule::Core2d,
    upscaling::{upscaling, MergedOutput},
    FullscreenShader,
};
use bevy_ecs::prelude::*;
use bevy_render::{
    camera::{ExtractedCamera, SortedCameras},
    gles2::on_gles2,
    render_phase::{ViewBinnedRenderPhases, ViewSortedRenderPhases},
    render_resource::{
        binding_types::{sampler, texture_2d},
        *,
    },
    renderer::{RenderContext, RenderDevice, ViewQuery},
    texture::FallbackImageZero,
    view::{ExtractedView, Msaa, ViewTarget},
    Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::Shader;
use bevy_sprite_render::{SrgbSpriteTexture, SrgbTransparent2d};
use bevy_utils::default;

/// The window's own format. Its sRGB view would encode the colors a second time.
const WINDOW_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

pub(super) struct MergedOutputPlugin;

impl Plugin for MergedOutputPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "merged_output.wgsl");
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_systems(RenderStartup, init_merged_output.run_if(on_gles2))
            .add_systems(
                Render,
                choose_merged_output
                    .in_set(RenderSystems::PrepareBindGroups)
                    .run_if(on_gles2),
            )
            .add_systems(
                Core2d,
                merged_output_pass
                    .after(srgb_ui_composite_pass)
                    .before(upscaling),
            );
    }
}

#[derive(Resource)]
struct MergedOutputPipeline {
    layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    id: CachedRenderPipelineId,
}

#[derive(Component)]
struct MergedOutputBindGroup {
    /// The sprites and the UI in `bind_group`.
    views: [TextureViewId; 2],
    bind_group: BindGroup,
}

fn init_merged_output(
    mut commands: Commands,
    device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
    fullscreen_shader: Res<FullscreenShader>,
) {
    let texture = || texture_2d(TextureSampleType::Float { filterable: false });
    let layout = BindGroupLayoutDescriptor::new(
        "merged_output_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture(),
                texture(),
                sampler(SamplerBindingType::NonFiltering),
            ),
        ),
    );
    let shader: Handle<Shader> = load_embedded_asset!(asset_server.as_ref(), "merged_output.wgsl");
    let id = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("merged_output_pipeline".into()),
        layout: vec![layout.clone()],
        vertex: fullscreen_shader.to_vertex_state(),
        fragment: Some(FragmentState {
            shader,
            entry_point: Some("fragment".into()),
            targets: vec![Some(WINDOW_FORMAT.into())],
            ..default()
        }),
        ..default()
    });
    commands.insert_resource(MergedOutputPipeline {
        layout,
        sampler: device.create_sampler(&SamplerDescriptor::default()),
        id,
    });
}

/// Merges the output of a camera when nothing but its sprites and UI reaches the window.
fn choose_merged_output(
    mut commands: Commands,
    device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    pipeline: Res<MergedOutputPipeline>,
    nothing: Res<FallbackImageZero>,
    sorted_cameras: Res<SortedCameras>,
    opaque: Res<ViewBinnedRenderPhases<Opaque2d>>,
    alpha_mask: Res<ViewBinnedRenderPhases<AlphaMask2d>>,
    transparent: Res<ViewSortedRenderPhases<Transparent2d>>,
    sprites: Res<ViewSortedRenderPhases<SrgbTransparent2d>>,
    ui: Res<ViewSortedRenderPhases<TransparentUi>>,
    ui_views: Query<(&ExtractedView, &SrgbUiTexture)>,
    cameras: Query<(
        Entity,
        &ExtractedCamera,
        &ExtractedView,
        &ViewTarget,
        &Msaa,
        &SrgbSpriteTexture,
        &UiCameraView,
        Option<&MergedOutputBindGroup>,
        Has<MergedOutput>,
    )>,
) {
    let is_ready = pipeline_cache.get_render_pipeline(pipeline.id).is_some();
    for (entity, camera, view, target, msaa, sprite_texture, ui_view, last, was_merged) in &cameras
    {
        let textures = (|| {
            let writes_window = matches!(camera.target, Some(NormalizedRenderTarget::Window(_)))
                && matches!(camera.output_mode, CameraOutputMode::Write { .. })
                && camera.viewport.is_none()
                && *msaa == Msaa::Off
                && target.out_texture()?.texture().format() == WINDOW_FORMAT;
            let on_same_target = sorted_cameras
                .0
                .iter()
                .filter(|other| other.target == camera.target);
            if !is_ready || !writes_window || on_same_target.count() > 1 {
                return None;
            }
            let key = &view.retained_view_entity;
            if !opaque.get(key)?.is_empty()
                || !alpha_mask.get(key)?.is_empty()
                || !transparent.get(key)?.items.is_empty()
            {
                return None;
            }
            let (ui_view, ui_texture) = ui_views.get(ui_view.0).ok()?;
            // Without items, the passes leave the last picture in their textures.
            if ui.get(&ui_view.retained_view_entity)?.items.is_empty() {
                return None;
            }
            let sprites = if sprites.get(key)?.items.is_empty() {
                &nothing.texture_view
            } else {
                sprite_texture.view()
            };
            Some([sprites, &ui_texture.texture.default_view])
        })();

        if let Some([sprites, ui]) = textures {
            let views = [sprites.id(), ui.id()];
            if last.is_none_or(|last| last.views != views) {
                let bind_group = device.create_bind_group(
                    "merged_output_bind_group",
                    &pipeline_cache.get_bind_group_layout(&pipeline.layout),
                    &BindGroupEntries::sequential((sprites, ui, &pipeline.sampler)),
                );
                let bind_group = MergedOutputBindGroup { views, bind_group };
                commands.entity(entity).insert(bind_group);
            }
        }
        if textures.is_some() && !was_merged {
            commands.entity(entity).insert(MergedOutput);
        } else if textures.is_none() && was_merged {
            commands.entity(entity).remove::<MergedOutput>();
        }
    }
}

fn merged_output_pass(
    view: ViewQuery<(&ViewTarget, &MergedOutputBindGroup), With<MergedOutput>>,
    pipeline: Res<MergedOutputPipeline>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let (target, bind_group) = view.into_inner();
    // Every pixel is written, but a clear saves loading the last ones.
    let (Some(render_pipeline), Some(attachment)) = (
        pipeline_cache.get_render_pipeline(pipeline.id),
        target.out_texture_color_attachment(Some(LinearRgba::BLACK)),
    ) else {
        return;
    };
    let window = attachment.view.texture();
    let window = window.create_view(&TextureViewDescriptor {
        format: Some(WINDOW_FORMAT),
        ..default()
    });
    let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("merged_output"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &window,
            ..attachment
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_render_pipeline(render_pipeline);
    pass.set_bind_group(0, &bind_group.bind_group, &[]);
    pass.draw(0..3, 0..1);
}
