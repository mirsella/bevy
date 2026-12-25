//! Shows sprites and UI on the window in one pass.
//!
//! Normally each is composited into the linear main texture, which the upscaling pass then brings
//! to the window: three passes that decode and encode every pixel of the screen. A camera that draws
//! only sprites into an image does the same, which leaves the image in gamma 2.2 like all others.

use crate::{srgb_ui_composite_pass, SrgbUiTexture, TransparentUi, UiCameraView};
use bevy_app::prelude::*;
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer, Handle};
use bevy_camera::{CameraOutputMode, ClearColor, ClearColorConfig, NormalizedRenderTarget};
use bevy_color::{Alpha, Color, ColorToComponents, LinearRgba};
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

const WINDOW_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const IMAGE_FORMAT: TextureFormat = TextureFormat::Bgra8UnormSrgb;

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
    window: CachedRenderPipelineId,
    image: CachedRenderPipelineId,
}

#[derive(Component)]
struct MergedOutputBindGroup {
    /// The pipeline, the sprites and the UI in `bind_group`, and the camera's clear color.
    key: (CachedRenderPipelineId, [TextureViewId; 2], Color),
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
    let pipeline = |format: TextureFormat, shader_defs| {
        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some("merged_output_pipeline".into()),
            layout: vec![layout.clone()],
            vertex: fullscreen_shader.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: shader.clone(),
                shader_defs,
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    ..format.into()
                })],
            }),
            ..default()
        })
    };
    commands.insert_resource(MergedOutputPipeline {
        window: pipeline(WINDOW_FORMAT, vec![]),
        image: pipeline(IMAGE_FORMAT, vec!["IMAGE".into()]),
        layout,
        sampler: device.create_sampler(&SamplerDescriptor::default()),
    });
}

/// Merges a camera's output when only its sprites and UI reach the window, or only sprites an image.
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
    clear_color: Res<ClearColor>,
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
    switched_off: Query<Entity, (With<MergedOutputBindGroup>, Without<SrgbSpriteTexture>)>,
) {
    // The bind group holds textures, which a camera that is switched off doesn't need.
    for entity in &switched_off {
        commands
            .entity(entity)
            .remove::<(MergedOutput, MergedOutputBindGroup)>();
    }
    for (entity, camera, view, target, msaa, sprite_texture, ui_view, last, was_merged) in &cameras
    {
        let clear_color = match camera.clear_color {
            ClearColorConfig::Default => clear_color.0,
            ClearColorConfig::Custom(color) => color,
            ClearColorConfig::None => Color::NONE,
        };
        let textures = (|| {
            let id = match (&camera.target, target.out_texture()?.texture().format()) {
                (Some(NormalizedRenderTarget::Window(_)), WINDOW_FORMAT) => pipeline.window,
                (Some(NormalizedRenderTarget::Image(_)), IMAGE_FORMAT) => pipeline.image,
                _ => return None,
            };
            let writes_all = matches!(camera.output_mode, CameraOutputMode::Write { .. })
                && camera.viewport.is_none()
                && *msaa == Msaa::Off
                && clear_color.is_fully_opaque()
                && pipeline_cache.get_render_pipeline(id).is_some();
            let on_same_target = sorted_cameras
                .0
                .iter()
                .filter(|other| other.target == camera.target);
            if !writes_all || on_same_target.count() > 1 {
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
            let has_ui = !ui.get(&ui_view.retained_view_entity)?.items.is_empty();
            if has_ui != (id == pipeline.window) {
                return None;
            }
            let sprites = if sprites.get(key)?.items.is_empty() {
                &nothing.texture_view
            } else {
                sprite_texture.view()
            };
            Some((id, [sprites, &ui_texture.texture.default_view]))
        })();

        if let Some((pipeline_id, [sprites, ui])) = textures {
            let key = (pipeline_id, [sprites.id(), ui.id()], clear_color);
            if last.is_none_or(|last| last.key != key) {
                let bind_group = device.create_bind_group(
                    "merged_output_bind_group",
                    &pipeline_cache.get_bind_group_layout(&pipeline.layout),
                    &BindGroupEntries::sequential((sprites, ui, &pipeline.sampler)),
                );
                commands
                    .entity(entity)
                    .insert(MergedOutputBindGroup { key, bind_group });
            }
        }
        if textures.is_some() && !was_merged {
            commands.entity(entity).insert(MergedOutput);
        } else if textures.is_none() && was_merged {
            commands
                .entity(entity)
                .remove::<(MergedOutput, MergedOutputBindGroup)>();
        }
    }
}

fn merged_output_pass(
    view: ViewQuery<(&ViewTarget, &MergedOutputBindGroup), With<MergedOutput>>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let (target, output) = view.into_inner();
    let (pipeline, _, clear_color) = output.key;
    let clear_color = match target.out_texture().map(|view| view.texture().format()) {
        // The window's format does not encode what it is given.
        Some(WINDOW_FORMAT) => LinearRgba::from_vec4(clear_color.to_srgba().to_vec4()),
        _ => clear_color.to_linear(),
    };
    let (Some(render_pipeline), Some(attachment)) = (
        pipeline_cache.get_render_pipeline(pipeline),
        target.out_texture_color_attachment(Some(clear_color)),
    ) else {
        return;
    };
    // In the texture's own format: a window's sRGB view would encode the colors a second time.
    let view = attachment.view.texture().create_view(&default());
    let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("merged_output"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &view,
            ..attachment
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_render_pipeline(render_pipeline);
    pass.set_bind_group(0, &output.bind_group, &[]);
    pass.draw(0..3, 0..1);
}
