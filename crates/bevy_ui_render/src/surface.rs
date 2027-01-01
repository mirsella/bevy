//! A node's fill and border form one surface. Paint their layers before applying
//! coverage, so adjacent antialiased regions never leak the backdrop or double opacity.

use crate::{
    clipping::{clip_polygon, rect_is_clipped, rect_without_hole, rounded_inner_rect},
    kept::{KeptBindGroup, UiLayers},
    pipeline::{ui_color_target_state, ui_render_target_format},
    render_pass::TransparentUi,
    stack_z_offsets,
    ui_mesh::{DrawUiMesh, UiMesh},
    RenderUiSystems, UiAntiAlias, UiCameraMap, UiCameraView, UiItemEntities, UiShaderVariants,
    QUAD_VERTEX_POSITIONS,
};
use bevy_app::{App, Plugin};
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer, Handle};
use bevy_camera::visibility::InheritedVisibility;
use bevy_color::{Alpha, LinearRgba};
use bevy_ecs::prelude::*;
use bevy_math::{ops, Affine2, FloatOrd, Rect, Vec2};
use bevy_platform::collections::HashMap;
use bevy_render::{
    render_phase::{
        AddRenderCommand, DrawFunctions, PhaseItem, PhaseItemExtraIndex, SetItemPipeline,
        ViewSortedRenderPhases,
    },
    render_resource::{
        binding_types::{texture_2d, uniform_buffer},
        *,
    },
    renderer::{RenderDevice, RenderQueue},
    sync_world::MainEntity,
    view::{ExtractedView, ViewUniform, ViewUniforms},
    Extract, ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::{load_shader_library, Shader};
use bevy_sprite::BorderRect;
use bevy_ui::{
    BackgroundColor, BackgroundGradient, BorderColor, BorderGradient, CalculatedClip, ComputedNode,
    ComputedStackIndex, ComputedUiRenderTargetInfo, ComputedUiTargetCamera, UiGlobalTransform,
};
use bytemuck::{Pod, Zeroable};
use core::ops::Range;

pub(crate) mod cache;
#[cfg(feature = "gles2")]
pub(crate) mod gles2;
pub(crate) mod gradient;
use gradient::GradientExtractor;

#[cfg(test)]
mod tests;

pub(crate) struct SurfacePlugin;

impl Plugin for SurfacePlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(cache::SurfaceCachePlugin);
        load_shader_library!(app, "paint.wgsl");
        load_shader_library!(app, "gradient.wgsl");
        embedded_asset!(app, "surface.wgsl");
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_resource::<ExtractedSurfaces>()
                .init_gpu_resource::<SurfacePaint>()
                .init_gpu_resource::<UiMesh<SurfaceVertex>>()
                .init_gpu_resource::<SpecializedRenderPipelines<SurfacePipeline>>()
                .init_gpu_resource::<SurfacePipelineVariants>()
                .add_render_command::<TransparentUi, (SetItemPipeline, DrawUiMesh<SurfaceVertex>)>()
                .add_systems(RenderStartup, init_surface_pipeline)
                .add_systems(
                    ExtractSchedule,
                    extract_surfaces.in_set(RenderUiSystems::ExtractBackgrounds),
                )
                .add_systems(
                    Render,
                    (
                        queue_surfaces.in_set(RenderSystems::Queue),
                        prepare_surfaces.in_set(RenderSystems::PrepareBindGroups),
                    ),
                );
        }
    }
}

// Records occupy whole RGBA32Uint texels. Integer fetches preserve float bits and
// work on WebGL2 as well as native/WebGPU, without storage buffers or stop limits.
// Geometry only carries a texel address; paint is uploaded once per node/layer.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GpuSurface {
    size: [f32; 2],
    background_gradients: [u32; 2],
    radius: [f32; 4],
    border: [f32; 4],
    background: [f32; 4],
    border_colors: [[f32; 4]; 4],
    border_gradients: [u32; 2],
    padding: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SurfaceVertex {
    position: [f32; 3],
    point: [f32; 2],
    surface: u32,
}

struct ExtractedSurface {
    shader: SurfaceShader,
    size: Vec2,
    paint: u32,
    paint_range: Range<usize>,
    transform: Affine2,
    clip: Option<CalculatedClip>,
    camera: Entity,
    entity: MainEntity,
    render_entity: Entity,
    z_order: f32,
    hole: Option<Rect>,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
#[repr(usize)]
enum SurfaceShader {
    Full,
    RoundedFill,
    RectFill,
}

impl SurfaceShader {
    // Each shader supports every paint supported by the shaders to its right.
    const ALL: [Self; 3] = [Self::Full, Self::RoundedFill, Self::RectFill];

    fn is_fill(self) -> bool {
        matches!(self, Self::RoundedFill | Self::RectFill)
    }
}

fn surface_shader(data: &GpuSurface) -> SurfaceShader {
    // The full shader clamps the inset radii. Only specialize when that clamp
    // is an identity, so its inner and outer SDFs really are equivalent.
    let max_radius = data.size[0].min(data.size[1]) * 0.5;
    // Gradients are found by extracted layer counts; an address is not a layer.
    if data.background_gradients[1] != 0
        || data.border_gradients[1] != 0
        || data.border != [0.; 4]
        || data.background[3] == 0.
        || data
            .radius
            .iter()
            .any(|r| !r.is_finite() || *r < 0. || *r > max_radius)
    {
        SurfaceShader::Full
    } else if data.radius == [0.; 4] {
        SurfaceShader::RectFill
    } else {
        SurfaceShader::RoundedFill
    }
}

fn select_surface_shader(
    shader: SurfaceShader,
    variants: UiShaderVariants,
    ready: impl Fn(SurfaceShader) -> bool,
) -> SurfaceShader {
    // Batches are promoted to the most general shader they contain, so
    // specialize only once the reference and both fills are compiled.
    if variants.surfaces && shader.is_fill() && SurfaceShader::ALL.into_iter().all(ready) {
        shader
    } else {
        SurfaceShader::Full
    }
}

fn common_surface_pipeline(
    choices: &[CachedRenderPipelineId; 3],
    a: CachedRenderPipelineId,
    b: CachedRenderPipelineId,
) -> CachedRenderPipelineId {
    let rank = |id| {
        choices
            .iter()
            .position(|candidate| *candidate == id)
            .expect("queued surface pipeline belongs to this view")
    };
    choices[rank(a).min(rank(b))]
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct SurfacePipelineKey {
    target_format: TextureFormat,
    anti_alias: bool,
    shader: SurfaceShader,
}

#[derive(Resource, Default)]
struct SurfacePipelineVariants(HashMap<Entity, [CachedRenderPipelineId; 3]>);

#[derive(Resource, Default)]
struct ExtractedSurfaces {
    nodes: Vec<ExtractedSurface>,
    texels: Vec<[u32; 4]>,
}

struct PaintTexture {
    texture: Texture,
    view: TextureView,
}

#[derive(Resource, Default)]
struct SurfacePaint {
    texture: Option<PaintTexture>,
}

fn append_paint<T: Pod>(texels: &mut Vec<[u32; 4]>, records: &[T]) -> u32 {
    let address = texels.len() as u32;
    texels.extend_from_slice(bytemuck::cast_slice(records));
    address
}

impl SurfacePaint {
    fn upload(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        texels: &mut Vec<[u32; 4]>,
    ) -> &TextureView {
        let limit = device.limits().max_texture_dimension_2d;
        let width = 1024.min(limit);
        let rows = texels.len().div_ceil(width as usize) as u32;
        assert!(
            rows <= limit,
            "UI paint data exceeds the device's texture capacity"
        );
        if self
            .texture
            .as_ref()
            .is_none_or(|paint| paint.texture.height() < rows)
        {
            let texture = device.create_texture(&TextureDescriptor {
                label: Some("ui_surface_paint"),
                size: Extent3d {
                    width,
                    height: rows.next_power_of_two().min(limit),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba32Uint,
                usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&TextureViewDescriptor::default());
            self.texture = Some(PaintTexture { texture, view });
        }
        let paint = self.texture.as_ref().unwrap();
        // Only upload used rows; a one-row table need not upload the unused columns.
        let upload_width = width.min(texels.len() as u32);
        texels.resize((upload_width * rows) as usize, [0; 4]);
        queue.write_texture(
            paint.texture.as_image_copy(),
            bytemuck::cast_slice(texels),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(upload_width * 16),
                rows_per_image: None,
            },
            Extent3d {
                width: upload_width,
                height: rows,
                depth_or_array_layers: 1,
            },
        );
        &paint.view
    }
}

// Match the UI's gamma-2.2 working space, once per constant color rather than per pixel.
fn gamma_color(color: LinearRgba) -> [f32; 4] {
    [
        ops::powf(color.red.max(0.), 1. / 2.2),
        ops::powf(color.green.max(0.), 1. / 2.2),
        ops::powf(color.blue.max(0.), 1. / 2.2),
        color.alpha,
    ]
}

fn extract_surfaces(
    mut entities: UiItemEntities,
    mut extracted: ResMut<ExtractedSurfaces>,
    paints: Extract<
        Query<(
            Entity,
            &InheritedVisibility,
            AnyOf<(
                &BackgroundColor,
                &BorderColor,
                &BackgroundGradient,
                &BorderGradient,
            )>,
        )>,
    >,
    nodes: Extract<
        Query<(
            &ComputedNode,
            &ComputedStackIndex,
            &ComputedUiTargetCamera,
            &ComputedUiRenderTargetInfo,
            &UiGlobalTransform,
            Option<&CalculatedClip>,
        )>,
    >,
    cameras: Extract<UiCameraMap>,
    mut gradients: Local<GradientExtractor>,
) {
    let mut cameras = cameras.get_mapper();
    let ExtractedSurfaces {
        nodes: surfaces,
        texels,
    } = &mut *extracted;
    for (entity, visibility, (background, border, background_gradient, border_gradient)) in &paints
    {
        // Most nodes are hidden or have no paint of their own, so the rest is looked up only for those that do.
        if !visibility.get()
            || background.is_none_or(|color| color.0.is_fully_transparent())
                && border.is_none_or(BorderColor::is_fully_transparent)
                && background_gradient.is_none_or(|gradient| gradient.0.is_empty())
                && border_gradient.is_none_or(|gradient| gradient.0.is_empty())
        {
            continue;
        }
        let Ok((node, stack, camera, target, transform, clip)) = nodes.get(entity) else {
            continue;
        };
        if node.is_empty() || rect_is_clipped(clip, transform.into(), node.size()) {
            continue;
        }
        let Some((camera, clip)) =
            cameras.map_uncovered(camera, stack, clip, transform, node.size())
        else {
            continue;
        };
        let background = background.map_or([0.; 4], |c| gamma_color(c.0.to_linear()));
        // Each extraction appends all referenced gradient/stop records before
        // its surface header. Keep their exact bytes for cache invalidation.
        let paint_start = texels.len();
        let background_gradients = gradients.extract(
            background_gradient.map_or(&[], |g| g.0.as_slice()),
            node.size(),
            target,
            texels,
        );
        let (border_colors, border_gradients) = if node.border() == BorderRect::ZERO {
            ([[0.; 4]; 4], [0; 2])
        } else {
            (
                border.map_or([[0.; 4]; 4], |c| {
                    [c.left, c.top, c.right, c.bottom].map(|color| gamma_color(color.to_linear()))
                }),
                gradients.extract(
                    border_gradient.map_or(&[], |g| g.0.as_slice()),
                    node.size(),
                    target,
                    texels,
                ),
            )
        };
        let has_fill = background[3] != 0. || background_gradients[1] != 0;
        let has_border = border_colors.iter().any(|c| c[3] != 0.) || border_gradients[1] != 0;
        if !has_fill && !has_border {
            continue;
        }
        let border = node.border();
        let data = GpuSurface {
            size: node.size().into(),
            radius: node.border_radius().into(),
            border: [
                border.min_inset.x,
                border.min_inset.y,
                border.max_inset.x,
                border.max_inset.y,
            ],
            background,
            border_colors,
            background_gradients,
            border_gradients,
            padding: [0; 2],
        };
        let paint = append_paint(texels, core::slice::from_ref(&data));
        surfaces.push(ExtractedSurface {
            shader: surface_shader(&data),
            size: node.size(),
            paint,
            paint_range: paint_start..texels.len(),
            transform: transform.into(),
            clip,
            camera,
            entity: entity.into(),
            render_entity: entities.next(),
            z_order: stack.0 as f32 + stack_z_offsets::BACKGROUND_COLOR,
            hole: if has_fill {
                None
            } else {
                rounded_inner_rect(node.size(), border, node.border_radius())
            },
        });
    }
}

#[derive(Resource)]
struct SurfacePipeline {
    layout: BindGroupLayoutDescriptor,
    shader: Handle<Shader>,
}

fn init_surface_pipeline(mut commands: Commands, assets: Res<AssetServer>) {
    commands.insert_resource(SurfacePipeline {
        layout: BindGroupLayoutDescriptor::new(
            "ui_surface_layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::VERTEX_FRAGMENT,
                (
                    (
                        0,
                        uniform_buffer::<ViewUniform>(true).visibility(ShaderStages::VERTEX),
                    ),
                    (1, texture_2d(TextureSampleType::Uint)),
                ),
            ),
        ),
        shader: load_embedded_asset!(assets.as_ref(), "surface.wgsl"),
    });
}

impl SpecializedRenderPipeline for SurfacePipeline {
    type Key = SurfacePipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let mut shader_defs = if key.anti_alias {
            vec!["ANTI_ALIAS".into()]
        } else {
            vec![]
        };
        match key.shader {
            SurfaceShader::Full => (),
            SurfaceShader::RectFill => shader_defs.push("SURFACE_RECT_FILL".into()),
            SurfaceShader::RoundedFill => shader_defs.push("SURFACE_ROUNDED_FILL".into()),
        }
        let mut target = ui_color_target_state(key.target_format);
        target.blend = Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        RenderPipelineDescriptor {
            label: Some("ui_surface_pipeline".into()),
            layout: vec![self.layout.clone()],
            vertex: VertexState {
                shader: self.shader.clone(),
                shader_defs: shader_defs.clone(),
                buffers: vec![bevy_mesh::VertexBufferLayout::from_vertex_formats(
                    VertexStepMode::Vertex,
                    vec![
                        VertexFormat::Float32x3,
                        VertexFormat::Float32x2,
                        VertexFormat::Uint32,
                    ],
                )],
                ..Default::default()
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs,
                targets: vec![Some(target)],
                ..Default::default()
            }),
            ..Default::default()
        }
    }
}

fn queue_surfaces(
    extracted: Res<ExtractedSurfaces>,
    pipeline: Res<SurfacePipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<SurfacePipeline>>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    ui_views: Query<
        (
            Entity,
            &UiCameraView,
            Option<&UiAntiAlias>,
            &UiShaderVariants,
        ),
        With<ExtractedView>,
    >,
    views: Query<&ExtractedView>,
    cache: Res<PipelineCache>,
    draw_functions: Res<DrawFunctions<TransparentUi>>,
    mut prepared: ResMut<SurfacePipelineVariants>,
) {
    prepared.0.clear();
    for surface in &extracted.nodes {
        let Ok((entity, camera, antialias, variants)) = ui_views.get(surface.camera) else {
            continue;
        };
        if prepared.0.contains_key(&entity) {
            continue;
        }
        let Ok(view) = views.get(camera.0) else {
            continue;
        };
        let target_format = ui_render_target_format(view.target_format);
        let anti_alias = matches!(antialias, None | Some(UiAntiAlias::On));
        prepared.0.insert(
            entity,
            SurfaceShader::ALL.map(|shader| {
                // Do not compile another pipeline for default cameras.
                let shader = if shader.is_fill() && !variants.surfaces {
                    SurfaceShader::Full
                } else {
                    shader
                };
                pipelines.specialize(
                    &cache,
                    &pipeline,
                    SurfacePipelineKey {
                        target_format,
                        anti_alias,
                        shader,
                    },
                )
            }),
        );
    }
    let draw_function = draw_functions
        .read()
        .id::<(SetItemPipeline, DrawUiMesh<SurfaceVertex>)>();
    for (index, surface) in extracted.nodes.iter().enumerate() {
        let Ok((_, camera, _, variants)) = ui_views.get(surface.camera) else {
            continue;
        };
        let Ok(view) = views.get(camera.0) else {
            continue;
        };
        let Some(phase) = phases.get_mut(&view.retained_view_entity) else {
            continue;
        };
        let choices = prepared.0[&surface.camera];
        let shader = select_surface_shader(surface.shader, *variants, |shader| {
            cache
                .get_render_pipeline(choices[shader as usize])
                .is_some()
        });
        let pipeline = choices[shader as usize];
        phase.add_transient(TransparentUi {
            draw_function,
            pipeline,
            entity: (surface.render_entity, surface.entity),
            sort_key: FloatOrd(surface.z_order),
            index,
            batch_range: 0..0,
            extra_index: PhaseItemExtraIndex::None,
            indexed: true,
        });
    }
}

fn prepare_surfaces(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    cache: Res<PipelineCache>,
    mut mesh: ResMut<UiMesh<SurfaceVertex>>,
    mut paint: ResMut<SurfacePaint>,
    mut extracted: ResMut<ExtractedSurfaces>,
    view_uniforms: Res<ViewUniforms>,
    pipeline: Res<SurfacePipeline>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    prepared: Res<SurfacePipelineVariants>,
    draw_functions: Res<DrawFunctions<TransparentUi>>,
    mut caching: cache::SurfaceCachePreparation,
    layers: Res<UiLayers>,
) {
    let cached_draw_function = draw_functions.read().id::<cache::DrawCachedSurface>();
    let ExtractedSurfaces { nodes, texels } = &mut *extracted;
    caching.begin_frame(nodes);
    if let Some(view_binding) = view_uniforms.uniforms.binding()
        && !nodes.is_empty()
    {
        mesh.vertices.clear();
        mesh.indices.clear();
        let paint_view = paint.upload(&device, &queue, texels);
        mesh.view_bind_group = KeptBindGroup::from(device.create_bind_group(
            "ui_surface_bind_group",
            &cache.get_bind_group_layout(&pipeline.layout),
            &BindGroupEntries::sequential((view_binding, paint_view)),
        ));
        let mut batches = Vec::new();
        for phase in phases.values_mut() {
            let mut first: Option<usize> = None;
            for item_index in 0..phase.items.len() {
                let item = &phase.items[item_index];
                let Some(surface) = nodes
                    .get(item.index)
                    .filter(|n| n.render_entity == item.entity())
                else {
                    continue;
                };
                let start = mesh.indices.len() as u32;
                let vertex_start = mesh.vertices.len();
                for part in rect_without_hole(surface.size, surface.hole) {
                    let corners = QUAD_VERTEX_POSITIONS.map(|p| {
                        let point = part.center() + p * part.size();
                        (surface.transform.transform_point2(point), point)
                    });
                    let vertices = clip_polygon(surface.clip.as_ref(), &corners, Vec2::lerp);
                    mesh.push_triangle_fan(vertices.iter().map(|&(position, point)| {
                        SurfaceVertex {
                            position: position.extend(0.).into(),
                            point: point.into(),
                            surface: surface.paint,
                        }
                    }));
                }
                let isolated = caching.is_enabled(surface.camera)
                    && caching.prepare(
                        &mut commands,
                        &device,
                        &queue,
                        &cache,
                        surface,
                        phase.items[item_index].pipeline,
                        &mesh.vertices.values()[vertex_start..],
                        vertex_start as u32,
                        &mesh.indices.values()[start as usize..],
                        start..mesh.indices.len() as u32,
                        &texels[surface.paint_range.clone()],
                    );
                if isolated {
                    // Only actual cached draws own a separate texture. Warming
                    // and unsupported items keep ordinary reference batching, and
                    // a draw that ignores the `CachedDraw` an earlier frame may
                    // have left on their reused entity.
                    phase.items[item_index].draw_function = cached_draw_function;
                    first = None;
                }
                // Preserve the original draw count: adjacent compatible paints
                // can share the least general shader that supports the batch.
                // Full > RoundedFill > RectFill. A gradient or border in any item
                // promotes the entire batch to Full. Consequently the fill shaders
                // cannot help an uninterrupted mixed paint batch.
                if !isolated
                    && start != mesh.indices.len() as u32
                    && let Some(first_index) = first
                    && phase.items[first_index].batch_range.end == item_index as u32
                {
                    let common = common_surface_pipeline(
                        &prepared.0[&surface.camera],
                        phase.items[first_index].pipeline,
                        phase.items[item_index].pipeline,
                    );
                    phase.items[first_index].pipeline = common;
                    phase.items[item_index].pipeline = common;
                }
                mesh.finish_batch(
                    &mut phase.items,
                    &mut first,
                    item_index,
                    start,
                    &mut batches,
                );
                if isolated {
                    first = None;
                }
            }
        }
        mesh.upload(&layers, &device, &queue);
        commands.try_insert_batch(batches);
    }
    caching.finish_frame();
    nodes.clear();
    texels.clear();
}
