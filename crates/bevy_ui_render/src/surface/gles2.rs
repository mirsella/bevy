//! UI surfaces on OpenGL ES 2.0, which has no integer textures to read all paints from: each
//! surface is a draw of its own that binds its paint as a uniform. Surfaces with a border or a
//! gradient are drawn from [pictures](crate::pictures).

use super::{
    init_surface_pipeline, prepare_surfaces, ExtractedSurface, ExtractedSurfaces, GpuSurface,
    SurfacePipeline, SurfaceShader, SurfaceVertex,
};
use crate::{
    clipping::{clip_polygon, rect_without_hole},
    kept::{AddListableDraw, UiLayers, Uploaded},
    pictures::{
        add_picture_pass, Footprint, Node, NodeUniform, PictureParams, Retained, SetPicture,
    },
    render_pass::TransparentUi,
    ui_mesh::{UiIndexedBatch, UiMesh},
    QUAD_VERTEX_POSITIONS,
};
use bevy_app::{App, Plugin};
use bevy_ecs::{
    prelude::*,
    system::{
        lifetimeless::{Read, SRes},
        SystemParamItem,
    },
};
use bevy_math::{Vec2, Vec4};
use bevy_render::{
    gles2::{on_gles2, replace_shader},
    render_phase::{
        DrawFunctions, PhaseItem, RenderCommand, RenderCommandResult, SetItemPipeline,
        TrackedRenderPass, ViewSortedRenderPhases,
    },
    render_resource::{binding_types::uniform_buffer, *},
    renderer::{RenderContext, RenderDevice, RenderQueue},
    view::{ViewUniform, ViewUniformOffset, ViewUniforms},
    GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_utils::once;
use tracing::error;

/// The most gradient layers and color stops a surface can have, as in `gles2.wgsl`.
const MAX_LAYERS: usize = 4;
const MAX_STOPS: usize = 16;
/// The last color space `gles2.wgsl` knows. The ones after it have a hue.
const OKLAB: u32 = 2;

type DrawSurfaceCommands = (SetItemPipeline, DrawSurface);
type DrawSurfacePicture = (SetItemPipeline, SetPicture<Paint>, DrawSurface);

pub(crate) struct Gles2SurfacePlugin;

impl Plugin for Gles2SurfacePlugin {
    fn build(&self, app: &mut App) {
        replace_shader(
            app,
            "embedded://bevy_ui_render/surface.wgsl",
            include_str!("gles2.wgsl"),
        );
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_gpu_resource::<Paints>()
            .init_gpu_resource::<Retained<Paint>>()
            .add_listable_draw::<DrawSurfaceCommands>()
            .add_listable_draw::<DrawSurfacePicture>()
            .add_systems(
                RenderStartup,
                bind_paints_as_uniforms
                    .after(init_surface_pipeline)
                    .run_if(on_gles2),
            )
            .add_systems(
                Render,
                (prepare_surfaces_with_uniforms, show_surface_pictures)
                    .chain()
                    .in_set(RenderSystems::PrepareBindGroups)
                    .before(prepare_surfaces)
                    .run_if(on_gles2),
            );
        add_picture_pass::<Paint, _>(render_app, draw_surface_pictures);
    }
}

#[derive(Clone, Copy, Default, ShaderType)]
struct Gradient {
    geometry: Vec4,
    /// The kind, the color space, the first stop and the number of stops.
    metadata: Vec4,
}

#[derive(Clone, Copy, Default, ShaderType)]
struct Stop {
    color: Vec4,
    position: Vec4,
}

#[derive(Clone, Default, ShaderType)]
struct Paint {
    /// The size, then the number of gradients of the background and of the border.
    header: Vec4,
    radius: Vec4,
    border: Vec4,
    background: Vec4,
    border_colors: [Vec4; 4],
    gradients: [Gradient; MAX_LAYERS],
    stops: [Stop; MAX_STOPS],
}

impl Paint {
    /// Collects what `surface.wgsl` would read from the paint texture, starting at `address`.
    fn from_texels(texels: &[[u32; 4]], address: u32) -> Self {
        let start = address as usize;
        let end = start + size_of::<GpuSurface>() / size_of::<[u32; 4]>();
        let surface: GpuSurface =
            bytemuck::pod_read_unaligned(bytemuck::cast_slice(&texels[start..end]));
        let mut paint = Self {
            header: Vec4::new(surface.size[0], surface.size[1], 0., 0.),
            radius: Vec4::from_array(surface.radius),
            border: Vec4::from_array(surface.border),
            background: Vec4::from_array(surface.background),
            border_colors: surface.border_colors.map(Vec4::from_array),
            ..Default::default()
        };
        let floats = |address: usize| Vec4::from_array(texels[address].map(f32::from_bits));
        let (mut layers, mut stops) = (0, 0);
        for (side, [first, count]) in [surface.background_gradients, surface.border_gradients]
            .into_iter()
            .enumerate()
        {
            for index in 0..count {
                let address = (first + index * 2) as usize;
                let [kind, space, first_stop, count] = texels[address + 1];
                let end = stops + count as usize;
                if layers == MAX_LAYERS || end > MAX_STOPS || space > OKLAB {
                    once!(error!(
                        "On OpenGL ES 2.0 a UI node can have {MAX_LAYERS} gradients with \
                         {MAX_STOPS} stops in all, without a hue. The others are not drawn."
                    ));
                    continue;
                }
                paint.gradients[layers] = Gradient {
                    geometry: floats(address),
                    metadata: Vec4::new(kind as f32, space as f32, stops as f32, count as f32),
                };
                for (i, stop) in paint.stops[stops..end].iter_mut().enumerate() {
                    let address = first_stop as usize + i * 2;
                    stop.color = floats(address);
                    stop.position = floats(address + 1);
                }
                paint.header[2 + side] += 1.;
                layers += 1;
                stops = end;
            }
        }
        paint
    }

    fn node(&self, surface: &ExtractedSurface, dynamic_offset: u32) -> Option<Node> {
        let mut bytes = encase::UniformBuffer::new(Vec::new());
        bytes.write(self).expect("a vector takes every paint");
        Some(Node {
            entity: surface.render_entity,
            footprint: Footprint::new(surface.transform, surface.size)?,
            // `SurfaceVertex::surface`
            attributes: [0.].into_iter().collect(),
            material: None,
            uniform: Some(NodeUniform {
                bytes: bytes.into_inner(),
                dynamic_offset,
            }),
        })
    }
}

#[derive(Resource, Default)]
struct Paints {
    uniforms: DynamicUniformBuffer<Paint>,
    uploaded: Uploaded,
}

/// Where the paint of a surface starts in [`Paints`].
#[derive(Component)]
struct PaintOffset(u32);

/// Puts the paint where the paint texture is on other devices.
fn bind_paints_as_uniforms(mut pipeline: ResMut<SurfacePipeline>) {
    pipeline.layout = BindGroupLayoutDescriptor::new(
        "gles2_ui_surface_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::VERTEX_FRAGMENT,
            (
                (
                    0,
                    uniform_buffer::<ViewUniform>(true).visibility(ShaderStages::VERTEX),
                ),
                (1, uniform_buffer::<Paint>(true)),
            ),
        ),
    );
}

struct DrawSurface;

impl RenderCommand<TransparentUi> for DrawSurface {
    type Param = SRes<UiMesh<SurfaceVertex>>;
    type ViewQuery = Read<ViewUniformOffset>;
    type ItemQuery = (Read<UiIndexedBatch>, Read<PaintOffset>);

    fn render<'w>(
        _: &TransparentUi,
        view: &'w ViewUniformOffset,
        surface: Option<(&'w UiIndexedBatch, &'w PaintOffset)>,
        mesh: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let mesh = mesh.into_inner();
        let Some((batch, paint)) = surface else {
            return RenderCommandResult::Skip;
        };
        let (Some(bind_group), Some(vertices), Some(indices)) = (
            mesh.view_bind_group.as_ref(),
            mesh.vertices.buffer(),
            mesh.indices.buffer(),
        ) else {
            return RenderCommandResult::Failure("the UI surfaces are not prepared");
        };
        pass.set_bind_group(0, bind_group, &[view.offset, paint.0]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_index_buffer(indices.slice(..), IndexFormat::Uint32);
        pass.draw_indexed(batch.range.clone(), 0, 0..1);
        RenderCommandResult::Success
    }
}

/// Takes the place of [`prepare_surfaces`], which finds no surfaces after this.
fn prepare_surfaces_with_uniforms(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    cache: Res<PipelineCache>,
    pipeline: Res<SurfacePipeline>,
    draw_functions: Res<DrawFunctions<TransparentUi>>,
    mut mesh: ResMut<UiMesh<SurfaceVertex>>,
    mut paints: ResMut<Paints>,
    mut retained: ResMut<Retained<Paint>>,
    mut extracted: ResMut<ExtractedSurfaces>,
    views: Res<ViewUniforms>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    layers: Res<UiLayers>,
) {
    let ExtractedSurfaces { nodes, texels } = &mut *extracted;
    let draw_function = draw_functions.read().id::<DrawSurfaceCommands>();
    mesh.vertices.clear();
    mesh.indices.clear();
    paints.uniforms.clear();
    retained.nodes.resize_with(nodes.len(), || None);
    let mut batches = Vec::new();
    for phase in phases.values_mut() {
        for (index, item) in phase.items.iter_mut().enumerate() {
            let Some(surface) = nodes
                .get(item.index)
                .filter(|node| node.render_entity == item.entity())
            else {
                continue;
            };
            let start = mesh.indices.len() as u32;
            for part in rect_without_hole(surface.size, surface.hole) {
                let corners = QUAD_VERTEX_POSITIONS.map(|p| {
                    let point = part.center() + p * part.size();
                    (surface.transform.transform_point2(point), point)
                });
                let vertices = clip_polygon(surface.clip.as_ref(), &corners, Vec2::lerp);
                mesh.push_triangle_fan(vertices.iter().map(|&(position, point)| SurfaceVertex {
                    position: position.extend(0.).into(),
                    // The uv, from which the shaders of surfaces and of pictures start.
                    point: (point / surface.size + 0.5).into(),
                    surface: 0,
                }));
            }
            let range = start..mesh.indices.len() as u32;
            if !range.is_empty() {
                let paint = Paint::from_texels(texels, surface.paint);
                let offset = paints.uniforms.push(&paint);
                if surface.shader == SurfaceShader::Full {
                    retained.nodes[item.index] = paint.node(surface, offset);
                }
                let draw = (UiIndexedBatch { range }, PaintOffset(offset));
                batches.push((surface.render_entity, draw));
                item.draw_function = draw_function;
                item.batch_range = index as u32..index as u32 + 1;
            }
        }
    }
    nodes.clear();
    texels.clear();
    if batches.is_empty() {
        return;
    }
    mesh.upload(&layers, &device, &queue);
    let Paints { uniforms, uploaded } = &mut *paints;
    if layers.needs_upload(uploaded, uniforms.data()) {
        uniforms.write_buffer(&device, &queue);
    }
    let (Some(view), Some(paint)) = (views.uniforms.binding(), paints.uniforms.binding()) else {
        return;
    };
    mesh.view_bind_group.update(
        &layers,
        [views.uniforms.buffer(), paints.uniforms.buffer()],
        || {
            device.create_bind_group(
                "gles2_ui_surface_bind_group",
                &cache.get_bind_group_layout(&pipeline.layout),
                &BindGroupEntries::sequential((view, paint)),
            )
        },
    );
    commands.try_insert_batch(batches);
}

fn show_surface_pictures(
    mut retained: ResMut<Retained<Paint>>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    pipeline: Res<SurfacePipeline>,
    mut params: PictureParams,
) {
    retained.show::<SurfaceVertex, DrawSurfaceCommands, DrawSurfacePicture>(
        &mut phases,
        &pipeline.layout,
        |_| None,
        &mut params,
    );
}

fn draw_surface_pictures(
    mut retained: ResMut<Retained<Paint>>,
    mesh: Res<UiMesh<SurfaceVertex>>,
    views: Query<&ViewUniformOffset>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut ctx: RenderContext,
) {
    let view = mesh.view_bind_group.as_ref();
    let pictures = &mut retained.pictures;
    pictures.draw(view, &views, &cache, &device, &queue, &mut ctx);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::append_paint;

    #[test]
    fn a_paint_holds_the_gradients_that_fit_and_their_stops() {
        let gradient =
            |space: u32, first_stop: u32, count: u32| [[0; 4], [1, space, first_stop, count]];
        let stop = |red: f32| [[red, 0., 0., 1.], [red * 10., 0., 0., 0.]];
        let mut texels = vec![[u32::MAX; 4]];
        let stops = append_paint(&mut texels, &[stop(1.), stop(2.), stop(3.)]);
        let hue = OKLAB + 1;
        let background = append_paint(
            &mut texels,
            &[gradient(OKLAB, stops, 2), gradient(hue, stops, 2)],
        );
        let border = append_paint(&mut texels, &[gradient(0, stops + 4, 1)]);
        let surface = GpuSurface {
            size: [30., 40.],
            background_gradients: [background, 2],
            border_gradients: [border, 1],
            ..Default::default()
        };
        let address = append_paint(&mut texels, &[surface]);

        let paint = Paint::from_texels(&texels, address);
        assert_eq!(paint.header, Vec4::new(30., 40., 1., 1.));
        let metadata = paint.gradients.map(|gradient| gradient.metadata);
        assert_eq!(metadata[0], Vec4::new(1., OKLAB as f32, 0., 2.));
        assert_eq!(metadata[1], Vec4::new(1., 0., 2., 1.));
        let positions = paint.stops.map(|stop| stop.position.x);
        assert_eq!(positions[..4], [10., 20., 30., 0.]);
    }
}
