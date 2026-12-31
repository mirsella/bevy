//! Pictures of UI nodes: draws a costly node once and then reuses the picture.
//!
//! The normal systems extract, queue and prepare every node. Afterwards a node that has a picture
//! gets the draw function and the pipeline that show it, and keeps the vertices it already has.

pub(crate) mod materials;

use crate::{pipeline::ui_render_target_format, ui_pass, TransparentUi};
use bevy_app::prelude::*;
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer, Handle, UntypedAssetId};
use bevy_color::LinearRgba;
use bevy_core_pipeline::schedule::{Core2d, Core2dSystems, Core3d, Core3dSystems};
use bevy_ecs::{
    entity::EntityHashMap,
    prelude::*,
    system::{lifetimeless::SRes, ScheduleSystem, SystemParam, SystemParamItem},
};
use bevy_math::{Affine2, Mat2, Rect, UVec2, Vec2, Vec4, Vec4Swizzles};
use bevy_mesh::VertexBufferLayout;
use bevy_platform::collections::HashMap;
use bevy_render::{
    error_handler::DrawnFramesLost,
    render_phase::*,
    render_resource::{
        binding_types::{sampler, texture_2d, uniform_buffer},
        *,
    },
    renderer::{RenderContext, RenderDevice, RenderQueue},
    view::{ExtractedView, ViewUniformOffset},
    GpuResourceAppExt, RenderApp, RenderStartup,
};
#[cfg(feature = "gles2")]
use bevy_render::{gles2::is_gles2, renderer::RenderAdapter};
use bevy_shader::Shader;
use core::{iter, marker::PhantomData};
use smallvec::SmallVec;
use tracing::error;

/// When nodes get their pictures.
#[derive(Clone, Copy)]
struct Pace {
    /// Frames with the same look before a node gets one, so that animated nodes do not pay for one
    /// they never reuse. Other looks may lie between them, or no node at all, as long as
    /// [`Entry`] outlives that.
    stable_frames: u32,
    /// New pictures per frame and kind. Each is a render pass of its own.
    new_per_frame: usize,
    /// Limit for all pictures. A node without one is shaded in every frame.
    max_bytes: usize,
}

/// As for [`UiCachedSurfaces`](crate::UiCachedSurfaces): opening a screen must not cost a pass per
/// node in a single frame.
const PACE: Pace = Pace {
    stable_frames: 8,
    new_per_frame: 4,
    max_bytes: 15 * 1024 * 1024,
};
/// The phones with OpenGL ES 2.0 draw few frames per second and are slow to shade a node, so
/// waiting costs them more than the passes.
#[cfg(feature = "gles2")]
const GLES2_PACE: Pace = Pace {
    stable_frames: 2,
    new_per_frame: usize::MAX,
    max_bytes: 64 * 1024 * 1024,
};
/// Frames a picture outlives its last draw at most, so going back and forth between two screens
/// does not draw it again. It outlives it no longer than it was used, so that a node which keeps
/// changing leaves no pictures behind.
const KEEP_FRAMES: u32 = 120;

pub(crate) struct PicturesPlugin;

impl Plugin for PicturesPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "picture.wgsl");
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_gpu_resource::<SpecializedRenderPipelines<PicturePipeline>>()
            .init_gpu_resource::<PictureBytes>()
            .add_systems(RenderStartup, init_picture_pipeline);
    }
}

/// Adds the pass that draws the pictures of the kind `T`.
pub(crate) fn add_picture_pass<T: 'static, Marker>(
    render_app: &mut SubApp,
    pass: impl IntoScheduleConfigs<ScheduleSystem, Marker> + Copy,
) {
    render_app.world_mut().add_observer(forget_pictures::<T>);
    render_app
        .add_systems(
            Core2d,
            pass.after(Core2dSystems::PostProcess).before(ui_pass),
        )
        .add_systems(
            Core3d,
            pass.after(Core3dSystems::PostProcess).before(ui_pass),
        );
}

/// The lost frames may have been the ones to draw them, and they would stay empty.
fn forget_pictures<T: 'static>(
    _: On<DrawnFramesLost>,
    If(mut retained): If<ResMut<Retained<T>>>,
    If(mut total): If<ResMut<PictureBytes>>,
) {
    total.0 -= retained.pictures.bytes;
    retained.pictures = Pictures::default();
}

/// The memory of all pictures, of every kind.
#[derive(Resource, Default)]
struct PictureBytes(usize);

#[derive(Resource)]
struct PicturePipeline {
    layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    shader: Handle<Shader>,
    pace: Pace,
}

fn init_picture_pipeline(
    mut commands: Commands,
    assets: Res<AssetServer>,
    device: Res<RenderDevice>,
    #[cfg(feature = "gles2")] adapter: Res<RenderAdapter>,
) {
    let pace = PACE;
    #[cfg(feature = "gles2")]
    let pace = if is_gles2(&adapter) { GLES2_PACE } else { pace };
    commands.insert_resource(PicturePipeline {
        pace,
        layout: BindGroupLayoutDescriptor::new(
            "ui_picture_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                    uniform_buffer::<Vec4>(false).visibility(ShaderStages::VERTEX),
                ),
            ),
        ),
        sampler: device.create_sampler(&SamplerDescriptor {
            label: Some("ui_picture_sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        }),
        shader: load_embedded_asset!(assets.as_ref(), "picture.wgsl"),
    });
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PicturePipelineKey {
    format: TextureFormat,
    view_layout: BindGroupLayoutDescriptor,
    vertex_stride: u64,
}

impl SpecializedRenderPipeline for PicturePipeline {
    type Key = PicturePipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        RenderPipelineDescriptor {
            label: Some("ui_picture_pipeline".into()),
            layout: vec![key.view_layout, self.layout.clone()],
            vertex: VertexState {
                shader: self.shader.clone(),
                buffers: vec![VertexBufferLayout {
                    array_stride: key.vertex_stride,
                    ..VertexBufferLayout::from_vertex_formats(
                        VertexStepMode::Vertex,
                        [VertexFormat::Float32x3, VertexFormat::Float32x2],
                    )
                }],
                ..Default::default()
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                targets: vec![Some(ColorTargetState {
                    format: key.format,
                    blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                ..Default::default()
            }),
            ..Default::default()
        }
    }
}

/// The pixels a node covers. A picture keeps the node's place within its first pixel, so nodes
/// between pixels look the same from their picture.
#[derive(Clone, Copy)]
pub(crate) struct Footprint {
    /// From the picture's top-left corner to the node's. Negative if the picture holds only a part.
    offset: Vec2,
    node: Vec2,
    picture: UVec2,
}

impl Footprint {
    /// Fractions of a pixel told apart. Rounding errors must not ask for a new picture.
    const STEPS: f32 = 256.;

    /// `None` for scaled and rotated nodes, whose pixels do not line up with a picture's.
    pub(crate) fn new(transform: Affine2, node: Vec2) -> Option<Self> {
        if transform.matrix2 != Mat2::IDENTITY {
            return None;
        }
        let min = ((transform.translation - 0.5 * node) * Self::STEPS).round() / Self::STEPS;
        let offset = min - min.floor();
        Some(Self {
            offset,
            node,
            picture: (offset + node).ceil().as_uvec2(),
        })
    }

    /// For pictures that are drawn filtered: under any transform and between any pixels. One
    /// picture of a `part` of the node, from its top-left corner, then serves it wherever it goes.
    #[cfg_attr(
        not(feature = "gles2"),
        expect(dead_code, reason = "only OpenGL ES 2.0 needs it")
    )]
    pub(crate) fn filtered(node: Vec2, part: Rect) -> Self {
        let [min, max] = [part.min, part.max].map(|at| (at * Self::STEPS).round() / Self::STEPS);
        let min = min.floor();
        Self {
            offset: Vec2::ZERO - min,
            node,
            picture: (max - min).ceil().as_uvec2(),
        }
    }

    /// The scale and the offset from the node's uv to the picture's.
    fn place(&self) -> Vec4 {
        let picture = self.picture.as_vec2();
        let (scale, offset) = (self.node / picture, self.offset / picture);
        Vec4::new(scale.x, scale.y, offset.x, offset.y)
    }
}

/// What follows the position and the uv in each vertex of a node.
pub(crate) type Attributes = SmallVec<[f32; 13]>;

/// A node that may have a picture.
pub(crate) struct Node {
    pub(crate) entity: Entity,
    pub(crate) footprint: Footprint,
    pub(crate) attributes: Attributes,
    pub(crate) material: Option<UntypedAssetId>,
    pub(crate) uniform: Option<NodeUniform>,
}

/// A uniform of the node's own, beside the view's.
#[derive(Clone)]
pub(crate) struct NodeUniform {
    pub(crate) bytes: Vec<u8>,
    pub(crate) dynamic_offset: u32,
}

/// Everything a picture's content depends on. A changed material is prepared again and gets a new
/// bind group, and a changed shader gets a new pipeline.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    pipeline: RenderPipelineId,
    material: Option<BindGroupId>,
    uniform: Option<Vec<u8>>,
    footprint: [u32; 4],
    picture: UVec2,
    attributes: SmallVec<[u32; 13]>,
}

struct Entry {
    /// How many frames used it.
    frames: u32,
    last_frame: u32,
    bytes: usize,
    picture: Option<BindGroup>,
    texture: Option<Texture>,
}

/// A picture that this frame's nodes already use, still to be drawn before the UI pass.
struct PendingPicture {
    key: Key,
    pipeline: CachedRenderPipelineId,
    view: Entity,
    material: Option<BindGroup>,
    uniform_offset: Option<u32>,
    target: TextureView,
}

/// The nodes and the pictures of one kind `T`: of box shadows or of a material.
#[derive(Resource)]
pub(crate) struct Retained<T> {
    /// In the order of the extracted nodes, which is what a phase item's index counts.
    pub(crate) nodes: Vec<Option<Node>>,
    pub(crate) pictures: Pictures,
    marker: PhantomData<fn() -> T>,
}

impl<T> Default for Retained<T> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            pictures: Pictures::default(),
            marker: PhantomData,
        }
    }
}

pub(crate) struct Pictures {
    entries: HashMap<Key, Entry>,
    pending: Vec<PendingPicture>,
    /// This frame's pictures by the render entity that draws them. Not a component, because the
    /// entities are reused and would keep pictures in memory long after their last draw.
    drawn: EntityHashMap<BindGroup>,
    /// The quads of `pending`.
    vertices: RawBufferVec<f32>,
    /// The part of [`PictureBytes`] that is this kind's.
    bytes: usize,
    frame: u32,
}

impl Default for Pictures {
    fn default() -> Self {
        Self {
            entries: HashMap::default(),
            pending: Vec::new(),
            drawn: EntityHashMap::default(),
            vertices: RawBufferVec::new(BufferUsages::VERTEX),
            bytes: 0,
            frame: 0,
        }
    }
}

#[derive(SystemParam)]
pub(crate) struct PictureParams<'w, 's> {
    device: Res<'w, RenderDevice>,
    cache: Res<'w, PipelineCache>,
    pipeline: Res<'w, PicturePipeline>,
    pipelines: ResMut<'w, SpecializedRenderPipelines<PicturePipeline>>,
    draw_functions: Res<'w, DrawFunctions<TransparentUi>>,
    total: ResMut<'w, PictureBytes>,
    views: Query<'w, 's, (Entity, &'static ExtractedView)>,
}

impl<T> Retained<T> {
    /// Lets every node that has a picture draw it instead of `Reference`.
    pub(crate) fn show<Vertex, Reference: 'static, Picture: 'static>(
        &mut self,
        phases: &mut ViewSortedRenderPhases<TransparentUi>,
        view_layout: &BindGroupLayoutDescriptor,
        material: impl Fn(UntypedAssetId) -> Option<BindGroup>,
        params: &mut PictureParams,
    ) {
        self.pictures.begin_frame(&mut params.total.0);
        if self.nodes.is_empty() {
            return;
        }
        let mut total = params.total.0;
        let (reference, picture) = {
            let functions = params.draw_functions.read();
            (functions.id::<Reference>(), functions.id::<Picture>())
        };
        for (view_entity, view) in &params.views {
            let Some(phase) = phases.get_mut(&view.retained_view_entity) else {
                continue;
            };
            let key = PicturePipelineKey {
                format: ui_render_target_format(view.target_format),
                view_layout: view_layout.clone(),
                vertex_stride: size_of::<Vertex>() as u64,
            };
            let pipeline = params
                .pipelines
                .specialize(&params.cache, &params.pipeline, key);
            if params.cache.get_render_pipeline(pipeline).is_none() {
                continue;
            }
            for item in phase.items.iter_mut() {
                // A draw of several nodes stays as it is, because they seldom share a picture.
                if item.draw_function != reference || item.batch_range.len() != 1 {
                    continue;
                }
                let Some(Some(node)) = self.nodes.get(item.index) else {
                    continue;
                };
                if node.entity != item.entity() {
                    continue;
                }
                let bind_group = node.material.and_then(&material);
                if node.material.is_some() && bind_group.is_none() {
                    continue;
                }
                let view = (view_entity, view);
                if self
                    .pictures
                    .prepare(node, item.pipeline, bind_group, view, params, &mut total)
                {
                    item.draw_function = picture;
                    item.pipeline = pipeline;
                }
            }
        }
        self.nodes.clear();
        params.total.0 = total;
    }
}

impl Pictures {
    fn begin_frame(&mut self, total: &mut usize) {
        self.drawn.clear();
        // Last frame drew no UI after asking for these.
        for pending in self.pending.drain(..) {
            if let Some(entry) = self.entries.get_mut(&pending.key) {
                entry.frames = 0;
            }
        }
        self.vertices.clear();
        self.frame = self.frame.wrapping_add(1);
        let frame = self.frame;
        self.entries.retain(|_, entry| {
            let keep = frame.wrapping_sub(entry.last_frame) <= entry.frames.min(KEEP_FRAMES);
            // Browsers keep the memory of a dropped texture until they collect garbage. The last
            // frame that used this one is submitted.
            if !keep && let Some(texture) = &entry.texture {
                texture.destroy();
            }
            keep
        });
        let bytes = self.entries.values().map(|entry| entry.bytes).sum();
        *total -= self.bytes - bytes;
        self.bytes = bytes;
    }

    /// Whether `node`, which is queued with the pipeline `reference`, has a picture to show.
    fn prepare(
        &mut self,
        node: &Node,
        reference: CachedRenderPipelineId,
        material: Option<BindGroup>,
        (view_entity, view): (Entity, &ExtractedView),
        params: &PictureParams,
        total: &mut usize,
    ) -> bool {
        let (device, cache) = (&params.device, &params.cache);
        let footprint = node.footprint;
        let size = footprint.picture;
        // Between pixels, what fills the view takes one more each way.
        let most = view.viewport.zw() + 1;
        if size.min_element() == 0
            || size.element_product() > most.element_product()
            || size.max_element() > device.limits().max_texture_dimension_2d
        {
            return false;
        }

        let Some(pipeline) = cache.get_render_pipeline(reference) else {
            return false;
        };
        let [offset, extent] = [footprint.offset, footprint.node];
        let key = Key {
            pipeline: pipeline.id(),
            material: material.as_ref().map(BindGroup::id),
            uniform: node.uniform.as_ref().map(|uniform| uniform.bytes.clone()),
            footprint: [offset.x, offset.y, extent.x, extent.y].map(f32::to_bits),
            picture: size,
            attributes: node
                .attributes
                .iter()
                .map(|value| value.to_bits())
                .collect(),
        };
        let entry = self.entries.entry(key.clone()).or_insert(Entry {
            frames: 0,
            last_frame: self.frame.wrapping_sub(1),
            bytes: 0,
            picture: None,
            texture: None,
        });
        if entry.last_frame != self.frame {
            entry.last_frame = self.frame;
            entry.frames += 1;
        }
        if let Some(picture) = &entry.picture {
            self.drawn.insert(node.entity, picture.clone());
            return true;
        }

        let format = ui_render_target_format(view.target_format);
        let texel = format
            .block_copy_size(None)
            .expect("UI targets are uncompressed color") as usize;
        let bytes = size.element_product() as usize * texel;
        let pace = params.pipeline.pace;
        if entry.frames < pace.stable_frames
            || self.pending.len() >= pace.new_per_frame
            || *total + bytes > pace.max_bytes
        {
            return false;
        }
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("ui_picture"),
            size: Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let target = texture.create_view(&TextureViewDescriptor::default());
        let place = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("ui_picture_place"),
            contents: bytemuck::bytes_of(&footprint.place().to_array()),
            usage: BufferUsages::UNIFORM,
        });
        let picture = device.create_bind_group(
            "ui_picture",
            &cache.get_bind_group_layout(&params.pipeline.layout),
            &BindGroupEntries::sequential((
                &target,
                &params.pipeline.sampler,
                place.as_entire_binding(),
            )),
        );
        self.bytes += bytes;
        *total += bytes;
        entry.bytes = bytes;
        entry.picture = Some(picture.clone());
        entry.texture = Some(texture);
        self.drawn.insert(node.entity, picture);
        self.vertices.extend(picture_quad(view, node));
        self.pending.push(PendingPicture {
            key,
            pipeline: reference,
            view: view_entity,
            material,
            uniform_offset: node.uniform.as_ref().map(|uniform| uniform.dynamic_offset),
            target,
        });
        true
    }

    /// Draws the pictures this frame's UI needs. They blend over a cleared target, which leaves
    /// premultiplied color.
    pub(crate) fn draw(
        &mut self,
        view_bind_group: Option<&BindGroup>,
        views: &Query<&ViewUniformOffset>,
        cache: &PipelineCache,
        device: &RenderDevice,
        queue: &RenderQueue,
        ctx: &mut RenderContext,
    ) {
        if self.pending.is_empty() {
            return;
        }
        self.vertices.write_buffer(device, queue);
        let (Some(view_bind_group), Some(vertices)) = (view_bind_group, self.vertices.buffer())
        else {
            return;
        };
        for (first_vertex, pending) in (0..).step_by(6).zip(self.pending.drain(..)) {
            let (Ok(view), Some(pipeline)) = (
                views.get(pending.view),
                cache.get_render_pipeline(pending.pipeline),
            ) else {
                error!("A UI picture lost its view or pipeline before it was drawn");
                self.entries.remove(&pending.key);
                continue;
            };
            let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("ui_picture"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &pending.target,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(LinearRgba::NONE.into()),
                        store: StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_render_pipeline(pipeline);
            let offsets: SmallVec<[u32; 2]> = iter::once(view.offset)
                .chain(pending.uniform_offset)
                .collect();
            pass.set_bind_group(0, view_bind_group, &offsets);
            if let Some(material) = &pending.material {
                pass.set_bind_group(1, material, &[]);
            }
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.draw(first_vertex..first_vertex + 6, 0..1);
        }
    }
}

/// The vertices of `node` in its picture, under the projection of `view`.
fn picture_quad(view: &ExtractedView, node: &Node) -> Vec<f32> {
    let world_from_clip = view
        .clip_from_world
        .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse())
        .inverse();
    let place = node.footprint.place();
    let mut quad = Vec::with_capacity(6 * (5 + node.attributes.len()));
    for uv in [
        Vec2::ZERO,
        Vec2::X,
        Vec2::ONE,
        Vec2::ZERO,
        Vec2::ONE,
        Vec2::Y,
    ] {
        let at = uv * place.xy() + place.zw();
        let clip = Vec2::new(2. * at.x - 1., 1. - 2. * at.y);
        // UI projections are orthographic, so any depth gives the same position.
        let world = world_from_clip.project_point3(clip.extend(0.5));
        quad.extend([world.x, world.y, 1., uv.x, uv.y]);
        quad.extend_from_slice(&node.attributes);
    }
    quad
}

/// Binds the picture a node draws.
pub(crate) struct SetPicture<T>(PhantomData<T>);

impl<P: PhaseItem, T: 'static> RenderCommand<P> for SetPicture<T> {
    type Param = SRes<Retained<T>>;
    type ViewQuery = ();
    type ItemQuery = ();

    fn render<'w>(
        item: &P,
        _view: (),
        _entity: Option<()>,
        retained: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(picture) = retained.into_inner().pictures.drawn.get(&item.entity()) else {
            return RenderCommandResult::Failure("UI node without its picture");
        };
        pass.set_bind_group(1, picture, &[]);
        RenderCommandResult::Success
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        prelude::{MaterialNode, UiMaterial, UiMaterialPlugin},
        test_app::{assert_draws_again_after_a_resume, show, test_app},
        RetainedUiMaterialPlugin,
    };
    use bevy_asset::{Asset, Assets};
    use bevy_reflect::TypePath;
    use bevy_ui::{px, Node};

    #[derive(Asset, AsBindGroup, TypePath, Clone)]
    struct Panel {}

    impl UiMaterial for Panel {}

    #[test]
    fn pictures_are_drawn_again_after_a_resume() {
        let mut app = test_app();
        app.add_plugins((
            UiMaterialPlugin::<Panel>::default(),
            RetainedUiMaterialPlugin::<Panel>(|_| true),
        ));
        let panel = app
            .world_mut()
            .resource_mut::<Assets<Panel>>()
            .add(Panel {});
        let node = Node {
            width: px(20),
            height: px(20),
            ..Default::default()
        };
        show(&mut app, (MaterialNode(panel), node));
        assert_draws_again_after_a_resume(&mut app, |world| {
            let mut entries = world
                .resource::<Retained<Panel>>()
                .pictures
                .entries
                .values();
            entries.any(|entry| entry.picture.is_some() && entry.frames == PACE.stable_frames)
        });
    }

    #[test]
    fn nodes_between_pixels_read_whole_texels() {
        let (min, node) = (Vec2::new(10.75, 3.25), Vec2::new(20.5, 7.));
        let footprint = Footprint::new(Affine2::from_translation(min + 0.5 * node), node).unwrap();
        assert_eq!(footprint.picture, UVec2::new(22, 8));

        let place = footprint.place();
        for pixel in [Vec2::new(11.5, 3.5), Vec2::new(30.5, 9.5)] {
            let uv = (pixel - min) / node * place.xy() + place.zw();
            let texel = uv * footprint.picture.as_vec2();
            assert!(texel.distance(pixel - min.floor()) < 1e-3);
        }
    }

    #[test]
    fn a_picture_of_a_part_reads_its_own_texels() {
        let node = Vec2::new(160., 220.);
        let part = Rect::new(30.25, 10., 130.25, 38.);
        let footprint = Footprint::filtered(node, part);
        assert_eq!(footprint.picture, UVec2::new(101, 28));

        let place = footprint.place();
        for at in [part.min, part.center(), part.max] {
            let uv = at / node * place.xy() + place.zw();
            let texel = uv * footprint.picture.as_vec2();
            assert!(texel.distance(at - Vec2::new(30., 10.)) < 1e-3);
        }
    }

    #[test]
    fn scaled_and_turned_nodes_have_no_picture() {
        for transform in [
            Affine2::from_scale(Vec2::splat(1.1)),
            Affine2::from_angle(0.1),
        ] {
            assert!(Footprint::new(transform, Vec2::ONE).is_none());
        }
    }
}
