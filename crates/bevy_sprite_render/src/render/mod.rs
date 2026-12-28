#[cfg(feature = "gles2")]
pub(crate) mod gles2;

use core::ops::Range;

use crate::ComputedTextureSlices;
use bevy_asset::{load_embedded_asset, AssetEvent, AssetId, AssetServer, Assets, Handle};
use bevy_camera::{
    visibility::ViewVisibility, Camera, Camera2d, CameraOutputMode, NormalizedRenderTarget,
};
use bevy_color::{ColorToComponents, LinearRgba};
use bevy_core_pipeline::retained_image_view::RetainedImageViews;
use bevy_core_pipeline::{
    tonemapping::{
        get_lut_bind_group_layout_entries, get_lut_bindings, Tonemapping, TonemappingLuts,
    },
    FullscreenShader,
};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{
    prelude::*,
    query::ROQueryItem,
    system::{lifetimeless::*, SystemParamItem},
};
use bevy_image::{AtlasRegion, Image, TextureAtlasLayout};
use bevy_math::{Affine3A, FloatOrd, Quat, Rect, Vec2, Vec4};
use bevy_mesh::VertexBufferLayout;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    camera::ExtractedCamera,
    view::{RenderVisibleEntities, RetainedViewEntity},
};
use bevy_render::{
    render_asset::RenderAssets,
    render_phase::{
        CachedRenderPipelinePhaseItem, DrawFunctionId, DrawFunctions, PhaseItem,
        PhaseItemExtraIndex, RenderCommand, RenderCommandResult, SetItemPipeline, SortedPhaseItem,
        TrackedRenderPass, ViewSortedRenderPhases,
    },
    render_resource::{
        binding_types::{sampler, texture_2d, uniform_buffer},
        *,
    },
    renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
    sync_world::{MainEntity, RenderEntity},
    texture::{CachedTexture, FallbackImage, GpuImage, TextureCache},
    view::{
        texture_format_from_code, texture_format_to_code, ExtractedView, Msaa, ViewTarget,
        ViewTargetAttachments, ViewUniform, ViewUniformOffset, ViewUniforms,
    },
    Extract,
};
use bevy_shader::{Shader, ShaderDefVal};
use bevy_sprite::{Anchor, DirectImage, Sprite, SpriteScalingMode};
use bevy_transform::components::GlobalTransform;
use bevy_utils::{default, once};
use bytemuck::{Pod, Zeroable};
use fixedbitset::FixedBitSet;

#[derive(Resource)]
pub struct SpritePipeline {
    view_layout: BindGroupLayoutDescriptor,
    material_layout: BindGroupLayoutDescriptor,
    shader: Handle<Shader>,
}

pub fn init_sprite_pipeline(mut commands: Commands, asset_server: Res<AssetServer>) {
    let tonemapping_lut_entries = get_lut_bind_group_layout_entries();
    let view_layout = BindGroupLayoutDescriptor::new(
        "sprite_view_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX_FRAGMENT,
            (
                uniform_buffer::<ViewUniform>(true),
                tonemapping_lut_entries[0].visibility(ShaderStages::FRAGMENT),
                tonemapping_lut_entries[1].visibility(ShaderStages::FRAGMENT),
            ),
        ),
    );

    let material_layout = BindGroupLayoutDescriptor::new(
        "sprite_material_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );

    commands.insert_resource(SpritePipeline {
        view_layout,
        material_layout,
        shader: load_embedded_asset!(asset_server.as_ref(), "sprite.wgsl"),
    });
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    #[repr(transparent)]
    // NOTE: Apparently quadro drivers support up to 64x MSAA.
    // MSAA uses the highest 3 bits for the MSAA log2(sample count) to support up to 128x MSAA.
    pub struct SpritePipelineKey: u32 {
        const NONE                              = 0;
        const TONEMAP_IN_SHADER                 = 1 << 0;
        const DEBAND_DITHER                     = 1 << 1;
        const SRGB_COMPOSITING                  = 1 << 2;
        const OKLAB_COMPOSITING                 = 1 << 3;
        const COLOR_TARGET_FORMAT_RESERVED_BITS = Self::COLOR_TARGET_FORMAT_MASK_BITS << Self::COLOR_TARGET_FORMAT_SHIFT_BITS;
        const MSAA_RESERVED_BITS                = Self::MSAA_MASK_BITS << Self::MSAA_SHIFT_BITS;
        const TONEMAP_METHOD_RESERVED_BITS      = Self::TONEMAP_METHOD_MASK_BITS << Self::TONEMAP_METHOD_SHIFT_BITS;
        const TONEMAP_METHOD_NONE               = 0 << Self::TONEMAP_METHOD_SHIFT_BITS;
        const TONEMAP_METHOD_REINHARD           = 1 << Self::TONEMAP_METHOD_SHIFT_BITS;
        const TONEMAP_METHOD_REINHARD_LUMINANCE = 2 << Self::TONEMAP_METHOD_SHIFT_BITS;
        const TONEMAP_METHOD_ACES_FITTED        = 3 << Self::TONEMAP_METHOD_SHIFT_BITS;
        const TONEMAP_METHOD_AGX                = 4 << Self::TONEMAP_METHOD_SHIFT_BITS;
        const TONEMAP_METHOD_SOMEWHAT_BORING_DISPLAY_TRANSFORM = 5 << Self::TONEMAP_METHOD_SHIFT_BITS;
        const TONEMAP_METHOD_TONY_MC_MAPFACE    = 6 << Self::TONEMAP_METHOD_SHIFT_BITS;
        const TONEMAP_METHOD_BLENDER_FILMIC     = 7 << Self::TONEMAP_METHOD_SHIFT_BITS;
        const TONEMAP_METHOD_PBR_NEUTRAL        = 8 << Self::TONEMAP_METHOD_SHIFT_BITS;

    }
}

impl SpritePipelineKey {
    const COLOR_TARGET_FORMAT_MASK_BITS: u32 = bevy_render::view::COLOR_TARGET_FORMAT_MASK_BITS;
    const COLOR_TARGET_FORMAT_SHIFT_BITS: u32 = 4;
    const MSAA_MASK_BITS: u32 = 0b111;
    const MSAA_SHIFT_BITS: u32 = 32 - Self::MSAA_MASK_BITS.count_ones();
    const TONEMAP_METHOD_MASK_BITS: u32 = 0b1111;
    const TONEMAP_METHOD_SHIFT_BITS: u32 =
        Self::MSAA_SHIFT_BITS - Self::TONEMAP_METHOD_MASK_BITS.count_ones();

    #[inline]
    pub const fn from_msaa_samples(msaa_samples: u32) -> Self {
        let msaa_bits =
            (msaa_samples.trailing_zeros() & Self::MSAA_MASK_BITS) << Self::MSAA_SHIFT_BITS;
        Self::from_bits_retain(msaa_bits)
    }

    #[inline]
    pub const fn msaa_samples(&self) -> u32 {
        1 << ((self.bits() >> Self::MSAA_SHIFT_BITS) & Self::MSAA_MASK_BITS)
    }

    /// Create a pipeline key from the view's color target format.
    #[inline]
    pub fn from_target_format(format: TextureFormat) -> Self {
        let code = texture_format_to_code(format)
            .expect("Texture format is not supported by the pipeline") as u32;
        Self::from_bits_retain(
            (code & Self::COLOR_TARGET_FORMAT_MASK_BITS) << Self::COLOR_TARGET_FORMAT_SHIFT_BITS,
        )
    }

    /// Color target format of the main pass for this pipeline key.
    #[inline]
    pub fn target_format(&self) -> TextureFormat {
        let code = ((self.bits() >> Self::COLOR_TARGET_FORMAT_SHIFT_BITS)
            & Self::COLOR_TARGET_FORMAT_MASK_BITS) as u8;
        texture_format_from_code(code)
            .expect("Unknown bits in `COLOR_TARGET_FORMAT_MASK_BITS` of the pipeline key")
    }
}

impl SpecializedRenderPipeline for SpritePipeline {
    type Key = SpritePipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let mut shader_defs = Vec::new();
        if key.contains(SpritePipelineKey::TONEMAP_IN_SHADER) {
            shader_defs.push("TONEMAP_IN_SHADER".into());
            shader_defs.push(ShaderDefVal::UInt(
                "TONEMAPPING_LUT_TEXTURE_BINDING_INDEX".into(),
                1,
            ));
            shader_defs.push(ShaderDefVal::UInt(
                "TONEMAPPING_LUT_SAMPLER_BINDING_INDEX".into(),
                2,
            ));

            let method = key.intersection(SpritePipelineKey::TONEMAP_METHOD_RESERVED_BITS);

            if method == SpritePipelineKey::TONEMAP_METHOD_NONE {
                shader_defs.push("TONEMAP_METHOD_NONE".into());
            } else if method == SpritePipelineKey::TONEMAP_METHOD_REINHARD {
                shader_defs.push("TONEMAP_METHOD_REINHARD".into());
            } else if method == SpritePipelineKey::TONEMAP_METHOD_REINHARD_LUMINANCE {
                shader_defs.push("TONEMAP_METHOD_REINHARD_LUMINANCE".into());
            } else if method == SpritePipelineKey::TONEMAP_METHOD_ACES_FITTED {
                shader_defs.push("TONEMAP_METHOD_ACES_FITTED".into());
            } else if method == SpritePipelineKey::TONEMAP_METHOD_AGX {
                shader_defs.push("TONEMAP_METHOD_AGX".into());
            } else if method == SpritePipelineKey::TONEMAP_METHOD_SOMEWHAT_BORING_DISPLAY_TRANSFORM
            {
                shader_defs.push("TONEMAP_METHOD_SOMEWHAT_BORING_DISPLAY_TRANSFORM".into());
            } else if method == SpritePipelineKey::TONEMAP_METHOD_BLENDER_FILMIC {
                shader_defs.push("TONEMAP_METHOD_BLENDER_FILMIC".into());
            } else if method == SpritePipelineKey::TONEMAP_METHOD_TONY_MC_MAPFACE {
                shader_defs.push("TONEMAP_METHOD_TONY_MC_MAPFACE".into());
            } else if method == SpritePipelineKey::TONEMAP_METHOD_PBR_NEUTRAL {
                shader_defs.push("TONEMAP_METHOD_PBR_NEUTRAL".into());
            }

            // Debanding is tied to tonemapping in the shader, cannot run without it.
            if key.contains(SpritePipelineKey::DEBAND_DITHER) {
                shader_defs.push("DEBAND_DITHER".into());
            }
        }

        if key.contains(SpritePipelineKey::SRGB_COMPOSITING) {
            shader_defs.push("SRGB_OUTPUT".into());
        }
        if key.contains(SpritePipelineKey::OKLAB_COMPOSITING) {
            shader_defs.push("OKLAB_OUTPUT".into());
        }

        let format = key.target_format();

        let instance_rate_vertex_buffer_layout = VertexBufferLayout::from_vertex_formats(
            VertexStepMode::Instance,
            [
                VertexFormat::Float32x4, // model transpose columns
                VertexFormat::Float32x4,
                VertexFormat::Float32x4,
                VertexFormat::Float32x4, // paint
                VertexFormat::Float32x4, // UV offset and scale
                VertexFormat::Uint32x4,  // text coverage, padded to the model's alignment
            ],
        );

        RenderPipelineDescriptor {
            vertex: VertexState {
                shader: self.shader.clone(),
                shader_defs: shader_defs.clone(),
                buffers: vec![instance_rate_vertex_buffer_layout],
                ..default()
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs,
                targets: vec![Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            layout: vec![self.view_layout.clone(), self.material_layout.clone()],
            // The sRGB pass is sorted internally and composited later; do not let
            // the main view depth buffer reject otherwise correctly sorted sprites.
            depth_stencil: None,
            multisample: MultisampleState {
                count: key.msaa_samples(),
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            label: Some("sprite_pipeline".into()),
            ..default()
        }
    }
}

pub(crate) fn srgb_intermediate_format(hdr: bool) -> TextureFormat {
    if hdr {
        TextureFormat::Rgba16Float
    } else {
        TextureFormat::Rgba8Unorm
    }
}

#[derive(Resource)]
pub struct SrgbCompositePipeline {
    layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    shader: Handle<Shader>,
    fullscreen_shader: FullscreenShader,
}

pub fn init_srgb_composite_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    fullscreen_shader: Res<FullscreenShader>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "srgb_composite_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );

    let sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("srgb_composite_sampler"),
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });

    commands.insert_resource(SrgbCompositePipeline {
        layout,
        sampler,
        shader: load_embedded_asset!(asset_server.as_ref(), "srgb_composite.wgsl"),
        fullscreen_shader: fullscreen_shader.clone(),
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SrgbCompositePipelineKey {
    format: TextureFormat,
    sample_count: u32,
}

impl SpecializedRenderPipeline for SrgbCompositePipeline {
    type Key = SrgbCompositePipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        RenderPipelineDescriptor {
            label: Some("srgb_composite_pipeline".into()),
            layout: vec![self.layout.clone()],
            vertex: self.fullscreen_shader.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs: Vec::new(),
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    format: key.format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multisample: MultisampleState {
                count: key.sample_count,
                ..default()
            },
            ..default()
        }
    }
}

#[derive(Component)]
pub struct SrgbCompositePipelineId(CachedRenderPipelineId);

pub fn queue_srgb_composite_pipelines(
    mut commands: Commands,
    composite_pipeline: Res<SrgbCompositePipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<SrgbCompositePipeline>>,
    pipeline_cache: Res<PipelineCache>,
    views: Query<(Entity, &ExtractedView, &Msaa), With<ViewTarget>>,
    srgb_phases: Res<ViewSortedRenderPhases<SrgbTransparent2d>>,
) {
    for (entity, view, msaa) in &views {
        if !srgb_phases.contains_key(&view.retained_view_entity) {
            continue;
        }

        let pipeline_id = pipelines.specialize(
            &pipeline_cache,
            &composite_pipeline,
            SrgbCompositePipelineKey {
                format: view.target_format,
                sample_count: msaa.samples(),
            },
        );

        commands
            .entity(entity)
            .insert(SrgbCompositePipelineId(pipeline_id));
    }
}

/// Phase item for gamma-space sprite rendering.
#[derive(Clone)]
pub struct SrgbTransparent2d {
    pub sort_key: FloatOrd,
    pub entity: (Entity, MainEntity),
    pub pipeline: CachedRenderPipelineId,
    pub draw_function: DrawFunctionId,
    pub batch_range: Range<u32>,
    pub extra_index: PhaseItemExtraIndex,
    pub extracted_index: usize,
    pub indexed: bool,
}

impl PhaseItem for SrgbTransparent2d {
    #[inline]
    fn entity(&self) -> Entity {
        self.entity.0
    }

    #[inline]
    fn main_entity(&self) -> MainEntity {
        self.entity.1
    }

    #[inline]
    fn draw_function(&self) -> DrawFunctionId {
        self.draw_function
    }

    #[inline]
    fn batch_range(&self) -> &Range<u32> {
        &self.batch_range
    }

    #[inline]
    fn batch_range_mut(&mut self) -> &mut Range<u32> {
        &mut self.batch_range
    }

    #[inline]
    fn extra_index(&self) -> PhaseItemExtraIndex {
        self.extra_index.clone()
    }

    #[inline]
    fn batch_range_and_extra_index_mut(&mut self) -> (&mut Range<u32>, &mut PhaseItemExtraIndex) {
        (&mut self.batch_range, &mut self.extra_index)
    }
}

impl SortedPhaseItem for SrgbTransparent2d {
    type SortKey = (FloatOrd, usize);

    #[inline]
    fn sort_key(&self) -> Self::SortKey {
        // At equal depth, keep text effects behind their fill and sprites behind meshes.
        (self.sort_key, self.extracted_index)
    }

    #[inline]
    fn sort(items: &mut [Self]) {
        items.sort_by_key(Self::sort_key);
    }

    fn recalculate_sort_keys(_: &mut [Self], _: &ExtractedView) {
        // Sort keys are precalculated for this phase.
    }

    #[inline]
    fn indexed(&self) -> bool {
        self.indexed
    }
}

impl CachedRenderPipelinePhaseItem for SrgbTransparent2d {
    #[inline]
    fn cached_pipeline(&self) -> CachedRenderPipelineId {
        self.pipeline
    }
}

pub struct ExtractedSlice {
    pub offset: Vec2,
    pub rect: Rect,
    pub size: Vec2,
    pub text_effect: ExtractedTextEffect,
}

/// Texture coverage for one sprite layer. Its paint is `ExtractedSprite::color`.
/// Discriminants match `sprite.wgsl`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default)]
pub enum ExtractedTextEffect {
    #[default]
    None = 0,
    Alpha = 1,
    Outline = 2,
    OutlinedShadow = 3,
    /// A premultiplied picture in gamma 2.2: a text group or a [`DirectImage`]. The paint is only
    /// its opacity.
    Picture = 4,
}

pub struct ExtractedSprite {
    pub main_entity: Entity,
    pub render_entity: Entity,
    pub transform: GlobalTransform,
    pub color: LinearRgba,
    /// Change the on-screen size of the sprite
    /// Asset ID of the [`Image`] of this sprite
    /// PERF: storing an `AssetId` instead of `Handle<Image>` enables some optimizations (`ExtractedSprite` becomes `Copy` and doesn't need to be dropped)
    pub image_handle_id: AssetId<Image>,
    pub flip_x: bool,
    pub flip_y: bool,
    pub kind: ExtractedSpriteKind,
}

pub enum ExtractedSpriteKind {
    /// A single sprite with custom sizing and scaling options
    Single {
        anchor: Vec2,
        rect: Option<Rect>,
        scaling_mode: Option<SpriteScalingMode>,
        custom_size: Option<Vec2>,
        text_effect: ExtractedTextEffect,
    },
    /// Indexes into the list of [`ExtractedSlice`]s stored in the [`ExtractedSlices`] resource
    /// Used for elements composed from multiple sprites such as text or nine-patched borders
    Slices { indices: Range<usize> },
}

#[derive(Resource, Default)]
pub struct ExtractedSprites {
    pub sprites: Vec<ExtractedSprite>,
}

#[derive(Resource, Default)]
pub struct ExtractedSlices {
    pub slices: Vec<ExtractedSlice>,
}

#[derive(Resource, Default)]
pub struct SpriteAssetEvents {
    pub images: Vec<AssetEvent<Image>>,
}

pub fn extract_sprite_events(
    mut events: ResMut<SpriteAssetEvents>,
    mut image_events: Extract<MessageReader<AssetEvent<Image>>>,
) {
    let SpriteAssetEvents { ref mut images } = *events;
    images.clear();

    for event in image_events.read() {
        images.push(*event);
    }
}

/// The anchor that puts the stored part of a picture, a `quad` around `center`, where it belongs in
/// a sprite of `size` with this `anchor`.
fn trimmed_anchor(anchor: Vec2, size: Vec2, quad: Vec2, center: Vec2) -> Vec2 {
    // Pictures have Y pointing down.
    let center = center * Vec2::new(1.0, -1.0);
    (anchor * size - center) / quad
}

pub fn extract_sprites(
    mut extracted_sprites: ResMut<ExtractedSprites>,
    mut extracted_slices: ResMut<ExtractedSlices>,
    texture_atlases: Extract<Res<Assets<TextureAtlasLayout>>>,
    sprite_query: Extract<
        Query<(
            Entity,
            RenderEntity,
            &ViewVisibility,
            &Sprite,
            &GlobalTransform,
            &Anchor,
            Option<&ComputedTextureSlices>,
            Has<DirectImage>,
        )>,
    >,
) {
    extracted_sprites.sprites.clear();
    extracted_slices.slices.clear();
    for (
        main_entity,
        render_entity,
        view_visibility,
        sprite,
        transform,
        anchor,
        slices,
        is_direct,
    ) in sprite_query.iter()
    {
        if !view_visibility.get() {
            continue;
        }

        if let Some(slices) = slices {
            let start = extracted_slices.slices.len();
            extracted_slices
                .slices
                .extend(slices.extract_slices(sprite, anchor.as_vec()));
            let end = extracted_slices.slices.len();
            extracted_sprites.sprites.push(ExtractedSprite {
                main_entity,
                render_entity,
                color: sprite.color.into(),
                transform: *transform,
                flip_x: sprite.flip_x,
                flip_y: sprite.flip_y,
                image_handle_id: sprite.image.id(),
                kind: ExtractedSpriteKind::Slices {
                    indices: start..end,
                },
            });
        } else {
            let region = sprite
                .texture_atlas
                .as_ref()
                .and_then(|atlas| atlas.region(&texture_atlases, sprite.rect));
            let mut anchor = anchor.as_vec();
            let mut custom_size = sprite.custom_size;
            if let Some(region) = region.filter(AtlasRegion::is_trimmed) {
                if sprite.image_mode.scale().is_some() {
                    once!(tracing::warn!(
                        "`SpriteImageMode::Scale` ignores the borders of trimmed pictures"
                    ));
                }
                let size = custom_size.unwrap_or(region.size);
                let (quad, center) = region.quad(size, sprite.flip_x, sprite.flip_y);
                if quad.cmpeq(Vec2::ZERO).any() {
                    continue;
                }
                anchor = trimmed_anchor(anchor, size, quad, center);
                custom_size = Some(quad);
            }

            // PERF: we don't check in this function that the `Image` asset is ready, since it should be in most cases and hashing the handle is expensive
            extracted_sprites.sprites.push(ExtractedSprite {
                main_entity,
                render_entity,
                color: sprite.color.into(),
                transform: *transform,
                flip_x: sprite.flip_x,
                flip_y: sprite.flip_y,
                image_handle_id: sprite.image.id(),
                kind: ExtractedSpriteKind::Single {
                    anchor,
                    rect: region.map(|region| region.texture).or(sprite.rect),
                    scaling_mode: sprite.image_mode.scale(),
                    custom_size,
                    text_effect: if is_direct {
                        ExtractedTextEffect::Picture
                    } else {
                        ExtractedTextEffect::None
                    },
                },
            });
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SpriteInstance {
    // Affine 4x3 transposed to 3x4
    pub i_model_transpose: [Vec4; 3],
    pub i_color: [f32; 4],
    pub i_uv_offset_scale: [f32; 4],
    pub i_text_effect: [u32; 4],
}

impl SpriteInstance {
    #[inline]
    fn from(
        transform: &Affine3A,
        color: &LinearRgba,
        uv_offset_scale: &Vec4,
        text_effect: ExtractedTextEffect,
    ) -> Self {
        let transpose_model_3x3 = transform.matrix3.transpose();
        Self {
            i_model_transpose: [
                transpose_model_3x3.x_axis.extend(transform.translation.x),
                transpose_model_3x3.y_axis.extend(transform.translation.y),
                transpose_model_3x3.z_axis.extend(transform.translation.z),
            ],
            i_color: color.to_f32_array(),
            i_uv_offset_scale: uv_offset_scale.to_array(),
            i_text_effect: [text_effect as u32, 0, 0, 0],
        }
    }
}

#[derive(Resource)]
pub struct SpriteMeta {
    sprite_index_buffer: RawBufferVec<u32>,
    sprite_instance_buffer: RawBufferVec<SpriteInstance>,
}

impl Default for SpriteMeta {
    fn default() -> Self {
        Self {
            sprite_index_buffer: RawBufferVec::<u32>::new(BufferUsages::INDEX),
            sprite_instance_buffer: RawBufferVec::<SpriteInstance>::new(BufferUsages::VERTEX),
        }
    }
}

#[derive(Component)]
pub struct SpriteViewBindGroup {
    pub value: BindGroup,
}

#[derive(Resource, Deref, DerefMut, Default)]
pub struct SpriteBatches(HashMap<(RetainedViewEntity, Entity), SpriteBatch>);

#[derive(PartialEq, Eq, Clone, Debug)]
pub struct SpriteBatch {
    image_handle_id: AssetId<Image>,
    range: Range<u32>,
}

#[derive(Resource, Default)]
pub struct ImageBindGroups {
    values: HashMap<AssetId<Image>, BindGroup>,
}

pub fn queue_sprites(
    mut view_entities: Local<FixedBitSet>,
    draw_functions: Res<DrawFunctions<SrgbTransparent2d>>,
    sprite_pipeline: Res<SpritePipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<SpritePipeline>>,
    pipeline_cache: Res<PipelineCache>,
    extracted_sprites: Res<ExtractedSprites>,
    mut srgb_render_phases: ResMut<ViewSortedRenderPhases<SrgbTransparent2d>>,
    mut cameras: Query<(
        &RenderVisibleEntities,
        &ExtractedCamera,
        &ExtractedView,
        &Msaa,
    )>,
) {
    let draw_sprite_function = draw_functions.read().id::<DrawSprite>();

    for (visible_entities, camera, view, msaa) in &mut cameras {
        let Some(srgb_phase) = srgb_render_phases.get_mut(&view.retained_view_entity) else {
            continue;
        };

        let pipeline = pipelines.specialize(
            &pipeline_cache,
            &sprite_pipeline,
            SpritePipelineKey::from_msaa_samples(msaa.samples())
                | SpritePipelineKey::from_target_format(srgb_intermediate_format(camera.hdr))
                | SpritePipelineKey::SRGB_COMPOSITING,
        );

        view_entities.clear();
        if let Some(visible_entities) = visible_entities.get::<Sprite>() {
            view_entities.extend(
                visible_entities
                    .iter_visible()
                    .map(|(_, e)| e.index_u32() as usize),
            );
        }

        srgb_phase.items.reserve(extracted_sprites.sprites.len());

        for (index, extracted_sprite) in extracted_sprites.sprites.iter().enumerate() {
            let view_index = extracted_sprite.main_entity.index_u32();

            if !view_entities.contains(view_index as usize) {
                continue;
            }

            // These items will be sorted by depth with other phase items
            let sort_key = FloatOrd(extracted_sprite.transform.translation().z);

            // Add the item to the render phase
            srgb_phase.add_transient(SrgbTransparent2d {
                draw_function: draw_sprite_function,
                pipeline,
                entity: (
                    extracted_sprite.render_entity,
                    extracted_sprite.main_entity.into(),
                ),
                sort_key,
                // `batch_range` is calculated in `prepare_sprite_image_bind_groups`
                batch_range: 0..0,
                extra_index: PhaseItemExtraIndex::None,
                extracted_index: index,
                indexed: true,
            });
        }
    }
}

pub fn prepare_sprite_view_bind_groups(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    sprite_pipeline: Res<SpritePipeline>,
    view_uniforms: Res<ViewUniforms>,
    views: Query<(Entity, &Tonemapping), With<ExtractedView>>,
    tonemapping_luts: Res<TonemappingLuts>,
    images: Res<RenderAssets<GpuImage>>,
    fallback_image: Res<FallbackImage>,
) {
    let Some(view_binding) = view_uniforms.uniforms.binding() else {
        return;
    };

    for (entity, tonemapping) in &views {
        let lut_bindings =
            get_lut_bindings(&images, &tonemapping_luts, tonemapping, &fallback_image);
        let view_bind_group = render_device.create_bind_group(
            "mesh2d_view_bind_group",
            &pipeline_cache.get_bind_group_layout(&sprite_pipeline.view_layout),
            &BindGroupEntries::sequential((view_binding.clone(), lut_bindings.0, lut_bindings.1)),
        );

        commands.entity(entity).insert(SpriteViewBindGroup {
            value: view_bind_group,
        });
    }
}

pub fn prepare_sprite_image_bind_groups(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    mut sprite_meta: ResMut<SpriteMeta>,
    sprite_pipeline: Res<SpritePipeline>,
    mut image_bind_groups: ResMut<ImageBindGroups>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    extracted_sprites: Res<ExtractedSprites>,
    extracted_slices: Res<ExtractedSlices>,
    mut phases: ResMut<ViewSortedRenderPhases<SrgbTransparent2d>>,
    events: Res<SpriteAssetEvents>,
    mut batches: ResMut<SpriteBatches>,
) {
    // If an image has changed, the GpuImage has (probably) changed
    for event in &events.images {
        match event {
            AssetEvent::Added { .. } |
            // Images don't have dependencies
            AssetEvent::LoadedWithDependencies { .. } => {}
            AssetEvent::Unused { id } | AssetEvent::Modified { id } | AssetEvent::Removed { id } => {
                image_bind_groups.values.remove(id);
            }
        };
    }

    batches.clear();

    // Clear the sprite instances
    sprite_meta.sprite_instance_buffer.clear();

    // Index buffer indices
    let mut index = 0;

    let image_bind_groups = &mut *image_bind_groups;

    for (retained_view, transparent_phase) in phases.iter_mut() {
        let mut current_batch = None;
        let mut batch_item_index = 0;
        let mut batch_image_size = Vec2::ZERO;
        let mut batch_image_handle = None;

        // Iterate through the phase items and detect when successive sprites that can be batched.
        // Spawn an entity with a `SpriteBatch` component for each possible batch.
        // Compatible items share the same entity.
        for item_index in 0..transparent_phase.items.len() {
            let item = &transparent_phase.items[item_index];

            let Some(extracted_sprite) = extracted_sprites
                .sprites
                .get(item.extracted_index)
                .filter(|extracted_sprite| extracted_sprite.render_entity == item.entity())
            else {
                // If there is a phase item that is not a sprite, then we must start a new
                // batch to draw the other phase item(s) and to respect draw order. This can be
                // done by invalidating the batch_image_handle
                batch_image_handle = None;
                continue;
            };

            if batch_image_handle != Some(extracted_sprite.image_handle_id) {
                let Some(gpu_image) = gpu_images.get(extracted_sprite.image_handle_id) else {
                    continue;
                };

                batch_image_size = gpu_image.size_2d().as_vec2();
                let image_handle = extracted_sprite.image_handle_id;
                batch_image_handle = Some(image_handle);
                image_bind_groups
                    .values
                    .entry(image_handle)
                    .or_insert_with(|| {
                        render_device.create_bind_group(
                            "sprite_material_bind_group",
                            &pipeline_cache.get_bind_group_layout(&sprite_pipeline.material_layout),
                            &BindGroupEntries::sequential((
                                &gpu_image.texture_view,
                                &gpu_image.sampler,
                            )),
                        )
                    });

                batch_item_index = item_index;
                current_batch = Some(batches.entry((*retained_view, item.entity())).insert(
                    SpriteBatch {
                        image_handle_id: image_handle,
                        range: index..index,
                    },
                ));
            }
            let Some(current_batch) = current_batch.as_mut() else {
                tracing::error!(
                    "Skipping sprite draw: missing batch for image {:?}",
                    extracted_sprite.image_handle_id
                );
                batch_image_handle = None;
                continue;
            };

            match extracted_sprite.kind {
                ExtractedSpriteKind::Single {
                    anchor,
                    rect,
                    scaling_mode,
                    custom_size,
                    text_effect,
                } => {
                    // By default, the size of the quad is the size of the texture
                    let mut quad_size = batch_image_size;
                    let mut texture_size = batch_image_size;

                    // Calculate vertex data for this item
                    // If a rect is specified, adjust UVs and the size of the quad
                    let mut uv_offset_scale = if let Some(rect) = rect {
                        let rect_size = rect.size();
                        quad_size = rect_size;
                        // Update texture size to the rect size
                        // It will help scale properly only portion of the image
                        texture_size = rect_size;
                        Vec4::new(
                            rect.min.x / batch_image_size.x,
                            rect.max.y / batch_image_size.y,
                            rect_size.x / batch_image_size.x,
                            -rect_size.y / batch_image_size.y,
                        )
                    } else {
                        Vec4::new(0.0, 1.0, 1.0, -1.0)
                    };

                    if extracted_sprite.flip_x {
                        uv_offset_scale.x += uv_offset_scale.z;
                        uv_offset_scale.z *= -1.0;
                    }
                    if extracted_sprite.flip_y {
                        uv_offset_scale.y += uv_offset_scale.w;
                        uv_offset_scale.w *= -1.0;
                    }

                    // Override the size if a custom one is specified
                    quad_size = custom_size.unwrap_or(quad_size);

                    // Used for translation of the quad if `TextureScale::Fit...` is specified.
                    let mut quad_translation = Vec2::ZERO;

                    // Scales the texture based on the `texture_scale` field.
                    if let Some(scaling_mode) = scaling_mode {
                        apply_scaling(
                            scaling_mode,
                            texture_size,
                            &mut quad_size,
                            &mut quad_translation,
                            &mut uv_offset_scale,
                        );
                    }

                    let transform = extracted_sprite.transform.affine()
                        * Affine3A::from_scale_rotation_translation(
                            quad_size.extend(1.0),
                            Quat::IDENTITY,
                            ((quad_size + quad_translation) * (-anchor - Vec2::splat(0.5)))
                                .extend(0.0),
                        );

                    // Store the vertex data and add the item to the render phase
                    sprite_meta
                        .sprite_instance_buffer
                        .push(SpriteInstance::from(
                            &transform,
                            &extracted_sprite.color,
                            &uv_offset_scale,
                            text_effect,
                        ));

                    current_batch.get_mut().range.end += 1;
                    index += 1;
                }
                ExtractedSpriteKind::Slices { ref indices } => {
                    for i in indices.clone() {
                        let slice = &extracted_slices.slices[i];
                        let rect = slice.rect;
                        let rect_size = rect.size();

                        // Calculate vertex data for this item
                        let mut uv_offset_scale: Vec4;

                        // If a rect is specified, adjust UVs and the size of the quad
                        uv_offset_scale = Vec4::new(
                            rect.min.x / batch_image_size.x,
                            rect.max.y / batch_image_size.y,
                            rect_size.x / batch_image_size.x,
                            -rect_size.y / batch_image_size.y,
                        );

                        if extracted_sprite.flip_x {
                            uv_offset_scale.x += uv_offset_scale.z;
                            uv_offset_scale.z *= -1.0;
                        }
                        if extracted_sprite.flip_y {
                            uv_offset_scale.y += uv_offset_scale.w;
                            uv_offset_scale.w *= -1.0;
                        }

                        let transform = extracted_sprite.transform.affine()
                            * Affine3A::from_scale_rotation_translation(
                                slice.size.extend(1.0),
                                Quat::IDENTITY,
                                (slice.size * -Vec2::splat(0.5) + slice.offset).extend(0.0),
                            );

                        // Store the vertex data and add the item to the render phase
                        sprite_meta
                            .sprite_instance_buffer
                            .push(SpriteInstance::from(
                                &transform,
                                &extracted_sprite.color,
                                &uv_offset_scale,
                                slice.text_effect,
                            ));

                        current_batch.get_mut().range.end += 1;
                        index += 1;
                    }
                }
            }
            transparent_phase.items[batch_item_index]
                .batch_range_mut()
                .end += 1;
        }
        sprite_meta
            .sprite_instance_buffer
            .write_buffer(&render_device, &render_queue);

        if sprite_meta.sprite_index_buffer.len() != 6 {
            sprite_meta.sprite_index_buffer.clear();

            // NOTE: This code is creating 6 indices pointing to 4 vertices.
            // The vertices form the corners of a quad based on their two least significant bits.
            // 10   11
            //
            // 00   01
            // The sprite shader can then use the two least significant bits as the vertex index.
            // The rest of the properties to transform the vertex positions and UVs (which are
            // implicit) are baked into the instance transform, and UV offset and scale.
            // See bevy_sprite_render/src/render/sprite.wgsl for the details.
            sprite_meta.sprite_index_buffer.push(2);
            sprite_meta.sprite_index_buffer.push(0);
            sprite_meta.sprite_index_buffer.push(1);
            sprite_meta.sprite_index_buffer.push(1);
            sprite_meta.sprite_index_buffer.push(3);
            sprite_meta.sprite_index_buffer.push(2);

            sprite_meta
                .sprite_index_buffer
                .write_buffer(&render_device, &render_queue);
        }
    }
}

pub fn extract_srgb_sprite_camera_phases(
    mut commands: Commands,
    mut srgb_phases: ResMut<ViewSortedRenderPhases<SrgbTransparent2d>>,
    cameras: Extract<Query<(Entity, RenderEntity, &Camera), With<Camera2d>>>,
    mut live_entities: Local<HashSet<RetainedViewEntity>>,
) {
    live_entities.clear();

    for (main_entity, render_entity, camera) in &cameras {
        if !camera.is_active {
            // This holds a GPU texture, which a camera that is switched off doesn't need.
            commands.entity(render_entity).remove::<SrgbSpriteTexture>();
            continue;
        }

        let retained_view_entity = RetainedViewEntity::new(main_entity.into(), None, 0);
        srgb_phases.prepare_for_new_frame(retained_view_entity);
        live_entities.insert(retained_view_entity);
    }

    srgb_phases.retain(|entity, _| live_entities.contains(entity));
}

#[derive(Component)]
pub struct SrgbSpriteTexture {
    texture: CachedTexture,
    resolve_texture: Option<CachedTexture>,
    composite_bind_group: BindGroup,
}

impl SrgbSpriteTexture {
    /// The result of [`srgb_sprite_pass`]. Nothing reads it after the camera's main pass.
    pub fn result(&self) -> &CachedTexture {
        self.resolve_texture.as_ref().unwrap_or(&self.texture)
    }
}

pub fn prepare_srgb_sprite_textures(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    mut texture_cache: ResMut<TextureCache>,
    pipeline_cache: Res<PipelineCache>,
    composite_pipeline: Res<SrgbCompositePipeline>,
    views: Query<(
        Entity,
        &ExtractedCamera,
        &ExtractedView,
        &Msaa,
        Option<&SrgbSpriteTexture>,
    )>,
    srgb_phases: Res<ViewSortedRenderPhases<SrgbTransparent2d>>,
) {
    for (entity, camera, view, msaa, current_texture) in &views {
        if !srgb_phases.contains_key(&view.retained_view_entity)
            || matches!(camera.output_mode, CameraOutputMode::Direct)
        {
            continue;
        }

        let size = Extent3d {
            width: view.viewport.z,
            height: view.viewport.w,
            depth_or_array_layers: 1,
        };
        let sample_count = msaa.samples();
        let format = srgb_intermediate_format(camera.hdr);

        let texture = texture_cache.get(
            &render_device,
            TextureDescriptor {
                label: Some("srgb_sprite_texture"),
                size,
                mip_level_count: 1,
                sample_count,
                dimension: TextureDimension::D2,
                format,
                // Multisampled attachments are resolved before sampling and may be renderbuffers.
                usage: if sample_count > 1 {
                    TextureUsages::RENDER_ATTACHMENT
                } else {
                    TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING
                },
                view_formats: &[],
            },
        );

        let resolve_texture = if sample_count > 1 {
            Some(texture_cache.get(
                &render_device,
                TextureDescriptor {
                    label: Some("srgb_sprite_resolve_texture"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            ))
        } else {
            None
        };

        let texture_view = &resolve_texture.as_ref().unwrap_or(&texture).default_view;
        if current_texture.is_some_and(|current| {
            current.texture.default_view.id() == texture.default_view.id()
                && current
                    .resolve_texture
                    .as_ref()
                    .map(|texture| texture.default_view.id())
                    == resolve_texture
                        .as_ref()
                        .map(|texture| texture.default_view.id())
        }) {
            continue;
        }
        let composite_bind_group = render_device.create_bind_group(
            "srgb_composite_bind_group",
            &pipeline_cache.get_bind_group_layout(&composite_pipeline.layout),
            &BindGroupEntries::sequential((texture_view, &composite_pipeline.sampler)),
        );
        commands.entity(entity).insert(SrgbSpriteTexture {
            texture,
            resolve_texture,
            composite_bind_group,
        });
    }
}

pub fn srgb_sprite_pass(
    world: &World,
    view: ViewQuery<(&SrgbSpriteTexture, &ExtractedView)>,
    srgb_phases: Res<ViewSortedRenderPhases<SrgbTransparent2d>>,
    #[cfg(target_os = "ios")] composite: Query<(&ViewTarget, &SrgbCompositePipelineId)>,
    #[cfg(target_os = "ios")] pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();
    let (srgb_texture, view) = view.into_inner();

    let Some(phase) = srgb_phases.get(&view.retained_view_entity) else {
        return;
    };
    if phase.items.is_empty() {
        return;
    }

    let color_attachment = RenderPassColorAttachment {
        view: &srgb_texture.texture.default_view,
        resolve_target: srgb_texture
            .resolve_texture
            .as_ref()
            .map(|texture| &*texture.default_view),
        ops: Operations {
            load: LoadOp::Clear(LinearRgba::NONE.into()),
            store: StoreOp::Store,
        },
        depth_slice: None,
    };

    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("srgb_sprite_pass"),
        color_attachments: &[Some(color_attachment)],
        // This pass has its own color target and relies on SrgbTransparent2d sorting.
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });

    if let Err(err) = phase.render(&mut render_pass, world, view_entity) {
        tracing::error!("Error rendering sRGB sprite phase: {err:?}");
    }

    #[cfg(target_os = "ios")]
    if bevy_render::pipelined_rendering::metal_srgb_pass_batching()
        && let Ok((target, pipeline_id)) = composite.get(view_entity)
    {
        drop(render_pass);
        draw_srgb_composite(target, srgb_texture, pipeline_id, &pipeline_cache, &mut ctx);
    }
}

/// Draws the sprites of a camera with [`CameraOutputMode::Direct`] into its image.
pub fn direct_sprite_pass(
    world: &World,
    view: ViewQuery<(&ExtractedCamera, &ExtractedView, &Msaa)>,
    srgb_phases: Res<ViewSortedRenderPhases<SrgbTransparent2d>>,
    images: Res<RenderAssets<GpuImage>>,
    attachments: Res<ViewTargetAttachments>,
    mut ctx: RenderContext,
    retained: Option<Res<RetainedImageViews>>,
) {
    let view_entity = view.entity();
    let (camera, view, msaa) = view.into_inner();
    if !matches!(camera.output_mode, CameraOutputMode::Direct) {
        return;
    }
    let image = match &camera.target {
        Some(NormalizedRenderTarget::Image(target)) => {
            let Some(image) = images.get(target.handle.id()) else {
                return;
            };
            Some(image)
        }
        _ => None,
    };
    let format = srgb_intermediate_format(false);
    let Some(image) = image.filter(|image| {
        image.texture.format() == format
            && *msaa == Msaa::Off
            && !camera.hdr
            && camera.viewport.is_none()
    }) else {
        bevy_utils::once!(tracing::error!(
            "A camera with `CameraOutputMode::Direct` draws nothing: its target must be an image \
            of the format {format:?}, and it can't have MSAA, HDR or a viewport"
        ));
        return;
    };
    let Some(phase) = srgb_phases.get(&view.retained_view_entity) else {
        return;
    };

    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("direct_sprite_pass"),
        color_attachments: &[Some(RenderPassColorAttachment {
            // A screenshot takes the picture first and then puts it into the image itself.
            view: (camera.target.as_ref())
                .and_then(|target| attachments.get(target))
                .map_or(&image.texture_view, |screenshot| &screenshot.view),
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
    let recorded = retained.as_deref().is_some_and(|retained| {
        record_retained_draws(retained, phase, &mut render_pass, world, view_entity)
    });
    if !recorded && let Err(err) = phase.render(&mut render_pass, world, view_entity) {
        tracing::error!("Error rendering sprites into an image: {err:?}");
    }
}

fn record_retained_draws<'w>(
    retained: &RetainedImageViews,
    phase: &bevy_render::render_phase::SortedRenderPhase<SrgbTransparent2d>,
    render_pass: &mut TrackedRenderPass<'w>,
    world: &'w World,
    view: Entity,
) -> bool {
    let Some(draws) = retained.expected_draws(view) else {
        return false;
    };
    if phase.items.len() != draws.len()
        || !phase
            .items
            .values()
            .all(|item| item.batch_range().len() == 1)
        || !draws.iter().all(|entity| {
            phase
                .items
                .values()
                .filter(|item| item.main_entity().id() == *entity)
                .count()
                == 1
        })
    {
        return false;
    }
    render_pass.count_direct_draws();
    let mut complete = true;
    let mut functions = world.resource::<DrawFunctions<SrgbTransparent2d>>().write();
    functions.prepare(world);
    for item in phase.items.values() {
        let before = render_pass.direct_draws();
        if let Err(err) =
            functions
                .get_mut(item.draw_function())
                .unwrap()
                .draw(world, render_pass, view, item)
        {
            tracing::error!("Error rendering sRGB sprite phase: {err:?}");
            return true;
        }
        complete &= render_pass.direct_draws() == before + 1;
    }
    if complete {
        retained.record_drawn(view);
    }
    true
}

pub fn srgb_composite_pass(
    view: ViewQuery<(
        &ViewTarget,
        &SrgbSpriteTexture,
        &SrgbCompositePipelineId,
        &ExtractedView,
    )>,
    srgb_phases: Res<ViewSortedRenderPhases<SrgbTransparent2d>>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    #[cfg(target_os = "ios")]
    if bevy_render::pipelined_rendering::metal_srgb_pass_batching() {
        return;
    }

    let (view_target, srgb_texture, composite_pipeline_id, view) = view.into_inner();

    let Some(phase) = srgb_phases.get(&view.retained_view_entity) else {
        return;
    };
    if phase.items.is_empty() {
        return;
    }

    draw_srgb_composite(
        view_target,
        srgb_texture,
        composite_pipeline_id,
        &pipeline_cache,
        &mut ctx,
    );
}

fn draw_srgb_composite(
    view_target: &ViewTarget,
    srgb_texture: &SrgbSpriteTexture,
    composite_pipeline_id: &SrgbCompositePipelineId,
    pipeline_cache: &PipelineCache,
    ctx: &mut RenderContext,
) {
    let pipeline = match pipeline_cache.get_render_pipeline_state(composite_pipeline_id.0) {
        CachedPipelineState::Queued | CachedPipelineState::Creating(_) => return,
        CachedPipelineState::Err(err) => {
            tracing::error!("Skipping sRGB sprite composite pass: pipeline creation failed: {err}");
            return;
        }
        CachedPipelineState::Ok(Pipeline::RenderPipeline(pipeline)) => pipeline,
        CachedPipelineState::Ok(Pipeline::ComputePipeline(_)) => {
            tracing::error!(
                "Skipping sRGB sprite composite pass: cached pipeline is not a render pipeline"
            );
            return;
        }
    };

    let color_attachments = [Some(view_target.get_color_attachment())];

    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("srgb_composite_pass"),
        color_attachments: &color_attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });

    render_pass.set_render_pipeline(pipeline);
    render_pass.set_bind_group(0, &srgb_texture.composite_bind_group, &[]);
    render_pass.draw(0..3, 0..1);
}

/// [`RenderCommand`] for sprite rendering.
pub type DrawSprite = (
    SetItemPipeline,
    SetSpriteViewBindGroup<0>,
    SetSpriteTextureBindGroup<1>,
    DrawSpriteBatch,
);

pub struct SetSpriteViewBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetSpriteViewBindGroup<I> {
    type Param = ();
    type ViewQuery = (Read<ViewUniformOffset>, Read<SpriteViewBindGroup>);
    type ItemQuery = ();

    fn render<'w>(
        _item: &P,
        (view_uniform, sprite_view_bind_group): ROQueryItem<'w, '_, Self::ViewQuery>,
        _entity: Option<()>,
        _param: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        pass.set_bind_group(I, &sprite_view_bind_group.value, &[view_uniform.offset]);
        RenderCommandResult::Success
    }
}
pub struct SetSpriteTextureBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetSpriteTextureBindGroup<I> {
    type Param = (SRes<ImageBindGroups>, SRes<SpriteBatches>);
    type ViewQuery = Read<ExtractedView>;
    type ItemQuery = ();

    fn render<'w>(
        item: &P,
        view: ROQueryItem<'w, '_, Self::ViewQuery>,
        _entity: Option<()>,
        (image_bind_groups, batches): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let image_bind_groups = image_bind_groups.into_inner();
        let Some(batch) = batches.get(&(view.retained_view_entity, item.entity())) else {
            return RenderCommandResult::Skip;
        };

        let Some(bind_group) = image_bind_groups.values.get(&batch.image_handle_id) else {
            tracing::error!(
                "Skipping sprite draw: missing bind group for image {:?}",
                batch.image_handle_id
            );
            return RenderCommandResult::Skip;
        };

        pass.set_bind_group(I, bind_group, &[]);
        RenderCommandResult::Success
    }
}

pub struct DrawSpriteBatch;
impl<P: PhaseItem> RenderCommand<P> for DrawSpriteBatch {
    type Param = (SRes<SpriteMeta>, SRes<SpriteBatches>);
    type ViewQuery = Read<ExtractedView>;
    type ItemQuery = ();

    fn render<'w>(
        item: &P,
        view: ROQueryItem<'w, '_, Self::ViewQuery>,
        _entity: Option<()>,
        (sprite_meta, batches): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let sprite_meta = sprite_meta.into_inner();
        let Some(batch) = batches.get(&(view.retained_view_entity, item.entity())) else {
            return RenderCommandResult::Skip;
        };

        let Some(index_buffer) = sprite_meta.sprite_index_buffer.buffer() else {
            tracing::error!("Skipping sprite draw: missing sprite index buffer");
            return RenderCommandResult::Skip;
        };
        let Some(instance_buffer) = sprite_meta.sprite_instance_buffer.buffer() else {
            tracing::error!("Skipping sprite draw: missing sprite instance buffer");
            return RenderCommandResult::Skip;
        };

        pass.set_index_buffer(index_buffer.slice(..), IndexFormat::Uint32);
        pass.set_vertex_buffer(0, instance_buffer.slice(..));
        pass.draw_indexed(0..6, 0, batch.range.clone());
        RenderCommandResult::Success
    }
}

/// Scales a texture to fit within a given quad size with keeping the aspect ratio.
fn apply_scaling(
    scaling_mode: SpriteScalingMode,
    texture_size: Vec2,
    quad_size: &mut Vec2,
    quad_translation: &mut Vec2,
    uv_offset_scale: &mut Vec4,
) {
    let quad_ratio = quad_size.x / quad_size.y;
    let texture_ratio = texture_size.x / texture_size.y;
    let tex_quad_scale = texture_ratio / quad_ratio;
    let quad_tex_scale = quad_ratio / texture_ratio;

    match scaling_mode {
        SpriteScalingMode::FillCenter => {
            if quad_ratio > texture_ratio {
                // offset texture to center by y coordinate
                uv_offset_scale.y += (uv_offset_scale.w - uv_offset_scale.w * tex_quad_scale) * 0.5;
                // sum up scales
                uv_offset_scale.w *= tex_quad_scale;
            } else {
                // offset texture to center by x coordinate
                uv_offset_scale.x += (uv_offset_scale.z - uv_offset_scale.z * quad_tex_scale) * 0.5;
                uv_offset_scale.z *= quad_tex_scale;
            };
        }
        SpriteScalingMode::FillStart => {
            if quad_ratio > texture_ratio {
                uv_offset_scale.y += uv_offset_scale.w - uv_offset_scale.w * tex_quad_scale;
                uv_offset_scale.w *= tex_quad_scale;
            } else {
                uv_offset_scale.z *= quad_tex_scale;
            }
        }
        SpriteScalingMode::FillEnd => {
            if quad_ratio > texture_ratio {
                uv_offset_scale.w *= tex_quad_scale;
            } else {
                uv_offset_scale.x += uv_offset_scale.z - uv_offset_scale.z * quad_tex_scale;
                uv_offset_scale.z *= quad_tex_scale;
            }
        }
        SpriteScalingMode::FitCenter => {
            if texture_ratio > quad_ratio {
                // Scale based on width
                quad_size.y *= quad_tex_scale;
            } else {
                // Scale based on height
                quad_size.x *= tex_quad_scale;
            }
        }
        SpriteScalingMode::FitStart => {
            if texture_ratio > quad_ratio {
                // The quad is scaled to match the image ratio, and the quad translation is adjusted
                // to start of the quad within the original quad size.
                let scale = Vec2::new(1.0, quad_tex_scale);
                let new_quad = *quad_size * scale;
                let offset = *quad_size - new_quad;
                *quad_translation = Vec2::new(0.0, -offset.y);
                *quad_size = new_quad;
            } else {
                let scale = Vec2::new(tex_quad_scale, 1.0);
                let new_quad = *quad_size * scale;
                let offset = *quad_size - new_quad;
                *quad_translation = Vec2::new(offset.x, 0.0);
                *quad_size = new_quad;
            }
        }
        SpriteScalingMode::FitEnd => {
            if texture_ratio > quad_ratio {
                let scale = Vec2::new(1.0, quad_tex_scale);
                let new_quad = *quad_size * scale;
                let offset = *quad_size - new_quad;
                *quad_translation = Vec2::new(0.0, offset.y);
                *quad_size = new_quad;
            } else {
                let scale = Vec2::new(tex_quad_scale, 1.0);
                let new_quad = *quad_size * scale;
                let offset = *quad_size - new_quad;
                *quad_translation = Vec2::new(-offset.x, 0.0);
                *quad_size = new_quad;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_render::render_phase::SortedRenderPhase;

    #[test]
    fn equal_depth_sprites_keep_extraction_order_below_meshes() {
        let mut world = World::new();
        let mut item = |extracted_index, z| {
            let entity = world.spawn_empty().id();
            SrgbTransparent2d {
                sort_key: FloatOrd(z),
                entity: (entity, entity.into()),
                pipeline: CachedRenderPipelineId::INVALID,
                draw_function: DrawFunctionId(0),
                batch_range: 0..0,
                extra_index: PhaseItemExtraIndex::None,
                extracted_index,
                indexed: true,
            }
        };
        let mut phase = SortedRenderPhase::<SrgbTransparent2d>::default();
        phase.add_retained(item(usize::MAX, 1.));
        // A text block is extracted in shadow, outline, fill order.
        for layer in 0..3 {
            phase.add_transient(item(layer, 1.));
        }
        phase.add_transient(item(3, -1.));
        phase.queue_retained();
        phase.sort();
        assert_eq!(
            phase
                .items
                .iter()
                .map(|item| item.extracted_index)
                .collect::<Vec<_>>(),
            [3, 0, 1, 2, usize::MAX]
        );
    }

    #[test]
    fn a_trimmed_quad_stays_in_its_place() {
        let size = Vec2::new(60., 80.);
        // 10 from the left and 16 from the top of the picture.
        let quad = Vec2::new(20., 40.);
        let center = Vec2::new(10. + 10. - 30., 16. + 20. - 40.);
        for anchor in [Vec2::ZERO, Vec2::new(-0.5, 0.5), Vec2::new(0.2, -0.7)] {
            let top_left = |anchor: Vec2, size: Vec2| size * (Vec2::new(-0.5, 0.5) - anchor);
            let moved =
                top_left(trimmed_anchor(anchor, size, quad, center), quad) - top_left(anchor, size);
            assert!(moved.abs_diff_eq(Vec2::new(10., -16.), 1e-4), "{moved}");
        }
    }
}
