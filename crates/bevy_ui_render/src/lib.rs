#![expect(missing_docs, reason = "Not all docs are written yet, see #3492.")]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://bevyengine.org/assets/icon.png",
    html_favicon_url = "https://bevyengine.org/assets/icon.png"
)]

//! Provides rendering functionality for `bevy_ui`.

pub mod box_shadow;
pub mod clipping;
mod covers;
#[cfg(feature = "gles2")]
mod gles2;
mod kept;
mod pictures;
mod pipeline;
pub use pictures::materials::RetainedUiMaterialPlugin;
pub mod render_pass;
mod surface;
pub use surface::cache::UiCachedSurfaces;
#[cfg(test)]
mod test_app;
mod text;
pub mod ui_material;
mod ui_material_pipeline;
mod ui_mesh;
pub mod ui_texture_slice_pipeline;

#[cfg(feature = "bevy_ui_debug")]
mod debug_overlay;

use bevy_camera::visibility::InheritedVisibility;
use bevy_camera::{Camera, Camera2d, Camera3d, CameraOutputMode, RenderTarget};
use bevy_reflect::prelude::ReflectDefault;
use bevy_reflect::Reflect;
use bevy_render::camera::{extract_cameras, CameraMainPassTextureFormats};
use bevy_shader::{load_shader_library, Shader};
use bevy_sprite_render::text_group::{
    TextGradientSpan, TextGroupCache, TextGroupEffects, TextGroupPlugin, TextGroupStyleQuery,
};
use bevy_sprite_render::{prepare_srgb_sprite_textures, SpriteAssetEvents};
use bevy_text::{InheritedTextOpacity, TextOpacity};
use bevy_ui::widget::{
    ImageNode, ImageNodeSize, NodeImageMode, TextOutline, TextScroll, TextShadow, ViewportNode,
};
use bevy_ui::{
    CalculatedClip, ComputedNode, ComputedStackIndex, ComputedUiRenderTargetInfo,
    ComputedUiTargetCamera, Display, Node, OuterColor, Outline, ResolvedBorderRadius, TextGradient,
    UiGlobalTransform, VisualBox,
};
use bevy_utils::once;

use bevy_app::prelude::*;
use bevy_asset::{embedded_asset, load_embedded_asset, AssetEvent, AssetId, Assets, Handle};
use bevy_color::{Alpha, ColorToComponents, LinearRgba};
use bevy_core_pipeline::schedule::{Core2d, Core2dSystems, Core3d, Core3dSystems};
use bevy_core_pipeline::upscaling::{has_separate_output, upscaling};
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::IntoScheduleConfigs;
use bevy_ecs::system::SystemParam;
use bevy_image::{prelude::*, AtlasRegion, TRANSPARENT_IMAGE_HANDLE};
use bevy_math::{Affine2, FloatOrd, Mat4, Rect, UVec4, Vec2, Vec3};
use bevy_render::{
    render_asset::RenderAssets,
    render_phase::{
        sort_phase_system, DrawFunctions, PhaseItem, PhaseItemExtraIndex, ViewSortedRenderPhases,
    },
    render_resource::*,
    renderer::{RenderDevice, RenderQueue},
    sync_world::{MainEntity, RenderEntity, TemporaryRenderEntity},
    texture::GpuImage,
    view::{ExtractedView, RetainedViewEntity, ViewUniforms},
    Extract, ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_sprite::BorderRect;
#[cfg(feature = "bevy_ui_debug")]
pub use debug_overlay::{GlobalUiDebugOptions, UiDebugOptions};

use surface::gradient::{color_space_id, GpuColorStop, GradientExtractor};
use surface::SurfacePlugin;

use bevy_platform::collections::{HashMap, HashSet};
use bevy_text::{
    text_effect_outline_extent, text_effect_shadow_offset, ComputedTextBlock, EditableText,
    EditableTextPlaceholderColor, PositionedGlyph, Strikethrough, StrikethroughColor,
    TextBackgroundColor, TextColor, TextCursorStyle, TextEffectLayer, TextEntity, TextFont,
    TextLayoutInfo, TextPaintOrder, Underline, UnderlineColor,
};
use bevy_transform::components::GlobalTransform;
use box_shadow::BoxShadowPlugin;
use bytemuck::{Pod, Zeroable};
use core::ops::Range;
use smallvec::SmallVec;

pub use pipeline::*;
pub use render_pass::*;
pub use ui_material_pipeline::*;
use ui_texture_slice_pipeline::UiTextureSlicerPlugin;

use crate::clipping::{clip_polygon, clip_polygon_to_band, rect_without_hole, rounded_inner_rect};
use crate::kept::{AddListableDraw, KeptBindGroup, UiLayers, Uploaded};
use crate::text::{
    calculate_text_scroll_clip, extract_preedit_underlines, extract_text_cursor, text_ink,
};
use crate::ui_mesh::UiMesh;

pub mod prelude {
    #[cfg(feature = "bevy_ui_debug")]
    pub use crate::debug_overlay::{GlobalUiDebugOptions, UiDebugOptions};

    pub use crate::{
        ui_material::*, ui_material_pipeline::UiMaterialPlugin, BoxShadowSamples, UiAntiAlias,
        UiCachedSurfaces, UiShaderVariants,
    };
}

/// Local Z offsets of "extracted nodes" for a given entity. These exist to allow rendering multiple "extracted nodes"
/// for a given source entity (ex: render both a background color _and_ a custom material for a given node).
///
/// When possible these offsets should be defined in _this_ module to ensure z-index coordination across contexts.
/// When this is _not_ possible, pick a suitably unique index unlikely to clash with other things (ex: `0.1826823` not `0.1`).
///
/// Offsets should be unique for a given node entity to avoid z fighting.
/// These should pretty much _always_ be larger than -0.5 and smaller than 0.5 to avoid clipping into nodes
/// above / below the current node in the stack.
///
/// A z-index of 0.0 is the baseline, which is used as the primary "background color" of the node.
///
/// Note that nodes "stack" on each other, so a negative offset on the node above could clip _into_
/// a positive offset on a node below.
pub mod stack_z_offsets {
    pub const BOX_SHADOW: f32 = -0.1;
    pub const BACKGROUND_COLOR: f32 = 0.0;
    pub const OUTER_COLOR: f32 = 0.005;
    pub const OUTLINE: f32 = 0.01;
    pub const IMAGE: f32 = 0.04;
    pub const MATERIAL: f32 = 0.05;
    pub const TEXT_SELECTION: f32 = 0.055;
    pub const TEXT_OUTLINE: f32 = 0.059;
    pub const TEXT: f32 = 0.06;
    pub const TEXT_STRIKETHROUGH: f32 = 0.07;
    pub const TEXT_CURSOR: f32 = 0.08;
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, SystemSet)]
pub enum RenderUiSystems {
    ExtractCameraViews,
    ExtractBoxShadows,
    ExtractBackgrounds,
    ExtractImages,
    ExtractTextureSlice,
    ExtractOutlines,
    ExtractViewportNodes,
    ExtractTextBackgrounds,
    ExtractTextShadows,
    ExtractText,
    ExtractCursor,
    ExtractDebug,
}

/// Marker for controlling whether UI is rendered with or without anti-aliasing
/// in a camera. By default, UI is always anti-aliased.
///
/// **Note:** This does not affect text anti-aliasing. For that, use the `font_smoothing` property of the [`TextFont`](bevy_text::TextFont) component.
///
/// ```
/// use bevy_camera::prelude::*;
/// use bevy_ecs::prelude::*;
/// use bevy_ui::prelude::*;
/// use bevy_ui_render::prelude::*;
///
/// fn spawn_camera(mut commands: Commands) {
///     commands.spawn((
///         Camera2d,
///         // This will cause all UI in this camera to be rendered without
///         // anti-aliasing
///         UiAntiAlias::Off,
///     ));
/// }
/// ```
#[derive(Component, Clone, Copy, Default, Debug, Reflect, Eq, PartialEq)]
#[reflect(Component, Default, PartialEq, Clone)]
pub enum UiAntiAlias {
    /// UI will render with anti-aliasing
    #[default]
    On,
    /// UI will render without anti-aliasing
    Off,
}

/// Selects cheaper shaders for the parts of a camera's UI that do not need the
/// general one.
///
/// Every variant keeps geometry, antialiasing and color conversion. Measured
/// differences from the general shaders stay within two 8-bit steps on a few
/// dozen pixels of a full screen. A specialized pipeline is used once it has
/// compiled, and nodes it cannot draw keep the general shader. Cameras without this component
/// use [`Self::FULL`].
#[derive(Component, Clone, Copy, Debug, Reflect, Eq, PartialEq)]
#[reflect(Component, Default, PartialEq, Clone)]
pub struct UiShaderVariants {
    /// Build stretched, axis-aligned nine-slice images on the CPU instead of
    /// slicing per fragment. Tiling, rotation or shear, tiny or invalid patches
    /// and textures with mips or nearest filtering keep the general shader.
    /// Eligible images can still differ by interpolation rounding.
    pub cpu_slices: bool,
    /// Draw fills with shaders specialized for plain and rounded rectangles.
    /// Borders, gradients and shadows keep the general shader.
    pub surfaces: bool,
    /// Draw images without rounded corners or borders with a shader that skips
    /// shape coverage.
    pub images: bool,
    /// With [`Self::images`], sample untransformed images that land exactly on
    /// the pixel grid without explicit gradients.
    pub aligned_images: bool,
    /// Let the driver use reduced precision for sampled colors and the gamma
    /// conversion in fragment shaders; coordinates and coverage keep full
    /// precision. Measured only on an Adreno 506, where it changed colors by up
    /// to four 8-bit steps.
    ///
    /// This is a hard requirement, not a hint: without the
    /// `bevy_render/experimental_relaxed_precision` feature, or off Vulkan with
    /// SPIR-V passthrough, the pipelines fail and the camera's UI is not drawn.
    pub relaxed_colors: bool,
}

impl UiShaderVariants {
    pub const FULL: Self = Self {
        cpu_slices: false,
        surfaces: false,
        images: false,
        aligned_images: false,
        relaxed_colors: false,
    };
    pub const SURFACES: Self = Self {
        surfaces: true,
        ..Self::FULL
    };
    pub const IMAGES: Self = Self {
        images: true,
        ..Self::FULL
    };
    /// Both shape specializations; the remaining fields stay opt-in.
    pub const ALL: Self = Self {
        surfaces: true,
        images: true,
        ..Self::FULL
    };
}

impl Default for UiShaderVariants {
    fn default() -> Self {
        Self::FULL
    }
}

/// Number of shadow samples.
/// A larger value will result in higher quality shadows.
/// Default is 4, values higher than ~10 offer diminishing returns.
///
/// ```
/// use bevy_camera::prelude::*;
/// use bevy_ecs::prelude::*;
/// use bevy_ui::prelude::*;
/// use bevy_ui_render::prelude::*;
///
/// fn spawn_camera(mut commands: Commands) {
///     commands.spawn((
///         Camera2d,
///         BoxShadowSamples(6),
///     ));
/// }
/// ```
#[derive(Component, Clone, Copy, Debug, Reflect, Eq, PartialEq)]
#[reflect(Component, Default, PartialEq, Clone)]
pub struct BoxShadowSamples(pub u32);

impl Default for BoxShadowSamples {
    fn default() -> Self {
        Self(4)
    }
}

#[derive(Default)]
pub struct UiRenderPlugin;

#[derive(Resource)]
struct SrgbUiCompositeShader {
    _handle: Handle<Shader>,
}

impl Plugin for UiRenderPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<TextGroupPlugin>() {
            app.add_plugins(TextGroupPlugin);
        }
        load_shader_library!(app, "ui.wgsl");
        embedded_asset!(app, "srgb_ui_composite.wgsl");
        app.insert_resource(SrgbUiCompositeShader {
            _handle: load_embedded_asset!(app, "srgb_ui_composite.wgsl"),
        });

        #[cfg(feature = "bevy_ui_debug")]
        app.init_resource::<GlobalUiDebugOptions>();

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app
            .init_gpu_resource::<SpecializedRenderPipelines<UiPipeline>>()
            .init_gpu_resource::<UiPipelineVariants>()
            .init_gpu_resource::<SpecializedRenderPipelines<SrgbUiCompositePipeline>>()
            .init_gpu_resource::<ImageNodeBindGroups>()
            .init_gpu_resource::<UiMesh<UiVertex>>()
            .init_gpu_resource::<UiLayers>()
            .add_observer(kept::forget_layers)
            .init_resource::<ExtractedUiNodes>()
            .allow_ambiguous_resource::<ExtractedUiNodes>()
            .init_resource::<UiItemEntityPool>()
            .allow_ambiguous_resource::<UiItemEntityPool>()
            .init_resource::<DrawFunctions<TransparentUi>>()
            .init_resource::<ViewSortedRenderPhases<TransparentUi>>()
            .allow_ambiguous_resource::<ViewSortedRenderPhases<TransparentUi>>()
            .add_listable_draw::<DrawUi>()
            .configure_sets(
                ExtractSchedule,
                (
                    RenderUiSystems::ExtractCameraViews,
                    RenderUiSystems::ExtractBoxShadows,
                    RenderUiSystems::ExtractBackgrounds,
                    RenderUiSystems::ExtractImages,
                    RenderUiSystems::ExtractTextureSlice,
                    RenderUiSystems::ExtractOutlines,
                    RenderUiSystems::ExtractTextBackgrounds,
                    RenderUiSystems::ExtractTextShadows,
                    RenderUiSystems::ExtractText,
                    RenderUiSystems::ExtractCursor,
                    RenderUiSystems::ExtractDebug,
                )
                    .chain(),
            )
            .add_systems(RenderStartup, init_ui_pipeline)
            .add_systems(
                ExtractSchedule,
                (
                    extract_ui_camera_view
                        .after(extract_cameras)
                        .in_set(RenderUiSystems::ExtractCameraViews),
                    extract_uinode_outer_colors.in_set(RenderUiSystems::ExtractBackgrounds),
                    extract_uinode_images.in_set(RenderUiSystems::ExtractImages),
                    extract_uinode_outlines.in_set(RenderUiSystems::ExtractOutlines),
                    extract_viewport_nodes.in_set(RenderUiSystems::ExtractViewportNodes),
                    extract_text_decorations.in_set(RenderUiSystems::ExtractTextBackgrounds),
                    extract_text_shadows.in_set(RenderUiSystems::ExtractTextShadows),
                    extract_text_sections.in_set(RenderUiSystems::ExtractText),
                    extract_text_cursor.in_set(RenderUiSystems::ExtractCursor),
                    extract_preedit_underlines.in_set(RenderUiSystems::ExtractCursor),
                    #[cfg(feature = "bevy_ui_debug")]
                    debug_overlay::extract_debug_overlay.in_set(RenderUiSystems::ExtractDebug),
                ),
            )
            .add_systems(
                Render,
                (
                    queue_uinodes.in_set(RenderSystems::Queue),
                    queue_srgb_ui_composite_pipelines.in_set(RenderSystems::Queue),
                    sort_phase_system::<TransparentUi>.in_set(RenderSystems::PhaseSort),
                    prepare_srgb_ui_textures
                        .in_set(RenderSystems::PrepareResources)
                        .after(prepare_srgb_sprite_textures),
                    kept::prepare_layers
                        .in_set(RenderSystems::PrepareBindGroups)
                        .before(prepare_uinodes)
                        .before(ui_texture_slice_pipeline::prepare_ui_slices),
                    prepare_uinodes.in_set(RenderSystems::PrepareBindGroups),
                    release_ui_item_entities.in_set(RenderSystems::Cleanup),
                    prepare_srgb_ui_composite_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                ),
            )
            .add_systems(
                Core2d,
                (ui_pass, srgb_ui_composite_pass.run_if(has_separate_output))
                    .chain()
                    .after(Core2dSystems::PostProcess)
                    .before(upscaling),
            )
            .add_systems(
                Core3d,
                (ui_pass, srgb_ui_composite_pass)
                    .chain()
                    .after(Core3dSystems::PostProcess)
                    .before(upscaling),
            );

        app.add_plugins(UiTextureSlicerPlugin);
        app.add_plugins(SurfacePlugin);
        app.add_plugins(BoxShadowPlugin);
        app.add_plugins(pictures::PicturesPlugin);
        #[cfg(feature = "gles2")]
        app.add_plugins(gles2::Gles2UiPlugin);
    }
}

#[derive(SystemParam)]
pub struct UiCameraMap<'w, 's> {
    mapping: Query<'w, 's, RenderEntity>,
    covers: covers::UiCovers<'w, 's>,
}

impl<'w, 's> UiCameraMap<'w, 's> {
    /// Creates a [`UiCameraMapper`] for performing repeated camera-to-render-entity lookups.
    ///
    /// The last successful mapping is cached to avoid redundant queries.
    pub fn get_mapper(&'w self) -> UiCameraMapper<'w, 's> {
        UiCameraMapper {
            mapping: &self.mapping,
            covers: self.covers.collect(),
            camera_entity: Entity::PLACEHOLDER,
            render_entity: Entity::PLACEHOLDER,
        }
    }
}

/// Helper for mapping UI target camera entities to their corresponding render entities,
/// with caching to avoid repeated lookups for the same camera.
pub struct UiCameraMapper<'w, 's> {
    mapping: &'w Query<'w, 's, RenderEntity>,
    covers: Vec<covers::Cover>,
    /// Cached camera entity from the last successful `map` call.
    camera_entity: Entity,
    /// Cached camera entity from the last successful `map` call.
    render_entity: Entity,
}

impl<'w, 's> UiCameraMapper<'w, 's> {
    /// Returns the render entity corresponding to the given [`ComputedUiTargetCamera`]'s camera, or none if no corresponding entity was found.
    pub fn map(&mut self, computed_target: &ComputedUiTargetCamera) -> Option<Entity> {
        let camera_entity = computed_target.get()?;
        if self.camera_entity != camera_entity {
            let new_render_camera_entity = self.mapping.get(camera_entity).ok()?;
            self.render_entity = new_render_camera_entity;
            self.camera_entity = camera_entity;
        }

        Some(self.render_entity)
    }

    /// Like [`Self::map`], but also none where a [`UiCover`](bevy_ui::UiCover) in front hides all of the given
    /// rectangle, which has its center at the origin of `transform`. The clip leaves out the sides
    /// of it that covers hide.
    pub fn map_uncovered(
        &mut self,
        computed_target: &ComputedUiTargetCamera,
        stack_index: &ComputedStackIndex,
        clip: Option<&CalculatedClip>,
        transform: impl Into<Affine2>,
        size: Vec2,
    ) -> Option<(Entity, Option<CalculatedClip>)> {
        let mut clip = clip.cloned();
        if !self.covers.is_empty() {
            let camera = computed_target.get()?;
            let rest =
                covers::uncovered(&self.covers, camera, stack_index, transform.into(), size)?;
            if rest != covers::EVERYWHERE {
                clip.get_or_insert_default()
                    .push_rect(rest, Affine2::IDENTITY);
            }
        }
        Some((self.map(computed_target)?, clip))
    }

    /// Like [`Self::map`], but also none where the clip or covers hide all of a text's ink, given as
    /// by [`text_ink`]. Texts are not cut.
    fn map_text(
        &mut self,
        computed_target: &ComputedUiTargetCamera,
        stack_index: &ComputedStackIndex,
        clip: Option<&CalculatedClip>,
        (transform, size): (Affine2, Vec2),
    ) -> Option<Entity> {
        if clipping::rect_is_clipped(clip, transform, size) {
            return None;
        }
        let (camera, _) =
            self.map_uncovered(computed_target, stack_index, None, transform, size)?;
        Some(camera)
    }

    /// Returns the cached camera entity from the last successful `map` call.
    pub fn current_camera(&self) -> Entity {
        self.camera_entity
    }
}

pub struct ExtractedUiNode {
    pub z_order: f32,
    pub image: AssetId<Image>,
    pub clip: Option<CalculatedClip>,
    /// Render world entity of the extracted camera corresponding to this node's target camera.
    pub extracted_camera_entity: Entity,
    pub item: ExtractedUiItem,
    pub main_entity: MainEntity,
    pub render_entity: Entity,
    pub transform: Affine2,
}

/// The type of UI node.
/// This is used to determine how to render the UI node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NodeType {
    Rect,
    Viewport,
    /// The viewport of a camera with [`CameraOutputMode::Direct`].
    DirectViewport,
    Inverted,
    Outline,
}

pub enum ExtractedUiItem {
    Node {
        color: LinearRgba,
        rect: Rect,
        atlas_scaling: Option<Vec2>,
        flip_x: bool,
        flip_y: bool,
        /// Border radius of the UI node.
        /// Ordering: top left, top right, bottom right, bottom left.
        border_radius: ResolvedBorderRadius,
        /// Border thickness of the UI node.
        /// Ordering: left, top, right, bottom.
        border: BorderRect,
        node_type: NodeType,
    },
    /// A contiguous sequence of text glyphs from the same section
    Glyphs {
        /// Indices into [`ExtractedUiNodes::glyphs`]
        range: Range<usize>,
    },
}

pub struct ExtractedGlyph {
    pub color: LinearRgba,
    pub translation: Vec2,
    pub rect: Rect,
    /// Text mask and effect selection; color is the paint for this layer.
    pub flags: u32,
    /// Index into [`ExtractedUiNodes::glyph_gradients`] for the part of a
    /// gradient fill this glyph draws. Its color is then ignored.
    pub gradient: Option<u32>,
}

#[derive(Resource, Default)]
pub struct ExtractedUiNodes {
    pub uinodes: Vec<ExtractedUiNode>,
    pub glyphs: Vec<ExtractedGlyph>,
    pub glyph_gradients: Vec<TextGradientSpan>,
}

impl ExtractedUiNodes {
    pub fn clear(&mut self) {
        self.uinodes.clear();
        self.glyphs.clear();
        self.glyph_gradients.clear();
    }
}

/// Render entities that carry the batches of UI items, handed out in extraction order.
///
/// They are reused every frame: spawning and despawning one per item costs more than queueing it. A
/// batch left from an earlier frame is never drawn, because items are queued with an empty batch range.
/// Any other component a draw function reads must be written in the frame that queues the item.
#[derive(SystemParam)]
pub struct UiItemEntities<'w, 's> {
    commands: Commands<'w, 's>,
    pool: ResMut<'w, UiItemEntityPool>,
}

impl UiItemEntities<'_, '_> {
    /// An entity that no other item of this frame has.
    pub fn next(&mut self) -> Entity {
        let UiItemEntityPool { entities, used } = &mut *self.pool;
        if *used == entities.len() {
            entities.push(self.commands.spawn_empty().id());
        }
        *used += 1;
        entities[*used - 1]
    }
}

#[derive(Resource, Default)]
pub struct UiItemEntityPool {
    entities: Vec<Entity>,
    used: usize,
}

fn release_ui_item_entities(mut pool: ResMut<UiItemEntityPool>) {
    pool.used = 0;
}

pub fn extract_uinode_outer_colors(
    mut entities: UiItemEntities,
    mut extracted_uinodes: ResMut<ExtractedUiNodes>,
    uinode_query: Extract<
        Query<(
            Entity,
            &ComputedNode,
            &ComputedStackIndex,
            &UiGlobalTransform,
            &InheritedVisibility,
            Option<&CalculatedClip>,
            &ComputedUiTargetCamera,
            &OuterColor,
        )>,
    >,
    camera_map: Extract<UiCameraMap>,
) {
    let mut camera_mapper = camera_map.get_mapper();
    for (entity, node, stack, transform, visibility, clip, camera, color) in &uinode_query {
        if !visibility.get()
            || color.is_fully_transparent()
            || node.is_empty()
            || clipping::rect_is_clipped(clip, transform.into(), node.size())
        {
            continue;
        }
        let Some((camera, clip)) =
            camera_mapper.map_uncovered(camera, stack, clip, transform, node.size())
        else {
            continue;
        };
        extracted_uinodes.uinodes.push(ExtractedUiNode {
            render_entity: entities.next(),
            z_order: stack.0 as f32 + stack_z_offsets::OUTER_COLOR,
            clip,
            image: AssetId::default(),
            extracted_camera_entity: camera,
            transform: transform.into(),
            main_entity: entity.into(),
            item: ExtractedUiItem::Node {
                color: color.0.into(),
                rect: Rect {
                    min: Vec2::ZERO,
                    max: node.size(),
                },
                atlas_scaling: None,
                flip_x: false,
                flip_y: false,
                border: BorderRect::ZERO,
                border_radius: node.border_radius(),
                node_type: NodeType::Inverted,
            },
        });
    }
}

pub fn extract_uinode_images(
    mut entities: UiItemEntities,
    mut extracted_uinodes: ResMut<ExtractedUiNodes>,
    texture_atlases: Extract<Res<Assets<TextureAtlasLayout>>>,
    uinode_query: Extract<
        Query<(
            Entity,
            &ComputedNode,
            &ComputedStackIndex,
            &UiGlobalTransform,
            &InheritedVisibility,
            Option<&CalculatedClip>,
            &ComputedUiTargetCamera,
            &ImageNode,
            &ImageNodeSize,
        )>,
    >,
    camera_map: Extract<UiCameraMap>,
) {
    let mut camera_mapper = camera_map.get_mapper();
    for (
        entity,
        uinode,
        stack_index,
        transform,
        inherited_visibility,
        clip,
        camera,
        image,
        image_size,
    ) in &uinode_query
    {
        let visual_box = match image.visual_box {
            VisualBox::ContentBox => uinode.content_box(),
            VisualBox::PaddingBox => uinode.padding_box(),
            VisualBox::BorderBox => uinode.border_box(),
        };
        // Skip invisible images
        if !inherited_visibility.get()
            || image.color.is_fully_transparent()
            || image.image.id() == TRANSPARENT_IMAGE_HANDLE.id()
            || image.image_mode.uses_slices()
            || visual_box.size().cmple(Vec2::ZERO).any()
            || clipping::rect_is_clipped(clip, transform.into(), uinode.size())
        {
            continue;
        }

        let Some((extracted_camera_entity, clip)) =
            camera_mapper.map_uncovered(camera, stack_index, clip, transform, uinode.size())
        else {
            continue;
        };

        let mut size = if matches!(image.image_mode, NodeImageMode::Auto) {
            let source = image_size.size().as_vec2();
            if source.cmple(Vec2::ZERO).any() {
                visual_box.size()
            } else {
                source * (visual_box.size() / source).min_element()
            }
        } else {
            visual_box.size()
        };

        let region = image
            .texture_atlas
            .as_ref()
            .and_then(|atlas| atlas.region(&texture_atlases, image.rect));
        let mut center = visual_box.center();
        let mut border_radius = uinode.border_radius;
        if let Some(region) = region.filter(AtlasRegion::is_trimmed) {
            let (quad, offset) = region.quad(size, image.flip_x, image.flip_y);
            if quad.cmpeq(Vec2::ZERO).any() {
                continue;
            }
            if border_radius != ResolvedBorderRadius::ZERO {
                once!(tracing::warn!(
                    "Rounded corners do not cut trimmed atlas pictures"
                ));
                border_radius = ResolvedBorderRadius::ZERO;
            }
            size = quad;
            center += offset;
        }

        let image_transform = Affine2::from(*transform) * Affine2::from_translation(center);
        let (rect, atlas_scaling) = match region.map(|region| region.texture).or(image.rect) {
            Some(texture) => {
                let scaling = size / texture.size();
                let rect = Rect {
                    min: texture.min * scaling,
                    max: texture.max * scaling,
                };
                (rect, Some(scaling))
            }
            None => (Rect::from_corners(Vec2::ZERO, size), None),
        };

        extracted_uinodes.uinodes.push(ExtractedUiNode {
            z_order: stack_index.0 as f32 + stack_z_offsets::IMAGE,
            render_entity: entities.next(),
            clip,
            image: image.image.id(),
            extracted_camera_entity,
            transform: image_transform,
            item: ExtractedUiItem::Node {
                color: image.color.into(),
                rect,
                atlas_scaling,
                flip_x: image.flip_x,
                flip_y: image.flip_y,
                border: BorderRect::ZERO,
                border_radius,
                node_type: NodeType::Rect,
            },
            main_entity: entity.into(),
        });
    }
}

pub fn extract_uinode_outlines(
    mut entities: UiItemEntities,
    mut extracted_uinodes: ResMut<ExtractedUiNodes>,
    uinode_query: Extract<
        Query<(
            Entity,
            Option<&Node>,
            &ComputedNode,
            &ComputedStackIndex,
            &UiGlobalTransform,
            &InheritedVisibility,
            Option<&CalculatedClip>,
            &ComputedUiTargetCamera,
            &Outline,
        )>,
    >,
    camera_map: Extract<UiCameraMap>,
) {
    let image = AssetId::<Image>::default();
    let mut camera_mapper = camera_map.get_mapper();

    for (
        entity,
        node,
        computed_node,
        stack_index,
        transform,
        inherited_visibility,
        maybe_clip,
        camera,
        outline,
    ) in &uinode_query
    {
        if !inherited_visibility.get()
            || node.is_some_and(|node| node.display == Display::None)
            || computed_node.outline_width() <= 0.
            || outline.color.is_fully_transparent()
        {
            continue;
        }
        let outline_size = computed_node.outlined_node_size();
        if clipping::rect_is_clipped(maybe_clip, transform.into(), outline_size) {
            continue;
        }
        let Some((extracted_camera_entity, clip)) =
            camera_mapper.map_uncovered(camera, stack_index, maybe_clip, transform, outline_size)
        else {
            continue;
        };
        extracted_uinodes.uinodes.push(ExtractedUiNode {
            z_order: stack_index.0 as f32 + stack_z_offsets::OUTLINE,
            render_entity: entities.next(),
            image,
            clip,
            extracted_camera_entity,
            transform: transform.into(),
            item: ExtractedUiItem::Node {
                color: outline.color.into(),
                rect: Rect {
                    max: outline_size,
                    ..Default::default()
                },
                atlas_scaling: None,
                flip_x: false,
                flip_y: false,
                border: BorderRect::all(computed_node.outline_width()),
                border_radius: computed_node.outline_radius(),
                node_type: NodeType::Outline,
            },
            main_entity: entity.into(),
        });
    }
}

/// The UI camera is "moved back" by this many units (plus the [`UI_CAMERA_TRANSFORM_OFFSET`]) and also has a view
/// distance of this many units. This ensures that with a left-handed projection,
/// as ui elements are "stacked on top of each other", they are within the camera's view
/// and have room to grow.
// TODO: Consider computing this value at runtime based on the maximum z-value.
const UI_CAMERA_FAR: f32 = 1000.0;

// This value is subtracted from the far distance for the camera's z-position to ensure nodes at z == 0.0 are rendered
// TODO: Evaluate if we still need this.
const UI_CAMERA_TRANSFORM_OFFSET: f32 = -0.1;

/// The ID of the subview associated with a camera on which UI is to be drawn.
///
/// When UI is present, cameras extract to two views: the main 2D/3D one and a
/// UI one. The main 2D or 3D camera gets subview 0, and the corresponding UI
/// camera gets this subview, 1.
const UI_CAMERA_SUBVIEW: u32 = 1;

/// A render-world component that lives on the main render target view and
/// specifies the corresponding UI view.
///
/// For example, if UI is being rendered to a 3D camera, this component lives on
/// the 3D camera and contains the entity corresponding to the UI view.
#[derive(Component)]
/// Entity id of the temporary render entity with the corresponding extracted UI view.
pub struct UiCameraView(pub Entity);

/// A render-world component that lives on the UI view and specifies the
/// corresponding main render target view.
///
/// For example, if the UI is being rendered to a 3D camera, this component
/// lives on the UI view and contains the entity corresponding to the 3D camera.
///
/// This is the inverse of [`UiCameraView`].
#[derive(Component)]
pub struct UiViewTarget(pub Entity);

/// Extracts all UI elements associated with a camera into the render world.
pub fn extract_ui_camera_view(
    mut commands: Commands,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    query: Extract<
        Query<
            (
                Entity,
                RenderEntity,
                &Camera,
                Option<&UiAntiAlias>,
                Option<&BoxShadowSamples>,
                Option<&UiShaderVariants>,
                Has<UiCachedSurfaces>,
            ),
            Or<(With<Camera2d>, With<Camera3d>)>,
        >,
    >,
    main_pass_formats: Res<CameraMainPassTextureFormats>,
    mut live_entities: Local<HashSet<RetainedViewEntity>>,
) {
    live_entities.clear();

    for (
        main_entity,
        render_entity,
        camera,
        ui_anti_alias,
        shadow_samples,
        variants,
        cached_surfaces,
    ) in &query
    {
        // ignore inactive cameras and those that draw no UI
        if !camera.is_active || matches!(camera.output_mode, CameraOutputMode::Direct) {
            commands
                .get_entity(render_entity)
                .expect("Camera entity wasn't synced.")
                .remove::<(
                    UiCameraView,
                    UiAntiAlias,
                    BoxShadowSamples,
                    UiShaderVariants,
                )>();
            continue;
        }

        if let (Some(physical_viewport_rect), Some(_viewport_size), Some(target_size)) = (
            camera.physical_viewport_rect(),
            camera.physical_viewport_size(),
            camera.physical_target_size(),
        ) && target_size.x != 0
            && target_size.y != 0
        {
            let Some(target_format) = main_pass_formats.get(&render_entity).copied() else {
                commands
                    .get_entity(render_entity)
                    .expect("Camera entity wasn't synced.")
                    .remove::<(
                        UiCameraView,
                        UiAntiAlias,
                        BoxShadowSamples,
                        UiShaderVariants,
                    )>();
                continue;
            };
            let variants = variants.copied().unwrap_or_default();

            // use a projection matrix with the origin in the top left instead of the bottom left that comes with OrthographicProjection
            let projection_matrix = Mat4::orthographic_rh(
                0.0,
                physical_viewport_rect.width() as f32,
                physical_viewport_rect.height() as f32,
                0.0,
                0.0,
                UI_CAMERA_FAR,
            );
            // We use `UI_CAMERA_SUBVIEW` here so as not to conflict with the
            // main 3D or 2D camera, which will have subview index 0.
            let retained_view_entity =
                RetainedViewEntity::new(main_entity.into(), None, UI_CAMERA_SUBVIEW);
            // Creates the UI view.
            let ui_camera_view = commands
                .spawn((
                    ExtractedView {
                        retained_view_entity,
                        clip_from_view: projection_matrix,
                        world_from_view: GlobalTransform::from_xyz(
                            0.0,
                            0.0,
                            UI_CAMERA_FAR + UI_CAMERA_TRANSFORM_OFFSET,
                        ),
                        clip_from_world: None,
                        target_format,
                        viewport: UVec4::from((
                            physical_viewport_rect.min,
                            physical_viewport_rect.size(),
                        )),
                        color_grading: Default::default(),
                        invert_culling: false,
                    },
                    // Link to the main camera view.
                    UiViewTarget(render_entity),
                    TemporaryRenderEntity,
                    variants,
                ))
                .id();
            if cached_surfaces {
                commands.entity(ui_camera_view).insert(UiCachedSurfaces);
            }

            let mut entity_commands = commands
                .get_entity(render_entity)
                .expect("Camera entity wasn't synced.");
            // Link from the main 2D/3D camera view to the UI view.
            entity_commands.insert(UiCameraView(ui_camera_view));
            // Always insert defaults too: removing an override must not leave the
            // previous frame's reference/optimized choice in the render world.
            entity_commands.insert(variants);
            if let Some(ui_anti_alias) = ui_anti_alias {
                entity_commands.insert(*ui_anti_alias);
            }
            if let Some(shadow_samples) = shadow_samples {
                entity_commands.insert(*shadow_samples);
            }
            transparent_render_phases.prepare_for_new_frame(retained_view_entity);

            live_entities.insert(retained_view_entity);
        }
    }

    transparent_render_phases.retain(|entity, _| live_entities.contains(entity));
}

pub fn extract_viewport_nodes(
    mut entities: UiItemEntities,
    mut extracted_uinodes: ResMut<ExtractedUiNodes>,
    camera_query: Extract<Query<(&Camera, &RenderTarget)>>,
    uinode_query: Extract<
        Query<(
            Entity,
            &ComputedNode,
            &ComputedStackIndex,
            &UiGlobalTransform,
            &InheritedVisibility,
            Option<&CalculatedClip>,
            &ComputedUiTargetCamera,
            &ViewportNode,
        )>,
    >,
    camera_map: Extract<UiCameraMap>,
) {
    let mut camera_mapper = camera_map.get_mapper();
    for (
        entity,
        uinode,
        stack_index,
        transform,
        inherited_visibility,
        clip,
        camera,
        viewport_node,
    ) in &uinode_query
    {
        // Skip invisible images
        if !inherited_visibility.get() || uinode.is_empty() {
            continue;
        }

        let Some((extracted_camera_entity, clip)) =
            camera_mapper.map_uncovered(camera, stack_index, clip, transform, uinode.size())
        else {
            continue;
        };
        let Some(camera_entity) = viewport_node.camera else {
            continue;
        };

        let Ok((camera, render_target)) = camera_query.get(camera_entity) else {
            continue;
        };
        let Some(image) = render_target.as_image() else {
            continue;
        };

        extracted_uinodes.uinodes.push(ExtractedUiNode {
            z_order: stack_index.0 as f32 + stack_z_offsets::IMAGE,
            render_entity: entities.next(),
            clip,
            image: image.id(),
            extracted_camera_entity,
            transform: transform.into(),
            item: ExtractedUiItem::Node {
                color: LinearRgba::WHITE,
                rect: Rect {
                    min: Vec2::ZERO,
                    max: uinode.size,
                },
                atlas_scaling: None,
                flip_x: false,
                flip_y: false,
                border: uinode.border(),
                border_radius: uinode.border_radius(),
                node_type: match camera.output_mode {
                    CameraOutputMode::Direct => NodeType::DirectViewport,
                    _ => NodeType::Viewport,
                },
            },
            main_entity: entity.into(),
        });
    }
}

pub fn extract_text_sections(
    mut entities: UiItemEntities,
    mut groups: ResMut<TextGroupCache>,
    group_styles: Extract<Query<TextGroupStyleQuery>>,
    images: Extract<Res<Assets<Image>>>,
    mut extracted_uinodes: ResMut<ExtractedUiNodes>,
    uinode_query: Extract<
        Query<(
            Entity,
            &ComputedNode,
            &ComputedStackIndex,
            &UiGlobalTransform,
            &InheritedVisibility,
            Option<&CalculatedClip>,
            &ComputedUiTargetCamera,
            &ComputedTextBlock,
            &TextColor,
            Ref<TextLayoutInfo>,
            (
                Option<&TextOpacity>,
                Option<&InheritedTextOpacity>,
                Option<&TextShadow>,
                Option<&TextOutline>,
            ),
            Option<&TextScroll>,
            Option<&TextCursorStyle>,
            Option<&EditableTextPlaceholderColor>,
            (Has<EditableText>, &TextFont, &ComputedUiRenderTargetInfo),
        )>,
    >,
    text_styles: Extract<Query<&TextColor>>,
    text_gradients: Extract<Query<&TextGradient>>,
    camera_map: Extract<UiCameraMap>,
    mut gradient_scratch: Local<TextGradientScratch>,
) {
    let mut camera_mapper = camera_map.get_mapper();
    for (
        entity,
        uinode,
        stack_index,
        global_transform,
        inherited_visibility,
        maybe_clip,
        camera,
        computed_block,
        text_color,
        text_layout_info,
        (opacity, inherited_opacity, maybe_shadow, maybe_outline),
        text_scroll,
        cursor_style,
        placeholder_color,
        (editable, text_font, target),
    ) in &uinode_query
    {
        // Skip if not visible or if size is set to zero (e.g. when a parent is set to `Display::None`)
        if !inherited_visibility.get() || uinode.is_empty() {
            continue;
        }

        let ink = text_ink(uinode, &text_layout_info, global_transform);
        let Some(extracted_camera_entity) =
            camera_mapper.map_text(camera, stack_index, maybe_clip, ink)
        else {
            // Whole again as soon as nothing covers or clips it.
            groups.keep_cached(entity);
            continue;
        };

        let transform = Affine2::from(*global_transform)
            * Affine2::from_translation(
                uinode.content_box().min - text_scroll.map_or(Vec2::ZERO, |s| s.0),
            );

        let clip = calculate_text_scroll_clip(text_scroll, maybe_clip, uinode, global_transform);
        let paint_order =
            maybe_outline.map_or(TextPaintOrder::default(), |outline| outline.paint_order);

        let selected_text_color = cursor_style
            .and_then(|cursor_style| cursor_style.selected_text_color)
            .map(|selected_text_color| selected_text_color.to_linear());

        let outline = maybe_outline
            .filter(|outline| !outline.color.is_fully_transparent())
            .and_then(|outline| {
                text_effect_outline_extent(
                    outline.stroke_width,
                    text_layout_info.scale_factor,
                    entity,
                    "TextOutline",
                )
                .map(|width| (outline.color.to_linear(), width))
            });
        let shadow = maybe_shadow
            .filter(|shadow| !shadow.color.is_fully_transparent())
            .and_then(|shadow| {
                text_effect_shadow_offset(
                    shadow.offset,
                    text_layout_info.scale_factor,
                    entity,
                    "TextShadow",
                )
                .map(|offset| (shadow.color.to_linear(), offset))
            });
        // EditableText owns its layout and does not populate ComputedTextBlock's spans.
        let root_section = TextEntity {
            entity,
            depth: 0,
            font_smoothing: text_font.font_smoothing,
        };
        let sections = if editable {
            core::slice::from_ref(&root_section)
        } else {
            computed_block.entities()
        };
        gradient_scratch.extract(sections, &text_layout_info, &text_gradients, target);
        if let Some(opacity) = opacity {
            let alpha = opacity.get() * inherited_opacity.map_or(1., |inherited| inherited.get());
            if alpha == 0. {
                groups.keep_cached(entity);
                continue;
            }
            let effects = TextGroupEffects {
                shadow,
                outline,
                paint_order,
                selected_color: selected_text_color,
                placeholder_color: placeholder_color.map(|c| c.0.to_linear()),
                tint_color_glyphs: false,
            };
            for tile in groups.extract(
                entity,
                &images,
                &text_layout_info,
                sections,
                &group_styles,
                |index| gradient_scratch.section(index),
                effects,
            ) {
                let start = extracted_uinodes.glyphs.len();
                extracted_uinodes.glyphs.push(ExtractedGlyph {
                    color: LinearRgba::WHITE.with_alpha(alpha),
                    translation: tile.bounds.center(),
                    rect: tile.rect,
                    flags: shader_flags::TEXTURED | shader_flags::PICTURE,
                    gradient: None,
                });
                push_glyph_batch(
                    &mut entities,
                    &mut extracted_uinodes,
                    tile.image,
                    start,
                    stack_index.0 as f32 + stack_z_offsets::TEXT,
                    clip.clone(),
                    extracted_camera_entity,
                    entity.into(),
                    transform,
                );
            }
            continue;
        }
        let first_span = extracted_uinodes.glyph_gradients.len() as u32;
        extracted_uinodes
            .glyph_gradients
            .extend_from_slice(&gradient_scratch.spans);
        let section_fill =
            |index: usize, color: &TextColor| match gradient_scratch.section_spans.get(index) {
                Some(spans) if !spans.is_empty() => {
                    GlyphFill::Gradient(first_span + spans.start..first_span + spans.end)
                }
                _ => GlyphFill::Color(color.0.to_linear()),
            };
        let mut fill = section_fill(0, text_color);
        let mut current_section_index = 0;
        extract_glyphs(
            &mut entities,
            &mut extracted_uinodes,
            text_layout_info.glyphs.iter(),
            |PositionedGlyph {
                 position,
                 atlas_info,
                 section_index,
                 ..
             }| {
                if current_section_index != *section_index {
                    let Some(section_entity) = computed_block
                        .entities()
                        .get(*section_index)
                        .map(|text_entity| text_entity.entity)
                    else {
                        tracing::warn!(
                        "Skipping UI text glyph for {entity:?}: missing text section {section_index}"
                    );
                        return None;
                    };

                    let Ok(text_color) = text_styles.get(section_entity) else {
                        tracing::warn!(
                        "Skipping UI text glyph for {entity:?}: missing TextColor on section entity {section_entity:?}"
                    );
                        return None;
                    };

                    fill = section_fill(*section_index, text_color);
                    current_section_index = *section_index;
                }

                if let Some(selected_text_color) = selected_text_color
                    && text_layout_info
                        .selection_rects
                        .iter()
                        .any(|selection_rect| {
                            let glyph_rect =
                                Rect::from_center_size(*position, atlas_info.rect.size());
                            selection_rect.contains(glyph_rect.min)
                                && selection_rect.contains(glyph_rect.max)
                        })
                {
                    Some(GlyphFill::Color(selected_text_color))
                } else {
                    Some(fill.clone())
                }
            },
            shadow,
            outline,
            paint_order,
            stack_index.0 as f32 + stack_z_offsets::TEXT,
            clip.clone(),
            extracted_camera_entity,
            entity.into(),
            transform,
        );

        if !text_layout_info.placeholder_glyphs.is_empty() {
            let placeholder_color = placeholder_color
                .map(|placeholder_color| placeholder_color.0)
                .unwrap_or(text_color.0)
                .to_linear();

            extract_glyphs(
                &mut entities,
                &mut extracted_uinodes,
                text_layout_info.placeholder_glyphs.iter(),
                |_| Some(GlyphFill::Color(placeholder_color)),
                shadow,
                outline,
                paint_order,
                stack_index.0 as f32 + stack_z_offsets::TEXT,
                clip,
                extracted_camera_entity,
                entity.into(),
                transform,
            );
        }
    }
}

/// The fill paint of a text section's glyphs.
#[derive(Clone)]
enum GlyphFill {
    Color(LinearRgba),
    /// Indices of the section's stop intervals in [`ExtractedUiNodes::glyph_gradients`].
    Gradient(Range<u32>),
}

/// Reused buffers for resolving [`TextGradient`]s in [`extract_text_sections`].
#[derive(Default)]
pub struct TextGradientScratch {
    resolver: GradientExtractor,
    /// The current text's stop intervals.
    spans: Vec<TextGradientSpan>,
    /// Each section's range of `spans`, empty for a solid fill.
    section_spans: Vec<Range<u32>>,
}

impl TextGradientScratch {
    /// Resolves each section's [`TextGradient`] against the union of its runs.
    fn extract(
        &mut self,
        sections: &[TextEntity],
        layout: &TextLayoutInfo,
        gradients: &Query<&TextGradient>,
        target: &ComputedUiRenderTargetInfo,
    ) {
        let Self {
            resolver,
            spans,
            section_spans,
        } = self;
        spans.clear();
        section_spans.clear();
        for (index, section) in sections.iter().enumerate() {
            let Ok(TextGradient(gradient)) = gradients.get(section.entity) else {
                continue;
            };
            let Some(bounds) = layout
                .run_geometry
                .iter()
                .filter(|run| run.section_index == index)
                .map(|run| run.bounds)
                .reduce(|a, b| a.union(b))
            else {
                continue;
            };
            let (start, direction) = resolver.resolve_linear(gradient, bounds.size(), target);
            let begin = spans.len() as u32;
            let stops = resolver.stops();
            if let (Some(first), Some(last)) = (stops.first(), stops.last()) {
                let span = |from: &GpuColorStop, to: &GpuColorStop, distances| TextGradientSpan {
                    start: bounds.center() + start,
                    direction,
                    distances,
                    colors: [from.color, to.color],
                    hint: from.hint,
                    color_space: color_space_id(gradient.color_space),
                };
                // Match `sample_gradient`: clamp outside the stops, and give
                // coincident stops' boundary to the later interval.
                spans.push(span(first, first, [f32::NEG_INFINITY, first.point]));
                spans.extend(
                    stops
                        .windows(2)
                        .filter(|pair| pair[0].point < pair[1].point)
                        .map(|pair| span(&pair[0], &pair[1], [pair[0].point, pair[1].point])),
                );
                spans.push(span(last, last, [last.point, f32::INFINITY]));
            }
            section_spans.resize(index, begin..begin);
            section_spans.push(begin..spans.len() as u32);
        }
    }

    /// A section's stop intervals, empty for a solid fill.
    fn section(&self, index: usize) -> &[TextGradientSpan] {
        self.section_spans.get(index).map_or(&[], |range| {
            &self.spans[range.start as usize..range.end as usize]
        })
    }
}

fn extract_glyphs<'a>(
    entities: &mut UiItemEntities,
    extracted_uinodes: &mut ExtractedUiNodes,
    glyphs: impl Iterator<Item = &'a PositionedGlyph> + Clone,
    mut fill: impl FnMut(&'a PositionedGlyph) -> Option<GlyphFill>,
    shadow: Option<(LinearRgba, Vec2)>,
    outline: Option<(LinearRgba, f32)>,
    paint_order: TextPaintOrder,
    z_order: f32,
    clip: Option<CalculatedClip>,
    extracted_camera_entity: Entity,
    main_entity: MainEntity,
    transform: Affine2,
) {
    // Keep block-wide paint order even when the run crosses atlas textures.
    for layer in paint_order.layers() {
        let (paint, offset, layer_flags) = match layer {
            TextEffectLayer::Shadow => {
                let Some((color, offset)) = shadow else {
                    continue;
                };
                (Some(color), offset, shader_flags::TEXT_EFFECT_SHADOW)
            }
            TextEffectLayer::Outline => {
                let Some((color, _)) = outline else { continue };
                (Some(color), Vec2::ZERO, 0)
            }
            TextEffectLayer::Fill => (None, Vec2::ZERO, 0),
        };
        let mask_flags = shader_flags::TEXT_GLYPH
            | if layer != TextEffectLayer::Fill && outline.is_some() {
                shader_flags::TEXT_EFFECT_OUTLINE
            } else {
                0
            };
        let mut start = extracted_uinodes.glyphs.len();
        let mut texture = None;

        for glyph in glyphs.clone() {
            if layer == TextEffectLayer::Outline && !glyph.atlas_info.is_alpha_mask {
                continue;
            }
            let Some(fill) = fill(glyph) else {
                continue;
            };

            if let Some(previous_texture) = texture
                && previous_texture != glyph.atlas_info.texture
            {
                push_glyph_batch(
                    entities,
                    extracted_uinodes,
                    previous_texture,
                    start,
                    z_order,
                    clip.clone(),
                    extracted_camera_entity,
                    main_entity,
                    transform,
                );
                start = extracted_uinodes.glyphs.len();
            }

            texture = Some(glyph.atlas_info.texture);

            let atlas_info = &glyph.atlas_info;
            let rect = if atlas_info.is_alpha_mask || shadow.is_some() {
                atlas_info
                    .rect
                    .inflate(layer.glyph_padding(atlas_info.padding))
            } else {
                atlas_info.rect
            };
            let translation = glyph.position + offset;
            let flags = shader_flags::TEXTURED
                | layer_flags
                | if atlas_info.is_alpha_mask {
                    mask_flags
                } else {
                    0
                };
            let color = match (paint, fill) {
                (Some(paint), _) => paint,
                // Color glyphs keep their own colors.
                (None, _) if !atlas_info.is_alpha_mask => LinearRgba::WHITE,
                (None, GlyphFill::Color(color)) => color,
                (None, GlyphFill::Gradient(intervals)) => {
                    let bounds = Rect::from_center_size(translation, rect.size());
                    let ExtractedUiNodes {
                        glyphs,
                        glyph_gradients,
                        ..
                    } = &mut *extracted_uinodes;
                    // Each interval draws the glyph clipped to its band.
                    glyphs.extend(
                        intervals
                            .filter(|&index| glyph_gradients[index as usize].overlaps(bounds))
                            .map(|index| ExtractedGlyph {
                                color: LinearRgba::WHITE,
                                translation,
                                rect,
                                flags: flags | shader_flags::TEXT_GRADIENT,
                                gradient: Some(index),
                            }),
                    );
                    continue;
                }
            };
            extracted_uinodes.glyphs.push(ExtractedGlyph {
                color,
                translation,
                rect,
                flags,
                gradient: None,
            });
        }

        if let Some(texture) = texture {
            push_glyph_batch(
                entities,
                extracted_uinodes,
                texture,
                start,
                z_order,
                clip.clone(),
                extracted_camera_entity,
                main_entity,
                transform,
            );
        }
    }
}

fn push_glyph_batch(
    entities: &mut UiItemEntities,
    extracted_uinodes: &mut ExtractedUiNodes,
    texture: AssetId<Image>,
    start: usize,
    z_order: f32,
    clip: Option<CalculatedClip>,
    extracted_camera_entity: Entity,
    main_entity: MainEntity,
    transform: Affine2,
) {
    let end = extracted_uinodes.glyphs.len();
    if start == end {
        return;
    }

    extracted_uinodes.uinodes.push(ExtractedUiNode {
        z_order,
        render_entity: entities.next(),
        image: texture,
        clip,
        extracted_camera_entity,
        item: ExtractedUiItem::Glyphs { range: start..end },
        main_entity,
        transform,
    });
}

pub fn extract_text_shadows(
    mut entities: UiItemEntities,
    mut extracted_uinodes: ResMut<ExtractedUiNodes>,
    uinode_query: Extract<
        Query<
            (
                Entity,
                &ComputedNode,
                &ComputedStackIndex,
                &UiGlobalTransform,
                &ComputedUiTargetCamera,
                &InheritedVisibility,
                Option<&CalculatedClip>,
                &TextLayoutInfo,
                &TextShadow,
                &ComputedTextBlock,
                Option<&TextScroll>,
            ),
            Without<TextOpacity>,
        >,
    >,
    text_decoration_query: Extract<Query<(Has<Strikethrough>, Has<Underline>)>>,
    camera_map: Extract<UiCameraMap>,
) {
    let mut camera_mapper = camera_map.get_mapper();
    for (
        entity,
        uinode,
        stack_index,
        global_transform,
        target,
        inherited_visibility,
        maybe_clip,
        text_layout_info,
        shadow,
        computed_block,
        text_scroll,
    ) in &uinode_query
    {
        // Skip if not visible or if size is set to zero (e.g. when a parent is set to `Display::None`)
        if !inherited_visibility.get() || uinode.is_empty() {
            continue;
        }

        if shadow.color.is_fully_transparent() {
            continue;
        }

        let Some(shadow_offset) = text_effect_shadow_offset(
            shadow.offset,
            text_layout_info.scale_factor,
            entity,
            "TextShadow",
        ) else {
            continue;
        };

        let ink = text_ink(uinode, text_layout_info, global_transform);
        let Some(extracted_camera_entity) =
            camera_mapper.map_text(target, stack_index, maybe_clip, ink)
        else {
            continue;
        };

        let node_transform = Affine2::from(*global_transform)
            * Affine2::from_translation(
                uinode.content_box().min + shadow_offset - text_scroll.map_or(Vec2::ZERO, |s| s.0),
            );

        let clip = calculate_text_scroll_clip(text_scroll, maybe_clip, uinode, global_transform);

        for run in text_layout_info.run_geometry.iter() {
            let Some(section_entity) = computed_block
                .entities()
                .get(run.section_index)
                .map(|t| t.entity)
            else {
                continue;
            };
            let Ok((has_strikethrough, has_underline)) = text_decoration_query.get(section_entity)
            else {
                continue;
            };

            if has_strikethrough {
                extracted_uinodes.uinodes.push(ExtractedUiNode {
                    z_order: stack_index.0 as f32 + stack_z_offsets::TEXT,
                    render_entity: entities.next(),
                    clip: clip.clone(),
                    image: AssetId::default(),
                    extracted_camera_entity,
                    transform: node_transform
                        * Affine2::from_translation(run.strikethrough_position()),
                    item: ExtractedUiItem::Node {
                        color: shadow.color.into(),
                        rect: Rect {
                            min: Vec2::ZERO,
                            max: run.strikethrough_size(),
                        },
                        atlas_scaling: None,
                        flip_x: false,
                        flip_y: false,
                        border: BorderRect::ZERO,
                        border_radius: ResolvedBorderRadius::ZERO,
                        node_type: NodeType::Rect,
                    },
                    main_entity: entity.into(),
                });
            }

            if has_underline {
                extracted_uinodes.uinodes.push(ExtractedUiNode {
                    z_order: stack_index.0 as f32 + stack_z_offsets::TEXT,
                    render_entity: entities.next(),
                    clip: clip.clone(),
                    image: AssetId::default(),
                    extracted_camera_entity,
                    transform: node_transform * Affine2::from_translation(run.underline_position()),
                    item: ExtractedUiItem::Node {
                        color: shadow.color.into(),
                        rect: Rect {
                            min: Vec2::ZERO,
                            max: run.underline_size(),
                        },
                        atlas_scaling: None,
                        flip_x: false,
                        flip_y: false,
                        border: BorderRect::ZERO,
                        border_radius: ResolvedBorderRadius::ZERO,
                        node_type: NodeType::Rect,
                    },
                    main_entity: entity.into(),
                });
            }
        }
    }
}

pub fn extract_text_decorations(
    mut entities: UiItemEntities,
    mut extracted_uinodes: ResMut<ExtractedUiNodes>,
    uinode_query: Extract<
        Query<
            (
                Entity,
                &ComputedNode,
                &ComputedStackIndex,
                &ComputedTextBlock,
                &UiGlobalTransform,
                &InheritedVisibility,
                Option<&CalculatedClip>,
                &ComputedUiTargetCamera,
                &TextLayoutInfo,
                Option<&TextScroll>,
            ),
            Without<TextOpacity>,
        >,
    >,
    text_background_colors_query: Extract<
        Query<(
            AnyOf<(&TextBackgroundColor, &Strikethrough, &Underline)>,
            &TextColor,
            Option<&StrikethroughColor>,
            Option<&UnderlineColor>,
        )>,
    >,
    camera_map: Extract<UiCameraMap>,
) {
    let mut camera_mapper = camera_map.get_mapper();
    for (
        entity,
        uinode,
        stack_index,
        computed_block,
        global_transform,
        inherited_visibility,
        maybe_clip,
        camera,
        text_layout_info,
        text_scroll,
    ) in &uinode_query
    {
        // Skip if not visible or if size is set to zero (e.g. when a parent is set to `Display::None`)
        if !inherited_visibility.get() || uinode.is_empty() {
            continue;
        }

        let ink = text_ink(uinode, text_layout_info, global_transform);
        let Some(extracted_camera_entity) =
            camera_mapper.map_text(camera, stack_index, maybe_clip, ink)
        else {
            continue;
        };

        let transform = Affine2::from(global_transform)
            * Affine2::from_translation(
                uinode.content_box().min - text_scroll.map_or(Vec2::ZERO, |s| s.0),
            );

        let clip = calculate_text_scroll_clip(text_scroll, maybe_clip, uinode, global_transform);

        for run in text_layout_info.run_geometry.iter() {
            let Some(section_entity) = computed_block
                .entities()
                .get(run.section_index)
                .map(|t| t.entity)
            else {
                continue;
            };
            let Ok((
                (text_background_color, maybe_strikethrough, maybe_underline),
                text_color,
                maybe_strikethrough_color,
                maybe_underline_color,
            )) = text_background_colors_query.get(section_entity)
            else {
                continue;
            };

            if let Some(text_background_color) = text_background_color {
                extracted_uinodes.uinodes.push(ExtractedUiNode {
                    z_order: stack_index.0 as f32 + stack_z_offsets::TEXT,
                    render_entity: entities.next(),
                    clip: clip.clone(),
                    image: AssetId::default(),
                    extracted_camera_entity,
                    transform: transform * Affine2::from_translation(run.bounds.center()),
                    item: ExtractedUiItem::Node {
                        color: text_background_color.0.to_linear(),
                        rect: Rect {
                            min: Vec2::ZERO,
                            max: run.bounds.size(),
                        },
                        atlas_scaling: None,
                        flip_x: false,
                        flip_y: false,
                        border: BorderRect::ZERO,
                        border_radius: ResolvedBorderRadius::ZERO,
                        node_type: NodeType::Rect,
                    },
                    main_entity: entity.into(),
                });
            }

            if maybe_strikethrough.is_some() {
                let color = maybe_strikethrough_color
                    .map(|sc| sc.0)
                    .unwrap_or(text_color.0)
                    .to_linear();

                extracted_uinodes.uinodes.push(ExtractedUiNode {
                    z_order: stack_index.0 as f32 + stack_z_offsets::TEXT_STRIKETHROUGH,
                    render_entity: entities.next(),
                    clip: clip.clone(),
                    image: AssetId::default(),
                    extracted_camera_entity,
                    transform: transform * Affine2::from_translation(run.strikethrough_position()),
                    item: ExtractedUiItem::Node {
                        color,
                        rect: Rect {
                            min: Vec2::ZERO,
                            max: run.strikethrough_size(),
                        },
                        atlas_scaling: None,
                        flip_x: false,
                        flip_y: false,
                        border: BorderRect::ZERO,
                        border_radius: ResolvedBorderRadius::ZERO,
                        node_type: NodeType::Rect,
                    },
                    main_entity: entity.into(),
                });
            }

            if maybe_underline.is_some() {
                let color = maybe_underline_color
                    .map(|uc| uc.0)
                    .unwrap_or(text_color.0)
                    .to_linear();

                extracted_uinodes.uinodes.push(ExtractedUiNode {
                    z_order: stack_index.0 as f32 + stack_z_offsets::TEXT_STRIKETHROUGH,
                    render_entity: entities.next(),
                    clip: clip.clone(),
                    image: AssetId::default(),
                    extracted_camera_entity,
                    transform: transform * Affine2::from_translation(run.underline_position()),
                    item: ExtractedUiItem::Node {
                        color,
                        rect: Rect {
                            min: Vec2::ZERO,
                            max: run.underline_size(),
                        },
                        atlas_scaling: None,
                        flip_x: false,
                        flip_y: false,
                        border: BorderRect::ZERO,
                        border_radius: ResolvedBorderRadius::ZERO,
                        node_type: NodeType::Rect,
                    },
                    main_entity: entity.into(),
                });
            }
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct UiVertex {
    pub position: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    /// Shader flags to determine how to render the UI node.
    /// See [`shader_flags`] for possible values.
    pub flags: u32,
    /// Border radius of the UI node.
    /// Ordering: top left, top right, bottom right, bottom left.
    pub radius: [f32; 4],
    /// Border thickness of the UI node.
    /// Ordering: left, top, right, bottom.
    pub border: [f32; 4],
    /// Size of the UI node.
    pub size: [f32; 2],
    /// Position relative to the center of the UI node.
    pub point: [f32; 2],
}

pub(crate) const QUAD_VERTEX_POSITIONS: [Vec2; 4] = [
    Vec2::new(-0.5, -0.5),
    Vec2::new(0.5, -0.5),
    Vec2::new(0.5, 0.5),
    Vec2::new(-0.5, 0.5),
];

#[derive(Component)]
pub struct UiBatch {
    pub range: Range<u32>,
    pub image: AssetId<Image>,
}

impl UiBatch {
    fn append(
        items: &mut [TransparentUi],
        first: &mut Option<usize>,
        batches: &mut Vec<(Entity, Self)>,
        item_index: usize,
        image: AssetId<Image>,
        range: Range<u32>,
        reference_pipeline: CachedRenderPipelineId,
    ) {
        if let Some(first) = *first
            && items[first].batch_range.end == item_index as u32
        {
            let batch = &mut batches.last_mut().unwrap().1;
            // Fully clipped nodes need neither a texture change nor a new draw.
            if range.is_empty() {
                items[first].batch_range.end += 1;
                return;
            }
            // Untextured vertices can share any texture binding.
            if batch.image == image
                || batch.image == AssetId::default()
                || image == AssetId::default()
            {
                // A batch may contain ordinary images together with rounded
                // images, outlines or text decorations. The general shader is
                // the common superset; never draw these with IMAGE_RECT merely
                // because the first node qualified for it.
                if items[first].pipeline != items[item_index].pipeline {
                    items[first].pipeline = reference_pipeline;
                }
                if batch.image == AssetId::default() {
                    batch.image = image;
                }
                batch.range.end = range.end;
                items[first].batch_range.end += 1;
                return;
            }
        }
        if !range.is_empty() {
            batches.push((items[item_index].entity(), Self { range, image }));
            items[item_index].batch_range = item_index as u32..item_index as u32 + 1;
            *first = Some(item_index);
        }
    }
}

/// The values here should match the values for the constants in `ui.wgsl`
pub mod shader_flags {
    /// Texture should be ignored
    pub const UNTEXTURED: u32 = 0;
    /// Textured
    pub const TEXTURED: u32 = 1;
    pub const OUTLINE: u32 = 256;
    pub const INVERT: u32 = 4096;
    pub const VIEWPORT_TEXTURE: u32 = 8192;
    pub const TEXT_GLYPH: u32 = 16384;
    pub const TEXT_EFFECT_OUTLINE: u32 = 32768;
    pub const TEXT_EFFECT_SHADOW: u32 = 65536;
    /// Premultiplied colors in gamma 2.2: a text group or the viewport of a direct camera.
    pub const PICTURE: u32 = 131072;
    pub const TEXT_GRADIENT: u32 = 262144;
}

fn node_flags(image: AssetId<Image>, node_type: NodeType) -> u32 {
    let texture = if image == AssetId::default() {
        shader_flags::UNTEXTURED
    } else {
        shader_flags::TEXTURED
    };
    texture
        | match node_type {
            NodeType::Outline => shader_flags::OUTLINE,
            NodeType::Inverted => shader_flags::INVERT,
            NodeType::Viewport => shader_flags::VIEWPORT_TEXTURE,
            NodeType::DirectViewport => shader_flags::VIEWPORT_TEXTURE | shader_flags::PICTURE,
            _ => 0,
        }
}

fn is_rect_image(node: &ExtractedUiNode) -> bool {
    matches!(&node.item, ExtractedUiItem::Node { border_radius, border, node_type, .. }
        if node_flags(node.image, *node_type) == shader_flags::TEXTURED
            && *border_radius == ResolvedBorderRadius::default() && *border == BorderRect::ZERO)
}

fn is_pixel_aligned_image(node: &ExtractedUiNode) -> bool {
    if !is_rect_image(node) || node.transform.matrix2 != bevy_math::Mat2::IDENTITY {
        return false;
    }
    let ExtractedUiItem::Node { rect, .. } = &node.item else {
        return false;
    };
    let size = rect.size();
    if !size.is_finite() || size.min_element() <= 0.0 {
        return false;
    }
    let min = node.transform.translation - 0.5 * size;
    let max = node.transform.translation + 0.5 * size;
    // Keep the proof in a range with ample f32 subpixel precision. A clip can
    // only remove fragments; it cannot expose pixels outside these original edges.
    min.is_finite()
        && max.is_finite()
        && min.abs().max(max.abs()).max_element() <= 16_384.0
        && min.floor() == min
        && max.floor() == max
}

#[derive(Clone, Copy)]
struct PreparedUiPipelines {
    full: CachedRenderPipelineId,
    rect: Option<CachedRenderPipelineId>,
    images: bool,
    aligned: Option<CachedRenderPipelineId>,
}

#[derive(Resource, Default)]
#[doc(hidden)]
pub struct UiPipelineVariants(HashMap<Entity, PreparedUiPipelines>);

pub fn queue_uinodes(
    extracted_uinodes: Res<ExtractedUiNodes>,
    ui_pipeline: Res<UiPipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<UiPipeline>>,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    render_views: Query<
        (&UiCameraView, Option<&UiAntiAlias>, &UiShaderVariants),
        With<ExtractedView>,
    >,
    camera_views: Query<&ExtractedView>,
    pipeline_cache: Res<PipelineCache>,
    draw_functions: Res<DrawFunctions<TransparentUi>>,
    mut prepared: ResMut<UiPipelineVariants>,
) {
    prepared.0.clear();
    for node in &extracted_uinodes.uinodes {
        let Ok((camera, antialias, variants)) = render_views.get(node.extracted_camera_entity)
        else {
            continue;
        };
        let entity = camera.0;
        if prepared.0.contains_key(&entity) {
            continue;
        }
        let Ok(view) = camera_views.get(camera.0) else {
            continue;
        };
        let key = UiPipelineKey {
            relaxed_colors: variants.relaxed_colors,
            target_format: ui_render_target_format(view.target_format),
            anti_alias: matches!(antialias, None | Some(UiAntiAlias::On)),
            shader: UiNodeShader::Full,
        };
        let full = pipelines.specialize(&pipeline_cache, &ui_pipeline, key);
        let rect = variants.images.then(|| {
            pipelines.specialize(
                &pipeline_cache,
                &ui_pipeline,
                UiPipelineKey {
                    shader: UiNodeShader::ImageRect,
                    ..key
                },
            )
        });
        let aligned = (variants.aligned_images && view.viewport.x == 0 && view.viewport.y == 0)
            .then(|| {
                pipelines.specialize(
                    &pipeline_cache,
                    &ui_pipeline,
                    UiPipelineKey {
                        shader: UiNodeShader::AlignedImageRect,
                        ..key
                    },
                )
            })
            .filter(|id| pipeline_cache.get_render_pipeline(*id).is_some());
        prepared.0.insert(
            entity,
            PreparedUiPipelines {
                full,
                rect,
                images: variants.images
                    && pipeline_cache.get_render_pipeline(full).is_some()
                    && rect.is_some_and(|id| pipeline_cache.get_render_pipeline(id).is_some()),
                aligned,
            },
        );
    }
    let draw_function = draw_functions.read().id::<DrawUi>();
    let mut current_camera_entity = Entity::PLACEHOLDER;
    let mut current_phase = None;

    for (index, extracted_uinode) in extracted_uinodes.uinodes.iter().enumerate() {
        if current_camera_entity != extracted_uinode.extracted_camera_entity {
            current_phase = render_views
                .get(extracted_uinode.extracted_camera_entity)
                .ok()
                .and_then(|(default_camera_view, _, _)| {
                    camera_views
                        .get(default_camera_view.0)
                        .ok()
                        .and_then(|view| {
                            transparent_render_phases
                                .get_mut(&view.retained_view_entity)
                                .map(|transparent_phase| {
                                    (prepared.0[&default_camera_view.0], transparent_phase)
                                })
                        })
                });
            current_camera_entity = extracted_uinode.extracted_camera_entity;
        }

        let Some((choice, transparent_phase)) = current_phase.as_mut() else {
            continue;
        };

        let pipeline = if choice.images && is_rect_image(extracted_uinode) {
            choice
                .aligned
                .filter(|_| is_pixel_aligned_image(extracted_uinode))
                .unwrap_or_else(|| choice.rect.expect("image specialization enabled"))
        } else {
            choice.full
        };

        transparent_phase.add_transient(TransparentUi {
            draw_function,
            pipeline,
            entity: (extracted_uinode.render_entity, extracted_uinode.main_entity),
            sort_key: FloatOrd(extracted_uinode.z_order),
            index,
            // batch_range will be calculated in prepare_uinodes
            batch_range: 0..0,
            extra_index: PhaseItemExtraIndex::None,
            indexed: true,
        });
    }
}

#[derive(Resource, Default)]
pub struct ImageNodeBindGroups {
    pub values: HashMap<AssetId<Image>, BindGroup>,
}

pub fn prepare_uinodes(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    mut ui_meta: ResMut<UiMesh<UiVertex>>,
    mut extracted_uinodes: ResMut<ExtractedUiNodes>,
    view_uniforms: Res<ViewUniforms>,
    ui_pipeline: Res<UiPipeline>,
    mut image_bind_groups: ResMut<ImageNodeBindGroups>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    events: Res<SpriteAssetEvents>,
    layers: Res<UiLayers>,
    mut previous_len: Local<usize>,
    prepared: Res<UiPipelineVariants>,
    render_views: Query<&UiCameraView>,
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

    if let Some(view_binding) = view_uniforms.uniforms.binding() {
        let mut batches: Vec<(Entity, UiBatch)> = Vec::with_capacity(*previous_len);

        ui_meta.vertices.clear();
        ui_meta.indices.clear();
        ui_meta
            .view_bind_group
            .update(&layers, [view_uniforms.uniforms.buffer()], || {
                render_device.create_bind_group(
                    "ui_view_bind_group",
                    &pipeline_cache.get_bind_group_layout(&ui_pipeline.view_layout),
                    &BindGroupEntries::single(view_binding),
                )
            });

        for ui_phase in phases.values_mut() {
            let mut first = None;
            // Consecutive items share a camera.
            let mut choices: Option<(Entity, PreparedUiPipelines)> = None;

            for item_index in 0..ui_phase.items.len() {
                let item = &ui_phase.items[item_index];
                let Some(extracted_uinode) = extracted_uinodes
                    .uinodes
                    .get(item.index)
                    .filter(|n| item.entity() == n.render_entity)
                else {
                    continue;
                };

                let Some(image) = gpu_images.get(extracted_uinode.image) else {
                    // Asset loading and GPU uploads can lag behind UI extraction.
                    // Retry next frame without batching across this skipped item.
                    continue;
                };
                let ui_camera = extracted_uinode.extracted_camera_entity;
                let choice = match choices {
                    Some((cached, choice)) if cached == ui_camera => choice,
                    _ => {
                        let choice = prepared.0[&render_views
                            .get(ui_camera)
                            .expect("queued UI camera exists")
                            .0];
                        choices = Some((ui_camera, choice));
                        choice
                    }
                };
                let start = ui_meta.indices.len() as u32;
                match &extracted_uinode.item {
                    ExtractedUiItem::Node {
                        atlas_scaling,
                        flip_x,
                        flip_y,
                        border_radius,
                        border,
                        node_type,
                        rect,
                        color,
                    } => {
                        let flags = node_flags(extracted_uinode.image, *node_type);

                        let rect_size = rect.size();

                        let transform = extracted_uinode.transform;

                        let uvs = if flags & shader_flags::TEXTURED == 0 {
                            [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y]
                        } else {
                            let mut uinode_rect = *rect;
                            // Rescale atlases. This is done here because we need texture data that might not be available in Extract.
                            let atlas_extent = atlas_scaling
                                .map(|scaling| image.size_2d().as_vec2() * scaling)
                                .unwrap_or(uinode_rect.max);
                            if *flip_x {
                                core::mem::swap(&mut uinode_rect.max.x, &mut uinode_rect.min.x);
                            }
                            if *flip_y {
                                core::mem::swap(&mut uinode_rect.max.y, &mut uinode_rect.min.y);
                            }
                            [
                                Vec2::new(uinode_rect.min.x, uinode_rect.min.y),
                                Vec2::new(uinode_rect.max.x, uinode_rect.min.y),
                                Vec2::new(uinode_rect.max.x, uinode_rect.max.y),
                                Vec2::new(uinode_rect.min.x, uinode_rect.max.y),
                            ]
                            .map(|pos| pos / atlas_extent)
                        };

                        let color = color.to_f32_array();
                        debug_assert!(
                            Some(item.pipeline) != choice.rect || is_rect_image(extracted_uinode),
                            "IMAGE_RECT pipeline queued for an incompatible UI node"
                        );
                        debug_assert!(
                            choice.aligned != Some(item.pipeline)
                                || is_pixel_aligned_image(extracted_uinode),
                            "pixel-aligned image pipeline queued without an exact edge proof"
                        );

                        // Outlines have no coverage in the interior.
                        let omit_interior = matches!(node_type, NodeType::Outline);
                        let hole = if omit_interior {
                            rounded_inner_rect(rect_size, *border, *border_radius)
                        } else {
                            None
                        };
                        for part in rect_without_hole(rect_size, hole) {
                            let corners = [0, 1, 2, 3].map(|i| {
                                let pos = QUAD_VERTEX_POSITIONS[i];
                                let point = part.center() + pos * part.size();
                                let uv = if hole.is_none() {
                                    uvs[i]
                                } else {
                                    uvs[0]
                                        + (point / rect_size + Vec2::splat(0.5)) * (uvs[2] - uvs[0])
                                };
                                (transform.transform_point2(point), (uv, point))
                            });
                            let vertices = clip_polygon(
                                extracted_uinode.clip.as_ref(),
                                &corners,
                                |a, b, t| (a.0.lerp(b.0, t), a.1.lerp(b.1, t)),
                            );
                            ui_meta.push_triangle_fan(vertices.iter().map(
                                |&(position, (uv, point))| UiVertex {
                                    position: position.extend(0.).into(),
                                    uv: uv.into(),
                                    color,
                                    flags,
                                    radius: (*border_radius).into(),
                                    border: [
                                        border.min_inset.x,
                                        border.min_inset.y,
                                        border.max_inset.x,
                                        border.max_inset.y,
                                    ],
                                    size: rect_size.into(),
                                    point: point.into(),
                                },
                            ));
                        }
                    }
                    ExtractedUiItem::Glyphs { range } => {
                        let atlas_extent = image.size_2d().as_vec2();

                        for glyph in &extracted_uinodes.glyphs[range.clone()] {
                            let glyph_rect = glyph.rect;
                            let rect_size = glyph_rect.size();
                            // Text-space corners with their atlas uv and gradient position.
                            let corners = QUAD_VERTEX_POSITIONS.map(|pos| {
                                let uv = (glyph_rect.center() + pos * rect_size) / atlas_extent;
                                (glyph.translation + pos * rect_size, uv.extend(0.))
                            });
                            let (mut corners, color, border, radius) = match glyph.gradient {
                                None => (
                                    SmallVec::from_slice(&corners),
                                    glyph.color.to_f32_array(),
                                    [0.0; 4],
                                    [0.0; 4],
                                ),
                                Some(index) => {
                                    let interval =
                                        &extracted_uinodes.glyph_gradients[index as usize];
                                    let origin = interval.start.dot(interval.direction);
                                    let [from, to] = interval.distances.map(|d| d + origin);
                                    let span = to - from;
                                    let corners = corners.map(|(point, uv)| {
                                        // Unbounded intervals are a single color.
                                        let position = if span.is_finite() {
                                            (point.dot(interval.direction) - from) / span
                                        } else {
                                            0.0
                                        };
                                        (point, uv.with_z(position))
                                    });
                                    (
                                        clip_polygon_to_band(
                                            &corners,
                                            interval.direction,
                                            [from, to],
                                            Vec3::lerp,
                                        ),
                                        interval.colors[0],
                                        interval.colors[1],
                                        [interval.hint, interval.color_space as f32, 0.0, 0.0],
                                    )
                                }
                            };
                            for (point, _) in &mut corners {
                                *point = extracted_uinode.transform.transform_point2(*point);
                            }
                            let vertices =
                                clip_polygon(extracted_uinode.clip.as_ref(), &corners, Vec3::lerp);
                            ui_meta.push_triangle_fan(vertices.iter().map(|vertex| UiVertex {
                                position: vertex.0.extend(0.).into(),
                                uv: vertex.1.truncate().into(),
                                color,
                                flags: glyph.flags,
                                radius,
                                border,
                                size: rect_size.into(),
                                point: [vertex.1.z, 0.0],
                            }));
                        }
                    }
                }
                UiBatch::append(
                    &mut ui_phase.items,
                    &mut first,
                    &mut batches,
                    item_index,
                    extracted_uinode.image,
                    start..ui_meta.indices.len() as u32,
                    choice.full,
                );
            }
        }

        for (_, batch) in &batches {
            image_bind_groups
                .values
                .entry(batch.image)
                .or_insert_with(|| {
                    let image = gpu_images
                        .get(batch.image)
                        .expect("UI batches only contain GPU-ready images");
                    render_device.create_bind_group(
                        "ui_material_bind_group",
                        &pipeline_cache.get_bind_group_layout(&ui_pipeline.image_layout),
                        &BindGroupEntries::sequential((&image.texture_view, &image.sampler)),
                    )
                });
        }
        ui_meta.upload(&layers, &render_device, &render_queue);
        *previous_len = batches.len();
        commands.try_insert_batch(batches);
    }
    extracted_uinodes.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app::{assert_draws_again_after_a_resume, show, test_app};
    use bevy_render::render_phase::DrawFunctionId;
    use bevy_text::Font;
    use bevy_ui::widget::Text;

    #[test]
    fn text_pages_are_drawn_again_after_a_resume() {
        let mut app = test_app();
        let font = include_bytes!("../../bevy_text/src/FiraMono-subset.ttf").to_vec();
        let mut fonts = app.world_mut().resource_mut::<Assets<Font>>();
        let font = TextFont {
            font: fonts.add(Font::from_bytes(font)).into(),
            ..Default::default()
        };
        // Only text with an opacity has a stored page.
        show(&mut app, (Text::new("Text"), font, TextOpacity::default()));
        assert_draws_again_after_a_resume(&mut app, |world| {
            world.resource::<TextGroupCache>().stats().redrawn_groups > 0
        });
    }

    #[test]
    fn ui_items_get_their_own_entity_and_reuse_it_next_frame() {
        let mut world = World::new();
        world.init_resource::<UiItemEntityPool>();
        let mut frame = |items: usize| {
            let entities = world
                .run_system_cached_with(
                    |items: In<usize>, mut entities: UiItemEntities| {
                        (0..*items).map(|_| entities.next()).collect::<Vec<_>>()
                    },
                    items,
                )
                .unwrap();
            world.run_system_cached(release_ui_item_entities).unwrap();
            assert!(entities
                .iter()
                .all(|&entity| world.entities().contains(entity)));
            entities
        };
        let first = frame(3);
        assert!(first[0] != first[1] && first[1] != first[2] && first[0] != first[2]);
        assert_eq!(frame(2), first[..2]);
        assert_eq!(frame(4)[..3], first);
    }

    #[test]
    fn image_variant_accepts_only_plain_textured_rectangles() {
        let mut images = Assets::<Image>::default();
        let image = images.add(Image::default());
        let mut node = ExtractedUiNode {
            z_order: 0.,
            image: image.id(),
            clip: None,
            extracted_camera_entity: Entity::PLACEHOLDER,
            main_entity: Entity::PLACEHOLDER.into(),
            render_entity: Entity::PLACEHOLDER,
            transform: Affine2::IDENTITY,
            item: ExtractedUiItem::Glyphs { range: 0..0 },
        };
        assert!(!is_rect_image(&node));
        for kind in [
            NodeType::Rect,
            NodeType::Outline,
            NodeType::Inverted,
            NodeType::Viewport,
            NodeType::DirectViewport,
        ] {
            for radius in [0., 1.] {
                for border in [0., 1.] {
                    node.item = ExtractedUiItem::Node {
                        color: LinearRgba::WHITE,
                        rect: Rect::from_corners(Vec2::ZERO, Vec2::splat(20.)),
                        atlas_scaling: None,
                        flip_x: false,
                        flip_y: false,
                        border_radius: ResolvedBorderRadius {
                            top_left: radius,
                            ..Default::default()
                        },
                        border: BorderRect {
                            min_inset: Vec2::new(border, 0.),
                            max_inset: Vec2::ZERO,
                        },
                        node_type: kind,
                    };
                    assert_eq!(
                        is_rect_image(&node),
                        kind == NodeType::Rect && radius == 0. && border == 0.
                    );
                    assert_eq!(is_pixel_aligned_image(&node), is_rect_image(&node));
                    if is_rect_image(&node) {
                        for transform in [
                            Affine2::from_translation(Vec2::splat(0.5)),
                            Affine2::from_translation(Vec2::splat(f32::NAN)),
                            Affine2::from_translation(Vec2::splat(20_000.0)),
                            Affine2::from_scale(Vec2::splat(1.25)),
                            Affine2::from_angle(0.21),
                        ] {
                            node.transform = transform;
                            assert!(!is_pixel_aligned_image(&node));
                        }
                        node.transform = Affine2::IDENTITY;
                    }
                    node.image = AssetId::default();
                    assert!(!is_rect_image(&node));
                    node.image = image.id();
                }
            }
        }
    }

    #[test]
    fn mixed_batches_choose_common_shader_without_extra_draws() {
        let full = CachedRenderPipelineId::new(0);
        let rect = CachedRenderPipelineId::new(1);
        let mut images = Assets::<Image>::default();
        let image = images.add(Image::default());
        let other = images.add(Image::default());
        for (pipelines, empty, change_image, expected) in [
            (vec![rect, rect], false, false, rect),
            (vec![full, rect], false, false, full),
            (vec![rect, full, rect], false, false, full),
            (vec![rect, full], true, false, rect),
            (vec![rect, full], false, true, rect),
        ] {
            let mut items: Vec<_> = pipelines
                .iter()
                .enumerate()
                .map(|(index, &pipeline)| {
                    let entity = Entity::from_raw_u32(index as u32).unwrap();
                    TransparentUi {
                        sort_key: FloatOrd(index as f32),
                        entity: (entity, entity.into()),
                        pipeline,
                        draw_function: DrawFunctionId(0),
                        batch_range: 0..0,
                        extra_index: PhaseItemExtraIndex::None,
                        index,
                        indexed: true,
                    }
                })
                .collect();
            let mut first = None;
            let mut batches = Vec::new();
            for index in 0..pipelines.len() {
                let start = index as u32 * 6;
                let range = start..if empty && index == 1 {
                    start
                } else {
                    start + 6
                };
                UiBatch::append(
                    &mut items,
                    &mut first,
                    &mut batches,
                    index,
                    if change_image && index == 1 {
                        other.id()
                    } else {
                        image.id()
                    },
                    range,
                    full,
                );
            }
            assert_eq!(batches.len(), if change_image { 2 } else { 1 });
            assert_eq!(items[0].pipeline, expected);
            if change_image {
                assert_eq!(items[1].pipeline, full);
            }
        }
    }

    #[test]
    fn image_batches_preserve_order_and_ignore_clipped_textures() {
        let mut images = Assets::<Image>::default();
        let a = images.add(Image::default());
        let b = images.add(Image::default());
        let white = AssetId::default();
        let mut items: Vec<_> = (0..10)
            .map(|index| {
                let entity = Entity::from_raw_u32(index as u32).unwrap();
                TransparentUi {
                    sort_key: FloatOrd(index as f32),
                    entity: (entity, entity.into()),
                    pipeline: CachedRenderPipelineId::new(0),
                    draw_function: DrawFunctionId(0),
                    batch_range: 0..0,
                    extra_index: PhaseItemExtraIndex::None,
                    index,
                    indexed: true,
                }
            })
            .collect();
        let mut batches = Vec::new();
        let mut first = None;
        // A rect-image batch may absorb a same-texture rounded node or an
        // untextured decoration. It must then use the common full shader.
        items[1].pipeline = CachedRenderPipelineId::new(1);
        items[6].pipeline = CachedRenderPipelineId::new(1);
        items[8].pipeline = CachedRenderPipelineId::new(1);
        for (index, image, range) in [
            (0, b.id(), 0..0),
            (1, white, 0..6),
            (2, a.id(), 6..12),
            (3, white, 12..18),
            (4, b.id(), 18..18),
            (5, a.id(), 18..24),
            (6, b.id(), 24..30),
            // Item 7 has a pending image or belongs to another preparer.
            (8, b.id(), 30..36),
        ] {
            UiBatch::append(
                &mut items,
                &mut first,
                &mut batches,
                index,
                image,
                range,
                CachedRenderPipelineId::new(0),
            );
        }
        assert_eq!(batches.len(), 3);
        assert_eq!(items[1].pipeline, CachedRenderPipelineId::new(0));
        assert_eq!(items[6].pipeline, CachedRenderPipelineId::new(1));
        // A new view cannot merge with the preceding view's last draw.
        first = None;
        UiBatch::append(
            &mut items,
            &mut first,
            &mut batches,
            9,
            b.id(),
            36..42,
            CachedRenderPipelineId::new(0),
        );
        assert_eq!(
            batches
                .iter()
                .map(|(_, batch)| (batch.image, batch.range.clone()))
                .collect::<Vec<_>>(),
            [
                (a.id(), 0..24),
                (b.id(), 24..30),
                (b.id(), 30..36),
                (b.id(), 36..42)
            ]
        );
        assert_eq!(
            items
                .iter()
                .map(|item| item.batch_range.clone())
                .collect::<Vec<_>>(),
            [0..0, 1..6, 0..0, 0..0, 0..0, 0..0, 6..7, 0..0, 8..9, 9..10]
        );
    }
}
