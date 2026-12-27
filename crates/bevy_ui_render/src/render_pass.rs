use core::ops::Range;

use crate::kept::{ListableDraws, UiLayers};
use crate::UiViewTarget;
use crate::{ui_mesh::UiMesh, ImageNodeBindGroups, UiBatch, UiVertex};

use crate::{SrgbUiCompositeBindGroup, SrgbUiCompositePipelineId, SrgbUiTexture, UiCameraView};
use bevy_color::LinearRgba;
use bevy_ecs::{
    prelude::*,
    system::{lifetimeless::*, SystemParamItem},
};
use bevy_math::FloatOrd;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_phase::*,
    render_resource::{
        CachedRenderPipelineId, LoadOp, Operations, PipelineCache, RenderPassColorAttachment,
        RenderPassDescriptor, StoreOp,
    },
    renderer::{RenderContext, ViewQuery},
    sync_world::MainEntity,
    view::*,
};
use tracing::{error, warn};

pub fn ui_pass(
    world: &World,
    view: ViewQuery<(&UiCameraView, &ExtractedCamera), With<ViewTarget>>,
    ui_view_query: Query<(&ExtractedView, Option<&SrgbUiTexture>), With<UiViewTarget>>,
    transparent_render_phases: Res<ViewSortedRenderPhases<TransparentUi>>,
    layers: Res<UiLayers>,
    listable: Res<ListableDraws>,
    #[cfg(target_os = "ios")] targets: Query<&ViewTarget>,
    #[cfg(target_os = "ios")] composite: Query<
        (
            Option<&SrgbUiCompositeBindGroup>,
            Option<&SrgbUiCompositePipelineId>,
        ),
        With<UiViewTarget>,
    >,
    #[cfg(target_os = "ios")] pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    #[cfg(target_os = "ios")]
    let view_entity = view.entity();
    let (ui_camera_view, camera) = view.into_inner();
    let ui_view_entity = ui_camera_view.0;

    let Ok((extracted_view, srgb_texture)) = ui_view_query.get(ui_view_entity) else {
        return;
    };

    let Some(transparent_phase) =
        transparent_render_phases.get(&extracted_view.retained_view_entity)
    else {
        return;
    };

    if transparent_phase.items.is_empty() {
        return;
    }

    if let Some(srgb_texture) = srgb_texture {
        draw_ui(
            world,
            camera,
            ui_view_entity,
            extracted_view,
            srgb_texture,
            transparent_phase,
            &layers,
            &listable,
            &mut ctx,
        );
    } else {
        warn!("Skipping UI pass for {ui_view_entity:?}: missing sRGB UI texture");
    }

    #[cfg(target_os = "ios")]
    if bevy_render::pipelined_rendering::metal_srgb_pass_batching() {
        let target = targets
            .get(view_entity)
            .expect("UI view was selected with ViewTarget");
        let (bind_group, pipeline_id) = composite
            .get(ui_view_entity)
            .expect("UI camera was selected with UiViewTarget");
        draw_ui_composite(
            target,
            camera,
            ui_view_entity,
            extracted_view,
            bind_group,
            pipeline_id,
            &pipeline_cache,
            &mut ctx,
        );
    }
}

fn draw_ui(
    world: &World,
    camera: &ExtractedCamera,
    ui_view_entity: Entity,
    extracted_view: &ExtractedView,
    srgb_texture: &SrgbUiTexture,
    transparent_phase: &SortedRenderPhase<TransparentUi>,
    layers: &UiLayers,
    listable: &ListableDraws,
    ctx: &mut RenderContext,
) {
    let texture = &srgb_texture.texture.texture;
    let is_listable = || listable.contain_all(transparent_phase.items.values());
    let kept = layers.shows(extracted_view, texture, || {
        if !is_listable() {
            return None;
        }
        let mut pass = TrackedRenderPass::listing(ctx.render_device());
        draw_items(&mut pass, world, camera, ui_view_entity, transparent_phase);
        pass.take_commands()
    });
    if kept {
        return;
    }

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("ui"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &srgb_texture.texture.default_view,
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
    // Main-world camera identity survives temporary render-view recreation and separates
    // cameras with the same order. Construct diagnostic labels only when recording.
    let pass_span = diagnostics.map(|diagnostics| {
        diagnostics.pass_span(
            &mut render_pass,
            format!(
                "ui/camera_{}_{}/draw",
                camera.order, *extracted_view.retained_view_entity.main_entity
            ),
        )
    });

    if layers.enabled {
        render_pass.list_commands();
    }
    draw_items(
        &mut render_pass,
        world,
        camera,
        ui_view_entity,
        transparent_phase,
    );
    let commands = render_pass.take_commands();
    layers.set_drawn(extracted_view, texture, commands, is_listable);

    if let Some(pass_span) = pass_span {
        pass_span.end(&mut render_pass);
    }
}

fn draw_items<'w>(
    pass: &mut TrackedRenderPass<'w>,
    world: &'w World,
    camera: &ExtractedCamera,
    ui_view_entity: Entity,
    phase: &SortedRenderPhase<TransparentUi>,
) {
    if let Some(viewport) = camera.viewport.as_ref() {
        pass.set_camera_viewport(viewport);
    }
    if let Err(err) = phase.render(pass, world, ui_view_entity) {
        error!("Error encountered while rendering the ui phase {err:?}");
        pass.mark_unrepeatable();
    }
}

pub fn srgb_ui_composite_pass(
    view: ViewQuery<(&UiCameraView, &ViewTarget, &ExtractedCamera)>,
    ui_view_query: Query<
        (
            &ExtractedView,
            Option<&SrgbUiCompositeBindGroup>,
            Option<&SrgbUiCompositePipelineId>,
        ),
        With<UiViewTarget>,
    >,
    transparent_render_phases: Res<ViewSortedRenderPhases<TransparentUi>>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    #[cfg(target_os = "ios")]
    if bevy_render::pipelined_rendering::metal_srgb_pass_batching() {
        return;
    }

    let (ui_camera_view, target, camera) = view.into_inner();
    let ui_view_entity = ui_camera_view.0;

    let Ok((extracted_view, composite_bind_group, pipeline_id)) = ui_view_query.get(ui_view_entity)
    else {
        return;
    };

    let Some(transparent_phase) =
        transparent_render_phases.get(&extracted_view.retained_view_entity)
    else {
        return;
    };
    if transparent_phase.items.is_empty() {
        return;
    }

    draw_ui_composite(
        target,
        camera,
        ui_view_entity,
        extracted_view,
        composite_bind_group,
        pipeline_id,
        &pipeline_cache,
        &mut ctx,
    );
}

fn draw_ui_composite(
    target: &ViewTarget,
    camera: &ExtractedCamera,
    ui_view_entity: Entity,
    extracted_view: &ExtractedView,
    composite_bind_group: Option<&SrgbUiCompositeBindGroup>,
    pipeline_id: Option<&SrgbUiCompositePipelineId>,
    pipeline_cache: &PipelineCache,
    ctx: &mut RenderContext,
) {
    let Some(composite_bind_group) = composite_bind_group else {
        warn!(
            "Skipping sRGB UI composite pass for {ui_view_entity:?}: missing composite bind group"
        );
        return;
    };
    let Some(pipeline_id) = pipeline_id else {
        warn!("Skipping sRGB UI composite pass for {ui_view_entity:?}: missing composite pipeline");
        return;
    };

    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline_id.0) else {
        return;
    };

    let diagnostics = ctx.diagnostic_recorder();
    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("srgb_ui_composite_pass"),
        color_attachments: &[Some(target.get_unsampled_color_attachment())],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.as_deref().map(|diagnostics| {
        diagnostics.pass_span(
            &mut render_pass,
            format!(
                "ui/camera_{}_{}/srgb_composite",
                camera.order, *extracted_view.retained_view_entity.main_entity
            ),
        )
    });

    render_pass.set_render_pipeline(pipeline);
    render_pass.set_bind_group(0, &composite_bind_group.bind_group, &[]);
    render_pass.draw(0..3, 0..1);
    if let Some(pass_span) = pass_span {
        pass_span.end(&mut render_pass);
    }
}

#[derive(Clone)]
pub struct TransparentUi {
    pub sort_key: FloatOrd,
    pub entity: (Entity, MainEntity),
    pub pipeline: CachedRenderPipelineId,
    pub draw_function: DrawFunctionId,
    pub batch_range: Range<u32>,
    pub extra_index: PhaseItemExtraIndex,
    pub index: usize,
    pub indexed: bool,
}

impl PhaseItem for TransparentUi {
    #[inline]
    fn entity(&self) -> Entity {
        self.entity.0
    }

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

impl SortedPhaseItem for TransparentUi {
    type SortKey = FloatOrd;

    #[inline]
    fn sort_key(&self) -> Self::SortKey {
        self.sort_key
    }

    #[inline]
    fn sort(items: &mut [Self]) {
        items.sort_by_key(Self::sort_key);
    }

    fn recalculate_sort_keys(_: &mut [Self], _: &ExtractedView) {
        // Sort keys are precalculated for UI phase items.
    }

    #[inline]
    fn indexed(&self) -> bool {
        self.indexed
    }
}

impl CachedRenderPipelinePhaseItem for TransparentUi {
    #[inline]
    fn cached_pipeline(&self) -> CachedRenderPipelineId {
        self.pipeline
    }
}

pub type DrawUi = (SetItemPipeline, DrawUiNode);

pub struct DrawUiNode;
impl<P: PhaseItem> RenderCommand<P> for DrawUiNode {
    type Param = (SRes<UiMesh<UiVertex>>, SRes<ImageNodeBindGroups>);
    type ViewQuery = Read<ViewUniformOffset>;
    type ItemQuery = Read<UiBatch>;

    fn render<'w>(
        _item: &P,
        view_uniform: &'w ViewUniformOffset,
        batch: Option<&'w UiBatch>,
        (ui_meta, image_bind_groups): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(batch) = batch else {
            return RenderCommandResult::Skip;
        };
        let ui_meta = ui_meta.into_inner();
        let image_bind_groups = image_bind_groups.into_inner();
        let Some(view_bind_group) = ui_meta.view_bind_group.as_ref() else {
            return RenderCommandResult::Failure("view_bind_group not available");
        };
        let Some(bind_group) = image_bind_groups.values.get(&batch.image) else {
            error!(
                "Skipping UI draw: missing bind group for image {:?}",
                batch.image
            );
            return RenderCommandResult::Skip;
        };

        let Some(vertices) = ui_meta.vertices.buffer() else {
            return RenderCommandResult::Failure("missing vertices to draw ui");
        };
        let Some(indices) = ui_meta.indices.buffer() else {
            return RenderCommandResult::Failure("missing indices to draw ui");
        };

        pass.set_bind_group(0, view_bind_group, &[view_uniform.offset]);
        pass.set_bind_group(1, bind_group, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_index_buffer(
            indices.slice(..),
            bevy_render::render_resource::IndexFormat::Uint32,
        );
        pass.draw_indexed(batch.range.clone(), 0, 0..1);
        RenderCommandResult::Success
    }
}
