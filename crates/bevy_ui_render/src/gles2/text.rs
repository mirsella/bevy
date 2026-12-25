//! Draws plain text with a short shader. Much of the screen is text, and choosing between all that
//! `ui.wgsl` can draw costs more for each pixel than drawing a glyph.

use crate::{
    queue_uinodes, shader_flags::*, ExtractedGlyph, ExtractedUiItem, ExtractedUiNode,
    ExtractedUiNodes, TransparentUi,
};
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_platform::collections::HashMap;
use bevy_render::{
    gles2::on_gles2,
    render_phase::{PhaseItem, ViewSortedRenderPhases},
    render_resource::{CachedRenderPipelineId, PipelineCache},
    GpuResourceAppExt, Render, RenderApp, RenderSystems,
};

pub(super) struct PlainTextPlugin;

impl Plugin for PlainTextPlugin {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app.init_gpu_resource::<TextPipelines>().add_systems(
            Render,
            choose_text_pipelines
                .in_set(RenderSystems::Queue)
                .after(queue_uinodes)
                .run_if(on_gles2),
        );
    }
}

/// For each UI pipeline, the one that draws only plain text.
#[derive(Resource, Default)]
struct TextPipelines(HashMap<CachedRenderPipelineId, CachedRenderPipelineId>);

fn choose_text_pipelines(
    extracted: Res<ExtractedUiNodes>,
    pipeline_cache: Res<PipelineCache>,
    mut text_pipelines: ResMut<TextPipelines>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
) {
    for phase in phases.values_mut() {
        for item in phase.items.iter_mut() {
            let is_plain = extracted
                .uinodes
                .get(item.index)
                .filter(|node| node.render_entity == item.entity())
                .is_some_and(|node| is_plain_text(node, &extracted.glyphs));
            // The descriptor can only be read once the pipeline is there.
            if !is_plain || pipeline_cache.get_render_pipeline(item.pipeline).is_none() {
                continue;
            }
            let text = *text_pipelines.0.entry(item.pipeline).or_insert_with(|| {
                let full = pipeline_cache.get_render_pipeline_descriptor(item.pipeline);
                let mut text = full.clone();
                text.label = Some("ui_text_pipeline".into());
                text.vertex.shader_defs.push("TEXT_GLYPHS".into());
                if let Some(fragment) = &mut text.fragment {
                    fragment.shader_defs.push("TEXT_GLYPHS".into());
                }
                pipeline_cache.queue_render_pipeline(text)
            });
            if pipeline_cache.get_render_pipeline(text).is_some() {
                item.pipeline = text;
            }
        }
    }
}

/// Whether every glyph in this node is a plain fill, outline or shadow.
fn is_plain_text(node: &ExtractedUiNode, glyphs: &[ExtractedGlyph]) -> bool {
    let ExtractedUiItem::Glyphs { range } = &node.item else {
        return false;
    };
    glyphs[range.clone()].iter().all(|glyph| {
        glyph.flags & (TEXT_GLYPH | TEXT_EFFECT_SHADOW) != 0
            && glyph.flags & (TEXT_GROUP | TEXT_GRADIENT) == 0
    })
}
