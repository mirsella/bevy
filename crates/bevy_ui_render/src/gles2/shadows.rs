//! Draws box shadows from [pictures](crate::pictures).

use crate::{
    box_shadow::{
        extract_shadows, prepare_shadows, BoxShadowPipeline, BoxShadowPlugin, BoxShadowVertex,
        DrawBoxShadows, ExtractedBoxShadows,
    },
    pictures::{
        add_picture_pass, Attributes, Footprint, Node, PictureParams, Retained, SetPicture,
    },
    ui_mesh::{DrawUiMesh, UiMesh},
    TransparentUi,
};
use bevy_app::prelude::*;
use bevy_color::ColorToComponents;
use bevy_ecs::prelude::*;
use bevy_render::{
    gles2::on_gles2,
    render_phase::{AddRenderCommand, SetItemPipeline, ViewSortedRenderPhases},
    render_resource::PipelineCache,
    renderer::{RenderContext, RenderDevice, RenderQueue},
    view::ViewUniformOffset,
    ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderSystems,
};

/// The least blur, in pixels, whose picture may be drawn filtered. The blur is a Gaussian of this
/// deviation, so along an edge linear filtering is off by at most 0.242 / (8 * 2 * 2) = 0.8 % of
/// the shadow's alpha.
const MIN_FILTERED_BLUR: f32 = 2.;

pub(super) struct ShadowPicturesPlugin;

impl Plugin for ShadowPicturesPlugin {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_gpu_resource::<Retained<BoxShadowPlugin>>()
            .add_render_command::<TransparentUi, DrawShadowPicture>()
            .add_systems(
                ExtractSchedule,
                remember_shadows.after(extract_shadows).run_if(on_gles2),
            )
            .add_systems(
                Render,
                show_shadow_pictures
                    .in_set(RenderSystems::PrepareBindGroups)
                    .after(prepare_shadows)
                    .run_if(on_gles2),
            );
        add_picture_pass::<BoxShadowPlugin, _>(render_app, draw_shadow_pictures);
    }
}

type DrawShadowPicture = (
    SetItemPipeline,
    SetPicture<BoxShadowPlugin>,
    DrawUiMesh<BoxShadowVertex>,
);

fn remember_shadows(
    mut retained: ResMut<Retained<BoxShadowPlugin>>,
    extracted: Res<ExtractedBoxShadows>,
) {
    retained.nodes.clear();
    retained
        .nodes
        .extend(extracted.box_shadows.iter().map(|shadow| {
            let footprint = if shadow.blur_radius >= MIN_FILTERED_BLUR {
                Footprint::filtered(shadow.bounds)
            } else {
                Footprint::new(shadow.transform, shadow.bounds)?
            };
            // As in `BoxShadowVertex`.
            let mut attributes = Attributes::new();
            attributes.extend(shadow.color.to_f32_array());
            attributes.extend(shadow.size.to_array());
            attributes.extend(<[f32; 4]>::from(shadow.radius));
            attributes.push(shadow.blur_radius);
            attributes.extend(shadow.bounds.to_array());
            Some(Node {
                entity: shadow.render_entity,
                footprint,
                attributes,
                material: None,
                uniform: None,
            })
        }));
}

fn show_shadow_pictures(
    mut retained: ResMut<Retained<BoxShadowPlugin>>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    pipeline: Res<BoxShadowPipeline>,
    mut params: PictureParams,
) {
    retained.show::<BoxShadowVertex, DrawBoxShadows, DrawShadowPicture>(
        &mut phases,
        &pipeline.view_layout,
        |_| None,
        &mut params,
    );
}

fn draw_shadow_pictures(
    mut retained: ResMut<Retained<BoxShadowPlugin>>,
    mesh: Res<UiMesh<BoxShadowVertex>>,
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
