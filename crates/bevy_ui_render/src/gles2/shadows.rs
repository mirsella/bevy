//! Draws box shadows from [pictures](crate::pictures).

use crate::{
    box_shadow::{
        extract_shadows, prepare_shadows, BoxShadowPipeline, BoxShadowPlugin, BoxShadowVertex,
        DrawBoxShadows, ExtractedBoxShadow, ExtractedBoxShadows,
    },
    kept::AddListableDraw,
    pictures::{
        add_picture_pass, Attributes, Footprint, Node, PictureParams, Retained, SetPicture,
    },
    ui_mesh::{DrawUiMesh, UiMesh},
    TransparentUi,
};
use bevy_app::prelude::*;
use bevy_color::ColorToComponents;
use bevy_ecs::prelude::*;
use bevy_math::{Affine2, Mat2, Rect, Vec2};
use bevy_render::{
    gles2::on_gles2,
    render_phase::{SetItemPipeline, ViewSortedRenderPhases},
    render_resource::PipelineCache,
    renderer::{RenderContext, RenderDevice, RenderQueue},
    view::ViewUniformOffset,
    Extract, ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderSystems,
};
use bevy_ui::{CalculatedClip, ComputedUiRenderTargetInfo};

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
            .add_listable_draw::<DrawShadowPicture>()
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

/// The part of a shadow to keep a picture of, from its top-left corner. That is all of it, unless
/// it is larger than the window, as a sheet's is. Then it is what its clip leaves, which stays the
/// same while the sheet slides, and no more than the window in either direction.
fn pictured_part(shadow: &ExtractedBoxShadow, window: Vec2) -> Rect {
    let whole = Rect::from_corners(Vec2::ZERO, shadow.bounds);
    if shadow.bounds.element_product() <= window.element_product()
        || shadow.transform.matrix2 != Mat2::IDENTITY
    {
        return whole;
    }
    let corner = shadow.transform.translation - 0.5 * shadow.bounds;
    let mut part = whole;
    if let Some(CalculatedClip::Rects(clips)) = &shadow.clip {
        for clip in clips {
            if clip.world_to_clip_local == Affine2::IDENTITY {
                part = part.intersect(Rect {
                    min: clip.rect.min - corner,
                    max: clip.rect.max - corner,
                });
            }
        }
    }
    for axis in 0..2 {
        if part.size()[axis] > window[axis] {
            part.min[axis] = part.min[axis].max(-corner[axis]);
            part.max[axis] = part.max[axis].min(window[axis] - corner[axis]);
        }
    }
    part
}

fn remember_shadows(
    mut retained: ResMut<Retained<BoxShadowPlugin>>,
    extracted: Res<ExtractedBoxShadows>,
    targets: Extract<Query<&ComputedUiRenderTargetInfo>>,
) {
    retained.nodes.clear();
    retained
        .nodes
        .extend(extracted.box_shadows.iter().map(|shadow| {
            let footprint = if shadow.blur_radius >= MIN_FILTERED_BLUR {
                let window = targets.get(shadow.main_entity.id()).ok()?.physical_size();
                Footprint::filtered(shadow.bounds, pictured_part(shadow, window.as_vec2()))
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

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_color::LinearRgba;
    use bevy_ecs::entity::Entity;
    use bevy_ui::ResolvedBorderRadius;

    #[test]
    fn a_sheet_keeps_a_picture_of_the_shadow_above_it_while_it_slides() {
        let window = Vec2::new(100., 200.);
        let part = |size: Vec2, top: f32| {
            let bounds = size + 6. * 10.;
            let mut clip = CalculatedClip::default();
            // The sheet itself hides the rest.
            let mut above = Rect::from_corners(Vec2::NEG_INFINITY, Vec2::INFINITY);
            above.max.y = top + 8.;
            clip.push_rect(above, Affine2::IDENTITY);
            pictured_part(
                &ExtractedBoxShadow {
                    stack_index: 0,
                    transform: Affine2::from_translation(Vec2::new(50., top + 0.5 * size.y)),
                    bounds,
                    opaque_rect: None,
                    clip: Some(clip),
                    extracted_camera_entity: Entity::PLACEHOLDER,
                    color: LinearRgba::BLACK,
                    radius: ResolvedBorderRadius::default(),
                    blur_radius: 10.,
                    size,
                    main_entity: Entity::PLACEHOLDER.into(),
                    render_entity: Entity::PLACEHOLDER,
                },
                window,
            )
        };
        let sheet = Vec2::new(100., 160.);
        let strip = Rect::new(30., 0., 130., 38.);
        for top in [20., 40., 71.25, 150.] {
            assert_eq!(part(sheet, top), strip);
        }
        let button = Vec2::new(60., 20.);
        assert_eq!(part(button, 40.), Rect::new(0., 0., 120., 80.));
    }
}
