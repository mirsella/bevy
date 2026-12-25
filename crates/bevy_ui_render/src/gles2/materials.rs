//! Draws nodes of the materials that [`RetainedUiMaterialPlugin`] names from
//! [pictures](super::pictures).

use super::pictures::{
    add_picture_pass, Attributes, Footprint, Node, PictureParams, Retained, SetPicture,
};
use crate::{
    prelude::UiMaterial, DrawUiMaterial, DrawUiMaterialNode, ExtractedUiMaterialNodes,
    PreparedUiMaterial, SetMatUiViewBindGroup, TransparentUi, UiMaterialMeta, UiMaterialPipeline,
    UiMaterialVertex,
};
use bevy_app::prelude::*;
use bevy_asset::Assets;
use bevy_ecs::prelude::*;
use bevy_render::{
    gles2::on_gles2,
    render_asset::RenderAssets,
    render_phase::{AddRenderCommand, SetItemPipeline, ViewSortedRenderPhases},
    render_resource::PipelineCache,
    renderer::{RenderContext, RenderDevice, RenderQueue},
    view::ViewUniformOffset,
    Extract, ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderSystems,
};

/// Draws nodes of the material `M` from a picture on OpenGL ES 2.0, as long as they look the same.
///
/// The function tells whether a material's nodes look the same every frame until the material, the
/// node's size, its border or its corner radius changes. That does not hold if the shaders read the
/// time, the position on screen or the rest of the view, or sample a texture whose content changes.
pub struct RetainedUiMaterialPlugin<M: UiMaterial>(pub fn(&M) -> bool);

impl<M: UiMaterial> Plugin for RetainedUiMaterialPlugin<M> {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .insert_resource(IsStatic(self.0))
            .init_gpu_resource::<Retained<M>>()
            .add_render_command::<TransparentUi, DrawMaterialPicture<M>>()
            .add_systems(
                ExtractSchedule,
                remember_materials::<M>
                    .after(crate::extract_ui_material_nodes::<M>)
                    .run_if(on_gles2),
            )
            .add_systems(
                Render,
                show_material_pictures::<M>
                    .in_set(RenderSystems::PrepareBindGroups)
                    .after(crate::prepare_uimaterial_nodes::<M>)
                    .run_if(on_gles2),
            );
        add_picture_pass(render_app, draw_material_pictures::<M>);
    }
}

#[derive(Resource)]
struct IsStatic<M: UiMaterial>(fn(&M) -> bool);

type DrawMaterialPicture<M> = (
    SetItemPipeline,
    SetMatUiViewBindGroup<M, 0>,
    SetPicture<M>,
    DrawUiMaterialNode<M>,
);

fn remember_materials<M: UiMaterial>(
    mut retained: ResMut<Retained<M>>,
    extracted: Res<ExtractedUiMaterialNodes<M>>,
    materials: Extract<Res<Assets<M>>>,
    is_static: Res<IsStatic<M>>,
) {
    retained.nodes.clear();
    retained.nodes.extend(extracted.uinodes.iter().map(|node| {
        if !materials.get(node.material).is_some_and(is_static.0) {
            return None;
        }
        let size = node.rect.size();
        let footprint = Footprint::new(node.transform, size)?;
        // As in `UiMaterialVertex`.
        let mut attributes = Attributes::new();
        attributes.extend(size.to_array());
        attributes.extend(node.border.min_inset.to_array());
        attributes.extend(node.border.max_inset.to_array());
        attributes.extend(node.border_radius);
        Some(Node {
            entity: node.render_entity,
            footprint,
            attributes,
            material: Some(node.material.untyped()),
            uniform: None,
        })
    }));
}

fn show_material_pictures<M: UiMaterial>(
    mut retained: ResMut<Retained<M>>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    pipeline: Res<UiMaterialPipeline<M>>,
    materials: Res<RenderAssets<PreparedUiMaterial<M>>>,
    mut params: PictureParams,
) {
    retained.show::<UiMaterialVertex, DrawUiMaterial<M>, DrawMaterialPicture<M>>(
        &mut phases,
        &pipeline.view_layout,
        |material| {
            let material = materials.get(material.typed::<M>())?;
            Some(material.bind_group.clone())
        },
        &mut params,
    );
}

fn draw_material_pictures<M: UiMaterial>(
    mut retained: ResMut<Retained<M>>,
    meta: Res<UiMaterialMeta<M>>,
    views: Query<&ViewUniformOffset>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut ctx: RenderContext,
) {
    let view = meta.view_bind_group.as_ref();
    let pictures = &mut retained.pictures;
    pictures.draw(view, &views, &cache, &device, &queue, &mut ctx);
}
