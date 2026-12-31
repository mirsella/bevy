//! Leaves out what an opaque node in front hides.

use crate::clipping::rounded_inner_rect;
use bevy_camera::visibility::InheritedVisibility;
use bevy_color::Alpha;
use bevy_ecs::{prelude::*, system::SystemParam};
use bevy_math::{Affine2, Mat2, Rect, Vec2};
use bevy_sprite::BorderRect;
use bevy_ui::{
    BackgroundColor, CalculatedClip, ComputedNode, ComputedStackIndex, ComputedUiRenderTargetInfo,
    ComputedUiTargetCamera, UiCover, UiGlobalTransform,
};

#[derive(SystemParam)]
pub(crate) struct UiCovers<'w, 's> {
    nodes: Query<
        'w,
        's,
        (
            &'static UiCover,
            &'static ComputedNode,
            &'static ComputedStackIndex,
            &'static UiGlobalTransform,
            &'static InheritedVisibility,
            Option<&'static BackgroundColor>,
            &'static ComputedUiTargetCamera,
            &'static ComputedUiRenderTargetInfo,
        ),
        // A clipped node would hide only what lies within its clip.
        Without<CalculatedClip>,
    >,
}

/// A node that hides others.
pub(crate) struct Cover {
    camera: Entity,
    stack_index: u32,
    /// What lies in here cannot be seen.
    area: Rect,
    window: Rect,
}

impl UiCovers<'_, '_> {
    pub(crate) fn collect(&self) -> Vec<Cover> {
        self.nodes
            .iter()
            .filter_map(
                |(cover, node, stack_index, transform, visibility, background, camera, target)| {
                    let transform = Affine2::from(transform);
                    if !visibility.get() || transform.matrix2 != Mat2::IDENTITY {
                        return None;
                    }
                    let area = opaque_rect(node, background, Some(cover))?;
                    Some(Cover {
                        camera: camera.get()?,
                        stack_index: stack_index.0,
                        area: Rect {
                            min: area.min + transform.translation,
                            max: area.max + transform.translation,
                        },
                        // The area ends a pixel within the node, also at the window's edges.
                        window: Rect::from_corners(Vec2::ZERO, target.physical_size().as_vec2())
                            .inflate(-1.),
                    })
                },
            )
            .collect()
    }
}

/// What the covers in front leave of a rectangle around the origin of `transform`: `None` where
/// they hide all of it, else [`EVERYWHERE`] without the sides they cut off.
pub(crate) fn uncovered(
    covers: &[Cover],
    camera: Entity,
    stack_index: &ComputedStackIndex,
    transform: Affine2,
    size: Vec2,
) -> Option<Rect> {
    let [x, y] = [transform.matrix2.x_axis, transform.matrix2.y_axis].map(Vec2::abs);
    let bounds =
        Rect::from_center_half_size(transform.translation, 0.5 * (x * size.x + y * size.y));
    let mut rest = EVERYWHERE;
    for cover in covers {
        if cover.stack_index <= stack_index.0 || cover.camera != camera {
            continue;
        }
        let shown = bounds.intersect(cover.window).intersect(rest);
        if shown.intersect(cover.area).is_empty() {
            continue;
        }
        rest = rest.intersect(beside(cover.area, shown));
        if shown.intersect(rest).is_empty() {
            return None;
        }
    }
    Some(rest)
}

pub(crate) const EVERYWHERE: Rect = Rect {
    min: Vec2::NEG_INFINITY,
    max: Vec2::INFINITY,
};

/// The side of `area` with all that it leaves of `shown`. [`EVERYWHERE`] if something is left on
/// several sides.
fn beside(area: Rect, shown: Rect) -> Rect {
    let mut side = EVERYWHERE;
    let starts = area.min.cmple(shown.min);
    let ends = area.max.cmpge(shown.max);
    for (axis, across) in [(0, 1), (1, 0)] {
        if !starts.test(across) || !ends.test(across) {
            continue;
        }
        if starts.test(axis) {
            side.min[axis] = area.max[axis];
        } else if ends.test(axis) {
            side.max[axis] = area.min[axis];
        }
    }
    side
}

/// Where a node paints everything opaque, around its centre. Clear of the rounded corners and the
/// half-pixel antialiasing band, including during transforms.
pub(crate) fn opaque_rect(
    node: &ComputedNode,
    background: Option<&BackgroundColor>,
    cover: Option<&UiCover>,
) -> Option<Rect> {
    let border = if cover.is_some_and(|cover| cover.opaque_material) {
        BorderRect::ZERO
    } else if background.is_some_and(|background| background.is_fully_opaque()) {
        // The background covers only the inside of the border.
        node.border()
    } else {
        return None;
    };
    rounded_inner_rect(node.size(), border, node.border_radius())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        box_shadow::ExtractedBoxShadows,
        test_app::{show, test_app},
        ExtractedUiNodes,
    };
    use bevy_app::App;
    use bevy_camera::visibility::Visibility;
    use bevy_color::Color;
    use bevy_math::Rot2;
    use bevy_render::{Render, RenderApp, RenderSystems};
    use bevy_ui::prelude::*;

    /// A box with an outline and a shadow, in the 64 pixel wide window.
    fn node(left: f32, top: f32, width: f32, height: f32) -> impl Bundle {
        (
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(left),
                top: Val::Px(top),
                width: Val::Px(width),
                height: Val::Px(height),
                ..Default::default()
            },
            Outline::new(Val::Px(1.), Val::ZERO, Color::WHITE),
            BoxShadow::new(Color::BLACK, Val::ZERO, Val::ZERO, Val::ZERO, Val::Px(1.)),
        )
    }

    #[test]
    fn covers_cut_off_the_sides_they_reach_across() {
        let rect = |x0, y0, x1, y1| Rect::from_corners(Vec2::new(x0, y0), Vec2::new(x1, y1));
        let (camera, other) = (
            Entity::from_raw_u32(1).unwrap(),
            Entity::from_raw_u32(2).unwrap(),
        );
        let cover = |camera, stack_index, area| Cover {
            camera,
            stack_index,
            area,
            window: rect(1., 1., 99., 199.),
        };
        let left = |covers: &[Cover], node: Rect| {
            let transform = Affine2::from_translation(node.center());
            uncovered(
                covers,
                camera,
                &ComputedStackIndex(1),
                transform,
                node.size(),
            )
        };
        let everything = rect(-50., -50., 150., 250.);
        let above = Rect {
            max: Vec2::new(f32::INFINITY, 80.),
            ..EVERYWHERE
        };
        let sheet = || cover(camera, 2, rect(1., 80., 99., 199.));
        assert_eq!(left(&[sheet()], everything), Some(above));
        assert_eq!(left(&[sheet()], rect(20., 90., 40., 110.)), None);
        assert_eq!(left(&[sheet()], rect(20., 10., 40., 30.)), Some(EVERYWHERE));
        // What a second one leaves of the rest.
        let top = cover(camera, 3, rect(1., 1., 99., 40.));
        let between = Rect {
            min: Vec2::new(f32::NEG_INFINITY, 40.),
            ..above
        };
        assert_eq!(left(&[sheet(), top], everything), Some(between));
        let page = cover(camera, 3, rect(1., 1., 99., 90.));
        assert_eq!(left(&[sheet(), page], everything), None);
        for (cover, why) in [
            (cover(camera, 2, rect(1., 80., 90., 199.)), "a side stays"),
            (cover(camera, 2, rect(1., 80., 99., 120.)), "both ends stay"),
            (cover(camera, 1, rect(1., 80., 99., 199.)), "it lies behind"),
            (cover(other, 2, rect(1., 80., 99., 199.)), "another camera"),
        ] {
            assert_eq!(left(&[cover], everything), Some(EVERYWHERE), "{why}");
        }
    }

    #[test]
    fn a_cover_hides_only_what_lies_behind_it_and_within_its_shape() {
        let mut app = test_app();
        // A sheet with rounded upper corners over all but the top of the window.
        let mut sheet = Node {
            position_type: PositionType::Absolute,
            top: Val::Px(16.),
            width: Val::Percent(100.),
            height: Val::Px(48.),
            border: UiRect::horizontal(Val::Px(1.)),
            border_radius: BorderRadius::top(Val::Px(12.)),
            ..Default::default()
        };
        show(
            &mut app,
            (
                Node {
                    width: Val::Percent(100.),
                    height: Val::Percent(100.),
                    ..Default::default()
                },
                children![
                    node(8., 34., 48., 8.),
                    // Past the window's edges, where a sheet's border is.
                    node(-20., 40., 104., 60.),
                    // Beside a corner, above the edge, and in front.
                    node(5., 22., 30., 8.),
                    node(20., 8., 20., 20.),
                    (
                        sheet.clone(),
                        UiCover::default(),
                        BoxShadow::new(Color::BLACK, Val::ZERO, Val::ZERO, Val::ZERO, Val::Px(1.)),
                        children![node(8., 8., 8., 8.)]
                    ),
                ],
            ),
        );
        // Outlines, shadows, and whether the sheet cuts off its own, before drawing takes them.
        #[derive(Resource, Default, Clone, Copy)]
        struct Extracted(usize, usize, bool);
        app.sub_app_mut(RenderApp)
            .init_resource::<Extracted>()
            .add_systems(
                Render,
                (|nodes: Res<ExtractedUiNodes>,
                  shadows: Res<ExtractedBoxShadows>,
                  mut extracted: ResMut<Extracted>| {
                    let shadows = &shadows.box_shadows;
                    let own = shadows.iter().find(|shadow| shadow.size.x == 64.);
                    *extracted = Extracted(
                        nodes.uinodes.len(),
                        shadows.len(),
                        own.is_some_and(|shadow| shadow.clip.is_some()),
                    );
                })
                .in_set(RenderSystems::ExtractCommands),
            );
        let seen = |app: &mut App| {
            app.update();
            let Extracted(outlines, shadows, cut) = *app.sub_app(RenderApp).world().resource();
            (outlines, shadows, cut)
        };
        let mut cover = app.world_mut().query_filtered::<Entity, With<UiCover>>();
        let cover = cover.single(app.world()).unwrap();
        let mut set = |app: &mut App, change: &dyn Fn(EntityWorldMut)| {
            change(app.world_mut().entity_mut(cover));
            seen(app)
        };
        assert_eq!(
            set(&mut app, &|_| ()),
            (5, 6, false),
            "a cover that is not opaque"
        );
        let opaque = |mut cover: EntityWorldMut| {
            cover.insert(UiCover {
                opaque_material: true,
            });
        };
        assert_eq!(set(&mut app, &opaque), (3, 4, true), "an opaque material");
        let faded = |mut cover: EntityWorldMut| {
            cover.insert((
                UiCover::default(),
                BackgroundColor(Color::BLACK.with_alpha(0.9)),
            ));
        };
        assert_eq!(set(&mut app, &faded), (5, 6, false), "a fading background");
        let filled = |mut cover: EntityWorldMut| {
            cover.insert(BackgroundColor(Color::BLACK));
        };
        assert_eq!(
            set(&mut app, &filled),
            (4, 5, false),
            "an opaque background within its border"
        );
        let turned = |mut cover: EntityWorldMut| {
            cover.insert(UiTransform::from_rotation(Rot2::degrees(5.)));
        };
        assert_eq!(set(&mut app, &turned), (5, 6, false), "a turned cover");
        let hidden = |mut cover: EntityWorldMut| {
            cover.insert((UiTransform::default(), Visibility::Hidden));
        };
        assert_eq!(set(&mut app, &hidden), (4, 4, false), "a hidden cover");
        // Slid down until only its corners are left.
        sheet.top = Val::Px(54.);
        let lowered = move |mut cover: EntityWorldMut| {
            cover.insert((sheet.clone(), Visibility::Inherited));
        };
        assert_eq!(set(&mut app, &lowered), (5, 6, false), "a sheet slid away");
    }
}
