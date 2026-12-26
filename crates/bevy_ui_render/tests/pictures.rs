//! Compares nodes that [`RetainedUiMaterialPlugin`] draws from pictures with the same nodes shaded
//! in every frame: whatever changes a node's look must show in the very next frame.
//!
//! `cargo test -p bevy_ui_render --test pictures -- --ignored`, with `WGPU_BACKEND` for another
//! graphics API than the default.

use bevy_app::PluginGroup;
use bevy_app::{App, PluginsState};
use bevy_asset::{uuid_handle, Asset, Assets, Handle};
use bevy_camera::{Camera2d, Hdr, RenderTarget};
use bevy_color::Color;
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_internal::{window::WindowPlugin, DefaultPlugins};
use bevy_math::{Affine2, Vec2, Vec4};
use bevy_reflect::TypePath;
use bevy_render::{
    error_handler::{RenderErrorHandler, RenderErrorPolicy},
    render_asset::RenderAssets,
    render_resource::*,
    renderer::{PendingCommandBuffers, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue},
    settings::WgpuSettings,
    texture::GpuImage,
    RenderApp, RenderPlugin, RenderStartup,
};
use bevy_shader::{Shader, ShaderRef};
use bevy_ui::prelude::*;
use bevy_ui::{ComputedNode, UiGlobalTransform, UiTargetCamera, UiTransform, Val2};
use bevy_ui_render::prelude::*;
use bevy_ui_render::RetainedUiMaterialPlugin;

const SHADER: Handle<Shader> = uuid_handle!("1f7a2c2e-6d0d-4c55-9b0c-3f6a0f2f6a11");

/// Red and green show all that a node's look may depend on. Blue tells odd from even frames, which
/// a picture cannot.
const SOURCE: &str = "
#import bevy_render::globals::Globals
#import bevy_ui::ui_vertex_output::UiVertexOutput

@group(0) @binding(1) var<uniform> globals: Globals;
@group(1) @binding(0) var<uniform> color: vec4<f32>;

const BRIGHTNESS = 1.0;

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let point = (in.uv - 0.5) * in.size;
    let radius = select(in.border_radius.x, in.border_radius.z, point.x + point.y > 0.0);
    let corner = abs(point) - 0.5 * in.size + radius;
    let edge = length(max(corner, vec2(0.0))) + min(max(corner.x, corner.y), 0.0) - radius;
    let rim = clamp(edge + in.border_widths.x + 0.5, 0.0, 1.0);
    let red = mix(color.r * in.uv.x, 1.0, rim) * BRIGHTNESS;
    let green = mix(color.g * in.uv.y, 0.0, rim) * BRIGHTNESS;
    let odd = f32(globals.frame_count % 2u);
    return vec4(red, green, odd, color.a * clamp(0.5 - edge, 0.0, 1.0));
}
";

#[derive(Asset, AsBindGroup, TypePath, Clone)]
struct Panel {
    #[uniform(0)]
    color: Vec4,
}

impl UiMaterial for Panel {
    fn fragment_shader() -> ShaderRef {
        SHADER.into()
    }
}

/// Longer than nodes wait for their pictures.
const SETTLE: usize = 16;

/// A picture is rounded to 8 bits once more before it is blended, in the UI's gamma.
const TOLERANCE: u8 = 4;

struct Frame {
    width: usize,
    pixels: Vec<[u8; 4]>,
}

impl Frame {
    fn at(&self, point: Vec2) -> [u8; 4] {
        self.pixels[point.y as usize * self.width + point.x as usize]
    }

    /// The largest difference in red and green.
    fn difference(&self, other: &Frame) -> u8 {
        assert_eq!(self.pixels.len(), other.pixels.len());
        self.pixels
            .iter()
            .zip(&other.pixels)
            .flat_map(|(a, b)| [a[0].abs_diff(b[0]), a[1].abs_diff(b[1])])
            .max()
            .unwrap()
    }
}

struct Scene {
    app: App,
    camera: Entity,
    target: Handle<Image>,
    root: Entity,
    list: Entity,
    /// The third is the one that `list` clips.
    nodes: [Entity; 4],
    /// One per node, because neighbours with the same material are one draw, and a spare one.
    materials: [Handle<Panel>; 5],
}

fn settings() -> WgpuSettings {
    WgpuSettings::default()
}

fn target(width: u32, height: u32) -> Image {
    let mut image = Image::new_target_texture(width, height, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    image
}

fn placed(left: f32, top: f32, width: f32, height: f32) -> Node {
    Node {
        position_type: PositionType::Absolute,
        left: px(left),
        top: px(top),
        width: px(width),
        height: px(height),
        border: UiRect::all(px(3)),
        border_radius: BorderRadius::all(px(9)),
        ..Default::default()
    }
}

impl Scene {
    fn new(pictures: bool) -> Self {
        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(RenderPlugin {
                    render_creation: settings().into(),
                    synchronous_pipeline_compilation: true,
                    ..Default::default()
                })
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: bevy_internal::window::ExitCondition::DontExit,
                    ..Default::default()
                }),
        )
        .add_plugins(UiMaterialPlugin::<Panel>::default());
        if pictures {
            app.add_plugins(RetainedUiMaterialPlugin::<Panel>(|_| true));
        }
        while app.plugins_state() == PluginsState::Adding {
            bevy_tasks::tick_global_task_pools_on_main_thread();
        }
        app.finish();
        app.cleanup();

        let world = app.world_mut();
        world
            .resource_mut::<Assets<Shader>>()
            .insert(&SHADER, Shader::from_wgsl(SOURCE, "pictures_test.wgsl"))
            .unwrap();
        let target = world.resource_mut::<Assets<Image>>().add(target(200, 160));
        let materials =
            [[1., 0.6], [0.3, 1.], [0.8, 0.8], [0.5, 0.2], [0.1, 0.4]].map(|[red, green]| {
                let color = Vec4::new(red, green, 0., 0.8);
                world.resource_mut::<Assets<Panel>>().add(Panel { color })
            });
        let camera = world
            .spawn((
                Camera2d,
                RenderTarget::from(target.clone()),
                IsDefaultUiCamera,
            ))
            .id();
        let root = world
            .spawn((
                Node {
                    width: percent(100),
                    height: percent(100),
                    ..Default::default()
                },
                BackgroundColor(Color::srgb(0.2, 0.4, 0.6)),
            ))
            .id();
        let list = world
            .spawn((
                Node {
                    border: UiRect::ZERO,
                    border_radius: BorderRadius::ZERO,
                    overflow: Overflow::clip(),
                    ..placed(10., 60., 100., 50.)
                },
                ChildOf(root),
            ))
            .id();
        let nodes = [
            (placed(10., 10., 60., 40.), root),
            (placed(80., 10., 60., 40.), root),
            (placed(5., 20., 50., 60.), list),
            (placed(120., 60., 50., 30.), root),
        ];
        let nodes = core::array::from_fn(|index| {
            let (node, parent) = nodes[index].clone();
            let material = MaterialNode(materials[index].clone());
            world.spawn((material, node, ChildOf(parent))).id()
        });
        Self {
            app,
            camera,
            target,
            root,
            list,
            nodes,
            materials,
        }
    }

    fn frame(&mut self) -> Frame {
        self.app.update();
        let world = self.app.sub_app(RenderApp).world();
        let (device, queue) = (
            world.resource::<RenderDevice>(),
            world.resource::<RenderQueue>(),
        );
        let texture = &world
            .resource::<RenderAssets<GpuImage>>()
            .get(&self.target)
            .expect("the target is on the GPU")
            .texture;
        let size = texture.size();
        let stride = RenderDevice::align_copy_bytes_per_row(size.width as usize * 4);
        let buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: stride as u64 * u64::from(size.height),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride as u32),
                    rows_per_image: None,
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(MapMode::Read, |result| result.unwrap());
        device.poll(PollType::wait_indefinitely()).unwrap();
        let bytes = buffer.slice(..).get_mapped_range();
        Frame {
            width: size.width as usize,
            pixels: bytes
                .chunks_exact(stride)
                .flat_map(|row| row[..size.width as usize * 4].chunks_exact(4))
                .map(|pixel| pixel.try_into().unwrap())
                .collect(),
        }
    }

    /// Whether each node is drawn from a picture, by a pixel near the middle of its top edge.
    fn from_pictures(&mut self) -> [bool; 4] {
        let points = self.nodes.map(|node| {
            let node = self.app.world().entity(node);
            let size = node.get::<ComputedNode>().unwrap().size;
            let transform: Affine2 = node.get::<UiGlobalTransform>().unwrap().affine();
            transform.transform_point2(Vec2::new(0., 10. - 0.5 * size.y))
        });
        let (one, next) = (self.frame(), self.frame());
        points.map(|point| one.at(point)[2].abs_diff(next.at(point)[2]) <= 1)
    }

    fn edit<C: Component<Mutability = bevy_ecs::component::Mutable>>(
        &mut self,
        entity: Entity,
        edit: impl FnOnce(&mut C),
    ) {
        edit(&mut self.app.world_mut().get_mut::<C>(entity).unwrap());
    }

    fn insert_shader(&mut self, source: String) {
        self.app
            .world_mut()
            .resource_mut::<Assets<Shader>>()
            .insert(&SHADER, Shader::from_wgsl(source, "pictures_test.wgsl"))
            .unwrap();
    }
}

const ALL: [bool; 4] = [true; 4];

struct Pair {
    pictures: Scene,
    shaded: Scene,
}

impl Pair {
    fn new() -> Self {
        let mut pair = Self {
            pictures: Scene::new(true),
            shaded: Scene::new(false),
        };
        // Until the shaders and the target are there.
        for _ in 0..4 {
            pair.pictures.app.update();
            pair.shaded.app.update();
        }
        pair.settle("at the start", ALL);
        pair
    }

    /// Both draw the same from the next frame on, and afterwards the nodes in `expected` are drawn
    /// from pictures.
    fn settle(&mut self, what: &str, expected: [bool; 4]) {
        for frame in 0..SETTLE {
            let difference = self.pictures.frame().difference(&self.shaded.frame());
            assert!(
                difference <= TOLERANCE,
                "{what}: frame {frame} is off by {difference}"
            );
        }
        assert_eq!(self.pictures.from_pictures(), expected, "{what}");
        assert_eq!(self.shaded.from_pictures(), [false; 4], "{what}");
    }

    /// `change` alters the look of the scene, so that an old picture would be noticed.
    fn change(&mut self, what: &str, expected: [bool; 4], change: impl Fn(&mut Scene)) {
        let before = self.shaded.frame();
        self.pictures.frame();
        change(&mut self.pictures);
        change(&mut self.shaded);
        let after = self.shaded.frame();
        let difference = self.pictures.frame().difference(&after);
        assert!(
            difference <= TOLERANCE,
            "{what}: the next frame is off by {difference}"
        );
        if before.pixels.len() == after.pixels.len() {
            let difference = before.difference(&after);
            assert!(
                difference > 4 * TOLERANCE,
                "{what}: a change of {difference} proves nothing"
            );
        }
        self.settle(what, expected);
    }
}

#[test]
#[ignore = "Requires a hardware graphics adapter"]
fn every_change_shows_in_the_next_frame() {
    let mut pair = Pair::new();

    pair.change("a material's values", ALL, |scene| {
        let mut panels = scene.app.world_mut().resource_mut::<Assets<Panel>>();
        panels.get_mut(&scene.materials[0]).unwrap().color = Vec4::new(0.5, 1., 0., 0.8);
    });
    pair.change("another material", ALL, |scene| {
        let other = scene.materials[4].clone();
        scene.edit::<MaterialNode<Panel>>(scene.nodes[0], |material| material.0 = other);
    });
    pair.change("the size", ALL, |scene| {
        scene.edit::<Node>(scene.nodes[0], |node| node.width = px(48));
    });
    pair.change("the border", ALL, |scene| {
        scene.edit::<Node>(scene.nodes[0], |node| node.border = UiRect::all(px(6)));
    });
    pair.change("the corners", ALL, |scene| {
        scene.edit::<Node>(scene.nodes[0], |node| {
            node.border_radius = BorderRadius::all(px(18));
        });
    });
    pair.change("the place between the pixels", ALL, |scene| {
        scene.edit::<UiTransform>(scene.nodes[1], |transform| {
            transform.translation = Val2::px(0.5, 0.25);
        });
    });
    pair.change("the shader", ALL, |scene| {
        scene.insert_shader(SOURCE.replace("BRIGHTNESS = 1.0", "BRIGHTNESS = 0.6"));
    });
    pair.change("another node in the place of one", ALL, |scene| {
        let world = scene.app.world_mut();
        world.despawn(scene.nodes[0]);
        scene.nodes[0] = world
            .spawn((
                MaterialNode(scene.materials[0].clone()),
                placed(20., 5., 50., 45.),
                ChildOf(scene.root),
            ))
            .id();
    });
}

/// Items of a phase that follow each other with one material become one draw.
#[test]
#[ignore = "Requires a hardware graphics adapter"]
fn neighbours_with_one_material_never_show_each_others_picture() {
    let mut pair = Pair::new();
    for scene in [&mut pair.pictures, &mut pair.shaded] {
        let hidden = (
            MaterialNode(scene.materials[2].clone()),
            placed(5., -200., 50., 25.),
        );
        let world = scene.app.world_mut();
        let hidden = world.spawn(hidden).id();
        world.entity_mut(scene.list).insert_children(0, &[hidden]);
    }
    pair.settle("a neighbour outside the clip, of another height", ALL);

    let merged = [false, false, true, true];
    pair.change("two that both show", merged, |scene| {
        let same = scene.materials[0].clone();
        scene.edit::<MaterialNode<Panel>>(scene.nodes[1], |material| material.0 = same);
    });
}

#[test]
#[ignore = "Requires a hardware graphics adapter"]
fn a_picture_serves_whole_pixels_and_ends_with_the_target_format() {
    let mut pair = Pair::new();
    // The last one scrolls out of its clip by half.
    let moves = [(0, 13., 10.), (1, 80., 14.), (2, 5., -30.)];
    for (index, left, top) in moves {
        for scene in [&mut pair.pictures, &mut pair.shaded] {
            scene.edit::<Node>(scene.nodes[index], |node| {
                (node.left, node.top) = (px(left), px(top));
            });
        }
        let difference = pair.pictures.frame().difference(&pair.shaded.frame());
        assert!(difference <= TOLERANCE, "{index} is off by {difference}");
    }
    for scene in [&mut pair.pictures, &mut pair.shaded] {
        // Back to where its top edge shows, which `from_pictures` looks at.
        scene.edit::<Node>(scene.nodes[2], |node| node.top = px(-9));
    }
    // No node has waited yet, so these are the old pictures.
    assert_eq!(pair.pictures.from_pictures(), ALL);
    pair.shaded.from_pictures();
    pair.settle("moved by whole pixels", ALL);

    for scene in [&mut pair.pictures, &mut pair.shaded] {
        scene.app.world_mut().entity_mut(scene.camera).insert(Hdr);
    }
    pair.settle("a target of another format", ALL);
}

/// The second view finds the pictures that were drawn for the first.
#[test]
#[ignore = "Requires a hardware graphics adapter"]
fn two_views_share_their_pictures() {
    let mut pair = Pair::new();
    for scene in [&mut pair.pictures, &mut pair.shaded] {
        let world = scene.app.world_mut();
        let image = world.resource_mut::<Assets<Image>>().add(target(90, 130));
        let camera = world
            .spawn((Camera2d, RenderTarget::from(image.clone())))
            .id();
        let look = (
            MaterialNode(scene.materials[0].clone()),
            placed(20., 70., 60., 40.),
        );
        let node = world.spawn((look, UiTargetCamera(camera))).id();
        (scene.target, scene.nodes) = (image, [node; 4]);
        // Until the target is there.
        scene.app.update();
    }
    assert_eq!(pair.pictures.from_pictures(), ALL);
    pair.shaded.from_pictures();
    pair.settle("the second view", ALL);
}

#[test]
#[ignore = "Requires a hardware graphics adapter"]
fn a_page_that_returns_shows_its_changes() {
    let mut pair = Pair::new();
    let show = |pair: &mut Pair, display| {
        for scene in [&mut pair.pictures, &mut pair.shaded] {
            scene.edit::<Node>(scene.root, |node| node.display = display);
        }
    };
    for hidden_for in [3, 200] {
        show(&mut pair, Display::None);
        for _ in 0..hidden_for {
            pair.pictures.app.update();
            pair.shaded.app.update();
        }
        show(&mut pair, Display::Flex);
        pair.settle("the same page again", ALL);

        show(&mut pair, Display::None);
        for _ in 0..hidden_for {
            pair.pictures.app.update();
            pair.shaded.app.update();
        }
        show(&mut pair, Display::Flex);
        pair.change("a page that changed while it was hidden", ALL, |scene| {
            let mut panels = scene.app.world_mut().resource_mut::<Assets<Panel>>();
            let mut panel = panels.get_mut(&scene.materials[0]).unwrap();
            panel.color = Vec4::new(panel.color.y, panel.color.x, 0., 0.8);
        });
    }
}

/// 2190 times 1970 pixels take more than the memory for all pictures together.
#[test]
#[ignore = "Requires a hardware graphics adapter"]
fn a_node_over_the_memory_limit_is_shaded() {
    let mut pair = Pair::new();
    let expected = [false, true, true, true];
    pair.change("a node over the limit", expected, |scene| {
        let mut images = scene.app.world_mut().resource_mut::<Assets<Image>>();
        images.insert(&scene.target, target(2200, 2100)).unwrap();
        scene.edit::<Node>(scene.nodes[0], |node| {
            *node = placed(4., 120., 2190., 1970.);
        });
    });
}

/// An app may go on after an error, but nothing was drawn in the frame that failed.
#[test]
#[ignore = "Requires a hardware graphics adapter"]
fn a_failed_frame_leaves_no_empty_pictures() {
    #[derive(Resource)]
    struct Fail;

    let mut pair = Pair::new();
    for scene in [&mut pair.pictures, &mut pair.shaded] {
        scene
            .app
            .insert_resource(RenderErrorHandler(|_, _, _| RenderErrorPolicy::Ignore));
        scene.app.sub_app_mut(RenderApp).add_systems(
            RenderGraph,
            (|device: Res<RenderDevice>, mut pending: ResMut<PendingCommandBuffers>| {
                let gone = device.create_buffer(&BufferDescriptor {
                    label: Some("gone"),
                    size: 4,
                    usage: BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut encoder =
                    device.create_command_encoder(&CommandEncoderDescriptor::default());
                encoder.clear_buffer(&gone, 0, None);
                gone.destroy();
                pending.push([encoder.finish()]);
            })
            .in_set(RenderGraphSystems::Render)
            .run_if(resource_exists::<Fail>),
        );
        let mut panels = scene.app.world_mut().resource_mut::<Assets<Panel>>();
        for (_, panel) in panels.iter_mut() {
            panel.color.y *= 0.5;
        }
        // The new pictures are due while the frames fail.
        let render_app = scene.app.sub_app_mut(RenderApp);
        render_app.insert_resource(Fail);
        for _ in 0..SETTLE {
            scene.app.update();
        }
        let render_app = scene.app.sub_app_mut(RenderApp);
        render_app.world_mut().remove_resource::<Fail>();
    }
    pair.settle("after a failed frame", ALL);
}

/// [`RenderStartup`] ran again.
#[derive(Resource)]
struct NewDevice;

#[test]
#[ignore = "Requires a hardware graphics adapter"]
fn pictures_go_with_a_lost_device() {
    let mut pair = Pair::new();
    for scene in [&mut pair.pictures, &mut pair.shaded] {
        scene.app.insert_resource(RenderErrorHandler(|_, _, _| {
            RenderErrorPolicy::Recover(settings().into())
        }));
        let render_app = scene.app.sub_app_mut(RenderApp);
        // Devices cannot tell: wgpu numbers them per instance, and a new device has a new instance.
        render_app.add_systems(RenderStartup, |mut commands: Commands| {
            commands.insert_resource(NewDevice);
        });
        let device = render_app.world().resource::<RenderDevice>().wgpu_device();
        device.destroy();
        // wgpu reports a destroyed device in the next poll, a device that the driver lost at once.
        device.poll(PollType::wait_indefinitely()).unwrap();
        let mut frames = 0;
        while !scene
            .app
            .sub_app(RenderApp)
            .world()
            .contains_resource::<NewDevice>()
        {
            scene.app.update();
            frames += 1;
            assert!(frames < 4, "no new device");
        }
        for _ in 0..4 {
            scene.app.update();
        }
    }
    pair.settle("a new device", ALL);
}
