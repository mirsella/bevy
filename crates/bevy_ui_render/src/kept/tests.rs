use super::*;
use crate::{
    prelude::{MaterialNode, UiMaterial, UiMaterialPlugin},
    surface::cache::tests::noop_device,
    test_app::{show, test_app, SETTLE},
    ui_mesh::UiMesh,
    UiVertex,
};
use bevy_app::App;
use bevy_asset::{Asset, Assets, Handle, RenderAssetUsages};
use bevy_camera::{Camera, Camera2d, RenderTarget};
use bevy_color::Color;
use bevy_ecs::system::{lifetimeless::SRes, SystemParamItem};
use bevy_internal::window::AppLifecycle;
use bevy_math::FloatOrd;
use bevy_reflect::TypePath;
use bevy_render::{
    render_phase::{PhaseItemExtraIndex, RenderCommandResult, TrackedRenderPass},
    render_resource::{
        AsBindGroup, BufferUsages, CachedRenderPipelineId, Extent3d, PipelineCache,
        TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    },
    sync_world::MainEntity,
    RenderApp,
};
use bevy_text::{Font, TextColor, TextFont, TextOpacity};
use bevy_ui::{
    px,
    widget::{ImageNode, Text},
    IsDefaultUiCamera, Node,
};
use core::time::Duration;
use std::time::Instant;

fn view(offset: u32) -> ExtractedView {
    ExtractedView {
        retained_view_entity: RetainedViewEntity::new(
            MainEntity::from(Entity::PLACEHOLDER),
            None,
            0,
        ),
        clip_from_view: Mat4::IDENTITY,
        world_from_view: Default::default(),
        clip_from_world: None,
        target_format: TextureFormat::Rgba8UnormSrgb,
        viewport: UVec4::new(offset, 0, 64, 64),
        color_grading: Default::default(),
        invert_culling: false,
    }
}

fn texture(device: &RenderDevice) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn commands(device: &RenderDevice, vertices: u32) -> Option<PassCommands> {
    let mut pass = TrackedRenderPass::listing(device);
    pass.draw(0..vertices, 0..1);
    pass.take_commands()
}

#[test]
fn a_layer_is_kept_only_while_everything_it_shows_is_the_same() {
    let (_, device, _) = noop_device();
    let layers = UiLayers::default();
    let (texture, other_texture) = (texture(&device), texture(&device));
    let shows =
        |offset, vertices| layers.shows(&view(offset), &texture, || commands(&device, vertices));
    let draw = |vertices| {
        layers.set_drawn(&view(0), &texture, commands(&device, vertices), || true);
    };

    assert!(!shows(0, 3), "nothing is drawn yet");
    draw(3);
    layers.shows(&view(0), &texture, || {
        panic!("a UI that has just changed is drawn without a comparison")
    });
    draw(3);
    assert!(shows(0, 3));
    assert!(shows(0, 3), "keeping a layer changes nothing");
    assert!(!shows(0, 6), "other commands");
    assert!(!shows(1, 3), "another viewport");
    let list = || commands(&device, 3);
    assert!(!layers.shows(&view(0), &other_texture, list));
    assert!(shows(0, 3));
    layers.note_change();
    assert!(!shows(0, 3), "other content");
    draw(3);
    assert!(!shows(0, 3), "the new content was drawn once");
    draw(3);
    assert!(shows(0, 3));
}

#[test]
fn what_cannot_be_repeated_is_drawn_in_every_frame() {
    let (_, device, _) = noop_device();
    let layers = UiLayers::default();
    let texture = texture(&device);
    let animated = || {
        let mut pass = TrackedRenderPass::listing(&device);
        pass.draw(0..3, 0..1);
        pass.mark_unrepeatable();
        pass.draw(0..3, 0..1);
        pass.take_commands()
    };
    for _ in 0..3 {
        layers.set_drawn(&view(0), &texture, animated(), || true);
        assert!(!layers.shows(&view(0), &texture, animated));
    }
}

#[test]
fn what_an_unknown_function_draws_is_never_kept_for_a_known_one() {
    let (_, device, _) = noop_device();
    let layers = UiLayers::default();
    let texture = texture(&device);
    let draw = |vertices, is_listable: fn() -> bool| {
        layers.set_drawn(&view(0), &texture, commands(&device, vertices), is_listable);
    };
    let shows = || layers.shows(&view(0), &texture, || commands(&device, 3));

    draw(6, || panic!("the first drawing is no repetition"));
    draw(3, || panic!("other commands are no repetition"));
    for _ in 0..2 {
        draw(3, || false);
        assert!(!shows(), "the same commands, but another function's");
    }
    draw(3, || true);
    assert!(shows(), "a known function has drawn it since");
}

#[test]
fn an_upload_counts_only_if_the_buffer_lacks_the_values() {
    let (_, device, queue) = noop_device();
    let mut layers = UiLayers {
        enabled: true,
        ..Default::default()
    };
    let mut buffer = RawBufferVec::<u32>::new(BufferUsages::VERTEX);
    let mut uploaded = Uploaded::default();
    let mut upload = |layers: &UiLayers, values: &[u32]| {
        let before = layers.changes.load(Ordering::Relaxed);
        buffer.clear();
        buffer.extend(values.iter().copied());
        layers.upload(&mut uploaded, &mut buffer, &device, &queue);
        layers.changes.load(Ordering::Relaxed) != before
    };
    assert!(upload(&layers, &[1, 2, 3]));
    assert!(!upload(&layers, &[1, 2, 3]));
    assert!(!upload(&layers, &[1, 2]), "the buffer starts with them");
    assert!(!upload(&layers, &[1, 2, 3]), "the rest is still there");
    assert!(upload(&layers, &[1, 5]));
    assert!(
        upload(&layers, &[1, 5, 3]),
        "a shorter upload may leave the rest"
    );
    layers.losses += 1;
    assert!(upload(&layers, &[1, 5, 3]), "a lost frame may have lost it");
    assert!(!upload(&layers, &[1, 5, 3]));
}

#[test]
fn a_bind_group_is_made_anew_only_for_other_buffers() {
    let (_, device, queue) = noop_device();
    let layers = UiLayers {
        enabled: true,
        ..Default::default()
    };
    let mut buffer = RawBufferVec::<u32>::new(BufferUsages::VERTEX);
    let mut fill = |len| {
        buffer.clear();
        buffer.extend(0..len);
        buffer.write_buffer(&device, &queue);
        buffer.buffer().unwrap().clone()
    };
    let layout = device.create_bind_group_layout(None, &[]);
    let create = || device.create_bind_group(None, &layout, &[]);
    let mut kept = KeptBindGroup::default();
    kept.update(&layers, [Some(&fill(4))], create);
    let first = kept.as_ref().unwrap().id();
    kept.update(&layers, [Some(&fill(2))], || {
        panic!("the buffer is the same")
    });
    assert_eq!(kept.as_ref().unwrap().id(), first);

    let mut is_anew = false;
    kept.update(&layers, [Some(&fill(400))], || {
        is_anew = true;
        create()
    });
    assert!(is_anew, "the buffer has grown into another one");
}

struct Draw<const N: usize>;

impl<const N: usize> RenderCommand<TransparentUi> for Draw<N> {
    type Param = SRes<ListableDraws>;
    type ViewQuery = ();
    type ItemQuery = ();

    fn render<'w>(
        _: &TransparentUi,
        _: (),
        _: Option<()>,
        _: SystemParamItem<'w, '_, Self::Param>,
        _: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        RenderCommandResult::Success
    }
}

#[test]
fn a_ui_with_an_unknown_draw_function_is_not_listed() {
    let mut app = SubApp::new();
    app.init_resource::<DrawFunctions<TransparentUi>>()
        .add_listable_draw::<Draw<0>>()
        .add_render_command::<TransparentUi, Draw<1>>();
    let world = app.world();
    let draws = world.resource::<DrawFunctions<TransparentUi>>().read();
    let item = |draw_function| TransparentUi {
        sort_key: FloatOrd(0.),
        entity: (Entity::PLACEHOLDER, Entity::PLACEHOLDER.into()),
        pipeline: CachedRenderPipelineId::INVALID,
        draw_function,
        batch_range: 0..1,
        extra_index: PhaseItemExtraIndex::None,
        index: 0,
        indexed: false,
    };
    let (known, unknown) = (item(draws.id::<Draw<0>>()), item(draws.id::<Draw<1>>()));
    let listable = world.resource::<ListableDraws>();
    assert!(listable.contain_all([&known, &known].into_iter()));
    assert!(!listable.contain_all([&known, &unknown].into_iter()));
}

fn layers(app: &App) -> &UiLayers {
    app.sub_app(RenderApp).world().resource()
}

/// Counts how many of the next frames draw a layer.
fn drawings(app: &mut App, frames: usize) -> u32 {
    let before = layers(app).drawings.load(Ordering::Relaxed);
    for _ in 0..frames {
        app.update();
    }
    layers(app).drawings.load(Ordering::Relaxed) - before
}

/// Shows `content` until nothing about it changes any more.
fn settle(app: &mut App, content: impl Bundle, enabled: bool) {
    show(app, content);
    app.update();
    let world = app.sub_app_mut(RenderApp).world_mut();
    world.resource_mut::<UiLayers>().enabled = enabled;

    // Shaders and fonts load in the background.
    let start = Instant::now();
    loop {
        let has_drawn = drawings(app, 1) > 0;
        let pipelines = app.sub_app(RenderApp).world().resource::<PipelineCache>();
        if has_drawn && pipelines.waiting_pipelines().next().is_none() {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(30), "nothing drawn");
    }
    drawings(app, SETTLE);
}

fn node() -> Node {
    Node {
        width: px(20),
        height: px(20),
        ..Default::default()
    }
}

fn add_image(app: &mut App) -> Handle<Image> {
    let mut image = Image::new_fill(
        Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[255; 4],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.usage |= TextureUsages::RENDER_ATTACHMENT;
    app.world_mut().resource_mut::<Assets<Image>>().add(image)
}

#[test]
fn a_ui_is_kept_until_its_image_changes() {
    let mut app = test_app();
    let image = add_image(&mut app);
    settle(&mut app, (ImageNode::new(image.clone()), node()), true);
    assert_eq!(drawings(&mut app, 10), 0);

    let mut images = app.world_mut().resource_mut::<Assets<Image>>();
    let clear = |image: &mut Image| image.data.as_mut().unwrap().fill(0);
    clear(&mut images.get_mut(&image).unwrap());
    assert_ne!(drawings(&mut app, 3), 0, "the image has other pixels");
    assert_eq!(drawings(&mut app, 10), 0);
}

#[test]
fn a_ui_is_drawn_in_every_frame_unless_layers_are_kept() {
    let mut app = test_app();
    let image = add_image(&mut app);
    settle(&mut app, (ImageNode::new(image), node()), false);
    assert_eq!(drawings(&mut app, 10), 10);
}

#[test]
fn a_ui_is_kept_until_its_text_is_drawn_again() {
    let mut app = test_app();
    let font = include_bytes!("../../../bevy_text/src/FiraMono-subset.ttf").to_vec();
    let mut fonts = app.world_mut().resource_mut::<Assets<Font>>();
    let font = TextFont {
        font: fonts.add(Font::from_bytes(font)).into(),
        ..Default::default()
    };
    let text = (Text::new("Text"), font, TextOpacity::default());
    settle(&mut app, text, true);
    assert_eq!(drawings(&mut app, 10), 0);

    let vertices = |app: &App| {
        let mesh = app
            .sub_app(RenderApp)
            .world()
            .resource::<UiMesh<UiVertex>>();
        bytemuck::cast_slice::<_, u8>(mesh.vertices.values()).to_vec()
    };
    let before = vertices(&app);
    assert!(!before.is_empty());
    let world = app.world_mut();
    let mut colors = world.query_filtered::<&mut TextColor, With<Text>>();
    colors.single_mut(world).unwrap().0 = Color::BLACK;
    assert_ne!(drawings(&mut app, 3), 0, "the text has another color");
    assert!(before == vertices(&app), "only its page tells");
    assert_eq!(drawings(&mut app, 10), 0);
}

#[test]
fn a_ui_that_shows_what_a_camera_draws_is_never_kept() {
    let mut app = test_app();
    let image = add_image(&mut app);
    let target = RenderTarget::from(image.clone());
    let camera = app.world_mut().spawn((Camera2d, target)).id();
    settle(&mut app, (ImageNode::new(image), node()), true);
    assert_eq!(drawings(&mut app, 10), 10);

    let mut camera = app.world_mut().get_mut::<Camera>(camera).unwrap();
    camera.is_active = false;
    drawings(&mut app, 3);
    assert_eq!(drawings(&mut app, 10), 0);
}

#[test]
fn a_frame_without_the_ui_forgets_the_layer() {
    let mut app = test_app();
    let image = add_image(&mut app);
    settle(&mut app, (ImageNode::new(image), node()), true);
    let turn = |app: &mut App, is_active| {
        let world = app.world_mut();
        let mut cameras = world.query_filtered::<&mut Camera, With<IsDefaultUiCamera>>();
        cameras.single_mut(world).unwrap().is_active = is_active;
    };
    // Nothing counts an image that is rewritten while no node shows it.
    turn(&mut app, false);
    assert_eq!(drawings(&mut app, 1), 0);
    turn(&mut app, true);
    assert_eq!(drawings(&mut app, 1), 1);
}

#[test]
fn a_resume_uploads_and_draws_everything_in_its_first_frame() {
    let mut app = test_app();
    let image = add_image(&mut app);
    settle(&mut app, (ImageNode::new(image), node()), true);
    let changes = |app: &App| layers(app).changes.load(Ordering::Relaxed);
    let before = changes(&app);
    assert_eq!(drawings(&mut app, 10), 0);
    assert_eq!(changes(&app), before);

    app.world_mut().write_message(AppLifecycle::WillResume);
    assert_eq!(drawings(&mut app, 1), 1);
    assert_eq!(changes(&app), before + 2, "the vertices and the indices");
    drawings(&mut app, 2);
    assert_eq!(drawings(&mut app, 10), 0);
}

#[derive(Asset, AsBindGroup, TypePath, Clone)]
struct Panel {
    #[uniform(0)]
    value: f32,
    is_animated: bool,
    is_visible: bool,
}

impl UiMaterial for Panel {
    fn is_animated(&self) -> bool {
        self.is_animated
    }

    fn is_visible(&self) -> bool {
        self.is_visible
    }
}

#[test]
fn a_material_is_kept_until_its_value_changes_unless_it_is_animated() {
    let mut app = test_app();
    app.add_plugins(UiMaterialPlugin::<Panel>::default());
    let mut panels = app.world_mut().resource_mut::<Assets<Panel>>();
    let panel = panels.add(Panel {
        value: 0.,
        is_animated: true,
        is_visible: true,
    });
    settle(&mut app, (MaterialNode(panel.clone()), node()), true);
    assert_eq!(drawings(&mut app, 10), 10, "animated");

    let change = |app: &mut App, change: fn(&mut Panel)| {
        let mut panels = app.world_mut().resource_mut::<Assets<Panel>>();
        change(&mut panels.get_mut(&panel).unwrap());
        drawings(app, 3)
    };
    change(&mut app, |panel| panel.is_animated = false);
    assert_eq!(drawings(&mut app, 10), 0, "still");
    assert_ne!(change(&mut app, |panel| panel.value = 1.), 0);
    assert_eq!(drawings(&mut app, 10), 0, "still again");
}

#[test]
fn a_material_that_shows_nothing_is_not_drawn() {
    let mut app = test_app();
    app.add_plugins(UiMaterialPlugin::<Panel>::default());
    let mut panels = app.world_mut().resource_mut::<Assets<Panel>>();
    let panel = panels.add(Panel {
        value: 0.,
        is_animated: true,
        is_visible: true,
    });
    settle(&mut app, (MaterialNode(panel.clone()), node()), true);
    assert_eq!(drawings(&mut app, 10), 10);

    let set_visible = |app: &mut App, is_visible| {
        let mut panels = app.world_mut().resource_mut::<Assets<Panel>>();
        panels.get_mut(&panel).unwrap().is_visible = is_visible;
        drawings(app, 3);
    };
    set_visible(&mut app, false);
    assert_eq!(drawings(&mut app, 10), 0);
    set_visible(&mut app, true);
    assert_eq!(drawings(&mut app, 10), 10, "it shows something again");
}
