//! Leaves the texture that a view's UI is drawn into as it is while the next frame would draw the
//! same into it. Only on OpenGL ES 2.0, because the gain is measured on no other device.
//!
//! A frame draws the same if its commands are the same and so is the content of everything they
//! refer to. [`ui_pass`](crate::ui_pass) compares the commands. [`UiLayers`] counts what writes
//! into a buffer or a texture that the commands may refer to.
//!
//! Both only look at what the UI shows in a frame, so a layer is kept from one frame to the very
//! next. A frame without the UI pass, for example without a window to draw to, forgets it.

use crate::{
    render_pass::TransparentUi, ui_texture_slice_pipeline::ExtractedUiTextureSlices,
    ExtractedUiNodes,
};
use bevy_app::SubApp;
use bevy_asset::AssetId;
use bevy_camera::NormalizedRenderTarget;
use bevy_derive::Deref;
use bevy_ecs::{prelude::*, system::ReadOnlySystemParam};
use bevy_image::Image;
use bevy_math::{Mat4, UVec4};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    camera::ExtractedCamera,
    error_handler::DrawnFramesLost,
    render_asset::RenderAssets,
    render_phase::{
        AddRenderCommand, DrawFunctionId, DrawFunctions, PassCommands, PhaseItem, RenderCommand,
    },
    render_resource::{BindGroup, Buffer, BufferId, RawBufferVec, Texture, TextureId},
    renderer::{RenderDevice, RenderQueue},
    texture::GpuImage,
    view::{ExtractedView, RetainedViewEntity},
};
use bevy_sprite_render::text_group::TextGroupCache;
use bevy_transform::components::GlobalTransform;
use bytemuck::NoUninit;
use core::{
    mem,
    sync::atomic::{AtomicU32, Ordering},
};
use smallvec::SmallVec;
use std::sync::Mutex;

#[cfg(test)]
mod tests;

/// What the textures show that the UI is drawn into.
#[derive(Resource, Default)]
pub struct UiLayers {
    /// Whether layers are kept. Otherwise every frame uploads and draws everything.
    pub(crate) enabled: bool,
    drawn: Mutex<HashMap<RetainedViewEntity, Drawn>>,
    /// Counts the changes to what the UI's draw commands refer to.
    changes: AtomicU32,
    /// How often frames were lost. What they uploaded may be missing.
    losses: u32,
    #[cfg(test)]
    drawings: AtomicU32,
}

/// What a layer shows.
struct Drawn {
    source: Source,
    commands: PassCommands,
    /// Whether it was drawn twice in a row, the last time by [`ListableDraws`] alone. Only such a
    /// layer is ever kept, so a UI that changes in every frame need not list its commands before it
    /// draws them, and what another draw function has drawn is never taken for the same.
    repeated: bool,
    /// Whether the UI pass has run since the last frame was prepared.
    current: bool,
}

/// What a layer shows depends on this and on the commands.
#[derive(PartialEq)]
struct Source {
    texture: TextureId,
    clip_from_view: Mat4,
    world_from_view: GlobalTransform,
    clip_from_world: Option<Mat4>,
    viewport: UVec4,
    changes: u32,
}

impl UiLayers {
    fn source(&self, view: &ExtractedView, texture: &Texture) -> Source {
        Source {
            texture: texture.id(),
            clip_from_view: view.clip_from_view,
            world_from_view: view.world_from_view,
            clip_from_world: view.clip_from_world,
            viewport: view.viewport,
            changes: self.changes.load(Ordering::Relaxed),
        }
    }

    /// Whether `texture` already shows what `list` lists.
    pub(crate) fn shows(
        &self,
        view: &ExtractedView,
        texture: &Texture,
        list: impl FnOnce() -> Option<PassCommands>,
    ) -> bool {
        let mut layers = self.drawn.lock().unwrap();
        let Some(drawn) = layers.get_mut(&view.retained_view_entity) else {
            return false;
        };
        drawn.current = drawn.repeated
            && drawn.source == self.source(view, texture)
            && list().as_ref() == Some(&drawn.commands);
        drawn.current
    }

    /// Remembers what was drawn into `texture`. `None` if the next frame may draw something else
    /// with the same commands. Asks whether [`ListableDraws`] drew all of it only if it is the same
    /// as in the last frame.
    pub(crate) fn set_drawn(
        &self,
        view: &ExtractedView,
        texture: &Texture,
        commands: Option<PassCommands>,
        is_listable: impl FnOnce() -> bool,
    ) {
        #[cfg(test)]
        self.drawings.fetch_add(1, Ordering::Relaxed);
        let mut layers = self.drawn.lock().unwrap();
        let last = layers.remove(&view.retained_view_entity);
        let Some(commands) = commands else {
            return;
        };
        let source = self.source(view, texture);
        let drawn = Drawn {
            repeated: last.is_some_and(|last| {
                last.source == source && last.commands == commands && is_listable()
            }),
            current: true,
            source,
            commands,
        };
        layers.insert(view.retained_view_entity, drawn);
    }

    fn note_change(&self) {
        self.changes.fetch_add(1, Ordering::Relaxed);
    }

    /// Whether `data` has to be uploaded, because it is not what `uploaded` starts with. The caller
    /// then uploads it.
    pub(crate) fn needs_upload(&self, uploaded: &mut Uploaded, data: &[u8]) -> bool {
        if !self.enabled {
            return true;
        }
        let is_there = uploaded.losses == self.losses && uploaded.bytes.starts_with(data);
        if is_there || data.is_empty() {
            return false;
        }
        uploaded.bytes.clear();
        uploaded.bytes.extend_from_slice(data);
        uploaded.losses = self.losses;
        self.note_change();
        true
    }

    /// Uploads what `buffer` was filled with, unless it is already there.
    pub(crate) fn upload<T: NoUninit>(
        &self,
        uploaded: &mut Uploaded,
        buffer: &mut RawBufferVec<T>,
        device: &RenderDevice,
        queue: &RenderQueue,
    ) {
        if self.needs_upload(uploaded, bytemuck::cast_slice(buffer.values())) {
            buffer.write_buffer(device, queue);
        }
    }
}

/// The bytes that a buffer on the device starts with. True only as long as every write to that
/// buffer asks [`UiLayers::needs_upload`] first.
#[derive(Default)]
pub(crate) struct Uploaded {
    bytes: Vec<u8>,
    /// [`UiLayers::losses`] at the time.
    losses: u32,
}

/// The draw functions that tell a pass nothing but what [`PassCommands`] can list, and whose
/// content [`UiLayers`] counts. A UI that any other draws is never kept: it may want the
/// [`RenderPass`](bevy_render::render_resource::RenderPass), which a pass that only lists does not
/// have, or rewrite something of its own. Surfaces that read the paint texture and cached surfaces
/// do the latter, but OpenGL ES 2.0 has neither.
#[derive(Resource, Default)]
pub struct ListableDraws(HashSet<DrawFunctionId>);

impl ListableDraws {
    pub(crate) fn contain_all<'a>(
        &self,
        mut items: impl Iterator<Item = &'a TransparentUi>,
    ) -> bool {
        items.all(|item| self.0.contains(&item.draw_function()))
    }
}

pub(crate) trait AddListableDraw {
    /// Adds a render command that belongs to [`ListableDraws`].
    fn add_listable_draw<C: RenderCommand<TransparentUi> + Send + Sync + 'static>(
        &mut self,
    ) -> &mut Self
    where
        C::Param: ReadOnlySystemParam;
}

impl AddListableDraw for SubApp {
    fn add_listable_draw<C: RenderCommand<TransparentUi> + Send + Sync + 'static>(
        &mut self,
    ) -> &mut Self
    where
        C::Param: ReadOnlySystemParam,
    {
        self.init_resource::<ListableDraws>()
            .add_render_command::<TransparentUi, C>();
        let draws = self.world().resource::<DrawFunctions<TransparentUi>>();
        let id = draws.read().id::<C>();
        let mut listable = self.world_mut().resource_mut::<ListableDraws>();
        listable.0.insert(id);
        self
    }
}

/// Forgets the layers that the last frame did not show, and counts the images that got other
/// content while their texture stayed the same.
pub(crate) fn prepare_layers(
    layers: Res<UiLayers>,
    images: Res<RenderAssets<GpuImage>>,
    groups: Res<TextGroupCache>,
    cameras: Query<&ExtractedCamera>,
    nodes: Res<ExtractedUiNodes>,
    slices: Res<ExtractedUiTextureSlices>,
) {
    if !layers.enabled {
        return;
    }
    let mut drawn = layers.drawn.lock().unwrap();
    drawn.retain(|_, drawn| mem::take(&mut drawn.current));
    if images.is_changed() {
        layers.note_change();
    }
    let mut rewritten: SmallVec<[AssetId<Image>; 8]> = groups.redrawn_pages().collect();
    rewritten.extend(cameras.iter().filter_map(|camera| match &camera.target {
        Some(NormalizedRenderTarget::Image(target)) => Some(target.handle.id()),
        _ => None,
    }));
    if !rewritten.is_empty() {
        let mut shown = (nodes.uinodes.iter().map(|node| node.image))
            .chain(slices.slices.iter().map(|slice| slice.image));
        if shown.any(|image| rewritten.contains(&image)) {
            layers.note_change();
        }
    }
}

/// The lost frames may have been the ones to draw a layer or to upload what it needs.
pub(crate) fn forget_layers(_: On<DrawnFramesLost>, If(mut layers): If<ResMut<UiLayers>>) {
    layers.losses += 1;
    layers.drawn.get_mut().unwrap().clear();
}

/// A bind group that is made anew only to bind other buffers, so that commands which use it stay
/// the same.
#[derive(Default, Deref)]
pub struct KeptBindGroup {
    #[deref]
    bind_group: Option<BindGroup>,
    buffers: SmallVec<[Option<BufferId>; 2]>,
}

impl KeptBindGroup {
    /// Calls `create` unless the bind group already binds `buffers`.
    pub(crate) fn update<const N: usize>(
        &mut self,
        layers: &UiLayers,
        buffers: [Option<&Buffer>; N],
        create: impl FnOnce() -> BindGroup,
    ) {
        let buffers = buffers.map(|buffer| buffer.map(Buffer::id));
        if !layers.enabled || self.bind_group.is_none() || *self.buffers != buffers {
            self.bind_group = Some(create());
            self.buffers = SmallVec::from_iter(buffers);
        }
    }
}

/// For what is made anew in every frame.
impl From<BindGroup> for KeptBindGroup {
    fn from(bind_group: BindGroup) -> Self {
        Self {
            bind_group: Some(bind_group),
            ..Default::default()
        }
    }
}
