//! Reuse a private 2D camera's output after its sRGB draws and output blit were submitted.

use crate::Core2d;
use bevy_asset::AssetId;
use bevy_camera::{CameraOutputMode, NormalizedRenderTarget};
use bevy_ecs::{entity::EntityHashMap, prelude::*, schedule::ScheduleLabel};
use bevy_image::Image;
use bevy_render::{
    camera::{ExtractedCamera, SortedCameras},
    extract_component::ExtractComponent,
    render_asset::{ExtractedAssets, RenderAssets},
    render_resource::TextureViewId,
    texture::GpuImage,
    view::ViewTarget,
};
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};

#[cfg(target_os = "ios")]
use bevy_app::{App, Plugin};
#[cfg(any(target_os = "ios", test))]
use bevy_render::error_handler::RenderErrorDetected;
#[cfg(target_os = "ios")]
use bevy_render::{extract_component::ExtractComponentPlugin, RenderApp};

/// Enables retention for private image views on iOS.
#[cfg(target_os = "ios")]
pub struct RetainedImageViewPlugin;

#[cfg(target_os = "ios")]
impl Plugin for RetainedImageViewPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractComponentPlugin::<RetainedImageView>::default());
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.init_resource::<RetainedImageViews>();
            render_app
                .world_mut()
                .add_observer(invalidate_on_render_error);
        }
    }
}

#[cfg(any(target_os = "ios", test))]
fn invalidate_on_render_error(_: On<RenderErrorDetected>, mut views: ResMut<RetainedImageViews>) {
    views.submitted.clear();
    views.next.clear();
    views.recorded.clear();
    views.current = None;
}

/// Opt-in for a private, static Core2d image view consisting solely of the
/// specified direct sRGB draws. Install `RetainedImageViewPlugin` on iOS.
/// Remove this component or change `revision` before extracting any
/// frame whose pixels could differ, including changes to source assets or draw
/// state. The image must not have any other writer.
#[derive(Clone, Component, ExtractComponent, PartialEq, Eq)]
pub struct RetainedImageView {
    /// Caller-provided content revision.
    pub revision: u64,
    /// Main-world entity of each expected draw. Each must issue one direct draw.
    pub draws: Arc<[Entity]>,
    /// Sampled images. A replaced, loading, or modified image invalidates reuse.
    pub images: Arc<[AssetId<Image>]>,
}

#[derive(Clone, PartialEq, Eq)]
struct Key {
    output: TextureViewId,
    content: RetainedImageView,
}

#[derive(Resource, Default)]
#[doc(hidden)]
pub struct RetainedImageViews {
    submitted: EntityHashMap<Key>,
    next: EntityHashMap<Key>,
    recorded: Vec<(Entity, Key)>,
    current: Option<Attempt>,
}

struct Attempt {
    view: Entity,
    key: Key,
    // The sRGB phase's draw functions also need &World. Recording the stage
    // cannot require exclusive ECS resource access from that system.
    stage: AtomicU8,
}

enum Stage {
    Start,
    Geometry,
    Composite,
    Output,
}

impl Attempt {
    fn at(&self, stage: Stage) -> bool {
        self.stage.load(Ordering::Relaxed) == stage as u8
    }

    fn advance(&self, from: Stage, to: Stage) {
        let _ =
            self.stage
                .compare_exchange(from as u8, to as u8, Ordering::Relaxed, Ordering::Relaxed);
    }
}

impl RetainedImageViews {
    /// `None`: ordinary view. `Some(true)`: reuse. `Some(false)`: try to record.
    pub(crate) fn begin(world: &mut World, view: Entity) -> Option<bool> {
        world.get_resource::<Self>()?;
        let content = world.get::<RetainedImageView>(view)?;
        let camera = world.get::<ExtractedCamera>(view)?;
        if content.draws.is_empty()
            || camera.schedule != Core2d.intern()
            || camera.viewport.is_some()
            || !matches!(camera.output_mode, CameraOutputMode::Write { .. })
        {
            return None;
        }
        let Some(NormalizedRenderTarget::Image(target)) = &camera.target else {
            return None;
        };
        // A later camera could overwrite the image even when this view was skipped.
        if world
            .resource::<SortedCameras>()
            .0
            .iter()
            .any(|other| {
                other.entity != view
                    && matches!(&other.target, Some(NormalizedRenderTarget::Image(image)) if image.handle == target.handle)
            })
        {
            return None;
        }
        let output = world.get::<ViewTarget>(view)?.out_texture()?;
        let output = output.id();
        let images = world.resource::<RenderAssets<GpuImage>>();
        if content.images.iter().any(|id| images.get(*id).is_none()) {
            return None;
        }
        let changed_images = world.resource::<ExtractedAssets<GpuImage>>();
        let image_changed = |id: AssetId<Image>| {
            changed_images.added.contains(&id)
                || changed_images.modified.contains(&id)
                || changed_images.removed.contains(&id)
        };
        if image_changed(target.handle.id()) || content.images.iter().copied().any(image_changed) {
            // Do not acknowledge the reload frame: even an available image can
            // still be waiting for dependent bind groups to be refreshed.
            return None;
        }
        let state = world.resource::<Self>();
        let reused = state
            .submitted
            .get(&view)
            .is_some_and(|key| key.output == output && &key.content == content);
        if reused {
            // Transfer the key (and its expected draw list) without allocating.
            let mut state = world.resource_mut::<Self>();
            let key = state.submitted.remove(&view).unwrap();
            state.next.insert(view, key);
            return Some(true);
        }
        let key = Key {
            output,
            content: content.clone(),
        };
        let mut state = world.resource_mut::<Self>();
        debug_assert!(state.current.is_none());
        state.current = Some(Attempt {
            view,
            key,
            stage: AtomicU8::new(Stage::Start as u8),
        });
        Some(false)
    }

    pub(crate) fn finish(&mut self) {
        if let Some(attempt) = self.current.take()
            && attempt.at(Stage::Output)
        {
            self.recorded.push((attempt.view, attempt.key));
        }
    }

    pub(crate) fn finish_frame(&mut self, submitted: bool) {
        if submitted {
            self.next.extend(self.recorded.drain(..));
        } else {
            self.recorded.clear();
        }
        core::mem::swap(&mut self.submitted, &mut self.next);
        self.next.clear();
    }

    /// Expected geometry for the active recording attempt.
    pub fn expected_draws(&self, view: Entity) -> Option<&[Entity]> {
        let attempt = self.current.as_ref()?;
        (attempt.view == view && attempt.at(Stage::Start))
            .then_some(attempt.key.content.draws.as_ref())
    }

    /// Record that the private view issued all its expected sRGB geometry draws.
    pub fn record_geometry(&self, view: Entity) {
        if let Some(attempt) = &self.current
            && attempt.view == view
        {
            attempt.advance(Stage::Start, Stage::Geometry);
        }
    }

    /// Record that the private view composited its sRGB geometry.
    pub fn record_composite(&self, view: Entity) {
        if let Some(attempt) = &self.current
            && attempt.view == view
        {
            attempt.advance(Stage::Geometry, Stage::Composite);
        }
    }

    pub(crate) fn record_output(&self, view: Entity, output: TextureViewId) {
        if let Some(attempt) = &self.current
            && attempt.view == view
            && attempt.key.output == output
        {
            attempt.advance(Stage::Composite, Stage::Output);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_image_requires_full_recording_and_submission() {
        let mut world = World::new();
        let view = world.spawn_empty().id();
        let draw = world.spawn_empty().id();
        let output = TextureViewId::new();
        let key = Key {
            output,
            content: RetainedImageView {
                revision: 0,
                draws: Arc::from([draw]),
                images: Arc::from([]),
            },
        };
        let mut state = RetainedImageViews::default();

        for (geometry, composite, final_output, submit) in [
            (false, true, output, true),
            (true, false, output, true),
            (true, true, TextureViewId::new(), true),
            (true, true, output, false),
            (true, true, output, true),
        ] {
            state.current = Some(Attempt {
                view,
                key: key.clone(),
                stage: AtomicU8::new(Stage::Start as u8),
            });
            assert_eq!(state.expected_draws(view), Some([draw].as_slice()));
            if geometry {
                state.record_geometry(view);
            }
            if composite {
                state.record_composite(view);
            }
            state.record_output(view, final_output);
            state.finish();
            state.finish_frame(submit);
            assert_eq!(
                state.submitted.get(&view) == Some(&key),
                geometry && composite && final_output == output && submit
            );
        }

        // A missed/hidden frame must not revive the old contents on reappearance.
        state.finish_frame(false);
        assert!(!state.submitted.contains_key(&view));
    }

    #[test]
    fn render_error_invalidates_submitted_and_in_flight_views() {
        let mut world = World::new();
        let view = world.spawn_empty().id();
        let key = Key {
            output: TextureViewId::new(),
            content: RetainedImageView {
                revision: 0,
                draws: Arc::from([view]),
                images: Arc::from([]),
            },
        };
        let mut state = RetainedImageViews::default();
        state.submitted.insert(view, key.clone());
        state.next.insert(view, key.clone());
        state.recorded.push((view, key.clone()));
        state.current = Some(Attempt {
            view,
            key,
            stage: AtomicU8::new(Stage::Output as u8),
        });
        world.insert_resource(state);
        world.add_observer(invalidate_on_render_error);
        world.trigger(RenderErrorDetected);
        let mut state = world.resource_mut::<RetainedImageViews>();
        assert!(state.submitted.is_empty());
        state.finish();
        state.finish_frame(true);
        assert!(state.submitted.is_empty());
    }
}
