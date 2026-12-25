use crate::Image;
use bevy_asset::{Handle, VisitAssetDependencies};
use wgpu_types::Extent3d;

/// Art for GPUs without ASTC, which is smaller than the image it stands for and has its alpha in a
/// second image. Only the upload to the GPU reads this, so nothing else may touch the pixels.
#[derive(VisitAssetDependencies, Debug, Clone, Default, PartialEq)]
pub struct StoredPixels {
    /// The size of the pixels, if they are fewer than the descriptor says.
    pub extent: Option<Extent3d>,
    /// An image with this one's alpha in its red channel, for formats without alpha. Only sprites
    /// on OpenGL ES 2.0 draw it.
    #[dependency]
    pub alpha: Option<Handle<Image>>,
}
