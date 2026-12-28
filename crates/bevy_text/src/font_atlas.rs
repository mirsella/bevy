use bevy_asset::{Assets, Handle, RenderAssetUsages};
use bevy_color::Srgba;
use bevy_ecs::entity::Entity;
use bevy_image::{prelude::*, DynamicTextureAtlasBuilderError, ImageSampler, ToExtents};
use bevy_math::{URect, UVec2, Vec2};
use swash::scale::Scaler;
use wgpu_types::{Extent3d, TextureDimension, TextureFormat};

use crate::{FontSmoothing, TextError};

/// A paint layer within a text block.
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TextEffectLayer {
    Shadow,
    Outline,
    Fill,
}

impl TextEffectLayer {
    /// Keep one transparent texel for filtering the face; only effect layers
    /// need the full stroke margin. This avoids shading empty face fragments.
    pub fn glyph_padding(self, padding: u32) -> f32 {
        (match self {
            Self::Fill => padding.min(1),
            _ => padding,
        }) as f32
    }
}

/// Returns a validated, physical-pixel offset for a translated text shadow.
#[doc(hidden)]
pub fn text_effect_shadow_offset(
    offset: Vec2,
    scale_factor: f32,
    entity: Entity,
    component: &str,
) -> Option<Vec2> {
    let offset = offset * scale_factor;

    if !offset.is_finite() {
        bevy_log::warn_once!(
            "Skipping {component} on {entity:?}: shadow offset must be finite, got {offset}"
        );
        return None;
    }

    // Shadows are translated geometry, not samples displaced inside the atlas.
    Some(offset)
}

/// Converts a full centered stroke width in logical pixels to its validated
/// outward extent in physical pixels, used by atlas padding and rasterization.
#[doc(hidden)]
pub fn text_effect_outline_extent(
    stroke_width: f32,
    scale_factor: f32,
    entity: Entity,
    component: &str,
) -> Option<f32> {
    let physical_stroke_width = stroke_width * scale_factor;

    if !physical_stroke_width.is_finite() {
        bevy_log::warn_once!(
            "Skipping {component} on {entity:?}: physical stroke width must be finite, got {physical_stroke_width}"
        );
        return None;
    }

    if physical_stroke_width <= 0.0 {
        return None;
    }

    Some(physical_stroke_width * 0.5)
}

/// A new [`FontAtlas`] starts at this size.
const INITIAL_ATLAS_SIZE: u32 = 128;
/// A [`FontAtlas`] doubles in place, keeping its glyphs where they are, until it reaches this size;
/// further glyphs then start a new atlas. The whole atlas is uploaded again when a glyph is added,
/// which keeps this small. An atlas for one larger glyph starts as large as that glyph needs.
const MAX_GROWN_ATLAS_SIZE: u32 = 256;
/// Gap between glyphs, and between glyphs and the atlas edge.
const GLYPH_GAP: u32 = 2;

/// A texture with rasterized glyphs, of any font, size and effect, packed into it.
///
/// Its [`FontAtlasSet`](crate::FontAtlasSet) knows which glyph lies where. Most font sizes only ever
/// rasterize a few dozen glyphs, so a texture for each of them would sit mostly empty.
pub struct FontAtlas {
    /// Used to update the [`TextureAtlasLayout`].
    pub dynamic_texture_atlas_builder: DynamicTextureAtlasBuilder,
    /// The layout for the font atlas.
    pub texture_atlas: TextureAtlasLayout,
    /// The texture where this font atlas is located
    pub texture: Handle<Image>,
    /// The antialiasing method of its glyphs, which decides how the texture is sampled.
    pub font_smoothing: FontSmoothing,
}

impl FontAtlas {
    /// Create a new [`FontAtlas`] with the given size, adding it to the appropriate asset collections.
    pub fn new(
        textures: &mut Assets<Image>,
        size: UVec2,
        font_smoothing: FontSmoothing,
    ) -> FontAtlas {
        let mut image = Image::new_fill(
            size.to_extents(),
            TextureDimension::D2,
            &[0, 0, 0, 0],
            TextureFormat::Rgba8UnormSrgb,
            // Need to keep this image CPU persistent in order to add additional glyphs later on
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        if font_smoothing == FontSmoothing::None {
            image.sampler = ImageSampler::nearest();
        }
        let texture = textures.add(image);
        Self {
            texture_atlas: TextureAtlasLayout::new_empty(size),
            dynamic_texture_atlas_builder: DynamicTextureAtlasBuilder::new(size, GLYPH_GAP),
            texture,
            font_smoothing,
        }
    }

    /// Create a new [`FontAtlas`] with room for a glyph of `glyph_size`.
    pub fn new_for(
        textures: &mut Assets<Image>,
        glyph_size: UVec2,
        font_smoothing: FontSmoothing,
    ) -> FontAtlas {
        let size = (glyph_size.max_element() + 2 * GLYPH_GAP)
            .next_power_of_two()
            .max(INITIAL_ATLAS_SIZE);
        Self::new(textures, UVec2::splat(size), font_smoothing)
    }

    /// Whether this atlas may grow to fit a glyph of `glyph_size` it has no room
    /// for: it is below its grown size and the glyph fits an atlas of that size.
    fn can_grow_for(&self, glyph_size: UVec2) -> bool {
        self.texture_atlas.size.max_element() < MAX_GROWN_ATLAS_SIZE
            && glyph_size.max_element() + 2 * GLYPH_GAP <= MAX_GROWN_ATLAS_SIZE
    }

    /// Copies a rasterized glyph into the texture and returns where it lies, or `None` if the
    /// atlas has no room for it. Without room the atlas may still have grown to its largest size,
    /// which keeps the room for later glyphs.
    pub fn add_glyph(
        &mut self,
        textures: &mut Assets<Image>,
        glyph: &Image,
    ) -> Result<Option<URect>, TextError> {
        let mut atlas_texture = textures
            .get_mut(&self.texture)
            .ok_or(TextError::MissingAtlasTexture)?;

        loop {
            // A full atlas stays as it is, and must not be uploaded again.
            match self.dynamic_texture_atlas_builder.add_texture(
                &mut self.texture_atlas,
                glyph,
                atlas_texture.bypass_change_detection(),
            ) {
                Ok(index) => {
                    // Marks the texture as changed.
                    atlas_texture.into_inner();
                    return Ok(Some(self.texture_atlas.textures[index]));
                }
                Err(DynamicTextureAtlasBuilderError::FailedToAllocateSpace)
                    if self.can_grow_for(glyph.size()) =>
                {
                    let size =
                        (self.texture_atlas.size * 2).min(UVec2::splat(MAX_GROWN_ATLAS_SIZE));
                    self.dynamic_texture_atlas_builder.grow(
                        size,
                        &mut self.texture_atlas,
                        &mut atlas_texture,
                    );
                }
                Err(_) => return Ok(None),
            }
        }
    }
}

impl core::fmt::Debug for FontAtlas {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FontAtlas")
            .field("texture_atlas", &self.texture_atlas)
            .field("texture", &self.texture)
            .field("font_smoothing", &self.font_smoothing)
            .field("dynamic_texture_atlas_builder", &"[...]")
            .finish()
    }
}

/// Get the glyph texture, its offset, whether it is an alpha mask, and its actual padding.
pub fn get_outlined_glyph_texture(
    scaler: &mut Scaler,
    glyph_id: u16,
    font_smoothing: FontSmoothing,
    text_effect_padding: bool,
    outline_width: Option<f32>,
) -> Result<(Image, Vec2, bool, u32), TextError> {
    let mut image = swash::scale::Render::new(&[
        swash::scale::Source::ColorOutline(0),
        swash::scale::Source::ColorBitmap(swash::scale::StrikeWith::BestFit),
        swash::scale::Source::Outline,
    ])
    .format(swash::zeno::Format::Alpha)
    .render(scaler, glyph_id)
    .ok_or(TextError::FailedToGetGlyphImage(glyph_id))?;

    let mut padding = u32::from(text_effect_padding);
    let left = image.placement.left;
    let top = image.placement.top;
    let mut width = image.placement.width;
    let mut height = image.placement.height;

    let (rgba, is_alpha_mask) = match image.content {
        swash::scale::image::Content::Mask => {
            let stroke = outline_width
                .filter(|outline_width| 0.0 < *outline_width)
                .map(|outline_width| {
                    swash::scale::Render::new(&[swash::scale::Source::Outline])
                        .format(swash::zeno::Format::Alpha)
                        .style(
                            swash::zeno::Stroke::new(outline_width * 2.0)
                                .join(swash::zeno::Join::Round),
                        )
                        .render(scaler, glyph_id)
                        .ok_or(TextError::FailedToGetGlyphImage(glyph_id))
                })
                .transpose()?;
            if let Some(stroke) = &stroke {
                // Curved strokes can extend beyond the nominal radius. Measure the
                // rasterized bounds before allocating, retaining a transparent texel
                // on every side and symmetric padding to preserve fill positioning.
                let left_padding = left - stroke.placement.left;
                let top_padding = stroke.placement.top - top;
                let right_padding = stroke.placement.width as i32 - width as i32 - left_padding;
                let bottom_padding = stroke.placement.height as i32 - height as i32 - top_padding;
                let stroke_padding = left_padding
                    .max(top_padding)
                    .max(right_padding)
                    .max(bottom_padding)
                    .max(0) as u32;
                padding = stroke_padding + 1;
            }
            apply_font_smoothing(&mut image.data, font_smoothing);
            let fill_alpha = if padding != 0 {
                width += padding * 2;
                height += padding * 2;
                pad_glyph::<1>(
                    &image.data,
                    image.placement.width,
                    image.placement.height,
                    padding,
                )
            } else {
                image.data
            };

            let outline_alpha = stroke.map(|stroke| {
                let padding = padding as i32;
                let mut alpha = vec![0; (width * height) as usize];
                let offset_x = stroke.placement.left - left + padding;
                let offset_y = top - stroke.placement.top + padding;
                assert!(
                    offset_x >= 0
                        && offset_y >= 0
                        && offset_x as u32 + stroke.placement.width <= width
                        && offset_y as u32 + stroke.placement.height <= height,
                    "text stroke exceeds glyph atlas padding"
                );
                let stroke_width = stroke.placement.width as usize;
                for y in 0..stroke.placement.height as usize {
                    let target = (y + offset_y as usize) * width as usize + offset_x as usize;
                    let source = y * stroke_width;
                    alpha[target..target + stroke_width]
                        .copy_from_slice(&stroke.data[source..source + stroke_width]);
                }
                apply_font_smoothing(&mut alpha, font_smoothing);
                alpha
            });

            (
                pack_text_glyph_texture(&fill_alpha, outline_alpha.as_deref()),
                true,
            )
        }
        swash::scale::image::Content::Color | swash::scale::image::Content::SubpixelMask => {
            let data = if padding != 0 {
                width += padding * 2;
                height += padding * 2;
                pad_glyph::<4>(
                    &image.data,
                    image.placement.width,
                    image.placement.height,
                    padding,
                )
            } else {
                image.data
            };

            (data, false)
        }
    };

    Ok((
        Image::new(
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            rgba,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD,
        ),
        Vec2::new(left as f32, -top as f32),
        is_alpha_mask,
        padding,
    ))
}

fn apply_font_smoothing(alpha: &mut [u8], font_smoothing: FontSmoothing) {
    if font_smoothing == FontSmoothing::None {
        for alpha in alpha {
            *alpha = if *alpha > 127 { 255 } else { 0 };
        }
    }
}

fn pad_glyph<const CHANNELS: usize>(data: &[u8], width: u32, height: u32, padding: u32) -> Vec<u8> {
    let width = width as usize;
    let height = height as usize;
    let padding = padding as usize;
    let stride = (width + padding * 2) * CHANNELS;
    let row_bytes = width * CHANNELS;
    let mut padded = vec![0; stride * (height + padding * 2)];

    for y in 0..height {
        let source = y * row_bytes;
        let target = (y + padding) * stride + padding * CHANNELS;
        padded[target..target + row_bytes].copy_from_slice(&data[source..source + row_bytes]);
    }
    padded
}

fn pack_text_glyph_texture(fill_alpha: &[u8], outline_alpha: Option<&[u8]>) -> Vec<u8> {
    let mut rgba = vec![0; fill_alpha.len() * 4];

    for (i, fill_alpha) in fill_alpha.iter().enumerate() {
        rgba[i * 4] =
            outline_alpha.map_or(0, |outline_alpha| linear_u8_to_srgb_u8(outline_alpha[i]));
        rgba[i * 4 + 1] = 255;
        rgba[i * 4 + 2] = 255;
        rgba[i * 4 + 3] = *fill_alpha;
    }

    rgba
}

fn linear_u8_to_srgb_u8(value: u8) -> u8 {
    if value == 0 || value == 255 {
        return value;
    }

    let value = value as f32 / 255.0;
    let srgb = Srgba::gamma_function_inverse(value);

    (srgb * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FontAtlasKey, FontAtlasSet, FontHinting};

    #[test]
    fn centered_stroke_width_converts_to_physical_outward_extent() {
        for (stroke_width, scale, extent) in [(0.5, 1.0, 0.25), (2.0, 1.0, 1.0), (2.0, 2.0, 2.0)] {
            assert_eq!(
                text_effect_outline_extent(stroke_width, scale, Entity::PLACEHOLDER, "test"),
                Some(extent)
            );
        }
        for stroke_width in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                text_effect_outline_extent(stroke_width, 1.0, Entity::PLACEHOLDER, "test"),
                None
            );
        }
    }

    fn glyph(width: f32) -> (Image, u32) {
        let font = swash::FontRef::from_index(include_bytes!("FiraMono-subset.ttf"), 0).unwrap();
        let mut context = swash::scale::ScaleContext::new();
        let mut scaler = context.builder(font).size(32.0).hint(false).build();
        let (image, _, _, padding) = get_outlined_glyph_texture(
            &mut scaler,
            font.charmap().map('A'),
            FontSmoothing::AntiAliased,
            true,
            Some(width),
        )
        .unwrap();
        (image, padding)
    }

    #[test]
    fn fractional_strokes_grow_smoothly_without_changing_the_fill() {
        let mut previous_coverage = 0;
        let face = |image: &Image, padding: u32| {
            let padding = padding as usize;
            let stride = image.width() as usize;
            let data = image.data.as_ref().unwrap();
            (padding..image.height() as usize - padding)
                .flat_map(|y| {
                    (padding..stride - padding).map(move |x| data[(y * stride + x) * 4 + 3])
                })
                .collect::<Vec<_>>()
        };
        let (image, padding) = glyph(0.1);
        let fill = face(&image, padding);
        for width in [0.1, 0.2, 0.3, 0.49, 0.51, 0.7, 1.0, 2.0] {
            let (image, padding) = glyph(width);
            let data = image.data.as_ref().unwrap();
            let coverage: u64 = data.chunks_exact(4).map(|pixel| u64::from(pixel[0])).sum();
            assert!(
                coverage > previous_coverage,
                "stroke did not grow at {width}"
            );
            assert!(
                face(&image, padding) == fill,
                "stroke changed the glyph face"
            );
            previous_coverage = coverage;
        }
    }

    #[test]
    fn stroke_covers_antialiased_fill_edges_without_subtracting_them() {
        let data = glyph(2.0).0.data.unwrap();
        let mut edges = 0;
        for pixel in data.chunks_exact(4) {
            if (1..255).contains(&pixel[3]) {
                edges += 1;
                assert_eq!(
                    pixel[0], 255,
                    "full stroke must back the antialiased fill edge"
                );
            }
        }
        assert!(edges > 0);
    }

    #[test]
    fn large_strokes_have_transparent_atlas_borders() {
        assert_transparent_border(&glyph(24.5).0);
    }

    fn assert_transparent_border(image: &Image) {
        let stride = image.width() as usize;
        let height = image.height() as usize;
        let data = image.data.as_ref().unwrap();
        for (i, pixel) in data.chunks_exact(4).enumerate() {
            if i < stride
                || i >= stride * (height - 1)
                || i % stride == 0
                || i % stride == stride - 1
            {
                assert_eq!(pixel[0], 0, "stroke touches the atlas border");
                assert_eq!(pixel[3], 0, "fill touches the atlas border");
            }
        }
    }

    fn square(size: u32) -> Image {
        Image::new_fill(
            UVec2::splat(size).to_extents(),
            TextureDimension::D2,
            &[255; 4],
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD,
        )
    }

    #[test]
    fn an_atlas_grows_in_place_until_its_glyphs_need_another() {
        let mut textures = Assets::default();
        let glyph = square(60);
        let mut atlas = FontAtlas::new_for(&mut textures, glyph.size(), FontSmoothing::AntiAliased);
        assert_eq!(atlas.texture_atlas.size, UVec2::splat(INITIAL_ATLAS_SIZE));
        let mut rects = Vec::new();
        while let Some(rect) = atlas.add_glyph(&mut textures, &glyph).unwrap() {
            rects.push(rect);
        }

        // A 128 px atlas holds four of these glyphs; this one grew to hold more.
        assert!(rects.len() > 4);
        let size = UVec2::splat(MAX_GROWN_ATLAS_SIZE);
        assert_eq!(atlas.texture_atlas.size, size);
        let texture = textures.get(&atlas.texture).unwrap();
        assert_eq!(texture.size(), size);
        let data = texture.data.as_ref().unwrap();
        for rect in &rects {
            assert_eq!(rect.size(), UVec2::splat(60));
            for y in rect.min.y..rect.max.y {
                let row = ((y * size.x + rect.min.x) * 4) as usize;
                assert!(
                    data[row..row + 60 * 4].iter().all(|&byte| byte == 255),
                    "a glyph placed before the atlas grew moved"
                );
            }
        }
    }

    #[test]
    fn a_new_atlas_fits_its_glyph_with_the_gap_around_it() {
        let mut textures = Assets::default();
        for (size, atlas_size) in [(1, 128), (124, 128), (125, 256), (254, 512), (700, 1024)] {
            let glyph = square(size);
            let mut atlas =
                FontAtlas::new_for(&mut textures, glyph.size(), FontSmoothing::AntiAliased);
            assert_eq!(atlas.texture_atlas.size, UVec2::splat(atlas_size));
            assert!(atlas.add_glyph(&mut textures, &glyph).unwrap().is_some());
            assert_eq!(atlas.texture_atlas.size, UVec2::splat(atlas_size));
        }
    }

    #[test]
    fn curved_stroke_bounds_determine_atlas_padding() {
        let font = swash::FontRef::from_index(include_bytes!("FiraMono-subset.ttf"), 0).unwrap();
        let mut context = swash::scale::ScaleContext::new();
        let mut scaler = context.builder(font).size(12.0).hint(false).build();
        let glyph_id = font.charmap().map('$');
        let extent = 24.5;
        let (image, offset, is_alpha_mask, padding) = get_outlined_glyph_texture(
            &mut scaler,
            glyph_id,
            FontSmoothing::AntiAliased,
            true,
            Some(extent),
        )
        .unwrap();
        // This glyph exceeds the old nominal stroke-radius-plus-one margin.
        assert!(padding > extent.ceil() as u32 + 1);
        assert_transparent_border(&image);

        let mut textures = Assets::default();
        let mut atlases = FontAtlasSet::default();
        let atlas = atlases
            .font(font_atlas_key(12.0, Some(extent)))
            .add(&mut textures, &mut scaler, glyph_id)
            .unwrap();
        assert!(is_alpha_mask);
        assert_eq!(atlas.padding, padding);
        assert_eq!(atlas.offset, offset);
        assert_eq!(
            atlas.rect.size(),
            Vec2::new(image.width() as f32, image.height() as f32)
                - Vec2::splat(2.0 * padding as f32)
        );
    }

    fn font_atlas_key(font_size: f32, outline_width: Option<f32>) -> FontAtlasKey {
        FontAtlasKey {
            id: 1,
            index: 0,
            font_size_bits: font_size.to_bits(),
            variations_hash: 0,
            hinting: FontHinting::Disabled,
            font_smoothing: FontSmoothing::AntiAliased,
            text_effect_padding: true,
            outline_width_bits: outline_width.map(f32::to_bits),
        }
    }

    #[test]
    fn fonts_share_an_atlas_and_lose_their_glyphs_with_it() {
        let font = swash::FontRef::from_index(include_bytes!("FiraMono-subset.ttf"), 0).unwrap();
        let mut context = swash::scale::ScaleContext::new();
        let mut textures = Assets::default();
        let mut atlases = FontAtlasSet::default();
        let glyph_id = font.charmap().map('A');
        let mut glyphs = Vec::new();
        for size in [12.0, 14.0, 90.0, 140.0] {
            let key = font_atlas_key(size, Some(1.0));
            let mut scaler = context.builder(font).size(size).hint(false).build();
            assert!(atlases.font(key).get(glyph_id).is_none());
            let added = atlases
                .font(key)
                .add(&mut textures, &mut scaler, glyph_id)
                .unwrap();
            let found = atlases.font(key).get(glyph_id).unwrap();
            assert_eq!((found.texture, found.rect), (added.texture, added.rect));

            // The glyph lies in the atlas exactly as it was rasterized.
            let (image, _, _, padding) = get_outlined_glyph_texture(
                &mut scaler,
                glyph_id,
                FontSmoothing::AntiAliased,
                true,
                Some(1.0),
            )
            .unwrap();
            let atlas = textures.get(added.texture).unwrap();
            let corner = added.rect.min.as_uvec2() - UVec2::splat(padding);
            for y in 0..image.height() {
                for x in 0..image.width() {
                    let pixel = UVec2::new(x, y);
                    assert_eq!(
                        image.pixel_bytes(pixel.extend(0)).unwrap(),
                        atlas.pixel_bytes((corner + pixel).extend(0)).unwrap()
                    );
                }
            }
            glyphs.push((key, added));
        }
        assert_eq!(atlases.atlases().len(), 1);
        for (index, (_, glyph)) in glyphs.iter().enumerate() {
            for (_, other) in &glyphs[..index] {
                assert!(glyph.rect.intersect(other.rect).is_empty());
            }
        }

        // Glyphs that are sampled differently need a texture of their own.
        let aliased = FontAtlasKey {
            font_smoothing: FontSmoothing::None,
            ..font_atlas_key(12.0, None)
        };
        let mut scaler = context.builder(font).size(12.0).hint(false).build();
        let kept = atlases
            .font(aliased)
            .add(&mut textures, &mut scaler, glyph_id)
            .unwrap();
        assert_eq!(atlases.atlases().len(), 2);

        atlases.retain_atlases(|atlas| atlas.texture.id() == kept.texture);
        assert!(atlases.font(aliased).get(glyph_id).is_some());
        for (key, _) in glyphs {
            assert!(atlases.font(key).get(glyph_id).is_none());
        }
    }

    #[test]
    fn a_glyph_leaves_older_atlases_as_they_are() {
        let font = swash::FontRef::from_index(include_bytes!("FiraMono-subset.ttf"), 0).unwrap();
        let mut context = swash::scale::ScaleContext::new();
        let mut textures = Assets::default();
        let mut atlases = FontAtlasSet::default();
        for _ in 0..3 {
            let size = UVec2::splat(INITIAL_ATLAS_SIZE);
            atlases.add_atlas(FontAtlas::new(
                &mut textures,
                size,
                FontSmoothing::AntiAliased,
            ));
        }
        let mut scaler = context.builder(font).size(12.0).hint(false).build();
        atlases
            .font(font_atlas_key(12.0, None))
            .add(&mut textures, &mut scaler, font.charmap().map('A'))
            .unwrap();
        let filled = |atlas: &FontAtlas| !atlas.texture_atlas.textures.is_empty();
        assert!(!filled(&atlases.atlases()[0]));
        assert_eq!(
            atlases
                .atlases()
                .iter()
                .filter(|atlas| filled(atlas))
                .count(),
            1
        );
    }

    #[test]
    fn effects_without_strokes_only_need_a_filtering_texel() {
        let font = swash::FontRef::from_index(include_bytes!("FiraMono-subset.ttf"), 0).unwrap();
        let mut context = swash::scale::ScaleContext::new();
        let mut scaler = context.builder(font).size(32.0).hint(false).build();
        for enabled in [false, true] {
            let (image, _, _, padding) = get_outlined_glyph_texture(
                &mut scaler,
                font.charmap().map('A'),
                FontSmoothing::AntiAliased,
                enabled,
                None,
            )
            .unwrap();
            assert_eq!(padding, u32::from(enabled));
            if enabled {
                assert_transparent_border(&image);
            }
        }
    }

    #[test]
    fn shadow_displacement_is_not_limited_by_atlas_padding() {
        let entity = Entity::PLACEHOLDER;
        let offset = Vec2::new(80.0, -48.0);
        assert_eq!(
            text_effect_shadow_offset(offset, 2.0, entity, "test"),
            Some(offset * 2.0)
        );
    }
}
