use crate::{
    get_outlined_glyph_texture, FontAtlas, FontHinting, FontSmoothing, GlyphAtlasInfo, TextError,
};
use bevy_asset::Assets;
use bevy_ecs::resource::Resource;
use bevy_image::Image;
use bevy_math::UVec2;
use bevy_platform::collections::HashMap;
use swash::scale::Scaler;

/// Identifies the glyphs of a particular font in [`FontAtlasSet`]
///
/// Allows an `f32` font size to be used as a key in a `HashMap`, by its binary representation.
#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
pub struct FontAtlasKey {
    /// Font data id
    pub id: u32,
    /// Font data index
    pub index: u32,
    /// Font size via `f32::to_bits`
    pub font_size_bits: u32,
    /// Hash of normalized variation coords for this run.
    pub variations_hash: u64,
    /// Hinting
    pub hinting: FontHinting,
    /// Antialiasing method
    pub font_smoothing: FontSmoothing,
    /// Whether these glyphs have transparent padding for text effects.
    pub text_effect_padding: bool,
    /// Physical outline width used to generate outline coverage, via `f32::to_bits`.
    pub outline_width_bits: Option<u32>,
}

/// A new glyph is packed into one of this many newest atlases of its smoothing, or a new one. Glyphs
/// that come together then lie together, so their atlases are free again once their texts are gone.
/// An older atlas may have room left, but one lasting glyph would keep all of it.
const ATLASES_FILLED: usize = 2;

/// The rasterized glyphs of all fonts, by their ID, and the [`FontAtlas`]es they lie in together.
#[derive(Debug, Default, Resource)]
pub struct FontAtlasSet {
    fonts: HashMap<FontAtlasKey, HashMap<u16, GlyphAtlasInfo>>,
    atlases: Vec<FontAtlas>,
}

impl FontAtlasSet {
    /// The glyphs of the font identified by the given [`FontAtlasKey`], to look up and add to.
    pub fn font(&mut self, key: FontAtlasKey) -> FontGlyphs<'_> {
        FontGlyphs {
            key,
            glyphs: self.fonts.entry(key).or_default(),
            atlases: &mut self.atlases,
        }
    }

    /// The textures the glyphs of all fonts lie in.
    pub fn atlases(&self) -> &[FontAtlas] {
        &self.atlases
    }

    /// Adds an atlas that further glyphs of any font may fill.
    pub fn add_atlas(&mut self, atlas: FontAtlas) {
        self.atlases.push(atlas);
    }

    /// Keeps only the [`FontAtlas`]es for which `keep` returns true, and the glyphs they hold.
    pub fn retain_atlases(&mut self, keep: impl FnMut(&FontAtlas) -> bool) {
        self.atlases.retain(keep);
        let atlases = &self.atlases;
        self.fonts.retain(|_, glyphs| {
            glyphs.retain(|_, glyph| {
                atlases
                    .iter()
                    .any(|atlas| atlas.texture.id() == glyph.texture)
            });
            !glyphs.is_empty()
        });
    }

    /// Returns the total size in bytes of the image data for all fonts.
    pub fn total_bytes(&self, images: &Assets<Image>) -> u64 {
        self.atlases
            .iter()
            .filter_map(|atlas| images.get(&atlas.texture)?.data.as_ref())
            .map(|data| data.len() as u64)
            .sum()
    }

    /// Clear all font atlases
    pub fn clear(&mut self) {
        self.fonts.clear();
        self.atlases.clear();
    }
}

/// The glyphs of one font in a [`FontAtlasSet`].
pub struct FontGlyphs<'a> {
    key: FontAtlasKey,
    glyphs: &'a mut HashMap<u16, GlyphAtlasInfo>,
    atlases: &'a mut Vec<FontAtlas>,
}

impl FontGlyphs<'_> {
    /// The glyph with the given ID, if it was added before.
    pub fn get(&self, glyph_id: u16) -> Option<GlyphAtlasInfo> {
        self.glyphs.get(&glyph_id).cloned()
    }

    /// Rasterizes a glyph with `scaler` and adds it to the newest atlases with room for it.
    pub fn add(
        &mut self,
        textures: &mut Assets<Image>,
        scaler: &mut Scaler,
        glyph_id: u16,
    ) -> Result<GlyphAtlasInfo, TextError> {
        let font_smoothing = self.key.font_smoothing;
        let (glyph, offset, is_alpha_mask, padding) = get_outlined_glyph_texture(
            scaler,
            glyph_id,
            font_smoothing,
            self.key.text_effect_padding,
            self.key.outline_width_bits.map(f32::from_bits),
        )?;

        let mut place = None;
        for atlas in self
            .atlases
            .iter_mut()
            .rev()
            .filter(|atlas| atlas.font_smoothing == font_smoothing)
            .take(ATLASES_FILLED)
        {
            if let Some(rect) = atlas.add_glyph(textures, &glyph)? {
                place = Some((atlas.texture.id(), rect));
                break;
            }
        }
        let (texture, mut rect) = match place {
            Some(place) => place,
            None => {
                let mut atlas = FontAtlas::new_for(textures, glyph.size(), font_smoothing);
                let rect = atlas
                    .add_glyph(textures, &glyph)?
                    .ok_or(TextError::FailedToAddGlyph(glyph_id))?;
                let texture = atlas.texture.id();
                self.atlases.push(atlas);
                (texture, rect)
            }
        };
        rect.min += UVec2::splat(padding);
        rect.max -= UVec2::splat(padding);

        let info = GlyphAtlasInfo {
            texture,
            rect: rect.as_rect(),
            offset,
            is_alpha_mask,
            padding,
        };
        self.glyphs.insert(glyph_id, info.clone());
        Ok(info)
    }
}
