//! Pictures that lie on the copper layers of the board, such as a map of its temperature.

use std::sync::Arc;

use egui::{Color32, ColorImage, Mesh, Painter, Pos2, Shape, TextureFilter, TextureHandle, TextureOptions, pos2};

use crate::preview3d::{CopperMap, CopperMaps, JOINED_ALPHA};

/// Values at the middle of square cells, row by row from the lowest y. NaN where there are none.
pub(super) struct CellMap<'a> {
    /// In the stackup.
    pub(super) row: usize,
    /// The only net that it is about, or all of them.
    pub(super) net: Option<&'a str>,
    /// The middle of the first cell (metres).
    pub(super) origin_m: [f64; 2],
    pub(super) cell_m: f64,
    pub(super) nx: usize,
    pub(super) values: &'a [f32],
    /// Cells of copper whose value isn't known.
    pub(super) unknown: Vec<u32>,
}

/// Of copper whose value isn't known.
pub(super) const UNKNOWN: Color32 = Color32::from_gray(115);

impl CellMap<'_> {
    pub(super) fn at(&self, [x, y]: [f64; 2]) -> Option<f32> {
        let cell = |x: f64, k: usize| ((x - self.origin_m[k]) / self.cell_m).round();
        let (i, j) = (cell(x, 0), cell(y, 1));
        if i < 0.0 || j < 0.0 || i >= self.nx as f64 {
            return None;
        }
        self.values.get(j as usize * self.nx + i as usize).copied().filter(|value| value.is_finite())
    }
}

/// How to show maps that are about the cells themselves.
pub(super) struct CellLook {
    /// The colour of those that are one with their neighbours.
    pub(super) joined: Color32,
    /// See [`CopperMaps::links`]. Only for 3D.
    pub(super) links: Vec<[ColorImage; 2]>,
}

/// How many pictures every graphics card can have in one texture.
const MAX_PICTURES: usize = 256;

/// A picture for each of several maps, which all have the same cells.
pub(super) struct LayerMaps {
    /// The row of each picture in the stackup.
    pictures: Vec<(usize, TextureHandle)>,
    /// The lowest and the highest corner on the board (metres).
    corners_m: [[f64; 2]; 2],
    /// Whether they cover the board between the copper too. Then a layer hides all behind it.
    pub(super) is_everywhere: bool,
    /// Whether they are about the cells themselves, which then have sharp edges and take the place of the copper.
    pub(super) is_cells: bool,
    pub(super) on_copper: Arc<CopperMaps>,
}

impl LayerMaps {
    /// `color` gets the index of a map, that of a cell in it, and its value.
    pub(super) fn new(
        ctx: &egui::Context,
        maps: &[CellMap<'_>],
        cells: Option<CellLook>,
        color: impl Fn(usize, usize, f32) -> Color32,
    ) -> Self {
        let is_cells = cells.is_some();
        let Some(first) = maps.first() else {
            let on_copper = Arc::new(CopperMaps { corners_m: [[0.0; 2]; 2], maps: Vec::new(), is_cells, links: Vec::new() });
            return Self { pictures: Vec::new(), corners_m: [[0.0; 2]; 2], is_everywhere: false, is_cells, on_copper };
        };
        debug_assert!(maps.iter().all(|map| (map.nx, map.values.len()) == (first.nx, first.values.len())));
        // Several cells for a pixel if the graphics card can't have more
        let step = first.nx.max(first.values.len() / first.nx).div_ceil(ctx.input(|i| i.max_texture_side));
        let pictured = |(index, map)| picture(map, step, &|cell, value| color(index, cell, value));
        let images: Vec<ColorImage> = maps.iter().enumerate().map(pictured).collect();
        let size = images[0].size;
        let low = first.origin_m.map(|x| x - 0.5 * first.cell_m);
        let corners_m = [low, [0, 1].map(|k| low[k] + (size[k] * step) as f64 * first.cell_m)];
        let load = |(map, image): (&CellMap<'_>, &ColorImage)| {
            let magnification = if is_cells { TextureFilter::Nearest } else { TextureFilter::Linear };
            let options = TextureOptions { magnification, ..TextureOptions::LINEAR };
            (map.row, ctx.load_texture("board map", image.clone(), options))
        };
        let pictures = maps.iter().zip(&images).map(load).collect();
        let joined = cells.as_ref().map(|cells| cells.joined);
        let on_copper = maps.iter().zip(images).map(|(map, mut image)| {
            if let Some(joined) = joined {
                let marked = image.pixels.iter_mut().filter(|pixel| **pixel == joined);
                marked.for_each(|pixel| *pixel = pixel.gamma_multiply_u8(JOINED_ALPHA));
            } else {
                // The cells end before the edge of the copper does
                (0..2).for_each(|_| widen(&mut image));
            }
            CopperMap { row: map.row, net: map.net.map(str::to_owned), image }
        });
        let on_copper = on_copper.collect();
        let fits = step == 1 && 3 * maps.len() <= MAX_PICTURES;
        let links = cells.filter(|_| fits).map_or_else(Vec::new, |cells| cells.links);
        let on_copper = Arc::new(CopperMaps { corners_m, maps: on_copper, is_cells, links });
        Self { pictures, corners_m, is_everywhere: first.net.is_none(), is_cells, on_copper }
    }

    /// The pictures on a row of the stackup.
    pub(super) fn draw(&self, painter: &Painter, row: usize, to_screen: &impl Fn([f64; 2]) -> Pos2) {
        let [low, high] = self.corners_m;
        for (_, texture) in self.pictures.iter().filter(|(of, _)| *of == row) {
            let mut mesh = Mesh::with_texture(texture.id());
            for uv in [[0, 0], [1, 0], [1, 1], [0, 1]] {
                let corner = [0, 1].map(|k| if uv[k] == 0 { low[k] } else { high[k] });
                let uv = pos2(uv[0] as f32, uv[1] as f32);
                mesh.vertices.push(egui::epaint::Vertex { pos: to_screen(corner), uv, color: Color32::WHITE });
            }
            mesh.add_triangle(0, 1, 2);
            mesh.add_triangle(0, 2, 3);
            painter.add(Shape::mesh(mesh));
        }
    }
}

/// `step` cells are one pixel, with the largest value in them.
fn picture(map: &CellMap<'_>, step: usize, color: &impl Fn(usize, f32) -> Color32) -> ColorImage {
    let ny = map.values.len() / map.nx;
    let size = [map.nx.div_ceil(step), ny.div_ceil(step)];
    let mut most = vec![(0, f32::NEG_INFINITY); size[0] * size[1]];
    for (index, &value) in map.values.iter().enumerate().filter(|(_, value)| value.is_finite()) {
        let pixel = &mut most[index / map.nx / step * size[0] + index % map.nx / step];
        if value > pixel.1 {
            *pixel = (index, value);
        }
    }
    let color = |&(cell, value): &(usize, f32)| if value == f32::NEG_INFINITY { Color32::TRANSPARENT } else { color(cell, value) };
    let mut image = ColorImage::new(size, most.iter().map(color).collect());
    for index in map.unknown.iter().map(|&index| index as usize) {
        let pixel = &mut image.pixels[index / map.nx / step * size[0] + index % map.nx / step];
        if *pixel == Color32::TRANSPARENT {
            *pixel = UNKNOWN;
        }
    }
    image
}

/// Gives the empty pixels next to others the mean of their colours.
fn widen(image: &mut ColorImage) {
    let [nx, ny] = image.size;
    let before = image.pixels.clone();
    for (index, pixel) in image.pixels.iter_mut().enumerate().filter(|(_, pixel)| **pixel == Color32::TRANSPARENT) {
        let (i, j) = (index % nx, index / nx);
        let (mut sum, mut count) = ([0u32; 3], 0);
        for j in j.saturating_sub(1)..(j + 2).min(ny) {
            for i in i.saturating_sub(1)..(i + 2).min(nx) {
                let [r, g, b, a] = before[j * nx + i].to_array().map(u32::from);
                if a > 0 {
                    sum = [sum[0] + r, sum[1] + g, sum[2] + b];
                    count += 1;
                }
            }
        }
        if count > 0 {
            let [r, g, b] = sum.map(|sum| (sum / count) as u8);
            *pixel = Color32::from_rgb(r, g, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_map_gives_the_value_of_the_nearest_cell() {
        let values = &[1.0, 2.0, 3.0, f32::NAN];
        let map = CellMap { row: 0, net: None, origin_m: [1.0, 2.0], cell_m: 0.5, nx: 2, values, unknown: Vec::new() };
        assert_eq!(map.at([1.2, 2.1]), Some(1.0));
        assert_eq!(map.at([1.3, 2.0]), Some(2.0));
        assert_eq!(map.at([0.9, 2.6]), Some(3.0));
        for beside in [[1.5, 2.5], [0.7, 2.0], [1.8, 2.0], [1.0, 3.1], [1.0, 1.7]] {
            assert_eq!(map.at(beside), None, "{beside:?}");
        }
    }

    #[test]
    fn a_picture_is_widened_by_a_pixel_at_a_time() {
        let mut image = ColorImage::new([4, 1], vec![Color32::TRANSPARENT; 4]);
        image.pixels[0] = Color32::from_rgb(10, 20, 30);
        widen(&mut image);
        assert_eq!(image.pixels.iter().filter(|p| **p == Color32::from_rgb(10, 20, 30)).count(), 2);
        widen(&mut image);
        assert_eq!(image.pixels[3], Color32::TRANSPARENT);
    }
}
