//! [`ContinuousScene25d`]: what is there, in metres and without cells.

mod material;

use std::f64::consts::PI;

use planar_shapes::PlanarShape;
use serde::{Deserialize, Serialize};

pub use material::Material25d;

use crate::ElectrothermalError;

macro_rules! ids {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        pub struct $name(pub u32);

        impl $name {
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }
    )*};
}

ids! {
    MaterialId,
    /// A sheet or a dielectric, counted from the top.
    LayerId,
    /// Copper that is connected. That of two nets never conducts to each other, however close it is.
    NetId,
    PortId,
    ResistorId,
    BarrelId,
    HeatSourceId,
}

impl MaterialId {
    /// Is in every scene.
    pub const AIR: Self = Self(0);
}

/// So thin that the voltage and the temperature are the same through it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    pub name: String,
    pub thickness_m: f64,
    /// Of the whole layer, or of what is between the shapes of a sheet.
    pub fill: MaterialId,
    /// What the shapes on it are made of. `None` for a dielectric, which has no shapes.
    pub conductor: Option<MaterialId>,
    /// In painter's order.
    pub ops: Vec<SheetOp>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SheetOp {
    /// Goes over what is there. Without a net it conducts only heat.
    Add { net: Option<NetId>, shape: PlanarShape },
    Remove { shape: PlanarShape },
}

impl SheetOp {
    pub fn shape(&self) -> &PlanarShape {
        match self {
            Self::Add { shape, .. } | Self::Remove { shape } => shape,
        }
    }
}

/// Shapes on sheets, such as all pads of one pin.
pub type Pads = Vec<(LayerId, PlanarShape)>;

/// Where something touches the copper of a net. All of it has one voltage, as solder and the lead of a part carry the
/// current across it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Contact {
    pub net: NetId,
    pub pads: Pads,
}

/// A tube that joins sheets, such as a via. A solid one has a wall of half its diameter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Barrel {
    /// The middles of the two round ends of a slot. Both are the same for a round hole.
    pub ends: [[f64; 2]; 2],
    /// Of the outside (metres).
    pub diameter_m: f64,
    pub wall_m: f64,
    pub material: MaterialId,
    /// The first and the last sheet that it reaches. Current gets on and off at the copper of its net on all from one to the
    /// other, and heat at all of them.
    pub layers: [LayerId; 2],
    /// Without one it conducts only heat.
    pub net: Option<NetId>,
    /// What is in it, if it isn't empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fill: Vec<Fill>,
}

/// Something that goes along the inside of a barrel, such as solder or the lead of a part.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fill {
    pub material: MaterialId,
    /// Square to the axis of the barrel (m²).
    pub section_m2: f64,
}

impl Barrel {
    /// An empty one.
    pub fn round(center: [f64; 2], diameter_m: f64, wall_m: f64, material: MaterialId, layers: [LayerId; 2], net: NetId) -> Self {
        Self { ends: [center; 2], diameter_m, wall_m, material, layers, net: Some(net), fill: Vec::new() }
    }

    pub fn is_slot(&self) -> bool {
        self.ends[0] != self.ends[1]
    }

    pub fn center(&self) -> [f64; 2] {
        if self.is_slot() { [0, 1].map(|k| 0.5 * (self.ends[0][k] + self.ends[1][k])) } else { self.ends[0] }
    }

    /// Seen from above.
    pub fn shape(&self) -> PlanarShape {
        let [a, b] = self.ends;
        PlanarShape::trace(a, b, self.diameter_m)
    }

    /// Of its wall, square to its axis (m²).
    pub fn section_m2(&self) -> f64 {
        let [a, b] = self.ends;
        let straight = 2.0 * (a[0] - b[0]).hypot(a[1] - b[1]);
        (PI * (self.diameter_m - self.wall_m) + straight) * self.wall_m
    }

    /// Of the room within its wall, square to its axis (m²).
    pub fn inner_section_m2(&self) -> f64 {
        let [a, b] = self.ends;
        let inner_m = (self.diameter_m - 2.0 * self.wall_m).max(0.0);
        (0.25 * PI * inner_m + (a[0] - b[0]).hypot(a[1] - b[1])) * inner_m
    }
}

/// Between two contacts, such as an inductor, a fuse or a shunt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeriesResistor {
    pub name: String,
    pub ends: [Contact; 2],
    pub resistance_ohm: f64,
}

/// Something outside of the scene that current flows through, such as a supply or a load: out of it into the copper at the
/// plus side, and back into it at the minus side. What it does is a [`Drive`](crate::Drive).
///
/// Each side has one contact for each pin. They all have the same voltage, as they are joined inside of the part. How much
/// each of them carries is a result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Port {
    pub name: String,
    pub plus: Vec<Contact>,
    /// Without any, the current returns at 0 V outside of the scene, where it loses nothing.
    pub minus: Vec<Contact>,
}

impl Port {
    pub fn side(&self, side: Side) -> &[Contact] {
        match side {
            Side::Plus => &self.plus,
            Side::Minus => &self.minus,
        }
    }

    pub fn contacts(&self) -> impl Iterator<Item = &Contact> + Clone {
        self.plus.iter().chain(&self.minus)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Plus,
    Minus,
}

impl Side {
    pub const BOTH: [Self; 2] = [Self::Plus, Self::Minus];
}

/// Where a part gives off its heat. If there is nothing under it, the closest place gets the heat.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeatSource {
    pub name: String,
    pub pads: Pads,
}

/// Layers from the top, shapes of copper on them, and what joins or touches these, all in metres. How it is driven and
/// cooled is the [`OperatingPoint`](crate::OperatingPoint).
///
/// The methods that take an id panic if it is of another scene with more in it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContinuousScene25d {
    materials: Vec<Material25d>,
    layers: Vec<Layer>,
    nets: Vec<String>,
    barrels: Vec<Barrel>,
    ports: Vec<Port>,
    resistors: Vec<SeriesResistor>,
    heat_sources: Vec<HeatSource>,
    /// Where there is something at all, such as the outline of a board. `None` is the rectangle around all shapes.
    pub outline: Option<PlanarShape>,
}

impl Default for ContinuousScene25d {
    fn default() -> Self {
        Self::new()
    }
}

impl ContinuousScene25d {
    pub fn new() -> Self {
        Self {
            materials: vec![Material25d::air()],
            layers: Vec::new(),
            nets: Vec::new(),
            barrels: Vec::new(),
            ports: Vec::new(),
            resistors: Vec::new(),
            heat_sources: Vec::new(),
            outline: None,
        }
    }

    pub fn add_material(&mut self, material: Material25d) -> MaterialId {
        MaterialId(push(&mut self.materials, material))
    }

    /// A layer with shapes of `conductor` on it, below those that are there already. `fill` is between the shapes, such as
    /// [`MaterialId::AIR`] for a bare busbar.
    pub fn add_sheet(&mut self, name: impl Into<String>, conductor: MaterialId, fill: MaterialId, thickness_m: f64) -> LayerId {
        let layer = Layer { name: name.into(), thickness_m, fill, conductor: Some(conductor), ops: Vec::new() };
        LayerId(push(&mut self.layers, layer))
    }

    /// A layer that only heat goes through, below those that are there already.
    pub fn add_dielectric(&mut self, name: impl Into<String>, material: MaterialId, thickness_m: f64) -> LayerId {
        let layer = Layer { name: name.into(), thickness_m, fill: material, conductor: None, ops: Vec::new() };
        LayerId(push(&mut self.layers, layer))
    }

    pub fn add_net(&mut self, name: impl Into<String>) -> NetId {
        NetId(push(&mut self.nets, name.into()))
    }

    pub fn net_by_name(&self, name: &str) -> Option<NetId> {
        self.nets.iter().position(|net| net == name).map(|index| NetId(index as u32))
    }

    /// Goes over what is there, also over that of another net. Without a net it conducts only heat.
    pub fn add_shape(&mut self, layer: LayerId, net: impl Into<Option<NetId>>, shape: PlanarShape) {
        self.layers[layer.index()].ops.push(SheetOp::Add { net: net.into(), shape });
    }

    pub fn remove_shape(&mut self, layer: LayerId, shape: PlanarShape) {
        self.layers[layer.index()].ops.push(SheetOp::Remove { shape });
    }

    pub fn add_barrel(&mut self, barrel: Barrel) -> BarrelId {
        BarrelId(push(&mut self.barrels, barrel))
    }

    /// Where a supply, a load or a probe is. Only nets with a port or a resistor are solved for current.
    pub fn add_port(&mut self, name: impl Into<String>, plus: Vec<Contact>, minus: Vec<Contact>) -> PortId {
        PortId(push(&mut self.ports, Port { name: name.into(), plus, minus }))
    }

    pub fn add_resistor(&mut self, name: impl Into<String>, ends: [Contact; 2], resistance_ohm: f64) -> ResistorId {
        ResistorId(push(&mut self.resistors, SeriesResistor { name: name.into(), ends, resistance_ohm }))
    }

    pub fn add_heat_source(&mut self, name: impl Into<String>, pads: Pads) -> HeatSourceId {
        HeatSourceId(push(&mut self.heat_sources, HeatSource { name: name.into(), pads }))
    }

    pub fn materials(&self) -> &[Material25d] {
        &self.materials
    }

    pub fn material(&self, id: MaterialId) -> &Material25d {
        &self.materials[id.index()]
    }

    /// From the top.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// The layers that have a conductor, from the top.
    pub fn sheets(&self) -> impl Iterator<Item = (LayerId, &Layer)> {
        let layers = self.layers.iter().enumerate().map(|(index, layer)| (LayerId(index as u32), layer));
        layers.filter(|(_, layer)| layer.conductor.is_some())
    }

    pub fn nets(&self) -> &[String] {
        &self.nets
    }

    pub fn barrels(&self) -> &[Barrel] {
        &self.barrels
    }

    /// What conducts along a barrel, each with its section (m²): the wall, then what it is filled with.
    pub fn along<'a>(&'a self, barrel: &'a Barrel) -> impl Iterator<Item = (&'a Material25d, f64)> {
        let fill = barrel.fill.iter().map(|fill| (self.material(fill.material), fill.section_m2));
        std::iter::once((self.material(barrel.material), barrel.section_m2())).chain(fill)
    }

    /// The part of the current in a barrel that its wall carries at 20 °C. 1 if it is empty.
    pub fn wall_share(&self, barrel: &Barrel) -> f64 {
        let wall = self.material(barrel.material).conductivity_s_m * barrel.section_m2();
        let all: f64 = self.along(barrel).map(|(material, section)| material.conductivity_s_m * section).sum();
        if all > 0.0 { wall / all } else { 1.0 }
    }

    pub fn ports(&self) -> &[Port] {
        &self.ports
    }

    pub fn resistors(&self) -> &[SeriesResistor] {
        &self.resistors
    }

    pub fn heat_sources(&self) -> &[HeatSource] {
        &self.heat_sources
    }

    /// From the middle of one layer to that of another below it (metres).
    pub fn distance_m(&self, upper: LayerId, lower: LayerId) -> f64 {
        let (upper, lower) = (upper.index(), lower.index());
        let between: f64 = self.layers[upper + 1..lower].iter().map(|layer| layer.thickness_m).sum();
        between + 0.5 * (self.layers[upper].thickness_m + self.layers[lower].thickness_m)
    }

    /// The rectangle around all shapes that `is_wanted` says yes to, by their net.
    pub(crate) fn bounds_of(&self, is_wanted: impl Fn(Option<NetId>) -> bool) -> Option<([f64; 2], [f64; 2])> {
        let (mut min, mut max) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for op in self.layers.iter().flat_map(|layer| &layer.ops) {
            let SheetOp::Add { net, shape } = op else { continue };
            if is_wanted(*net) {
                let (from, to) = shape.aabb();
                for k in 0..2 {
                    (min[k], max[k]) = (min[k].min(from[k]), max[k].max(to[k]));
                }
            }
        }
        min[0].is_finite().then_some((min, max))
    }

    /// Whether all sizes make sense, and everything refers to something that is there.
    pub fn validate(&self) -> Result<(), ElectrothermalError> {
        let check = |is_valid: bool, reason: &dyn Fn() -> String| {
            if is_valid { Ok(()) } else { Err(ElectrothermalError::InvalidScene(reason())) }
        };
        let is_positive = |value: f64| value.is_finite() && value > 0.0;
        let is_not_negative = |value: f64| value.is_finite() && value >= 0.0;
        let has_material = |id: MaterialId| id.index() < self.materials.len();
        let has_net = |id: NetId| id.index() < self.nets.len();
        let is_sheet = |id: LayerId| self.layers.get(id.index()).is_some_and(|layer| layer.conductor.is_some());

        for material in &self.materials {
            let is_valid = is_not_negative(material.conductivity_s_m)
                && material.resistance_per_k.is_finite()
                && material.heat_w_mk.into_iter().all(is_positive);
            check(is_valid, &|| format!("'{}' has to conduct heat, and can't have {} S/m", material.name, material.conductivity_s_m))?;
        }
        check(self.sheets().next().is_some(), &|| "there is no sheet".into())?;
        for layer in &self.layers {
            let name = &layer.name;
            let materials = [Some(layer.fill), layer.conductor];
            check(materials.into_iter().flatten().all(has_material), &|| format!("'{name}' has a material that isn't there"))?;
            check(is_not_negative(layer.thickness_m), &|| format!("'{name}' can't be {} m thick", layer.thickness_m))?;
            check(layer.conductor.is_some() || layer.ops.is_empty(), &|| format!("'{name}' is a dielectric, which has no shapes"))?;
            for op in &layer.ops {
                check(op.shape().has_valid_size(), &|| format!("a shape on '{name}' has no valid size"))?;
                let is_there = !matches!(op, SheetOp::Add { net: Some(net), .. } if !has_net(*net));
                check(is_there, &|| format!("a shape on '{name}' has a net that isn't there"))?;
            }
        }
        for (index, barrel) in self.barrels.iter().enumerate() {
            let is_hollow = is_positive(barrel.diameter_m) && is_positive(barrel.wall_m) && barrel.wall_m <= 0.5 * barrel.diameter_m;
            check(is_hollow, &|| format!("barrel {index} can't have a wall of {} m", barrel.wall_m))?;
            let is_connected = barrel.layers.into_iter().all(is_sheet) && barrel.layers[0] < barrel.layers[1];
            check(is_connected, &|| format!("barrel {index} doesn't go from a sheet to one below it"))?;
            let is_there = has_material(barrel.material) && barrel.net.is_none_or(has_net);
            check(is_there, &|| format!("barrel {index} has a material or a net that isn't there"))?;
            let is_valid = barrel.fill.iter().all(|fill| has_material(fill.material) && is_positive(fill.section_m2));
            check(is_valid, &|| format!("barrel {index} is filled with something without a size or a material"))?;
            let filled: f64 = barrel.fill.iter().map(|fill| fill.section_m2).sum();
            let has_room = filled <= barrel.inner_section_m2() * (1.0 + 1e-9);
            check(has_room, &|| format!("barrel {index} has no room for a filling of {filled} m²"))?;
        }
        for resistor in &self.resistors {
            check(is_positive(resistor.resistance_ohm), &|| format!("'{}' can't have {} ohm", resistor.name, resistor.resistance_ohm))?;
        }
        for port in &self.ports {
            check(!port.plus.is_empty(), &|| format!("'{}' has no plus side", port.name))?;
        }
        let contacts = (self.ports.iter().flat_map(|port| port.contacts().map(|contact| (&port.name, contact))))
            .chain(self.resistors.iter().flat_map(|resistor| resistor.ends.iter().map(|end| (&resistor.name, end))));
        for (name, contact) in contacts.clone() {
            check(has_net(contact.net), &|| format!("'{name}' has a net that isn't there"))?;
        }
        let sources = self.heat_sources.iter().map(|source| (&source.name, &source.pads));
        for (name, pads) in contacts.map(|(name, contact)| (name, &contact.pads)).chain(sources) {
            let is_valid = |(layer, shape): &(LayerId, PlanarShape)| is_sheet(*layer) && shape.has_valid_size();
            check(!pads.is_empty() && pads.iter().all(is_valid), &|| format!("'{name}' isn't on a sheet"))?;
        }
        Ok(())
    }
}

fn push<T>(all: &mut Vec<T>, one: T) -> u32 {
    all.push(one);
    (all.len() - 1) as u32
}
