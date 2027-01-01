//! A network as unknowns with conductances between them.
//!
//! @design(solver/electrothermal_25d#from-shapes-to-resistors)

use sparse_cholesky::grid_order;

use super::{Contact, Footprint, Grid, Network};

const NONE: u32 = u32::MAX;
/// A footprint is never closer to the next node than this part of a cell, or their conductance would have no limit.
const MIN_REACH: f64 = 1e-3;

/// Sets of things that are joined one by one.
pub(crate) struct Sets(Vec<u32>);

impl Sets {
    pub fn new(count: usize) -> Self {
        Self((0..count as u32).collect())
    }

    /// The first of the set that `x` is in.
    pub fn first(&mut self, mut x: u32) -> u32 {
        while self.0[x as usize] != x {
            self.0[x as usize] = self.0[self.0[x as usize] as usize];
            x = self.0[x as usize];
        }
        x
    }

    pub fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.first(a), self.first(b));
        self.0[a.max(b) as usize] = a.min(b);
    }
}

/// What a link of the mesh comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinkPlace {
    /// From a node to the next in x, or in y.
    Sheet { sheet: u16, node: u32, is_y: bool },
    /// Of [`Network::between`], at a node.
    Between { index: u16, node: u32 },
    /// Of [`Network::links`].
    Posts(u32),
}

/// A conductance between two unknowns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MeshLink {
    pub unknowns: [u32; 2],
    pub conductance: f64,
    /// How many times larger that is than in the network, as a post reaches into the link.
    pub reach: f32,
    pub place: LinkPlace,
}

/// A network as unknowns with conductances between them. Each node of a sheet has an unknown, but all that a post
/// touches share that of the post.
#[derive(Clone, Debug)]
pub(crate) struct Mesh {
    pub grid: Grid,
    pub links: Vec<MeshLink>,
    /// How much of each face of the stack every unknown has (m²).
    pub exposed_m2: Vec<[f64; 2]>,
    /// For each sheet and node, or [`u32::MAX`].
    of_node: Vec<u32>,
    of_post: Vec<u32>,
    /// For each contact of each post.
    touches: Vec<Vec<bool>>,
    /// The first of the posts that touch the same copper as each, without [`Network::joins`].
    pads: Vec<u32>,
    /// The ends of links at the posts that are watched.
    pub around: Vec<LinkEnd>,
}

/// Where a link begins or ends at a post.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinkEnd {
    pub link: u32,
    /// Which of its two ends.
    pub end: u8,
    /// As [`Mesh::pad_of`] gives it.
    pub pad: u32,
}

/// A contact that has nodes.
struct Placed<'a> {
    post: u32,
    footprint: &'a Footprint,
    /// Whether it is smaller than a cell and has the closest node, which isn't in it.
    is_moved: bool,
}

impl Placed<'_> {
    /// How many times better than over a whole cell what flows into it gets from its rim to the node at `out`. `node` is
    /// the one of its own next to that.
    fn reach(&self, node: [f64; 2], out: [f64; 2], cell_m: f64) -> f64 {
        match *self.footprint {
            Footprint::Disc { center, radius_m } => {
                // It flows out evenly around the disc, so this link gets the angle that its cell's side is seen at
                let center = if self.is_moved { node } else { center };
                let half = [0.5 * (out[0] - node[0]), 0.5 * (out[1] - node[1])];
                let middle = [node[0] + half[0] - center[0], node[1] + half[1] - center[1]];
                let [a, b] = [1.0, -1.0].map(|s| [middle[0] - s * half[1], middle[1] + s * half[0]]);
                let angle = (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1]).abs();
                let distance = (out[0] - center[0]).hypot(out[1] - center[1]);
                angle / (distance / radius_m).max(1.0 + MIN_REACH * cell_m / radius_m).ln()
            }
            Footprint::Area(ref shape) => {
                if self.is_moved {
                    return 1.0;
                }
                let (mut inside, mut outside) = (0.0, 1.0);
                for _ in 0..12 {
                    let at = 0.5 * (inside + outside);
                    let p = [node[0] + at * (out[0] - node[0]), node[1] + at * (out[1] - node[1])];
                    *(if shape.contains_point(p) { &mut inside } else { &mut outside }) = at;
                }
                1.0 / (1.0 - inside).max(MIN_REACH)
            }
        }
    }
}

impl Mesh {
    pub fn new(network: &Network) -> Self {
        scope::scope!("Mesh::new");
        let grid = network.grid;
        let nodes = grid.nodes();
        // The next node in x and y
        let steps = [(false, 1), (true, grid.nx)];
        let is_last = |node: usize, is_y: bool| if is_y { node + grid.nx >= nodes } else { (node + 1).is_multiple_of(grid.nx) };

        let mut is_used = vec![false; nodes * network.sheets.len()];
        for (sheet, conductances) in network.sheets.iter().enumerate() {
            for (is_y, step) in steps {
                let to_next = if is_y { &conductances.to_next_y } else { &conductances.to_next_x };
                for node in (0..nodes).filter(|&node| to_next[node] > 0.0 && !is_last(node, is_y)) {
                    is_used[sheet * nodes + node] = true;
                    is_used[sheet * nodes + node + step] = true;
                }
            }
        }
        let everywhere = (network.between.iter().flat_map(|b| b.sheets.map(|sheet| (sheet, &b.conductance))))
            .chain(network.exposed.iter().map(|exposed| (exposed.sheet, &exposed.area_m2)));
        for (sheet, conductance) in everywhere {
            (0..nodes).filter(|&node| conductance[node] > 0.0).for_each(|node| is_used[sheet * nodes + node] = true);
        }

        // Which contact has each node
        let mut placed: Vec<Placed<'_>> = Vec::new();
        let mut contact_at = vec![NONE; is_used.len()];
        let mut sets = Sets::new(network.posts.len());
        let mut touches = Vec::with_capacity(network.posts.len());
        for (post, contacts) in network.posts.iter().enumerate() {
            let mut touching = Vec::with_capacity(contacts.contacts.len());
            for Contact { sheet, footprint } in &contacts.contacts {
                let (own, is_moved) = nodes_of(&grid, footprint);
                let mut is_touching = false;
                for node in own.into_iter().map(|node| sheet * nodes + node).filter(|&node| is_used[node]) {
                    is_touching = true;
                    match contact_at[node] {
                        NONE => contact_at[node] = placed.len() as u32,
                        other => sets.join(placed[other as usize].post, post as u32),
                    }
                }
                placed.push(Placed { post: post as u32, footprint, is_moved });
                touching.push(is_touching);
            }
            touches.push(touching);
        }

        let pads: Vec<u32> = (0..network.posts.len() as u32).map(|post| sets.first(post)).collect();
        network.joins.iter().for_each(|[a, b]| sets.join(*a as u32, *b as u32));
        let mut is_watched = vec![false; pads.len()];
        pads.iter().take(network.watched).for_each(|&pad| is_watched[pad as usize] = true);
        let mut around = Vec::new();
        let mut watch = |link: usize, pads: [Option<u32>; 2]| {
            for (end, pad) in pads.into_iter().enumerate() {
                if let Some(pad) = pad.filter(|&pad| is_watched[pad as usize]) {
                    around.push(LinkEnd { link: link as u32, end: end as u8, pad });
                }
            }
        };

        let mut count = 0;
        let mut next = || {
            count += 1;
            count - 1
        };
        let mut of_post = vec![NONE; network.posts.len()];
        for post in 0..of_post.len() {
            let first = sets.first(post as u32) as usize;
            of_post[post] = if first == post { next() } else { of_post[first] };
        }
        let of_node: Vec<u32> = (is_used.iter().zip(&contact_at))
            .map(|(&is_used, &contact)| match (is_used, contact) {
                (false, _) => NONE,
                (true, NONE) => next(),
                (true, contact) => of_post[placed[contact as usize].post as usize],
            })
            .collect();

        let mut links = Vec::new();
        for (sheet, conductances) in network.sheets.iter().enumerate() {
            for node in 0..nodes {
                for (is_y, step) in steps {
                    let conductance = (if is_y { &conductances.to_next_y } else { &conductances.to_next_x })[node];
                    if conductance <= 0.0 || is_last(node, is_y) {
                        continue;
                    }
                    let ends = [node, node + step];
                    let unknowns = ends.map(|node| of_node[sheet * nodes + node]);
                    if unknowns[0] == unknowns[1] {
                        continue;
                    }
                    let places = ends.map(|node| grid.position(node));
                    // What each end takes off the length of the link
                    let taken = |own: usize| match contact_at[sheet * nodes + ends[own]] {
                        NONE => 0.0,
                        contact => 1.0 - 1.0 / placed[contact as usize].reach(places[own], places[1 - own], grid.cell_m),
                    };
                    let reach = 1.0 / (1.0 - taken(0) - taken(1)).max(MIN_REACH);
                    let place = LinkPlace::Sheet { sheet: sheet as u16, node: node as u32, is_y };
                    let pad = |node: usize| match contact_at[sheet * nodes + node] {
                        NONE => None,
                        contact => Some(pads[placed[contact as usize].post as usize]),
                    };
                    watch(links.len(), ends.map(pad));
                    links.push(MeshLink { unknowns, conductance: conductance * reach, reach: reach as f32, place });
                }
            }
        }
        for (index, between) in network.between.iter().enumerate() {
            for (node, &conductance) in between.conductance.iter().enumerate() {
                let unknowns = between.sheets.map(|sheet| of_node[sheet * nodes + node]);
                if conductance > 0.0 && unknowns[0] != unknowns[1] {
                    let place = LinkPlace::Between { index: index as u16, node: node as u32 };
                    links.push(MeshLink { unknowns, conductance, reach: 1.0, place });
                }
            }
        }
        for (index, link) in network.links.iter().enumerate() {
            let unknowns = link.posts.map(|post| of_post[post]);
            if unknowns[0] != unknowns[1] {
                let place = LinkPlace::Posts(index as u32);
                watch(links.len(), link.posts.map(|post| Some(pads[post])));
                links.push(MeshLink { unknowns, conductance: link.conductance, reach: 1.0, place });
            }
        }
        let mut exposed_m2 = vec![[0.0; 2]; count as usize];
        for exposed in &network.exposed {
            for (node, &area) in exposed.area_m2.iter().enumerate().filter(|(_, area)| **area > 0.0) {
                exposed_m2[of_node[exposed.sheet * nodes + node] as usize][exposed.face] += area;
            }
        }
        Self { grid, links, exposed_m2, of_node, of_post, touches, pads, around }
    }

    /// How many unknowns there are.
    pub fn unknowns(&self) -> usize {
        self.exposed_m2.len()
    }

    /// The unknown of a node, by its [`Grid::index`]. `None` if nothing flows there.
    pub fn at_node(&self, sheet: usize, node: usize) -> Option<u32> {
        Some(self.of_node[sheet * self.grid.nodes() + node]).filter(|&unknown| unknown != NONE)
    }

    /// The order to eliminate the unknowns in, for sheets that are joined all over. What is above each other goes together,
    /// and something that is in several places goes with the last of them.
    pub fn order_by_place(&self) -> Vec<u32> {
        let nodes = self.grid.nodes();
        let places: Vec<Option<usize>> = (0..nodes).map(Some).collect();
        let mut is_left = vec![true; self.unknowns()];
        let mut order = Vec::with_capacity(is_left.len());
        for node in grid_order(self.grid.nx, self.grid.ny, &places).into_iter().rev() {
            for &unknown in self.of_node[node..].iter().step_by(nodes) {
                if unknown != NONE && std::mem::take(&mut is_left[unknown as usize]) {
                    order.push(unknown);
                }
            }
        }
        order.extend((0..is_left.len() as u32).filter(|&unknown| is_left[unknown as usize]));
        order.reverse();
        order
    }

    pub fn at_post(&self, post: usize) -> u32 {
        self.of_post[post]
    }

    /// The same for all posts whose contacts touch each other.
    pub fn pad_of(&self, post: usize) -> u32 {
        self.pads[post]
    }

    /// Whether each contact of a post is on something that conducts.
    pub fn touches(&self, post: usize) -> &[bool] {
        &self.touches[post]
    }

    /// How fast the potential falls at each node of a sheet in x and y, per metre. 0 where nothing flows, and at the nodes
    /// of posts.
    pub fn gradient(&self, sheet: usize, potentials: &[f64]) -> Vec<[f64; 2]> {
        let mut sums = vec![[[0.0; 2]; 2]; self.grid.nodes()];
        for link in &self.links {
            let LinkPlace::Sheet { sheet: at, node, is_y } = link.place else { continue };
            let fall = potentials[link.unknowns[0] as usize] - potentials[link.unknowns[1] as usize];
            if at as usize != sheet || !fall.is_finite() {
                continue;
            }
            let weight = link.conductance / f64::from(link.reach);
            let step = if is_y { self.grid.nx } else { 1 };
            for node in [node as usize, node as usize + step] {
                let sum = &mut sums[node][usize::from(is_y)];
                sum[0] += weight * fall * f64::from(link.reach) / self.grid.cell_m;
                sum[1] += weight;
            }
        }
        let posts = self.of_post.iter().max().map_or(0, |last| last + 1);
        let is_post = |node: usize| self.at_node(sheet, node).is_some_and(|unknown| unknown < posts);
        let mean = |[sum, weight]: [f64; 2]| if weight > 0.0 { sum / weight } else { 0.0 };
        sums.into_iter().enumerate().map(|(node, sums)| if is_post(node) { [0.0; 2] } else { sums.map(mean) }).collect()
    }
}

/// The nodes in a footprint. If it is too small to have any, it is the one whose cell it is in, and `true`. None if it is
/// beside the grid.
fn nodes_of(grid: &Grid, footprint: &Footprint) -> (Vec<usize>, bool) {
    let (inside, center): (Vec<usize>, _) = match *footprint {
        Footprint::Disc { center, radius_m } => {
            let is_inside = |&node: &usize| {
                let p = grid.position(node);
                (p[0] - center[0]).hypot(p[1] - center[1]) < radius_m
            };
            let [min, max] = [-radius_m, radius_m].map(|r| [center[0] + r, center[1] + r]);
            (grid.within(min, max).filter(is_inside).collect(), center)
        }
        Footprint::Area(ref shape) => {
            let (min, max) = shape.aabb();
            let inside = grid.within(min, max).filter(|&node| shape.contains_point(grid.position(node)));
            (inside.collect(), [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])])
        }
    };
    if !inside.is_empty() {
        return (inside, false);
    }
    let nearest = grid.nearest(center);
    let p = grid.position(nearest);
    let is_in_cell = (0..2).all(|k| (p[k] - center[k]).abs() < 0.5001 * grid.cell_m);
    (if is_in_cell { vec![nearest] } else { Vec::new() }, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{Between, Post, Sheet};

    #[test]
    fn each_unknown_is_in_the_order_once() {
        let grid = Grid { origin: [0.0; 2], cell_m: 1.0, nx: 7, ny: 5 };
        let sheet = Sheet { to_next_x: vec![1.0; 35], to_next_y: vec![1.0; 35] };
        // One post has several nodes, and the other one none
        let contact = |x: f64, radius_m: f64| Contact { sheet: 1, footprint: Footprint::Disc { center: [x, 2.0], radius_m } };
        let posts = [(3.0, 1.5), (50.0, 0.1)].map(|(x, radius)| Post { contacts: vec![contact(x, radius)] });
        let mesh = Mesh::new(&Network {
            grid,
            sheets: vec![sheet.clone(), sheet],
            posts: posts.into(),
            links: Vec::new(),
            joins: Vec::new(),
            watched: 0,
            between: vec![Between { sheets: [0, 1], conductance: vec![1.0; 35] }],
            exposed: Vec::new(),
        });
        assert!(mesh.unknowns() < 70);
        let mut order = mesh.order_by_place();
        order.sort_unstable();
        assert!(order.into_iter().eq(0..mesh.unknowns() as u32));
    }
}
