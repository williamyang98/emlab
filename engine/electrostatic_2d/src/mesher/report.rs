use crate::scene::NetId;

/// Summary and diagnostic report produced by [`Mesher2d::mesh`](super::Mesher2d::mesh).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MeshReport2d {
    pub nx: usize,
    pub ny: usize,
    pub num_cells: usize,
    pub num_nodes: usize,
    pub min_dx: f64,
    pub max_dx: f64,
    pub min_dy: f64,
    pub max_dy: f64,
    pub max_aspect_ratio: f64,
    pub net_node_counts: Vec<(NetId, String, usize)>,
    pub warnings: Vec<String>,
}
