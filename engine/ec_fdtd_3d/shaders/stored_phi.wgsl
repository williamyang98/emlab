// The faces whose phi isn't that of a whole face without magnetic material (see current_factors.rs). This is added to
// the shaders that read it.
struct PhiMarks {
    bits: u32,  // One for each of 32 faces
    first: u32, // Where the phi of the first marked one is
}

@group(0) @binding(6) var<storage,read> phi_marks: array<PhiMarks>;
@group(0) @binding(7) var<storage,read> stored_phi: array<f32>;

// `whole` is for a face without a mark.
fn phi_of_face(i_idx: u32, whole: f32) -> f32 {
    let marks = phi_marks[i_idx >> 5u];
    let bit = 1u << (i_idx & 31u);
    if ((marks.bits & bit) == 0u) { return whole; }
    return stored_phi[marks.first + countOneBits(marks.bits & (bit - 1u))];
}
