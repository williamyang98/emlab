use serde::{Deserialize, Serialize};

/// How the equations of a mesh are solved. It is the last step, and everything before and after it is the same: any scene
/// can be solved with each, and [`Solution25d::differences`](crate::Solution25d::differences) says how far apart they are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Method {
    /// A sparse Cholesky factorisation. It is exact, and then quick for other sources. Its time and memory grow faster than
    /// the board.
    Direct,
    /// Corrects a guess in steps, until it is within about 1e-8. It needs little memory, and uses several threads.
    Multigrid,
}

impl Method {
    pub const ALL: [Self; 2] = [Self::Direct, Self::Multigrid];

    pub fn label(self) -> &'static str {
        match self {
            Self::Direct => "Direct",
            Self::Multigrid => "Multigrid",
        }
    }
}

/// Which [`Method`] to use: always the same one, or by how large each of the two networks of a scene is.
///
/// @design(solver/electrothermal_25d#choosing-between-them)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MethodChoice {
    /// For both networks, whatever their size. `None` is automatic.
    pub always: Option<Method>,
    /// If it is automatic, a network with at least this many unknowns is solved by multigrid, and a smaller one directly.
    pub multigrid_from: usize,
}

impl Default for MethodChoice {
    /// Automatic. On one thread a factorisation takes about as long as multigrid at 100,000 unknowns. On several it takes twice
    /// as long, and it needs more memory the larger the network is.
    fn default() -> Self {
        Self { always: None, multigrid_from: 100_000 }
    }
}

impl From<Method> for MethodChoice {
    fn from(method: Method) -> Self {
        Self { always: Some(method), ..Self::default() }
    }
}

impl MethodChoice {
    /// What this leads to for a network of that many unknowns.
    pub fn of_network(self, unknowns: usize) -> SolvedBy {
        let by_size = if unknowns < self.multigrid_from { Method::Direct } else { Method::Multigrid };
        let multigrid_from = self.always.is_none().then_some(self.multigrid_from);
        SolvedBy { method: self.always.unwrap_or(by_size), unknowns, multigrid_from }
    }
}

/// How one of the two networks of a scene is solved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolvedBy {
    pub method: Method,
    /// How many voltages or temperatures are to be found.
    pub unknowns: usize,
    /// The [`MethodChoice::multigrid_from`] that decided it. `None` if the method was chosen.
    pub multigrid_from: Option<usize>,
}

impl SolvedBy {
    /// Why it is this method, such as `41,210 unknowns, fewer than 100,000`.
    pub fn reason(&self) -> String {
        let unknowns = with_commas(self.unknowns);
        match (self.multigrid_from.map(with_commas), self.method) {
            (None, _) => format!("{unknowns} unknowns, chosen by hand"),
            (Some(from), Method::Direct) => format!("{unknowns} unknowns, fewer than {from}"),
            (Some(from), Method::Multigrid) => format!("{unknowns} unknowns, at least {from}"),
        }
    }
}

/// How many voltages and temperatures are to be found in a mesh. A [`MethodChoice`] goes by them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Unknowns {
    /// `None` if no current flows.
    pub current: Option<usize>,
    /// `None` without cooling, or without a mesh for the heat.
    pub heat: Option<usize>,
}

fn with_commas(number: usize) -> String {
    let digits = number.to_string();
    let mut text = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_size_decides_unless_someone_chose() {
        let automatic = MethodChoice { multigrid_from: 5_000, ..MethodChoice::default() };
        let of = |choice: MethodChoice, unknowns: usize| {
            let by = choice.of_network(unknowns);
            (by.method, by.reason())
        };
        assert_eq!(of(automatic, 4_999), (Method::Direct, "4,999 unknowns, fewer than 5,000".into()));
        assert_eq!(of(automatic, 5_000), (Method::Multigrid, "5,000 unknowns, at least 5,000".into()));
        assert_eq!(of(Method::Direct.into(), 1_234_567), (Method::Direct, "1,234,567 unknowns, chosen by hand".into()));
        assert_eq!(of(Method::Multigrid.into(), 999).1, "999 unknowns, chosen by hand");
    }
}
