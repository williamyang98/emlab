//! What kind of test a scenario is, for lists of them.

/// How long a scenario takes on a desktop computer, so that a quick check can leave out the slow ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    /// About a second or less.
    #[default]
    Quick,
    /// Up to about 20 seconds.
    Standard,
    /// Longer: fine meshes and large domains.
    Long,
}

impl Tier {
    pub const ALL: [Self; 3] = [Self::Quick, Self::Standard, Self::Long];

    pub fn name(self) -> &'static str {
        match self {
            Self::Quick => "quick",
            Self::Standard => "standard",
            Self::Long => "long",
        }
    }
}

/// Where the values come from that a scenario's main results are checked against. It says how much passing is worth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComparedWith {
    /// A formula from the literature.
    Formula,
    /// Another solver of ours, which can share a mistake.
    OtherSolver,
    /// The solver of someone else, which shares no code with ours.
    OtherProgram,
    /// A real board that someone measured.
    Measurement,
    /// The same solver on one thread.
    OneThread,
    /// Only a range that the results have to be in, such as fields that decay or a passive network.
    Limits,
}

impl ComparedWith {
    pub const ALL: [Self; 6] = [
        Self::Formula,
        Self::OtherSolver,
        Self::OtherProgram,
        Self::Measurement,
        Self::OneThread,
        Self::Limits,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Formula => "Formula",
            Self::OtherSolver => "Our other solver",
            Self::OtherProgram => "Another program",
            Self::Measurement => "Measurement",
            Self::OneThread => "One thread",
            Self::Limits => "Limits",
        }
    }
}
