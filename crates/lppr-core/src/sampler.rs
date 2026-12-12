//! NUTS sampler plumbing around `nuts-rs`.
//!
//! Adapted from the LPPR proof of concept (`opentargets/LPPR`,
//! `crates/lppr-core/src/sampler.rs`).

use crate::error::LpprError;
use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, DiagNutsSettings, Settings,
    rand::{RngExt, SeedableRng, rngs::StdRng},
};

/// Settings for [`crate::structural::StructuralModel::sample`].
#[derive(Clone, Debug, PartialEq)]
pub struct SampleSettings {
    /// Number of post-warmup draws to keep.
    pub draws: usize,
    /// Number of warmup (tuning) draws.
    pub warmup: usize,
    /// RNG seed.
    pub seed: u64,
    /// Maximum NUTS tree depth.
    pub maxdepth: u64,
    /// Target acceptance rate of the step-size adaptation, in `(0, 1)`.
    pub target_accept: f64,
    /// Optional initial position in the unconstrained coordinates. When it is
    /// not a valid position the sampler falls back to the seeded jitter
    /// search.
    pub init: Option<Vec<f64>>,
}

impl Default for SampleSettings {
    fn default() -> Self {
        Self {
            draws: 1000,
            warmup: 1000,
            seed: 0,
            maxdepth: 10,
            target_accept: 0.8,
            init: None,
        }
    }
}

/// Output of a NUTS run.
#[derive(Clone, Debug)]
pub struct SampleOutput<Param> {
    /// Post-warmup draws in the constrained parameter space.
    pub draws: Vec<Param>,
    /// Per-draw divergence flag.
    pub diverging: Vec<bool>,
    /// Number of divergent transitions in the kept draws.
    pub divergences: usize,
    /// Step size at the end of sampling.
    pub step_size: f64,
}

/// Raw NUTS output in unconstrained coordinates.
pub(crate) struct RawSampleOutput {
    pub positions: Vec<Vec<f64>>,
    pub diverging: Vec<bool>,
    pub divergences: usize,
    pub step_size: f64,
}

/// Run NUTS on an unnormalised log density with gradient.
///
/// The initial position is a small seeded jitter: nuts-rs rejects positions
/// with an exactly zero gradient component (e.g. a prior mean at zero), so
/// the jitter scale widens on retry and the whole procedure is reproducible
/// from `settings.seed`.
pub(crate) fn run_nuts<M>(
    math: M,
    dim: usize,
    settings: &SampleSettings,
) -> Result<RawSampleOutput, LpprError>
where
    M: CpuLogpFunc,
{
    if settings.draws == 0 {
        return Err(LpprError::Value("draws must be positive".to_string()));
    }
    if !(settings.target_accept > 0.0 && settings.target_accept < 1.0) {
        return Err(LpprError::Value(format!(
            "target_accept must lie in (0, 1), got {}",
            settings.target_accept
        )));
    }
    let mut nuts_settings = DiagNutsSettings {
        num_tune: settings.warmup as u64,
        num_draws: settings.draws as u64,
        maxdepth: settings.maxdepth,
        seed: settings.seed,
        ..DiagNutsSettings::default()
    };
    nuts_settings.adapt_options.step_size_settings.target_accept = settings.target_accept;
    let math = CpuMath::new(math);
    let mut rng = StdRng::seed_from_u64(settings.seed);
    let mut chain = nuts_settings
        .new_chain(0, math, &mut rng)
        .map_err(|e| LpprError::Sampler(e.to_string()))?;
    let mut positioned = false;
    if let Some(init) = &settings.init {
        if init.len() != dim {
            return Err(LpprError::ParamDim {
                expected: dim,
                got: init.len(),
            });
        }
        if chain.set_position(init).is_ok() {
            positioned = true;
        }
    }
    if !positioned {
        'outer: for _ in 0..3 {
            for scale in [1e-4, 1e-3, 1e-2, 5e-2] {
                let init: Vec<f64> = (0..dim).map(|_| rng.random_range(-scale..scale)).collect();
                if chain.set_position(&init).is_ok() {
                    positioned = true;
                    break 'outer;
                }
            }
        }
    }
    if !positioned {
        return Err(LpprError::Sampler(
            "could not find a valid initial position".to_string(),
        ));
    }

    let mut positions = Vec::with_capacity(settings.draws);
    let mut diverging = Vec::with_capacity(settings.draws);
    let mut divergences = 0;
    let mut step_size = f64::NAN;
    for _ in 0..settings.warmup + settings.draws {
        let (position, progress) = chain
            .draw()
            .map_err(|e| LpprError::Sampler(e.to_string()))?;
        step_size = progress.step_size;
        if progress.tuning {
            continue;
        }
        if progress.diverging {
            divergences += 1;
        }
        diverging.push(progress.diverging);
        positions.push(position.to_vec());
    }
    Ok(RawSampleOutput {
        positions,
        diverging,
        divergences,
        step_size,
    })
}
