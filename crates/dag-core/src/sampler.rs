//! NUTS sampling for the baseline programme model.

use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, DiagNutsSettings, HasDims, Settings,
    rand::{RngExt, SeedableRng, rngs::StdRng},
};
use std::collections::HashMap;

use crate::annotation::AnnotationTerm;
use crate::error::DagError;
use crate::model::BaselineModel;
use crate::params::BaselineParams;

/// Settings of [`BaselineModel::sample`].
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
}

impl Default for SampleSettings {
    fn default() -> Self {
        Self {
            draws: 500,
            warmup: 500,
            seed: 0,
            maxdepth: 8,
            target_accept: 0.8,
        }
    }
}

/// Output of [`BaselineModel::sample`], in the constrained space.
#[derive(Clone, Debug)]
pub struct BaselineSampleOutput {
    /// Post-warmup draws.
    pub draws: Vec<BaselineParams>,
    /// Per-draw programme concentrations `phi_k` (all equal to `phi` when the
    /// dispersion is scalar).
    pub phi_programme: Vec<Vec<f64>>,
    /// Per-draw divergence flag.
    pub diverging: Vec<bool>,
    /// Number of divergent transitions in the kept draws.
    pub divergences: usize,
    /// Step size at the end of sampling.
    pub step_size: f64,
}

struct Posterior<'a, A: AnnotationTerm> {
    model: &'a BaselineModel<A>,
}

impl<A: AnnotationTerm> HasDims for Posterior<'_, A> {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([("theta".to_string(), self.model.dim() as u64)])
    }
}

impl<A: AnnotationTerm> CpuLogpFunc for Posterior<'_, A> {
    type LogpError = DagError;
    type ExpandedVector = Vec<f64>;
    type FlowParameters = ();

    fn dim(&self) -> usize {
        self.model.dim()
    }

    fn expand_vector<R: nuts_rs::rand::Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        position: &[f64],
    ) -> Result<Self::ExpandedVector, nuts_rs::CpuMathError> {
        Ok(position.to_vec())
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, Self::LogpError> {
        match self.model.logp_and_grad(position) {
            Ok((lp, grad)) if lp.is_finite() && grad.iter().all(|g| g.is_finite()) => {
                gradient.copy_from_slice(&grad);
                Ok(lp)
            }
            Ok(_) => {
                gradient.fill(0.0);
                Ok(f64::NEG_INFINITY)
            }
            Err(e) => Err(e),
        }
    }
}

impl<A: AnnotationTerm> BaselineModel<A> {
    /// Run NUTS on the baseline posterior.
    pub fn sample(&self, settings: &SampleSettings) -> Result<BaselineSampleOutput, DagError> {
        if settings.draws == 0 {
            return Err(DagError::Sampler("draws must be positive".to_string()));
        }
        if !(settings.target_accept > 0.0 && settings.target_accept < 1.0) {
            return Err(DagError::Sampler(format!(
                "target_accept must lie in (0, 1), got {}",
                settings.target_accept
            )));
        }
        let dim = self.dim();
        let mut nuts_settings = DiagNutsSettings {
            num_tune: settings.warmup as u64,
            num_draws: settings.draws as u64,
            maxdepth: settings.maxdepth,
            seed: settings.seed,
            ..DiagNutsSettings::default()
        };
        nuts_settings.adapt_options.step_size_settings.target_accept = settings.target_accept;
        let math = CpuMath::new(Posterior { model: self });
        let mut rng = StdRng::seed_from_u64(settings.seed);
        let mut chain = nuts_settings
            .new_chain(0, math, &mut rng)
            .map_err(|e| DagError::Sampler(e.to_string()))?;

        // NUTS rejects an initial point with an exactly zero gradient
        // component, so start from the model's ripple initialisation and, if
        // that fails, widen a seeded jitter until it is accepted.
        let mut positioned = chain.set_position(&self.init()).is_ok();
        if !positioned {
            'outer: for _ in 0..3 {
                for scale in [1e-4, 1e-3, 1e-2, 5e-2] {
                    let init: Vec<f64> =
                        (0..dim).map(|_| rng.random_range(-scale..scale)).collect();
                    if chain.set_position(&init).is_ok() {
                        positioned = true;
                        break 'outer;
                    }
                }
            }
        }
        if !positioned {
            return Err(DagError::Sampler(
                "could not find a valid initial position".to_string(),
            ));
        }

        let mut draws = Vec::with_capacity(settings.draws);
        let mut phi_programme = Vec::with_capacity(settings.draws);
        let mut diverging = Vec::with_capacity(settings.draws);
        let mut divergences = 0;
        let mut step_size = f64::NAN;
        for _ in 0..settings.warmup + settings.draws {
            let (position, progress) =
                chain.draw().map_err(|e| DagError::Sampler(e.to_string()))?;
            step_size = progress.step_size;
            if progress.tuning {
                continue;
            }
            if progress.diverging {
                divergences += 1;
            }
            diverging.push(progress.diverging);
            let params = self
                .constrain(&position)
                .map_err(|e| DagError::Sampler(e.to_string()))?;
            if self.options().dispersion == crate::params::Dispersion::PerProgramme {
                let l = self.layout();
                let free = &position[l.phi_prog..l.phi_prog + self.phi_programme_dim()];
                let z = Self::expand_sum_zero(free, self.data().n_programmes());
                phi_programme.push(
                    z.iter()
                        .map(|zi| (position[l.log_phi] + zi).exp())
                        .collect(),
                );
            } else {
                phi_programme.push(vec![params.phi; self.data().n_programmes()]);
            }
            draws.push(params);
        }
        Ok(BaselineSampleOutput {
            draws,
            phi_programme,
            diverging,
            divergences,
            step_size,
        })
    }
}
