//! NUTS over the structural posterior.

mod common;

use lppr_core::SampleSettings;
use lppr_core::structural::{MapSettings, StructuralModel, StructuralParams};

fn marker_mask() -> Vec<bool> {
    // 2 programmes x 2 cell types: programme 0 -> type 0, programme 1 -> type 1.
    vec![true, false, false, true]
}

fn truth(data: &lppr_core::StructuralData) -> StructuralParams {
    let mut p = StructuralParams::zeros(data);
    p.mu0 = vec![0.4, -0.4];
    p.gamma[0] = 0.5;
    p.gamma[data.n_cell_type + 1] = -0.3;
    p.delta = vec![0.3, -0.2, -0.1, 0.4, 0.2, -0.3, -0.4, 0.1];
    p.log_tau_d = 0.3f64.ln();
    p.zeta = vec![0.2, -0.1];
    p.log_alpha0 = 30.0f64.ln();
    p
}

#[test]
fn nuts_returns_finite_draws_with_diagnostics() {
    let base = common::design(32, 2, 2, 2, 2, marker_mask());
    let truth = truth(&base);
    let model0 = StructuralModel::new(base.clone());
    let y = common::simulate_y(&model0, &truth, 21);
    let model = StructuralModel::new(common::with_y(&base, y));
    let init = model
        .map_fit(
            &StructuralParams::zeros(model.data()),
            &MapSettings {
                steps: 1500,
                ..MapSettings::default()
            },
        )
        .unwrap()
        .params;
    let settings = SampleSettings {
        draws: 200,
        warmup: 200,
        seed: 3,
        maxdepth: 8,
        target_accept: 0.9,
        init: Some(model.unconstrain(&init).unwrap()),
    };
    let out = model.sample(&settings).unwrap();
    assert_eq!(out.draws.len(), 200);
    for (i, d) in out.draws.iter().enumerate() {
        assert!(d.mu0.iter().all(|v| v.is_finite()), "draw {i}");
        assert!(d.delta.iter().all(|v| v.is_finite()), "draw {i}");
        assert!(d.zeta.iter().all(|v| v.is_finite()), "draw {i}");
        assert!(d.tau_d() > 0.0 && d.tau_d().is_finite(), "draw {i}");
        assert!(d.alpha0() > 0.0 && d.alpha0().is_finite(), "draw {i}");
        for (j, t) in (0..2).flat_map(|j| (0..2).map(move |t| (j, t))) {
            if !model.data().is_marker(j, t) {
                assert_eq!(d.gamma[j * 2 + t], 0.0, "draw {i} gamma[{j},{t}]");
            }
        }
    }
    assert!(out.step_size > 0.0 && out.step_size.is_finite());
    assert!(
        out.divergences * 10 <= out.draws.len(),
        "too many divergences: {} of {}",
        out.divergences,
        out.draws.len()
    );
    // The posterior mean of mu0 stays close to the planted value.
    let n = out.draws.len() as f64;
    for j in 0..2 {
        let mean = out.draws.iter().map(|d| d.mu0[j]).sum::<f64>() / n;
        assert!(
            (mean - truth.mu0[j]).abs() < 0.6,
            "mu0[{j}] posterior mean {mean} vs truth {}",
            truth.mu0[j]
        );
    }
}
