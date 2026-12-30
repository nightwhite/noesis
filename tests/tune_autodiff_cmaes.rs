use std::fs;

use noesis::base85;
use noesis::jit::{JitArg, JitModule};
use noesis::nir::{decode_noeb_v2, lower_n1_module, lower_n2_module, NirInterp};
use noesis::sys::{parse_sys_noe, verify_sys_module};
use noesis::tune::{
    dequantize_q8_cell, emit_tuned_n1_noe, emit_tuned_noeb_v2, flatten_value,
    jacobi_eigen_symmetric, quantize_q8_cell, quantize_q8_signed, reflex_cell_from_signed,
    ste_fake_quantize_slice, ste_quantize_scalar, tune_autodiff, tune_autodiff_loss, tune_module,
    tune_module_objective, AutoDiffConfig, CmaEsConfig, CmaEsOptimizer, Dataset, Dual64,
    NirDualEval, ParamConfig, ParamSpec, Q4ReflexCell, QuantMode, TuneConfig, TuneMethod,
    TuneStrategy,
};
use noesis::{parse_noe, NoesisVm, ReflexCell};

fn central_fd<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    (f(x + h) - f(x - h)) / (2.0 * h)
}

// ============================================================================
// 1. Dual64 Exact Analytical Derivatives vs Central Finite Differences
// ============================================================================

#[test]
fn dual64_exact_derivatives_vs_central_finite_differences() {
    let h = 1e-6;
    let x0 = 0.73;
    let y0 = -1.27;
    let z0 = 0.41;

    // Helper: check partial wrt x and partial wrt y for binary op
    let check_unary = |name: &str, f_dual: fn(Dual64) -> Dual64, f_val: fn(f64) -> f64, x: f64| {
        let d = f_dual(Dual64::variable(x));
        let fd = central_fd(f_val, x, h);
        let val_err = (d.val - f_val(x)).abs();
        let dot_err = (d.dot - fd).abs();
        assert!(
            val_err < 1e-12,
            "{name} primal mismatch at x={x}: dual={}, ref={}",
            d.val,
            f_val(x)
        );
        assert!(
            dot_err < 1e-7,
            "{name} derivative mismatch at x={x}: dual={}, fd={fd} (err={dot_err})",
            d.dot
        );
    };

    check_unary("neg", Dual64::neg, |x| -x, x0);
    check_unary("abs_pos", Dual64::abs, f64::abs, 1.35);
    check_unary("abs_neg", Dual64::abs, f64::abs, -1.35);
    check_unary("sqrt", Dual64::sqrt, f64::sqrt, 2.25);
    check_unary("sin", Dual64::sin, f64::sin, x0);
    check_unary("cos", Dual64::cos, f64::cos, x0);
    check_unary("tanh", Dual64::tanh, f64::tanh, x0);
    check_unary("exp", Dual64::exp, f64::exp, x0);
    check_unary(
        "exp_total",
        Dual64::exp_total,
        |x| x.clamp(-80.0, 80.0).exp(),
        x0,
    );

    // Binary ops wrt both lhs and rhs
    let check_binary = |name: &str,
                        f_dual: fn(Dual64, Dual64) -> Dual64,
                        f_val: fn(f64, f64) -> f64,
                        a: f64,
                        b: f64| {
        let da = f_dual(Dual64::variable(a), Dual64::constant(b));
        let fda = central_fd(|t| f_val(t, b), a, h);
        assert!(
            (da.dot - fda).abs() < 1e-7,
            "{name} d/da mismatch: dual={}, fd={fda}",
            da.dot
        );

        let db = f_dual(Dual64::constant(a), Dual64::variable(b));
        let fdb = central_fd(|t| f_val(a, t), b, h);
        assert!(
            (db.dot - fdb).abs() < 1e-7,
            "{name} d/db mismatch: dual={}, fd={fdb}",
            db.dot
        );
    };

    check_binary("add", Dual64::add, |a, b| a + b, x0, y0);
    check_binary("sub", Dual64::sub, |a, b| a - b, x0, y0);
    check_binary("mul", Dual64::mul, |a, b| a * b, x0, y0);
    check_binary("div", Dual64::div, |a, b| a / b, x0, y0);
    check_binary("min_left", Dual64::min, f64::min, -0.8, 0.5);
    check_binary("min_right", Dual64::min, f64::min, 0.9, 0.5);
    check_binary("max_left", Dual64::max, f64::max, 0.9, 0.5);
    check_binary("max_right", Dual64::max, f64::max, -0.8, 0.5);
    check_binary("pow", Dual64::pow, f64::powf, 1.85, 2.3);
    check_binary("atan2_q1", Dual64::atan2, f64::atan2, 0.6, 0.8);
    check_binary("atan2_q2", Dual64::atan2, f64::atan2, 0.6, -0.8);
    check_binary("atan2_q3", Dual64::atan2, f64::atan2, -0.6, -0.8);
    check_binary("atan2_q4", Dual64::atan2, f64::atan2, -0.6, 0.8);
    check_binary("rem", Dual64::rem, |a, b| a % b, 5.4, 2.3);
    check_binary(
        "euclid_mod",
        Dual64::euclid_mod,
        |a, b| a.rem_euclid(b.abs()),
        -1.7,
        3.1,
    );

    // FMA wrt all 3 arguments
    let fma_a = Dual64::variable(x0).fma(Dual64::constant(y0), Dual64::constant(z0));
    let fma_b = Dual64::constant(x0).fma(Dual64::variable(y0), Dual64::constant(z0));
    let fma_c = Dual64::constant(x0).fma(Dual64::constant(y0), Dual64::variable(z0));
    assert!((fma_a.dot - central_fd(|t| t.mul_add(y0, z0), x0, h)).abs() < 1e-7);
    assert!((fma_b.dot - central_fd(|t| x0.mul_add(t, z0), y0, h)).abs() < 1e-7);
    assert!((fma_c.dot - central_fd(|t| x0.mul_add(y0, t), z0, h)).abs() < 1e-7);

    // Clamp inside, below lo, above hi, and wrt lo/hi bounds
    let cl_in = Dual64::variable(0.3).clamp(Dual64::constant(-1.0), Dual64::constant(1.0));
    assert!((cl_in.val - 0.3).abs() < 1e-12 && (cl_in.dot - 1.0).abs() < 1e-12);
    let cl_lo = Dual64::variable(-2.0).clamp(Dual64::constant(-1.0), Dual64::constant(1.0));
    assert!((cl_lo.val - (-1.0)).abs() < 1e-12 && cl_lo.dot.abs() < 1e-12);
    let cl_lo_bound = Dual64::constant(-2.0).clamp(Dual64::variable(-1.0), Dual64::constant(1.0));
    assert!((cl_lo_bound.dot - 1.0).abs() < 1e-12);
    let cl_hi_bound = Dual64::constant(2.5).clamp(Dual64::constant(-1.0), Dual64::variable(1.0));
    assert!((cl_hi_bound.dot - 1.0).abs() < 1e-12);

    // Select
    let s_t = Dual64::sel(true, Dual64::new(3.0, 2.5), Dual64::new(-1.0, 9.0));
    let s_f = Dual64::sel(false, Dual64::new(3.0, 2.5), Dual64::new(-1.0, 9.0));
    assert_eq!(s_t, Dual64::new(3.0, 2.5));
    assert_eq!(s_f, Dual64::new(-1.0, 9.0));

    // Composite expression chain rule
    let comp_dual = |t: f64| {
        let d = Dual64::variable(t);
        let a = d.sin().fma(d.cos(), d.tanh());
        let b = (d * 0.5 + 1.2).sqrt();
        (a / b)
            .exp()
            .clamp(Dual64::constant(-5.0), Dual64::constant(10.0))
    };
    let comp_f64 = |t: f64| {
        let a = t.sin().mul_add(t.cos(), t.tanh());
        let b = (t * 0.5 + 1.2).sqrt();
        (a / b).exp().clamp(-5.0, 10.0)
    };
    let res = comp_dual(0.62);
    let fd = central_fd(comp_f64, 0.62, h);
    assert!(
        (res.dot - fd).abs() < 1e-7,
        "composite chain rule mismatch: dual={}, fd={fd}",
        res.dot
    );
}

#[test]
fn dual64_finite_guards_prevent_nan_and_inf_gradients() {
    let cases = [
        Dual64::variable(1.0).div(Dual64::constant(0.0)),
        Dual64::variable(0.0).sqrt(),
        Dual64::variable(-4.0).sqrt(),
        Dual64::variable(900.0).exp(),
        Dual64::variable(200.0).exp_total(),
        Dual64::variable(-200.0).exp_total(),
        Dual64::variable(-2.5).pow(Dual64::constant(0.5)),
        Dual64::variable(0.0).atan2(Dual64::constant(0.0)),
        Dual64::new(f64::NAN, f64::INFINITY),
        Dual64::new(f64::NEG_INFINITY, f64::NAN),
    ];
    for (idx, d) in cases.iter().enumerate() {
        assert!(
            d.val.is_finite() && d.dot.is_finite(),
            "case #{idx} produced non-finite Dual64: {d:?}"
        );
    }
}

// ============================================================================
// 2. NirDualEval Gradient Parity on dex_pen_spin.noe & Smooth !N1 / !N2 Kernels
// ============================================================================

#[test]
fn nir_dual_eval_gradient_parity_on_dex_pen_spin_and_smooth_n1() {
    // Part A: Exact gradient parity on `examples/dex_pen_spin.noe` (@Q8 weights + scalar constants)
    let src = fs::read_to_string("examples/dex_pen_spin.noe")
        .expect("examples/dex_pen_spin.noe must exist");
    let n1_mod = parse_noe(&src).expect("dex_pen_spin.noe must parse");
    let nir = lower_n1_module(&n1_mod).expect("dex_pen_spin must lower to NIR");

    let spec = ParamSpec::extract(&nir, &ParamConfig::default()).expect("extract ParamSpec");
    assert_eq!(spec.cell_param_count(), 8 * 22);
    assert!(
        spec.const_param_count() >= 3,
        "expected >= 3 scalar constants in dex_pen_spin, got {}",
        spec.const_param_count()
    );

    let eye = vec![0.01, -0.02, 0.12, 0.72, 0.68, 0.05];
    let interp = NirInterp::default();
    let ref_out = interp.eval_reflex(&nir, &eye).expect("NirInterp eval");
    let eval = NirDualEval::default();
    let primal_out = eval
        .eval_primal(&nir, &spec, &spec.initial_values, &eye)
        .expect("NirDualEval primal");

    let ref_flat = flatten_value(&ref_out);
    let primal_flat = flatten_value(&primal_out);
    assert_eq!(ref_flat.len(), 48 * 22);
    for (a, b) in ref_flat.iter().zip(primal_flat.iter()) {
        assert!((a - b).abs() < 1e-12, "primal mismatch: {a} vs {b}");
    }

    // Build a perturbed target and verify MSE gradient wrt EVERY parameter (all 176 @Q8 weights + constants)
    let target: Vec<f64> = ref_flat
        .iter()
        .enumerate()
        .map(|(i, &v)| v + 0.05 * ((i as f64) * 0.13).sin())
        .collect();
    let dataset = Dataset::new(vec![(eye.clone(), target)]);
    let (mse, grad) = eval
        .eval_mse_and_grad(&nir, &spec, &spec.initial_values, &dataset)
        .expect("eval_mse_and_grad");
    assert!(mse > 0.0);

    // Check every single parameter (176 @Q8 weights + scalar constants) against central FD!
    let h = 1e-6;
    let mut max_err = 0.0_f64;
    let mut theta = spec.initial_values.clone();
    for j in 0..spec.len() {
        let orig = theta[j];
        theta[j] = orig + h;
        let (lp, _) = eval
            .eval_mse_and_grad(&nir, &spec, &theta, &dataset)
            .unwrap();
        theta[j] = orig - h;
        let (lm, _) = eval
            .eval_mse_and_grad(&nir, &spec, &theta, &dataset)
            .unwrap();
        theta[j] = orig;
        let fd = (lp - lm) / (2.0 * h);
        let err = (grad[j] - fd).abs();
        max_err = max_err.max(err);
    }
    assert!(
        max_err < 1e-6,
        "dex_pen_spin.noe gradient mismatch vs central FD: max_err={max_err}"
    );

    // Also verify single-direction Dual64 sweep matches simultaneous Jacobian exactly
    for &check_idx in &[0usize, 17, 99, 175, spec.len() - 1] {
        let dv = eval
            .eval_directional(&nir, &spec, &spec.initial_values, check_idx, &eye)
            .expect("eval_directional");
        let (_, jac) = eval
            .eval_jacobian(&nir, &spec, &spec.initial_values, &eye)
            .expect("eval_jacobian");
        let tang = dv.flatten_tangent();
        for d in 0..tang.len() {
            assert!(
                (tang[d] - jac[d][check_idx]).abs() < 1e-12,
                "single Dual64 vs multi-tangent mismatch at param={check_idx}, out={d}"
            );
        }
    }

    // Part B: Smooth !N1 capsule with CellMatVec + scalar constants having non-zero gradients
    let cell = quantize_q8_cell(0, 2, 3, &[0.45, -0.32, 0.71, -0.55, 0.62, 0.18]).unwrap();
    let payload = base85::encode(&cell.weights);
    let smooth_src = format!(
        "!N1 2\n\
         ~0:2x3:{}:{}|{payload}\n\
         = V 3 S * 1.35 r0 C * -0.85 r1 + * 0.42 r0 0.25\n\
         @ + T W ~0 r2 * 0.31 A r1 r0\n",
        cell.scale, cell.bias
    );
    let smooth_nir = lower_n1_module(&parse_noe(&smooth_src).unwrap()).unwrap();
    let smooth_spec = ParamSpec::extract(&smooth_nir, &ParamConfig::default()).unwrap();
    assert_eq!(smooth_spec.cell_param_count(), 6);
    assert_eq!(smooth_spec.const_param_count(), 5);

    let smooth_ds = Dataset::new(vec![
        (vec![0.4, -0.7], vec![0.25, -0.15]),
        (vec![-0.5, 0.8], vec![-0.3, 0.42]),
    ]);
    let (_, smooth_grad) = eval
        .eval_mse_and_grad(
            &smooth_nir,
            &smooth_spec,
            &smooth_spec.initial_values,
            &smooth_ds,
        )
        .unwrap();
    let mut theta2 = smooth_spec.initial_values.clone();
    let mut non_zero_const_grads = 0usize;
    for j in 0..smooth_spec.len() {
        let orig = theta2[j];
        theta2[j] = orig + h;
        let (lp, _) = eval
            .eval_mse_and_grad(&smooth_nir, &smooth_spec, &theta2, &smooth_ds)
            .unwrap();
        theta2[j] = orig - h;
        let (lm, _) = eval
            .eval_mse_and_grad(&smooth_nir, &smooth_spec, &theta2, &smooth_ds)
            .unwrap();
        theta2[j] = orig;
        let fd = (lp - lm) / (2.0 * h);
        assert!(
            (smooth_grad[j] - fd).abs() < 1e-6,
            "smooth !N1 param #{j} grad={} vs fd={fd}",
            smooth_grad[j]
        );
        if j >= smooth_spec.cell_param_count() && smooth_grad[j].abs() > 1e-4 {
            non_zero_const_grads += 1;
        }
    }
    assert_eq!(
        non_zero_const_grads, 5,
        "all 5 scalar constants must have non-trivial exact gradients"
    );
}

#[test]
fn nir_dual_eval_gradient_parity_on_smooth_n2_fma_kernel() {
    let cell = quantize_q8_cell(0, 1, 2, &[0.65, -0.42]).unwrap();
    let payload = base85::encode(&cell.weights);
    let src = format!(
        "!N2\n\
         ~0:1x2:{}:{}|{payload}\n\
         fn poly_control %0:f64 %1:f64 -> f64\n\
           %2:f64 = mul %0 %0\n\
           %3:f64 = fma %2 0.75 %1\n\
           %4:f64 = sin %3\n\
           %5:f64 = fma %4 1.25 -0.35\n\
           %6:f32 = q8_ld ~0 0 0\n\
           %7:f64 = cast f64 %6\n\
           %8:f64 = fma %7 %0 %5\n\
           %9:f64 = clamp %8 -2.5 2.5\n\
           ret %9\n\
         end\n",
        cell.scale, cell.bias
    );

    let sys_mod = parse_sys_noe(&src).expect("!N2 kernel must parse");
    verify_sys_module(&sys_mod).expect("!N2 kernel must pass formal verifier");
    let nir = lower_n2_module(&sys_mod).expect("!N2 must lower to NIR");

    let spec = ParamSpec::extract(&nir, &ParamConfig::default()).expect("extract ParamSpec");
    assert_eq!(spec.cell_param_count(), 2);
    assert_eq!(spec.const_param_count(), 3); // 0.75, 1.25, -0.35 (clamp bounds -2.5/2.5 fixed by default)

    // Verify primal parity against native Tier-1 x86_64 JIT!
    let jit = JitModule::compile(&nir).expect("JIT compile must succeed");
    let eval = NirDualEval::default();
    let inputs = vec![0.45, -0.3];
    let jit_val = jit
        .call_f64("poly_control", &[JitArg::F64(0.45), JitArg::F64(-0.3)])
        .expect("JIT call");
    let ad_val = eval
        .eval_primal(&nir, &spec, &spec.initial_values, &inputs)
        .unwrap()
        .as_scalar()
        .unwrap();
    assert!(
        (jit_val - ad_val).abs() < 1e-6,
        "NirDualEval ({ad_val}) must match native JIT ({jit_val})"
    );

    // Verify exact analytical gradient vs central finite differences (< 1e-6)
    let ds = Dataset::new(vec![
        (vec![0.45, -0.3], vec![0.8]),
        (vec![-0.6, 0.5], vec![-0.25]),
    ]);
    let (_, grad) = eval
        .eval_mse_and_grad(&nir, &spec, &spec.initial_values, &ds)
        .unwrap();
    let h = 1e-6;
    let mut theta = spec.initial_values.clone();
    for j in 0..spec.len() {
        let orig = theta[j];
        theta[j] = orig + h;
        let (lp, _) = eval.eval_mse_and_grad(&nir, &spec, &theta, &ds).unwrap();
        theta[j] = orig - h;
        let (lm, _) = eval.eval_mse_and_grad(&nir, &spec, &theta, &ds).unwrap();
        theta[j] = orig;
        let fd = (lp - lm) / (2.0 * h);
        assert!(
            (grad[j] - fd).abs() < 1e-6,
            "!N2 FMA kernel param #{j} grad={} vs fd={fd}",
            grad[j]
        );
    }
}

// ============================================================================
// 3. Pure-Rust CMA-ES: Jacobi Eigen, Determinism, Benchmarks & Discontinuous Obj
// ============================================================================

#[test]
fn cmaes_jacobi_eigendecomposition_orthogonality_and_reconstruction() {
    let n = 10usize;
    // Construct deterministic correlated SPD matrix A = M^T M + 0.1 I
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = (((i * 13 + j * 7 + 3) as f64) * 0.37).sin();
        }
    }
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += m[k * n + i] * m[k * n + j];
            }
            if i == j {
                s += 0.1;
            }
            a[i * n + j] = s;
        }
    }

    let (eigs, b) = jacobi_eigen_symmetric(&a, n);
    assert_eq!(eigs.len(), n);
    for &lam in &eigs {
        assert!(lam > 0.05, "SPD eigenvalue must be positive, got {lam}");
    }

    // Verify B^T B == I
    let mut max_orth_err = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let mut dot = 0.0;
            for k in 0..n {
                dot += b[k * n + i] * b[k * n + j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            max_orth_err = max_orth_err.max((dot - target).abs());
        }
    }
    assert!(
        max_orth_err < 1e-11,
        "eigenvectors not orthonormal: max_orth_err={max_orth_err}"
    );

    // Verify B diag(eigs) B^T == A
    let mut max_rec_err = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let mut val = 0.0;
            for k in 0..n {
                val += b[i * n + k] * eigs[k] * b[j * n + k];
            }
            max_rec_err = max_rec_err.max((val - a[i * n + j]).abs());
        }
    }
    assert!(
        max_rec_err < 1e-11,
        "eigen reconstruction mismatch: max_rec_err={max_rec_err}"
    );
}

#[test]
fn cmaes_deterministic_reproducibility_splitmix64() {
    let cfg = CmaEsConfig {
        sigma: 1.2,
        max_evals: 400,
        seed: 0xDEAD_BEEF_2026,
        ..CmaEsConfig::default()
    };
    let sphere = |x: &[f64]| x.iter().map(|v| (v - 0.7).powi(2)).sum::<f64>();

    let mut opt1 = CmaEsOptimizer::new(vec![2.5; 5], cfg.clone()).unwrap();
    let r1 = opt1.minimize(sphere);

    let mut opt2 = CmaEsOptimizer::new(vec![2.5; 5], cfg.clone()).unwrap();
    let r2 = opt2.minimize(sphere);

    assert_eq!(r1.best_params, r2.best_params);
    assert_eq!(r1.best_fitness.to_bits(), r2.best_fitness.to_bits());
    assert_eq!(r1.final_sigma.to_bits(), r2.final_sigma.to_bits());
    assert_eq!(r1.evals, r2.evals);

    // Different seed must produce a distinct search trajectory
    let mut cfg3 = cfg;
    cfg3.seed = 0x1234_5678_9ABC;
    let mut opt3 = CmaEsOptimizer::new(vec![2.5; 5], cfg3).unwrap();
    let r3 = opt3.minimize(sphere);
    assert_ne!(r1.best_params, r3.best_params);
}

#[test]
fn cmaes_converges_on_sphere_and_rosenbrock() {
    // 8D Sphere
    let sphere_cfg = CmaEsConfig {
        sigma: 2.0,
        max_evals: 3_000,
        max_generations: 500,
        target_fitness: 1e-10,
        seed: 42,
        ..CmaEsConfig::default()
    };
    let mut sphere_opt = CmaEsOptimizer::new(vec![3.0; 8], sphere_cfg).unwrap();
    let sphere_res = sphere_opt.minimize(|x| x.iter().map(|v| v * v).sum());
    assert!(
        sphere_res.best_fitness < 1e-8,
        "8D Sphere did not converge: best={}",
        sphere_res.best_fitness
    );

    // 5D Non-Separable Rosenbrock (exercises full covariance adaptation!)
    let rosen_cfg = CmaEsConfig {
        sigma: 0.8,
        max_evals: 6_000,
        max_generations: 800,
        target_fitness: 1e-6,
        seed: 1337,
        ..CmaEsConfig::default()
    };
    let mut rosen_opt = CmaEsOptimizer::new(vec![-1.2, 1.0, -1.2, 1.0, -1.2], rosen_cfg).unwrap();
    let rosen_res = rosen_opt.minimize(|x| {
        x.windows(2)
            .map(|w| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2))
            .sum()
    });
    assert!(
        rosen_res.best_fitness < 1e-4,
        "5D Rosenbrock did not converge: best={}, params={:?}",
        rosen_res.best_fitness,
        rosen_res.best_params
    );
}

#[test]
fn cmaes_converges_on_rastrigin_multimodal() {
    // 4D Rastrigin with larger population for global basin escape
    let cfg = CmaEsConfig {
        sigma: 2.2,
        population_size: Some(48),
        max_evals: 8_000,
        max_generations: 250,
        target_fitness: 1e-4,
        seed: 202605,
        ..CmaEsConfig::default()
    };
    let mut opt = CmaEsOptimizer::new(vec![2.1, -1.9, 1.7, -2.2], cfg).unwrap();
    let res = opt.minimize(|x| {
        let n = x.len() as f64;
        10.0 * n
            + x.iter()
                .map(|&xi| xi * xi - 10.0 * (std::f64::consts::TAU * xi).cos())
                .sum::<f64>()
    });
    assert!(
        res.best_fitness < 1e-3,
        "4D Rastrigin did not reach global basin: best={}, params={:?}",
        res.best_fitness,
        res.best_params
    );
}

#[test]
fn cmaes_converges_on_discontinuous_step_threshold_simulator() {
    // Non-differentiable bang-bang discrete threshold controller:
    // At every step, action is piecewise constant {-1, 0, +1} -> gradient is 0 everywhere!
    let rollout_loss = |params: &[f64]| -> f64 {
        let k_pos = params[0];
        let k_vel = params[1];
        let deadband = params[2].abs();
        let mut total_cost = 0.0;
        for &(x0, v0) in &[(-1.2, 0.0), (1.0, 0.4), (-0.7, -0.5), (0.8, -0.6)] {
            let mut x = x0;
            let mut v = v0;
            for _ in 0..40 {
                let score = -(k_pos * x + k_vel * v);
                // Hard discontinuous 3-level bang-bang thruster!
                let u = if score > deadband {
                    1.0
                } else if score < -deadband {
                    -1.0
                } else {
                    0.0
                };
                v += 0.1 * (u - 0.15 * v);
                x += 0.1 * v;
                // Discrete step penalty + target capture bonus
                let step_pen = if x.abs() > 0.25 {
                    2.0
                } else if x.abs() > 0.08 {
                    0.5
                } else {
                    0.0
                };
                total_cost += step_pen + 0.05 * u.abs();
            }
            if x.abs() > 0.15 || v.abs() > 0.3 {
                total_cost += 15.0; // Discontinuous failure cliff
            }
        }
        total_cost
    };

    let init = vec![0.05, -0.5, 2.0]; // Bad initial thresholds (never stabilizes!)
    let init_loss = rollout_loss(&init);
    let cfg = CmaEsConfig {
        sigma: 1.0,
        max_evals: 1_500,
        max_generations: 200,
        seed: 777,
        ..CmaEsConfig::default()
    };
    let mut opt = CmaEsOptimizer::new(init, cfg).unwrap();
    let res = opt.minimize(rollout_loss);
    // Physically unavoidable transit time from |x0| in [0.7, 1.2] with |u|<=1 sets floor ~105
    assert!(
        res.best_fitness < 125.0 && res.best_fitness < init_loss * 0.35,
        "CMA-ES must dramatically improve discontinuous simulator: init={init_loss}, best={}",
        res.best_fitness
    );
}

// ============================================================================
// 4. @Q8 & @Q4 Quantization Accuracy, Compactness & Straight-Through Estimator
// ============================================================================

#[test]
fn q8_and_q4_quantization_roundtrip_accuracy_and_2x_compactness() {
    let src = fs::read_to_string("examples/dex_pen_spin.noe").unwrap();
    let n1_mod = parse_noe(&src).unwrap();
    let orig_cell = n1_mod.cell(0).unwrap();
    let orig_f64 = dequantize_q8_cell(orig_cell);
    let w_min = orig_f64.iter().copied().fold(f64::INFINITY, f64::min);
    let w_max = orig_f64.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = w_max - w_min;

    // 1. Optimal affine @Q8 roundtrip error <= span / 510
    let q8_cell = quantize_q8_cell(0, orig_cell.rows, orig_cell.cols, &orig_f64).unwrap();
    let q8_back = dequantize_q8_cell(&q8_cell);
    let q8_max_err = orig_f64
        .iter()
        .zip(q8_back.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        q8_max_err <= span / 510.0 + 1e-12,
        "@Q8 max error {q8_max_err} exceeded theoretical bound {}",
        span / 510.0
    );

    // 2. Signed i8 view roundtrips bit-exact with ReflexCell
    let (i8_w, s_scale, s_bias) = quantize_q8_signed(&orig_f64);
    let from_signed =
        reflex_cell_from_signed(0, orig_cell.rows, orig_cell.cols, &i8_w, s_scale, s_bias).unwrap();
    let signed_back = dequantize_q8_cell(&from_signed);
    for (a, b) in q8_back.iter().zip(signed_back.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // 3. @Q4 nibble-packed cell: exact 2x smaller than @Q8 + accuracy <= span / 30
    let q4_cell = Q4ReflexCell::from_q8(orig_cell);
    assert_eq!(q4_cell.expected_len(), 176);
    assert_eq!(q4_cell.packed_byte_len(), 88);
    assert_eq!(
        q4_cell.packed_byte_len() * 2,
        q8_cell.weights.len(),
        "@Q4 packed payload must be exactly 2x smaller than @Q8"
    );

    let q4_f64 = q4_cell.to_f64();
    let q4_max_err = orig_f64
        .iter()
        .zip(q4_f64.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        q4_max_err <= span / 30.0 + 1e-12,
        "@Q4 max error {q4_max_err} exceeded theoretical bound {}",
        span / 30.0
    );

    // 4. @Q4 Base85 roundtrip & lossless embedding into runtime ReflexCell
    let b85 = q4_cell.encode_base85();
    let q8_b85 = base85::encode(&q8_cell.weights);
    assert_eq!(
        b85.len() * 2,
        q8_b85.len(),
        "@Q4 Base85 encoding ({} chars) must be 2x smaller than @Q8 ({} chars)",
        b85.len(),
        q8_b85.len()
    );
    let decoded_q4 = Q4ReflexCell::decode_base85(
        q4_cell.id,
        q4_cell.rows,
        q4_cell.cols,
        q4_cell.scale,
        q4_cell.bias,
        &b85,
    )
    .unwrap();
    assert_eq!(q4_cell, decoded_q4);

    let unpacked_rt = q4_cell.to_q8_cell();
    assert_eq!(dequantize_q8_cell(&unpacked_rt), q4_f64);
    for r in 0..usize::from(q4_cell.rows) {
        assert_eq!(q4_cell.decode_row(r), unpacked_rt.decode_row(r));
    }
    let test_x: Vec<f64> = (0..22).map(|i| (i as f64) * 0.05 - 0.5).collect();
    assert_eq!(q4_cell.mat_vec(&test_x), unpacked_rt.mat_vec(&test_x));
}

#[test]
fn straight_through_estimator_qat_and_q4_tuning() {
    // 1. Unit test STE primal snapping + straight-through tangent + out-of-range clipping
    let in_range = ste_quantize_scalar(Dual64::new(0.37, 1.0), 0.1, -5.0, 15);
    assert!((in_range.val - 0.4).abs() < 1e-12);
    assert!((in_range.dot - 1.0).abs() < 1e-12);

    let clipped = ste_quantize_scalar(Dual64::new(5.0, 1.0), 0.1, -5.0, 15);
    assert!((clipped.val - 1.0).abs() < 1e-12);
    assert_eq!(clipped.dot, 0.0, "STE must clip tangent outside grid range");

    let slice_in = vec![
        Dual64::new(-1.0, 0.5),
        Dual64::new(0.12, 1.0),
        Dual64::new(1.0, -0.5),
    ];
    let slice_out = ste_fake_quantize_slice(&slice_in, 15);
    assert_eq!(slice_out.len(), 3);
    assert!((slice_out[1].dot - 1.0).abs() < 1e-12);

    // 2. End-to-end QuantMode::SteQ4 QAT tuning of a !N1 skeleton
    let zero_payload = base85::encode(&[0u8; 6]);
    let src = format!(
        "!N1 2\n\
         ~0:2x3:0.01:0|{zero_payload}\n\
         = V 3 r0 r1 1\n\
         @ W ~0 r2\n"
    );
    let nir = lower_n1_module(&parse_noe(&src).unwrap()).unwrap();

    let mut samples = Vec::new();
    for i in -3..=3 {
        for j in -3..=3 {
            let x0 = (i as f64) * 0.3;
            let x1 = (j as f64) * 0.3;
            let y0 = 0.8 * x0 - 0.4 * x1 + 0.2;
            let y1 = -0.5 * x0 + 0.9 * x1 - 0.1;
            samples.push((vec![x0, x1], vec![y0, y1]));
        }
    }
    let dataset = Dataset::new(samples);

    let cfg = AutoDiffConfig {
        max_steps: 200,
        learning_rate: 0.08,
        param_config: ParamConfig {
            tune_cells: true,
            tune_constants: false,
            quant_mode: QuantMode::SteQ4,
            ..ParamConfig::default()
        },
        ..AutoDiffConfig::default()
    };
    let res = tune_autodiff(&nir, &dataset, &cfg).expect("SteQ4 tuning must succeed");
    assert!(
        res.final_loss < 0.01,
        "SteQ4 QAT must achieve low quantized MSE, got {} (init={})",
        res.final_loss,
        res.initial_loss
    );
    // Every committed weight byte must be a valid 4-bit code 0..=15
    assert!(res.tuned_module.cells[0].weights.iter().all(|&q| q <= 15));
}

#[test]
fn tuned_n1_noe_and_noeb_v2_roundtrip_bit_exact() {
    // Module with @Q8 cell, binding, Select (`?`), and Generate (`G`)
    let cell = quantize_q8_cell(0, 2, 2, &[0.2, -0.1, 0.3, 0.4]).unwrap();
    let payload = base85::encode(&cell.weights);
    let src = format!(
        "!N1 2\n\
         ~0:2x2:{}:{}|{payload}\n\
         = + * 0.5 r0 * -0.25 r1\n\
         @ G 4 ? r2 + * 0.2 i0 X W ~0 V 2 r0 r1 0 - * 0.1 i0 X W ~0 V 2 r0 r1 1\n",
        cell.scale, cell.bias
    );
    let nir = lower_n1_module(&parse_noe(&src).unwrap()).unwrap();

    // Tune cell weights + scalar constants slightly against a synthetic target
    let ds = Dataset::new(vec![
        (vec![1.0, 0.2], vec![0.4, 0.6, 0.8, 1.0]),
        (vec![-1.0, 0.5], vec![-0.2, -0.3, -0.4, -0.5]),
    ]);
    let res = tune_autodiff(
        &nir,
        &ds,
        &AutoDiffConfig {
            max_steps: 60,
            learning_rate: 0.05,
            ..AutoDiffConfig::default()
        },
    )
    .expect("tune_autodiff must succeed");

    // 1. Lossless .noeb v2 roundtrip
    let noeb_bytes = emit_tuned_noeb_v2(&res.tuned_module);
    let decoded_nir = decode_noeb_v2(&noeb_bytes).expect(".noeb v2 must decode");
    assert_eq!(res.tuned_module, decoded_nir);

    // 2. Canonical !N1 .noe text roundtrip (with updated @Q8 Base85 & constants)
    let emitted_noe = emit_tuned_n1_noe(&res.tuned_module).expect("emit_tuned_n1_noe");
    assert!(emitted_noe.starts_with("!N1 2"));
    let reparsed_n1 = parse_noe(&emitted_noe).expect("emitted .noe must parse cleanly");
    let reparsed_nir = lower_n1_module(&reparsed_n1).expect("reparsed !N1 must lower");

    let interp = NirInterp::default();
    let vm = NoesisVm::default();
    for probe in &[&[1.0, 0.2][..], &[-1.0, 0.5][..], &[0.3, -0.8][..]] {
        let v_orig = interp.eval_reflex(&res.tuned_module, probe).unwrap();
        let v_noeb = interp.eval_reflex(&decoded_nir, probe).unwrap();
        let v_noe = interp.eval_reflex(&reparsed_nir, probe).unwrap();
        let v_vm = vm.eval(&reparsed_n1, probe).unwrap();
        assert_eq!(v_orig, v_noeb);
        assert_eq!(v_orig, v_noe);
        assert_eq!(v_orig, v_vm);
    }
}

#[test]
fn custom_differentiable_dual64_loss_closure_tuning() {
    // Tune a !N1 scalar formula `a * r0 + b * r1 + c` using a custom smooth Huber Dual64 loss
    let src = "!N1 2\n@ + + * 0.1 r0 * 0.1 r1 0.0\n";
    let nir = lower_n1_module(&parse_noe(src).unwrap()).unwrap();

    let inputs: Vec<Vec<f64>> = vec![
        vec![-1.0, -0.5],
        vec![-0.4, 0.8],
        vec![0.3, -0.6],
        vec![0.9, 0.7],
        vec![1.2, -0.2],
    ];
    // Target: 2.0 * r0 - 1.5 * r1 + 0.5
    let targets: Vec<f64> = inputs
        .iter()
        .map(|x| 2.0 * x[0] - 1.5 * x[1] + 0.5)
        .collect();

    let delta = 0.25;
    let res = tune_autodiff_loss(
        &nir,
        &inputs,
        |idx, out| {
            // Smooth pseudo-Huber loss: delta^2 * (sqrt(1 + (e / delta)^2) - 1)
            let err = out[0] - targets[idx];
            let scaled = err / Dual64::constant(delta);
            let inner = (scaled * scaled + 1.0).sqrt() - 1.0;
            inner * (delta * delta)
        },
        &AutoDiffConfig {
            max_steps: 250,
            learning_rate: 0.1,
            target_loss: 1e-8,
            ..AutoDiffConfig::default()
        },
    )
    .expect("custom Dual64 loss tuning must succeed");

    assert!(
        res.final_loss < 1e-5,
        "custom Dual64 Huber loss did not converge: init={}, final={}",
        res.initial_loss,
        res.final_loss
    );
    assert_eq!(res.method, TuneMethod::AutoDiff);
}

#[test]
fn hybrid_auto_fallback_to_cmaes_on_zero_gradient_argmax_capsule() {
    // `examples/reflex_classifier.noe` ends with `R` (ArgMax) -> zero gradient everywhere!
    let src = fs::read_to_string("examples/reflex_classifier.noe").unwrap();
    let mut n1_mod = parse_noe(&src).unwrap();
    // Corrupt weights to all zeros so initial predictions are wrong
    n1_mod
        .patch_cell(0, vec![128u8; 16], Some(0.025), Some(-128.0))
        .unwrap();
    let nir = lower_n1_module(&n1_mod).unwrap();

    // 4-class classification targets (ArgMax output in {0, 1, 2, 3})
    let dataset = Dataset::new(vec![
        (vec![0.9, -0.8, 0.2, 0.1], vec![0.0]),
        (vec![-0.8, 0.9, 0.2, 0.1], vec![1.0]),
        (vec![0.1, 0.1, 0.9, 0.9], vec![2.0]),
        (vec![-0.9, -0.9, 0.8, -0.8], vec![3.0]),
    ]);

    let cfg = TuneConfig {
        strategy: TuneStrategy::Hybrid,
        param_config: ParamConfig::cells_only(),
        cmaes: CmaEsConfig {
            sigma: 0.8,
            max_evals: 600,
            max_generations: 80,
            seed: 99,
            ..CmaEsConfig::default()
        },
        target_loss: 1e-6,
        ..TuneConfig::default()
    };

    let res = tune_module(&nir, &dataset, &cfg).expect("Hybrid fallback must succeed");
    assert_eq!(
        res.method,
        TuneMethod::HybridFallbackCmaEs,
        "Hybrid must detect zero gradient on ArgMax and fall back to CMA-ES"
    );
    assert!(
        res.final_loss < res.initial_loss,
        "CMA-ES fallback must strictly improve ArgMax classifier loss: init={}, final={}",
        res.initial_loss,
        res.final_loss
    );
    assert!(
        res.final_loss < 0.01,
        "expected exact 4/4 classification (loss == 0.0), got {}",
        res.final_loss
    );
}

// ============================================================================
// 5. End-to-End < 1 Second AI Skeleton Tuning Demos (Demo A, Demo B, Demo C)
// ============================================================================

#[test]
fn demo_a_ai_skeleton_zeroed_q8_tuned_under_1s_and_noeb_v2_bit_exact() {
    // AI-authored !N1 robotic control skeleton with ALL-ZERO @Q8 weights (2x8 = 16 weights):
    // Maps 2D joint state (q0, q1) -> 8 kinematic basis features -> quantized reflex matrix -> tanh torque
    let zero_weights = vec![0u8; 16];
    let zero_b85 = base85::encode(&zero_weights);
    let ai_skeleton = format!(
        "!N1 2\n\
         ~0:2x8:0.01:0|{zero_b85}\n\
         = V 8 1 r0 r1 S r0 C r0 S r1 C r1 T - r0 r1\n\
         @ T W ~0 r2\n"
    );
    let n1_mod = parse_noe(&ai_skeleton).expect("AI skeleton must parse");
    let nir = lower_n1_module(&n1_mod).expect("AI skeleton must lower to NIR");

    // Nonlinear 2D robotic control target law on [-1, 1]^2 (5x5 = 25 grid samples)
    let target_policy = |q0: f64, q1: f64| -> Vec<f64> {
        let u0 = (0.72 * (1.1 * q0 - 0.5 * q1).sin() + 0.18 * q1.cos() - 0.12).tanh();
        let u1 = (-0.65 * q0 + 0.85 * q1.sin() + 0.22 * (q0 - q1).tanh() + 0.10).tanh();
        vec![u0, u1]
    };

    let mut samples = Vec::new();
    for i in 0..5 {
        for j in 0..5 {
            let q0 = -1.0 + 0.5 * (i as f64);
            let q1 = -1.0 + 0.5 * (j as f64);
            samples.push((vec![q0, q1], target_policy(q0, q1)));
        }
    }
    let dataset = Dataset::new(samples.clone());

    let cfg = TuneConfig {
        strategy: TuneStrategy::Hybrid,
        param_config: ParamConfig::cells_only(),
        autodiff: AutoDiffConfig {
            max_steps: 220,
            learning_rate: 0.08,
            min_lr: 1e-3,
            patience: 50,
            ..AutoDiffConfig::default()
        },
        cmaes: CmaEsConfig {
            seed: 202_601,
            ..CmaEsConfig::default()
        },
        polish_sigma: 0.02,
        polish_max_evals: 120,
        target_loss: 1e-5,
        ..TuneConfig::default()
    };

    let res = tune_module(&nir, &dataset, &cfg).expect("Demo A Hybrid tuning must succeed");
    eprintln!(
        "[Demo A] !N1 zeroed @Q8 Hybrid: init_mse={:.4} -> final_mse={:.2e} ({}) in {} ms ({} evals)",
        res.initial_loss, res.final_loss, res.method, res.elapsed_ms, res.evals
    );
    assert!(
        matches!(
            res.method,
            TuneMethod::HybridAutoDiffThenCmaEs | TuneMethod::AutoDiff
        ),
        "Demo A must use AutoDiff/Hybrid path, got {:?}",
        res.method
    );
    assert!(
        res.final_loss < 1e-3,
        "Demo A expected final_mse < 1e-3, got {} (initial={})",
        res.final_loss,
        res.initial_loss
    );
    assert!(
        res.elapsed_ms < 1000,
        "Demo A must complete in < 1000 ms, took {} ms",
        res.elapsed_ms
    );

    // Pack to lossless .noeb v2, decode, and verify bit-exact execution on NirInterp!
    let packed_v2 = emit_tuned_noeb_v2(&res.tuned_module);
    let decoded_v2 = decode_noeb_v2(&packed_v2).expect("decode_noeb_v2 must succeed");
    assert_eq!(
        res.tuned_module.structural_hash(),
        decoded_v2.structural_hash()
    );

    // Also verify canonical !N1 .noe text roundtrip!
    let tuned_noe = emit_tuned_n1_noe(&res.tuned_module).expect("emit_tuned_n1_noe");
    let reparsed_nir = lower_n1_module(&parse_noe(&tuned_noe).unwrap()).unwrap();

    let interp = NirInterp::default();
    let mut verified_sq_err = 0.0;
    let mut count = 0usize;
    for (inp, tgt) in &samples {
        let out_tuned = interp.eval_reflex(&res.tuned_module, inp).unwrap();
        let out_v2 = interp.eval_reflex(&decoded_v2, inp).unwrap();
        let out_noe = interp.eval_reflex(&reparsed_nir, inp).unwrap();
        assert_eq!(out_tuned, out_v2, "decoded .noeb v2 must match bit-exact");
        assert_eq!(out_tuned, out_noe, "reparsed .noe must match bit-exact");
        for (&p, &t) in flatten_value(&out_v2).iter().zip(tgt.iter()) {
            verified_sq_err += (p - t).powi(2);
            count += 1;
        }
    }
    let verified_mse = verified_sq_err / (count as f64);
    assert!(
        (verified_mse - res.final_loss).abs() < 1e-12,
        "NirInterp MSE ({verified_mse}) must match TuneResult::final_loss ({})",
        res.final_loss
    );
    assert!(verified_mse < 1e-3);
}

#[test]
fn demo_b_dex_pen_spin_discontinuous_rollout_cmaes_under_1s() {
    // Load reference `examples/dex_pen_spin.noe`
    let ref_src = fs::read_to_string("examples/dex_pen_spin.noe").unwrap();
    let ref_n1 = parse_noe(&ref_src).unwrap();
    let ref_nir = lower_n1_module(&ref_n1).unwrap();
    let interp = NirInterp::default();

    // Precompute reference Unitree drop states & ideal 48x22 spin trajectories
    let drops: Vec<[f64; 6]> = vec![
        [0.01, -0.01, 0.14, 0.98, 0.18, 0.04],
        [-0.01, 0.02, 0.19, -0.60, 0.79, -0.05],
        [0.02, 0.01, 0.22, -0.92, -0.38, 0.03],
        [-0.02, -0.01, 0.16, 0.35, -0.93, -0.02],
    ];
    let ref_trajs: Vec<Vec<Vec<f64>>> = drops
        .iter()
        .map(|eye| {
            interp
                .eval_reflex(&ref_nir, eye)
                .unwrap()
                .as_seq()
                .unwrap()
                .to_vec()
        })
        .collect();

    // Build a perturbed dex_pen_spin.noe with misaligned phase calibration constants
    // (note: constants feed `F / M + r6 i0 48 6` -> 100% zero gradient everywhere!)
    let cell = ref_n1.cell(0).unwrap();
    let cell_b85 = base85::encode(&cell.weights);
    let perturbed_src = format!(
        "!N1 6\n\
         ~0:{}x{}:{}:{}|{cell_b85}\n\
         = + * -11.5 A r4 r3 + * -122.0 r2 11.0\n\
         @ G 48 L ~0 F / M + r6 i0 48 6\n",
        cell.rows, cell.cols, cell.scale, cell.bias
    );
    let perturbed_nir = lower_n1_module(&parse_noe(&perturbed_src).unwrap()).unwrap();

    // Discontinuous multi-step pen-spinning rollout simulator:
    // - Rewards sustained angular velocity at every tick where grip tracks pen phase
    // - Inflicts a sharp discontinuous pen-drop cliff penalty and early rollout termination
    //   if phase misalignment causes grip error > threshold for 3 ticks!
    let eval_rollout_reward = |cand: &noesis::nir::NirModule| -> Result<f64, String> {
        let mut total_reward = 0.0;
        for (eye, ref_seq) in drops.iter().zip(ref_trajs.iter()) {
            let val = interp.eval_reflex(cand, eye).map_err(|e| e.to_string())?;
            let Some(seq) = val.as_seq() else {
                return Ok(-100.0);
            };
            let mut bad_ticks = 0u32;
            let mut dropped = false;
            for (tick_cand, tick_ref) in seq.iter().zip(ref_seq.iter()) {
                let err_l1: f64 = tick_cand
                    .iter()
                    .zip(tick_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>()
                    / 22.0;
                if err_l1 < 0.05 {
                    // Synchronized finger gait imparts full angular velocity
                    total_reward += 2.0;
                    bad_ticks = 0;
                } else if err_l1 < 0.22 {
                    // Partial slip: degraded spin rate
                    total_reward += 0.3 - err_l1;
                } else {
                    bad_ticks += 1;
                    total_reward -= 0.5;
                    if bad_ticks >= 3 {
                        // Discontinuous pen-drop cliff!
                        total_reward -= 40.0;
                        dropped = true;
                        break;
                    }
                }
            }
            if !dropped {
                total_reward += 20.0; // Full 48-tick spin survival bonus
            }
        }
        Ok(total_reward / (drops.len() as f64))
    };

    let init_reward = eval_rollout_reward(&perturbed_nir).unwrap();
    let cfg = TuneConfig {
        strategy: TuneStrategy::CmaEs,
        param_config: ParamConfig::constants_only(),
        cmaes: CmaEsConfig {
            sigma: 6.0,
            population_size: Some(12),
            max_evals: 280,
            max_generations: 30,
            seed: 202_602,
            ..CmaEsConfig::default()
        },
        target_loss: -115.0, // Maximizing reward == minimizing (-reward)
        ..TuneConfig::default()
    };

    let res = tune_module_objective(&perturbed_nir, &cfg, |cand| {
        eval_rollout_reward(cand).map(|r| -r)
    })
    .expect("Demo B CMA-ES tuning must succeed");

    let tuned_reward = -res.final_loss;
    eprintln!(
        "[Demo B] dex_pen_spin CMA-ES rollout: init_reward={init_reward:.2} -> tuned_reward={tuned_reward:.2} in {} ms ({} evals)",
        res.elapsed_ms, res.evals
    );
    assert_eq!(res.method, TuneMethod::CmaEs);
    assert!(
        tuned_reward > init_reward + 60.0,
        "Demo B must dramatically improve pen-spinning rollout reward: init={init_reward:.2}, tuned={tuned_reward:.2}"
    );
    assert!(
        tuned_reward > 70.0,
        "Demo B tuned capsule should sustain high-velocity spin without dropping: tuned_reward={tuned_reward:.2}"
    );
    assert!(
        res.elapsed_ms < 1000,
        "Demo B must complete in < 1000 ms, took {} ms",
        res.elapsed_ms
    );

    // Tuned capsule emits cleanly back to canonical !N1 .noe and .noeb v2
    let tuned_noe = emit_tuned_n1_noe(&res.tuned_module).expect("emit tuned dex_pen_spin .noe");
    let reparsed = lower_n1_module(&parse_noe(&tuned_noe).unwrap()).unwrap();
    let reparsed_reward = eval_rollout_reward(&reparsed).unwrap();
    assert!((reparsed_reward - tuned_reward).abs() < 1e-9);
}

#[test]
fn demo_c_n2_physics_control_kernel_verified_tuned_and_jit_sub_ms() {
    // AI-authored !N2 nonlinear PD + gravity-compensation physics control kernel
    // with inaccurate initial scalar gains (0.5, 0.2, 0.1, 0.0)
    let src = "\
!N2
fn arm_torque_ctrl %0:f64 %1:f64 -> f64
  %2:f64 = mul %0 0.5
  %3:f64 = fma %1 0.2 %2
  %4:f64 = sin %0
  %5:f64 = fma %4 0.1 %3
  %6:f64 = add %5 0.0
  %7:f64 = clamp %6 -12.0 12.0
  ret %7
end
";
    // 1. Parse & formally verify !N2 module via verify_sys_module
    let sys_mod = parse_sys_noe(src).expect("!N2 kernel must parse");
    verify_sys_module(&sys_mod).expect("!N2 kernel must pass formal verifier");
    let nir = lower_n2_module(&sys_mod).expect("!N2 must lower to NIR");

    // True physical plant controller target: kp=3.2, kd=-1.45, k_grav=1.85, bias=0.35
    let target_torque = |q: f64, qd: f64| -> f64 {
        (3.2 * q - 1.45 * qd + 1.85 * q.sin() + 0.35).clamp(-12.0, 12.0)
    };

    let mut samples = Vec::new();
    for i in -2..=2 {
        for j in -2..=2 {
            let q = (i as f64) * 1.1;
            let qd = (j as f64) * 0.6;
            samples.push((vec![q, qd], vec![target_torque(q, qd)]));
        }
    }
    let dataset = Dataset::new(samples);

    // 2. Tune scalar constants via Hybrid (AutoDiff + CMA-ES polish)
    let cfg = TuneConfig {
        strategy: TuneStrategy::Hybrid,
        param_config: ParamConfig::constants_only(),
        autodiff: AutoDiffConfig {
            max_steps: 500,
            learning_rate: 0.25,
            min_lr: 1e-4,
            ..AutoDiffConfig::default()
        },
        polish_max_evals: 0, // AutoDiff hits < 1e-8 directly on smooth constants
        target_loss: 1e-8,
        ..TuneConfig::default()
    };

    let res = tune_module(&nir, &dataset, &cfg).expect("Demo C !N2 tuning must succeed");
    assert!(
        res.final_loss < 1e-6,
        "Demo C !N2 tuning did not converge: init={}, final={}",
        res.initial_loss,
        res.final_loss
    );
    assert!(
        res.elapsed_ms < 1000,
        "Demo C must complete in < 1000 ms, took {} ms",
        res.elapsed_ms
    );
    res.tuned_module
        .validate()
        .expect("tuned !N2 NirModule must validate");

    // 3. Compile tuned NIR via Tier-1 JitModule::compile in sub-millisecond!
    let warm = JitModule::compile(&res.tuned_module).expect("JIT compile must succeed");
    let mut best_us = warm.compile_time_us;
    for _ in 0..3 {
        let m = JitModule::compile(&res.tuned_module).expect("JIT compile must succeed");
        best_us = best_us.min(m.compile_time_us);
    }
    eprintln!(
        "[Demo C] !N2 tune+JIT: init_mse={:.4} -> final_mse={:.2e} in {} ms, JIT={best_us} us",
        res.initial_loss, res.final_loss, res.elapsed_ms
    );
    assert!(
        best_us < 1_000,
        "Tier-1 JIT compilation of tuned !N2 kernel must be sub-ms (< 1000 us), got {best_us} us"
    );

    // 4. Confirm native x86_64 execution matches physical target on unseen test points!
    for &(q, qd) in &[
        (0.75, -0.4),
        (-1.1, 0.85),
        (0.25, 1.3),
        (-0.35, -0.9),
        (1.4, -0.2),
    ] {
        let native_out = warm
            .call_f64("arm_torque_ctrl", &[JitArg::F64(q), JitArg::F64(qd)])
            .expect("native JIT execution must succeed");
        let expected = target_torque(q, qd);
        assert!(
            (native_out - expected).abs() < 1e-3,
            "native JIT output mismatch at ({q}, {qd}): got {native_out}, expected {expected}"
        );
    }
}

#[test]
fn cmaes_with_native_jit_module_evaluator_on_n2_threshold_controller() {
    // End-to-end proof that CMA-ES can evaluate candidate !N2 NirModules directly
    // via Tier-1 native x86_64 JitModule::compile on a discontinuous threshold kernel!
    let src = "\
!N2
fn step_gate %0:f64 -> f64
  %1:f64 = mul %0 0.5
  %2:f64 = add %1 0.0
  %3:bool = gt %2 0.0
  %4:f64 = sel %3 1.0 -1.0
  ret %4
end
";
    let sys_mod = parse_sys_noe(src).unwrap();
    verify_sys_module(&sys_mod).unwrap();
    let nir = lower_n2_module(&sys_mod).unwrap();

    // Target step switch at x = 0.65 (i.e. +1.0 for x > 0.65, -1.0 for x <= 0.65)
    let probe_xs: Vec<f64> = (-10..=10).map(|k| (k as f64) * 0.15).collect();
    let probe_targets: Vec<f64> = probe_xs
        .iter()
        .map(|&x| if x > 0.65 { 1.0 } else { -1.0 })
        .collect();

    let cfg = TuneConfig {
        strategy: TuneStrategy::CmaEs,
        param_config: ParamConfig {
            tune_cells: false,
            tune_constants: true,
            tune_cmp_constants: false,
            tune_clamp_bounds: false,
            ..ParamConfig::default()
        },
        cmaes: CmaEsConfig {
            sigma: 1.0,
            max_evals: 500,
            max_generations: 70,
            seed: 4040,
            ..CmaEsConfig::default()
        },
        target_loss: 1e-6,
        ..TuneConfig::default()
    };

    let res = tune_module_objective(&nir, &cfg, |cand_nir| {
        let jit = JitModule::compile(cand_nir).map_err(|e| e.to_string())?;
        let mut mse = 0.0;
        for (&x, &t) in probe_xs.iter().zip(probe_targets.iter()) {
            let y = jit
                .call_f64("step_gate", &[JitArg::F64(x)])
                .map_err(|e| e.to_string())?;
            mse += (y - t).powi(2);
        }
        Ok(mse / (probe_xs.len() as f64))
    })
    .expect("CMA-ES + Tier-1 JIT objective tuning must succeed");

    assert!(
        res.final_loss < 1e-6,
        "CMA-ES + JIT must find exact threshold switch (loss=0), got {} (init={})",
        res.final_loss,
        res.initial_loss
    );
    assert!(
        res.elapsed_ms < 1000,
        "CMA-ES + JIT loop must complete in < 1000 ms, took {} ms",
        res.elapsed_ms
    );
}

#[test]
fn q8_quantize_constant_and_edge_cases() {
    // Constant weight matrix (zero dynamic range) must quantize & dequantize exact
    let c_zero = quantize_q8_cell(0, 2, 2, &[0.0, 0.0, 0.0, 0.0]).unwrap();
    assert_eq!(dequantize_q8_cell(&c_zero), vec![0.0; 4]);

    let c_pos = quantize_q8_cell(1, 2, 2, &[1.75, 1.75, 1.75, 1.75]).unwrap();
    for v in dequantize_q8_cell(&c_pos) {
        assert!((v - 1.75).abs() < 1e-12);
    }

    let c_neg = quantize_q8_cell(2, 1, 3, &[-2.5, -2.5, -2.5]).unwrap();
    for v in dequantize_q8_cell(&c_neg) {
        assert!((v - (-2.5)).abs() < 1e-12);
    }

    // Odd-sized @Q4 cell (3x3 = 9 weights -> 5 packed bytes)
    let odd_w: Vec<f64> = (0..9).map(|i| -1.0 + 0.25 * (i as f64)).collect();
    let q4_odd = Q4ReflexCell::from_f64(3, 3, 3, &odd_w).unwrap();
    assert_eq!(q4_odd.packed_byte_len(), 5);
    let back = q4_odd.to_f64();
    assert_eq!(back.len(), 9);
    for (a, b) in odd_w.iter().zip(back.iter()) {
        assert!((a - b).abs() <= 2.0 / 30.0 + 1e-12);
    }

    // Empty/invalid inputs return clean errors
    assert!(quantize_q8_cell(0, 0, 2, &[]).is_err());
    assert!(Q4ReflexCell::from_f64(0, 2, 2, &[0.0; 3]).is_err());
    assert!(CmaEsOptimizer::new(vec![], CmaEsConfig::default()).is_err());
    let empty_cell = ReflexCell {
        id: 0,
        rows: 1,
        cols: 1,
        scale: 1.0,
        bias: 0.0,
        weights: vec![0],
    };
    assert_eq!(dequantize_q8_cell(&empty_cell), vec![0.0]);
}

#[test]
fn hybrid_strategy_polishes_quantized_q4_cell_after_autodiff() {
    // Demonstrate Hybrid (AutoDiff -> CMA-ES quantization polish) specifically on coarse @Q4 weights
    let zero_b85 = base85::encode(&[0u8; 8]);
    let src = format!(
        "!N1 2\n\
         ~0:2x4:0.01:0|{zero_b85}\n\
         = V 4 1 r0 r1 T + r0 r1\n\
         @ T W ~0 r2\n"
    );
    let nir = lower_n1_module(&parse_noe(&src).unwrap()).unwrap();

    let mut samples = Vec::new();
    for i in -2..=2 {
        for j in -2..=2 {
            let x0 = (i as f64) * 0.45;
            let x1 = (j as f64) * 0.45;
            let y0 = (0.9 * x0 - 0.5 * x1 + 0.25 * (x0 + x1).tanh() + 0.1).tanh();
            let y1 = (-0.7 * x0 + 0.8 * x1 - 0.3 * (x0 + x1).tanh() - 0.15).tanh();
            samples.push((vec![x0, x1], vec![y0, y1]));
        }
    }
    let ds = Dataset::new(samples);

    let cfg = TuneConfig {
        strategy: TuneStrategy::Hybrid,
        param_config: ParamConfig {
            tune_cells: true,
            tune_constants: false,
            quant_mode: QuantMode::ShadowQ4,
            ..ParamConfig::default()
        },
        autodiff: AutoDiffConfig {
            max_steps: 150,
            learning_rate: 0.1,
            ..AutoDiffConfig::default()
        },
        cmaes: CmaEsConfig {
            seed: 202_604,
            ..CmaEsConfig::default()
        },
        polish_sigma: 0.08,
        polish_max_evals: 200,
        target_loss: 1e-6,
        ..TuneConfig::default()
    };

    let res = tune_module(&nir, &ds, &cfg).expect("Hybrid @Q4 polish must succeed");
    assert_eq!(res.method, TuneMethod::HybridAutoDiffThenCmaEs);
    assert!(
        res.final_loss < 0.005,
        "Hybrid @Q4 tuned loss should be < 0.005, got {} (init={})",
        res.final_loss,
        res.initial_loss
    );
    assert!(res.tuned_module.cells[0].weights.iter().all(|&q| q <= 15));
    assert!(res.elapsed_ms < 1000);
}
