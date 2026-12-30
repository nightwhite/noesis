//! Hybrid Differentiable Optimizer (`noesis tune`): Forward-Mode AutoDiff + CMA-ES.
//!
//! Bridges discrete program synthesis and continuous parameter optimization:
//! - [`dual`]: Exact forward-mode dual numbers ([`Dual64`]) with total-arithmetic finite guards.
//! - [`reflex`]: Inline `@Q8` & 4-bit nibble-packed `@Q4` ([`Q4ReflexCell`]) parameterization,
//!   Straight-Through Estimator (STE), optimal affine re-quantization, and `.noe`/`.noeb` v2 emission.
//! - [`autodiff`]: Unified `NIR` forward-mode AutoDiff evaluator ([`NirDualEval`]) and Adam tuner
//!   with cosine LR annealing, gradient clipping, and early stopping.
//! - [`cmaes`]: Pure-Rust zero-dependency Hansen CMA-ES ([`CmaEsOptimizer`]) with deterministic
//!   `SplitMix64` + Box-Muller sampling and symmetric Jacobi eigendecomposition.
//!
//! The unified [`tune_module`] / [`tune_module_objective`] drivers support three strategies via
//! [`TuneStrategy`]: `AutoDiff`, `CmaEs`, and `Hybrid` (fast gradient descent followed by
//! quantization-aware CMA-ES polish, with automatic fallback to CMA-ES on non-differentiable
//! objectives).

pub mod autodiff;
pub mod cmaes;
pub mod dual;
pub mod reflex;

use std::fmt;
use std::time::Instant;

pub use autodiff::{
    flatten_value, tune_autodiff, tune_autodiff_loss, AutoDiffConfig, ConstSite, Dataset,
    DualValue, FloatConstKind, NirDualEval, ParamConfig, ParamSpec, ParamTarget, TuneError,
};
pub use cmaes::{
    jacobi_eigen_symmetric, CmaEsConfig, CmaEsOptimizer, CmaEsResult, CmaEsStopReason, SplitMix64,
};
pub use dual::Dual64;
pub use reflex::{
    compute_affine_params, dequantize_q8_cell, emit_tuned_n1_noe, emit_tuned_noeb_v2,
    lift_nir_to_n1, quantize_q8_cell, quantize_q8_signed, quantize_q8_weights,
    reflex_cell_from_signed, requantize_cell, ste_fake_quantize_f64, ste_fake_quantize_slice,
    ste_quantize_scalar, Q4ReflexCell, QuantMode,
};

use crate::ir::sanitize_f64;
use crate::nir::ir::NirModule;
use crate::tune::autodiff::{l2_norm, run_adam_loop};

/// Optimization strategy for [`tune_module`] and [`tune_module_objective`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TuneStrategy {
    /// Forward-mode AutoDiff + Adam gradient descent only.
    AutoDiff,
    /// Derivative-free Hansen CMA-ES only (works on discontinuous/simulator objectives).
    CmaEs,
    /// Fast forward-mode AutoDiff when gradients are informative, followed by quantization-aware
    /// CMA-ES polish (or automatic fallback to CMA-ES on non-differentiable objectives).
    #[default]
    Hybrid,
}

/// Records which optimization path actually produced a [`TuneResult`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuneMethod {
    AutoDiff,
    CmaEs,
    HybridAutoDiffThenCmaEs,
    HybridFallbackCmaEs,
}

impl TuneMethod {
    pub const fn name(self) -> &'static str {
        match self {
            Self::AutoDiff => "autodiff",
            Self::CmaEs => "cma-es",
            Self::HybridAutoDiffThenCmaEs => "hybrid(autodiff+cma-es)",
            Self::HybridFallbackCmaEs => "hybrid(cma-es-fallback)",
        }
    }
}

impl fmt::Display for TuneMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Result returned by [`tune_autodiff`], [`tune_module`], and [`tune_module_objective`].
#[derive(Debug, Clone)]
pub struct TuneResult {
    /// Validated tuned [`NirModule`] with re-quantized Reflex Cells and updated constants.
    pub tuned_module: NirModule,
    /// Objective loss measured on the original un-tuned module.
    pub initial_loss: f64,
    /// Objective loss measured on the final committed `tuned_module`.
    pub final_loss: f64,
    /// Total number of module/sample evaluations executed.
    pub evals: usize,
    /// Wall-clock optimization time in milliseconds.
    pub elapsed_ms: u64,
    /// Concrete strategy path that produced `tuned_module`.
    pub method: TuneMethod,
    /// Final continuous shadow parameter vector corresponding to the extracted [`ParamSpec`].
    pub tuned_params: Vec<f64>,
}

/// Unified configuration for the hybrid [`tune_module`] / [`tune_module_objective`] driver.
#[derive(Debug, Clone)]
pub struct TuneConfig {
    /// Strategy selection (`AutoDiff`, `CmaEs`, or `Hybrid`).
    pub strategy: TuneStrategy,
    /// Parameter extraction and `@Q8`/`@Q4` quantization settings.
    pub param_config: ParamConfig,
    /// AutoDiff Adam hyperparameters.
    pub autodiff: AutoDiffConfig,
    /// CMA-ES hyperparameters (used directly in `CmaEs` / fallback mode).
    pub cmaes: CmaEsConfig,
    /// Base step size for CMA-ES quantization-aware polish after AutoDiff in `Hybrid` mode.
    pub polish_sigma: f64,
    /// Evaluation budget for CMA-ES quantization-aware polish after AutoDiff (`0` disables polish).
    pub polish_max_evals: usize,
    /// Minimum initial gradient L2 norm below which `Hybrid` switches directly to CMA-ES.
    pub min_grad_norm: f64,
    /// Early-stopping loss target shared across AutoDiff and CMA-ES stages.
    pub target_loss: f64,
}

impl Default for TuneConfig {
    fn default() -> Self {
        Self {
            strategy: TuneStrategy::Hybrid,
            param_config: ParamConfig::default(),
            autodiff: AutoDiffConfig::default(),
            cmaes: CmaEsConfig::default(),
            polish_sigma: 0.05,
            polish_max_evals: 250,
            min_grad_norm: 1e-12,
            target_loss: 1e-6,
        }
    }
}

/// Optimizes a [`NirModule`] against a supervised [`Dataset`] (MSE loss) using the
/// configured [`TuneStrategy`] (`AutoDiff`, `CmaEs`, or `Hybrid`).
pub fn tune_module(
    module: &NirModule,
    dataset: &Dataset,
    config: &TuneConfig,
) -> Result<TuneResult, TuneError> {
    if dataset.is_empty() {
        return Err(TuneError("cannot tune on empty dataset".to_string()));
    }
    let t0 = Instant::now();
    let spec = ParamSpec::extract(module, &config.param_config)?;
    if spec.is_empty() {
        return Err(TuneError(
            "no tunable parameters found in module".to_string(),
        ));
    }

    let mut ad_cfg = config.autodiff.clone();
    ad_cfg.param_config = config.param_config.clone();
    ad_cfg.target_loss = config.target_loss;

    match config.strategy {
        TuneStrategy::AutoDiff => tune_autodiff(module, dataset, &ad_cfg),
        TuneStrategy::CmaEs => {
            let eval = NirDualEval::with_fuel(ad_cfg.fuel_limit);
            let fn_name = config.param_config.function_name.clone();
            let mut cma_cfg = config.cmaes.clone();
            cma_cfg.target_fitness = config.target_loss;
            run_cmaes_on_spec(
                module,
                &spec,
                spec.initial_values.clone(),
                cma_cfg,
                TuneMethod::CmaEs,
                t0,
                0,
                |cand_mod| eval.eval_module_mse(cand_mod, dataset, fn_name.as_deref()),
            )
        }
        TuneStrategy::Hybrid => {
            let eval = NirDualEval::with_fuel(ad_cfg.fuel_limit);
            let fn_name = config.param_config.function_name.as_deref();
            let initial_loss = eval.eval_module_mse(module, dataset, fn_name)?;
            let mut total_evals = dataset.len();

            // Probe gradient informativeness (with symmetry-breaking check for zeroed cells)
            let (_, init_grad) =
                eval.eval_mse_and_grad(module, &spec, &spec.initial_values, dataset)?;
            total_evals += dataset.len();
            let has_gradient = gradient_is_informative(
                &init_grad,
                &spec,
                config.min_grad_norm,
                ad_cfg.seed,
                |probe_theta| {
                    total_evals += dataset.len();
                    eval.eval_mse_and_grad(module, &spec, probe_theta, dataset)
                        .map(|(_, g)| g)
                },
            )?;

            if !has_gradient {
                let mut cma_cfg = config.cmaes.clone();
                cma_cfg.target_fitness = config.target_loss;
                let mut res = run_cmaes_on_spec(
                    module,
                    &spec,
                    spec.initial_values.clone(),
                    cma_cfg,
                    TuneMethod::HybridFallbackCmaEs,
                    t0,
                    total_evals,
                    |cand_mod| eval.eval_module_mse(cand_mod, dataset, fn_name),
                )?;
                res.initial_loss = initial_loss;
                return Ok(res);
            }

            // Stage 1: Fast forward-mode AutoDiff + Adam
            let (ad_theta, _) = run_adam_loop(&spec, &ad_cfg, &mut |theta| {
                total_evals += dataset.len();
                eval.eval_mse_and_grad(module, &spec, theta, dataset)
            })?;
            let ad_module = spec.apply_to_module(module, &ad_theta)?;
            let ad_loss = eval.eval_module_mse(&ad_module, dataset, fn_name)?;
            total_evals += dataset.len();

            if ad_loss <= config.target_loss || config.polish_max_evals == 0 {
                return Ok(TuneResult {
                    tuned_module: ad_module,
                    initial_loss,
                    final_loss: ad_loss,
                    evals: total_evals,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    method: TuneMethod::AutoDiff,
                    tuned_params: ad_theta,
                });
            }

            // Stage 2: Quantization-aware CMA-ES polish directly on committed quantized module
            let max_cell_scale = ad_module
                .cells
                .iter()
                .map(|c| c.scale.abs())
                .fold(0.0_f64, f64::max);
            let polish_sigma = config
                .polish_sigma
                .max(2.0 * max_cell_scale)
                .clamp(1e-4, 0.5);

            let mut polish_cfg = config.cmaes.clone();
            polish_cfg.sigma = polish_sigma;
            polish_cfg.max_evals = config.polish_max_evals;
            polish_cfg.target_fitness = config.target_loss;

            let polish_res = run_cmaes_on_spec(
                module,
                &spec,
                ad_theta.clone(),
                polish_cfg,
                TuneMethod::HybridAutoDiffThenCmaEs,
                t0,
                total_evals,
                |cand_mod| eval.eval_module_mse(cand_mod, dataset, fn_name),
            )?;

            if polish_res.final_loss < ad_loss {
                Ok(TuneResult {
                    tuned_module: polish_res.tuned_module,
                    initial_loss,
                    final_loss: polish_res.final_loss,
                    evals: polish_res.evals,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    method: TuneMethod::HybridAutoDiffThenCmaEs,
                    tuned_params: polish_res.tuned_params,
                })
            } else {
                Ok(TuneResult {
                    tuned_module: ad_module,
                    initial_loss,
                    final_loss: ad_loss,
                    evals: polish_res.evals,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    method: TuneMethod::HybridAutoDiffThenCmaEs,
                    tuned_params: ad_theta,
                })
            }
        }
    }
}

/// Optimizes a [`NirModule`] against an arbitrary differentiable [`Dual64`] loss closure
/// `loss_fn(sample_idx, output_duals) -> Dual64` using [`TuneStrategy`].
pub fn tune_module_loss<F>(
    module: &NirModule,
    inputs_batch: &[Vec<f64>],
    mut loss_fn: F,
    config: &TuneConfig,
) -> Result<TuneResult, TuneError>
where
    F: FnMut(usize, &[Dual64]) -> Dual64,
{
    if inputs_batch.is_empty() {
        return Err(TuneError("inputs_batch must be non-empty".to_string()));
    }
    let t0 = Instant::now();
    let spec = ParamSpec::extract(module, &config.param_config)?;
    if spec.is_empty() {
        return Err(TuneError(
            "no tunable parameters found in module".to_string(),
        ));
    }

    let mut ad_cfg = config.autodiff.clone();
    ad_cfg.param_config = config.param_config.clone();
    ad_cfg.target_loss = config.target_loss;

    if config.strategy == TuneStrategy::AutoDiff {
        return tune_autodiff_loss(module, inputs_batch, loss_fn, &ad_cfg);
    }

    let eval = NirDualEval::with_fuel(ad_cfg.fuel_limit);
    let fn_name = config.param_config.function_name.clone();
    let eval_committed = |cand: &NirModule, lf: &mut F| -> Result<f64, TuneError> {
        let cfg = ParamConfig {
            tune_cells: false,
            tune_constants: false,
            function_name: fn_name.clone(),
            ..ParamConfig::default()
        };
        let empty = ParamSpec::extract(cand, &cfg)?;
        let mut sum = 0.0;
        for (idx, inputs) in inputs_batch.iter().enumerate() {
            let val = eval.eval_primal(cand, &empty, &[], inputs)?;
            let duals: Vec<Dual64> = flatten_value(&val)
                .into_iter()
                .map(Dual64::constant)
                .collect();
            sum += lf(idx, &duals).val;
        }
        Ok(sanitize_f64(sum / (inputs_batch.len().max(1) as f64)))
    };

    if config.strategy == TuneStrategy::CmaEs {
        let mut cma_cfg = config.cmaes.clone();
        cma_cfg.target_fitness = config.target_loss;
        return run_cmaes_on_spec(
            module,
            &spec,
            spec.initial_values.clone(),
            cma_cfg,
            TuneMethod::CmaEs,
            t0,
            0,
            |cand| eval_committed(cand, &mut loss_fn),
        );
    }

    // Hybrid path
    let initial_loss = eval_committed(module, &mut loss_fn)?;
    let mut total_evals = inputs_batch.len();
    let (_, init_grad) = eval.eval_custom_loss_and_grad(
        module,
        &spec,
        &spec.initial_values,
        inputs_batch,
        &mut loss_fn,
    )?;
    total_evals += inputs_batch.len();

    let has_gradient = gradient_is_informative(
        &init_grad,
        &spec,
        config.min_grad_norm,
        ad_cfg.seed,
        |probe_theta| {
            total_evals += inputs_batch.len();
            eval.eval_custom_loss_and_grad(module, &spec, probe_theta, inputs_batch, &mut loss_fn)
                .map(|(_, g)| g)
        },
    )?;

    if !has_gradient {
        let mut cma_cfg = config.cmaes.clone();
        cma_cfg.target_fitness = config.target_loss;
        let mut res = run_cmaes_on_spec(
            module,
            &spec,
            spec.initial_values.clone(),
            cma_cfg,
            TuneMethod::HybridFallbackCmaEs,
            t0,
            total_evals,
            |cand| eval_committed(cand, &mut loss_fn),
        )?;
        res.initial_loss = initial_loss;
        return Ok(res);
    }

    let (ad_theta, _) = run_adam_loop(&spec, &ad_cfg, &mut |theta| {
        total_evals += inputs_batch.len();
        eval.eval_custom_loss_and_grad(module, &spec, theta, inputs_batch, &mut loss_fn)
    })?;
    let ad_module = spec.apply_to_module(module, &ad_theta)?;
    let ad_loss = eval_committed(&ad_module, &mut loss_fn)?;
    total_evals += inputs_batch.len();

    if ad_loss <= config.target_loss || config.polish_max_evals == 0 {
        return Ok(TuneResult {
            tuned_module: ad_module,
            initial_loss,
            final_loss: ad_loss,
            evals: total_evals,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            method: TuneMethod::AutoDiff,
            tuned_params: ad_theta,
        });
    }

    let max_cell_scale = ad_module
        .cells
        .iter()
        .map(|c| c.scale.abs())
        .fold(0.0_f64, f64::max);
    let mut polish_cfg = config.cmaes.clone();
    polish_cfg.sigma = config
        .polish_sigma
        .max(2.0 * max_cell_scale)
        .clamp(1e-4, 0.5);
    polish_cfg.max_evals = config.polish_max_evals;
    polish_cfg.target_fitness = config.target_loss;

    let polish_res = run_cmaes_on_spec(
        module,
        &spec,
        ad_theta.clone(),
        polish_cfg,
        TuneMethod::HybridAutoDiffThenCmaEs,
        t0,
        total_evals,
        |cand| eval_committed(cand, &mut loss_fn),
    )?;

    if polish_res.final_loss < ad_loss {
        Ok(TuneResult {
            tuned_module: polish_res.tuned_module,
            initial_loss,
            final_loss: polish_res.final_loss,
            evals: polish_res.evals,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            method: TuneMethod::HybridAutoDiffThenCmaEs,
            tuned_params: polish_res.tuned_params,
        })
    } else {
        Ok(TuneResult {
            tuned_module: ad_module,
            initial_loss,
            final_loss: ad_loss,
            evals: polish_res.evals,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            method: TuneMethod::HybridAutoDiffThenCmaEs,
            tuned_params: ad_theta,
        })
    }
}

/// Optimizes a [`NirModule`] against any black-box / non-differentiable simulator objective
/// `objective(&NirModule) -> Result<f64, String>` (minimization).
///
/// The caller's closure may evaluate each candidate module using `NirInterp`, `NoesisVm`,
/// or sub-millisecond native Tier-1 `JitModule::compile`.
pub fn tune_module_objective<F>(
    module: &NirModule,
    config: &TuneConfig,
    mut objective: F,
) -> Result<TuneResult, TuneError>
where
    F: FnMut(&NirModule) -> Result<f64, String>,
{
    if config.strategy == TuneStrategy::AutoDiff {
        return Err(TuneError(
            "TuneStrategy::AutoDiff requires a differentiable dataset or Dual64 loss; use CmaEs or Hybrid for black-box simulator objectives"
                .to_string(),
        ));
    }
    let t0 = Instant::now();
    let spec = ParamSpec::extract(module, &config.param_config)?;
    if spec.is_empty() {
        return Err(TuneError(
            "no tunable parameters found in module".to_string(),
        ));
    }
    let method = match config.strategy {
        TuneStrategy::CmaEs => TuneMethod::CmaEs,
        TuneStrategy::Hybrid => TuneMethod::HybridFallbackCmaEs,
        TuneStrategy::AutoDiff => unreachable!(),
    };
    let mut cma_cfg = config.cmaes.clone();
    cma_cfg.target_fitness = config.target_loss;

    run_cmaes_on_spec(
        module,
        &spec,
        spec.initial_values.clone(),
        cma_cfg,
        method,
        t0,
        0,
        |cand| objective(cand).map_err(TuneError),
    )
}

fn gradient_is_informative<P>(
    init_grad: &[f64],
    spec: &ParamSpec,
    min_grad_norm: f64,
    seed: u64,
    mut probe_grad: P,
) -> Result<bool, TuneError>
where
    P: FnMut(&[f64]) -> Result<Vec<f64>, TuneError>,
{
    if l2_norm(init_grad) >= min_grad_norm {
        return Ok(true);
    }
    if spec.cell_slices.is_empty() {
        return Ok(false);
    }
    let all_cell_zero = spec.cell_slices.iter().all(|&(_, s, l)| {
        spec.initial_values[s..s + l]
            .iter()
            .all(|&x| x.abs() < 1e-12)
    });
    if !all_cell_zero {
        return Ok(false);
    }
    let mut rng = SplitMix64::new(seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
    let mut probe = spec.initial_values.clone();
    for &(_, start, len) in &spec.cell_slices {
        for x in &mut probe[start..start + len] {
            *x = (rng.next_open01() * 2.0 - 1.0) * 0.1;
        }
    }
    let g = probe_grad(&probe)?;
    Ok(l2_norm(&g) >= min_grad_norm)
}

#[allow(clippy::too_many_arguments)]
fn run_cmaes_on_spec<F>(
    base_module: &NirModule,
    spec: &ParamSpec,
    start_mean: Vec<f64>,
    cma_cfg: CmaEsConfig,
    method: TuneMethod,
    t0: Instant,
    prior_evals: usize,
    mut eval_fn: F,
) -> Result<TuneResult, TuneError>
where
    F: FnMut(&NirModule) -> Result<f64, TuneError>,
{
    let mut opt = CmaEsOptimizer::new(start_mean, cma_cfg).map_err(TuneError)?;
    let res = opt.minimize_fallible(|theta| {
        let cand_mod = spec.apply_to_module(base_module, theta)?;
        eval_fn(&cand_mod)
    })?;
    let tuned_module = spec.apply_to_module(base_module, &res.best_params)?;
    Ok(TuneResult {
        tuned_module,
        initial_loss: res.initial_fitness,
        final_loss: res.best_fitness,
        evals: prior_evals + res.evals,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        method,
        tuned_params: res.best_params,
    })
}
