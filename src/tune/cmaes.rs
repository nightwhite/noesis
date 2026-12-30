//! Pure-Rust Zero-Dependency Hansen CMA-ES (Covariance Matrix Adaptation Evolution Strategy).
//!
//! Features:
//! - 100% deterministic [`SplitMix64`] PRNG + Box-Muller standard normal sampling
//! - Log-weighted mean recombination with effective selection mass `mu_eff`
//! - Cumulative step-size adaptation (`p_sigma`, `sigma`) with Heaviside stall guard `h_sigma`
//! - Full rank-1 + rank-mu covariance matrix adaptation (`p_c`, `C`)
//! - Pure-Rust cyclic symmetric Jacobi eigendecomposition (`C = B D² Bᵀ`) with
//!   eigenvalue floor & condition-number stability guards
//! - Optional diagonal (`sep-CMA-ES`) mode for high-dimensional problems

use std::cmp::Ordering;

/// Deterministic SplitMix64 PRNG with cached Box-Muller Gaussian sampling.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
    spare_normal: Option<f64>,
}

impl SplitMix64 {
    /// Initializes a deterministic PRNG from `seed`.
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    /// Generates the next uniform 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Generates a uniform `f64` strictly inside `(0.0, 1.0)` (safe for `ln()`).
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates an independent standard Gaussian sample `N(0, 1)` via Box-Muller.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        let (s, c) = theta.sin_cos();
        self.spare_normal = Some(r * s);
        r * c
    }
}

/// Pure-Rust cyclic symmetric Jacobi eigendecomposition of an `n × n` symmetric matrix `A`.
///
/// Computes orthonormal eigenvectors `B` (stored row-major, columns are eigenvectors) and
/// eigenvalues `lambda` such that `A ≈ B diag(lambda) Bᵀ` and `Bᵀ B ≈ I`.
pub fn jacobi_eigen_symmetric(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(matrix.len(), n * n, "matrix must have length n*n");
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![matrix[0]], vec![1.0]);
    }

    let mut a = matrix.to_vec();
    // Enforce exact symmetry on input copy
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }

    let mut b = vec![0.0; n * n];
    for i in 0..n {
        b[i * n + i] = 1.0;
    }

    const MAX_SWEEPS: usize = 64;
    for sweep in 0..MAX_SWEEPS {
        let mut max_off = 0.0_f64;
        let mut max_diag = 0.0_f64;
        for i in 0..n {
            max_diag = max_diag.max(a[i * n + i].abs());
            for j in (i + 1)..n {
                max_off = max_off.max(a[i * n + j].abs());
            }
        }
        let scale = max_diag.max(1.0);
        if max_off <= 1e-13 * scale {
            break;
        }
        let threshold = if sweep < 3 {
            0.2 * max_off
        } else {
            1e-15 * scale
        };

        for p in 0..(n - 1) {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= threshold {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * n + p] = nrp;
                    a[p * n + r] = nrp;
                    a[r * n + q] = nrq;
                    a[q * n + r] = nrq;
                }

                for r in 0..n {
                    let brp = b[r * n + p];
                    let brq = b[r * n + q];
                    b[r * n + p] = c * brp - s * brq;
                    b[r * n + q] = s * brp + c * brq;
                }
            }
        }
    }

    let eigenvalues: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    (eigenvalues, b)
}

/// Configuration for [`CmaEsOptimizer`].
#[derive(Debug, Clone)]
pub struct CmaEsConfig {
    /// Initial global step size `sigma > 0` (default: `0.5`).
    pub sigma: f64,
    /// Population size `lambda` (`None` uses Hansen's `4 + floor(3 * ln(n))`).
    pub population_size: Option<usize>,
    /// Maximum number of generations (default: `500`).
    pub max_generations: usize,
    /// Maximum number of objective evaluations (default: `5_000`).
    pub max_evals: usize,
    /// Early-stop once `best_fitness <= target_fitness` (default: `1e-9`).
    pub target_fitness: f64,
    /// Early-stop if `sigma` decays below `tol_sigma` (default: `1e-12`).
    pub tol_sigma: f64,
    /// Optional symmetric/asymmetric box bounds `(lo, hi)` clamped onto every candidate coordinate.
    pub bounds: Option<(f64, f64)>,
    /// Deterministic PRNG seed (default: `0xC4A3_5EED_2026_0001`).
    pub seed: u64,
    /// Use diagonal covariance adaptation (`sep-CMA-ES`) instead of full covariance (default: `false`).
    pub diagonal: bool,
}

impl Default for CmaEsConfig {
    fn default() -> Self {
        Self {
            sigma: 0.5,
            population_size: None,
            max_generations: 500,
            max_evals: 5_000,
            target_fitness: 1e-9,
            tol_sigma: 1e-12,
            bounds: None,
            seed: 0xC4A3_5EED_2026_0001,
            diagonal: false,
        }
    }
}

/// Reason why [`CmaEsOptimizer`] terminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmaEsStopReason {
    TargetFitnessReached,
    MaxEvalsReached,
    MaxGenerationsReached,
    SigmaConverged,
}

/// Output summary returned by [`CmaEsOptimizer::minimize`].
#[derive(Debug, Clone)]
pub struct CmaEsResult {
    pub best_params: Vec<f64>,
    pub best_fitness: f64,
    pub initial_fitness: f64,
    pub evals: usize,
    pub generations: usize,
    pub final_sigma: f64,
    pub stop_reason: CmaEsStopReason,
}

/// Stateful Hansen CMA-ES optimizer supporting both ask/tell and single-call minimization.
#[derive(Debug, Clone)]
pub struct CmaEsOptimizer {
    dim: usize,
    config: CmaEsConfig,
    lambda: usize,
    mu: usize,
    weights: Vec<f64>,
    mu_eff: f64,
    c_sigma: f64,
    d_sigma: f64,
    c_c: f64,
    c_1: f64,
    c_mu: f64,
    chi_n: f64,
    eigen_interval: usize,

    mean: Vec<f64>,
    sigma: f64,
    p_sigma: Vec<f64>,
    p_c: Vec<f64>,
    /// Full symmetric covariance matrix `C` (empty when `config.diagonal == true`).
    cov: Vec<f64>,
    /// Orthonormal eigenvector matrix `B` (row-major; empty when `config.diagonal == true`).
    b_mat: Vec<f64>,
    /// Square-root eigenvalues `D` (`D[i] = sqrt(lambda_i)`).
    d_diag: Vec<f64>,
    /// Precomputed `C^{-1/2} = B D^{-1} Bᵀ` (empty when `config.diagonal == true`).
    inv_sqrt_c: Vec<f64>,

    generation: usize,
    evals: usize,
    best_params: Vec<f64>,
    best_fitness: f64,
    rng: SplitMix64,
}

impl CmaEsOptimizer {
    /// Constructs a new deterministic CMA-ES optimizer initialized at `initial_mean`.
    pub fn new(initial_mean: Vec<f64>, config: CmaEsConfig) -> Result<Self, String> {
        let dim = initial_mean.len();
        if dim == 0 {
            return Err("CMA-ES dimension must be >= 1".to_string());
        }
        if !config.sigma.is_finite() || config.sigma <= 0.0 {
            return Err(format!(
                "CMA-ES initial sigma must be finite and > 0, got {}",
                config.sigma
            ));
        }

        let n = dim as f64;
        let default_lambda = (4 + (3.0 * n.ln()).floor().max(0.0) as usize).max(4);
        let lambda = config.population_size.unwrap_or(default_lambda).max(4);
        let mu = (lambda / 2).max(2);

        // Log-linear recombination weights
        let mut weights = Vec::with_capacity(mu);
        let log_denom = ((lambda as f64) + 1.0) * 0.5;
        let mut w_sum = 0.0;
        for i in 0..mu {
            let w = log_denom.ln() - ((i + 1) as f64).ln();
            weights.push(w);
            w_sum += w;
        }
        for w in &mut weights {
            *w /= w_sum;
        }
        let w_sq_sum: f64 = weights.iter().map(|&w| w * w).sum();
        let mu_eff = 1.0 / w_sq_sum;

        // Hansen's canonical step-size & covariance adaptation constants
        let c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n);
        let c_1 = 2.0 / ((n + 1.3).powi(2) + mu_eff);
        let c_mu_raw = 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0).powi(2) + mu_eff);
        let c_mu = c_mu_raw.clamp(0.0, (1.0 - c_1).max(0.0));
        let chi_n = n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));

        // Eigendecomposition refresh interval (always every gen for small dim <= 16)
        let eigen_interval = if config.diagonal || dim <= 16 {
            1
        } else {
            let rate = 10.0 * n * (c_1 + c_mu).max(1e-9);
            (1.0 / rate).floor().max(1.0) as usize
        };

        let (cov, b_mat, inv_sqrt_c) = if config.diagonal {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let mut id = vec![0.0; dim * dim];
            for i in 0..dim {
                id[i * dim + i] = 1.0;
            }
            (id.clone(), id.clone(), id)
        };
        let d_diag = vec![1.0; dim];

        let rng = SplitMix64::new(config.seed);
        let sigma = config.sigma;
        let best_params = initial_mean.clone();

        Ok(Self {
            dim,
            config,
            lambda,
            mu,
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            chi_n,
            eigen_interval,
            mean: initial_mean,
            sigma,
            p_sigma: vec![0.0; dim],
            p_c: vec![0.0; dim],
            cov,
            b_mat,
            d_diag,
            inv_sqrt_c,
            generation: 0,
            evals: 0,
            best_params,
            best_fitness: f64::INFINITY,
            rng,
        })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn population_size(&self) -> usize {
        self.lambda
    }

    #[inline]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    #[inline]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    #[inline]
    pub fn best_params(&self) -> &[f64] {
        &self.best_params
    }

    #[inline]
    pub fn best_fitness(&self) -> f64 {
        self.best_fitness
    }

    #[inline]
    pub fn generation(&self) -> usize {
        self.generation
    }

    #[inline]
    pub fn evals(&self) -> usize {
        self.evals
    }

    /// Returns the current covariance matrix `C` (row-major `n × n`, or empty in diagonal mode).
    pub fn covariance(&self) -> &[f64] {
        &self.cov
    }

    /// Returns current covariance eigenvalues `D²`.
    pub fn eigenvalues(&self) -> Vec<f64> {
        self.d_diag.iter().map(|&d| d * d).collect()
    }

    /// Samples `lambda` candidate parameter vectors from `N(mean, sigma² C)`.
    pub fn ask(&mut self) -> Vec<Vec<f64>> {
        let n = self.dim;
        let mut candidates = Vec::with_capacity(self.lambda);
        let mut dz = vec![0.0; n];

        for _ in 0..self.lambda {
            for j in 0..n {
                dz[j] = self.d_diag[j] * self.rng.next_normal();
            }
            let mut x = vec![0.0; n];
            if self.config.diagonal {
                for i in 0..n {
                    x[i] = self.mean[i] + self.sigma * dz[i];
                }
            } else {
                for i in 0..n {
                    let row_off = i * n;
                    let mut y_i = 0.0;
                    for j in 0..n {
                        y_i += self.b_mat[row_off + j] * dz[j];
                    }
                    x[i] = self.mean[i] + self.sigma * y_i;
                }
            }
            if let Some((lo, hi)) = self.config.bounds {
                for xi in &mut x {
                    *xi = xi.clamp(lo, hi);
                }
            }
            candidates.push(x);
        }

        candidates
    }

    /// Updates internal distribution (`mean`, `sigma`, `p_sigma`, `p_c`, `C`) from evaluated
    /// candidates and their scalar minimization fitness values.
    pub fn tell(&mut self, candidates: &[Vec<f64>], fitnesses: &[f64]) -> Result<(), String> {
        if candidates.len() != fitnesses.len() || candidates.len() < self.mu {
            return Err(format!(
                "CMA-ES tell expects matching candidates/fitnesses of length >= {} (got {}, {})",
                self.mu,
                candidates.len(),
                fitnesses.len()
            ));
        }
        let n = self.dim;
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        order.sort_by(|&a, &b| {
            let fa = sanitize_fitness(fitnesses[a]);
            let fb = sanitize_fitness(fitnesses[b]);
            fa.partial_cmp(&fb)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });

        let best_idx = order[0];
        let gen_best = sanitize_fitness(fitnesses[best_idx]);
        if gen_best < self.best_fitness {
            self.best_fitness = gen_best;
            self.best_params.clone_from(&candidates[best_idx]);
        }

        // 1. Weighted recombination of top-mu parents
        let old_mean = self.mean.clone();
        self.mean.fill(0.0);
        for (rank, &idx) in order.iter().take(self.mu).enumerate() {
            let w = self.weights[rank];
            let cand = &candidates[idx];
            for i in 0..n {
                self.mean[i] += w * cand[i];
            }
        }

        let inv_sigma = 1.0 / self.sigma.max(1e-30);
        let mut y_w = vec![0.0; n];
        for i in 0..n {
            y_w[i] = (self.mean[i] - old_mean[i]) * inv_sigma;
        }

        // 2. Cumulative step-size evolution path `p_sigma`
        let c_s_coeff = (self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff).sqrt();
        if self.config.diagonal {
            for i in 0..n {
                let c_inv_yw = y_w[i] / self.d_diag[i].max(1e-12);
                self.p_sigma[i] = (1.0 - self.c_sigma) * self.p_sigma[i] + c_s_coeff * c_inv_yw;
            }
        } else {
            for i in 0..n {
                let row_off = i * n;
                let mut c_inv_yw = 0.0;
                for j in 0..n {
                    c_inv_yw += self.inv_sqrt_c[row_off + j] * y_w[j];
                }
                self.p_sigma[i] = (1.0 - self.c_sigma) * self.p_sigma[i] + c_s_coeff * c_inv_yw;
            }
        }

        self.generation += 1;
        let ps_norm = self.p_sigma.iter().map(|&x| x * x).sum::<f64>().sqrt();

        // 3. Heaviside stall indicator `h_sigma`
        let decay = 1.0 - (1.0 - self.c_sigma).powi((2 * self.generation) as i32);
        let lhs = ps_norm / decay.max(1e-30).sqrt();
        let rhs = (1.4 + 2.0 / ((n as f64) + 1.0)) * self.chi_n;
        let h_sigma = if lhs < rhs { 1.0 } else { 0.0 };

        // 4. Rank-1 evolution path `p_c`
        let c_c_coeff = (self.c_c * (2.0 - self.c_c) * self.mu_eff).sqrt();
        for i in 0..n {
            self.p_c[i] = (1.0 - self.c_c) * self.p_c[i] + h_sigma * c_c_coeff * y_w[i];
        }

        // 5. Rank-1 + Rank-mu covariance update
        let delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c);
        let c_decay = (1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h).max(0.0);

        if self.config.diagonal {
            // Diagonal covariance `d_diag[i]^2` update (`sep-CMA-ES`)
            let mut diag_c: Vec<f64> = self.d_diag.iter().map(|&d| d * d).collect();
            for i in 0..n {
                let mut rank_mu_i = 0.0;
                for (rank, &idx) in order.iter().take(self.mu).enumerate() {
                    let y_i = (candidates[idx][i] - old_mean[i]) * inv_sigma;
                    rank_mu_i += self.weights[rank] * y_i * y_i;
                }
                let updated = c_decay * diag_c[i]
                    + self.c_1 * self.p_c[i] * self.p_c[i]
                    + self.c_mu * rank_mu_i;
                diag_c[i] = updated.clamp(1e-24, 1e24);
            }
            let max_eig = diag_c.iter().copied().fold(1e-24_f64, f64::max);
            let floor = (max_eig * 1e-14).max(1e-24);
            for i in 0..n {
                self.d_diag[i] = diag_c[i].max(floor).sqrt();
            }
        } else {
            // Full symmetric rank-1 + rank-mu covariance matrix `C`
            let mut ys: Vec<Vec<f64>> = Vec::with_capacity(self.mu);
            for &idx in order.iter().take(self.mu) {
                let cand = &candidates[idx];
                let mut y = Vec::with_capacity(n);
                for i in 0..n {
                    y.push((cand[i] - old_mean[i]) * inv_sigma);
                }
                ys.push(y);
            }

            for i in 0..n {
                for j in i..n {
                    let mut rank_mu_ij = 0.0;
                    for (rank, y) in ys.iter().enumerate() {
                        rank_mu_ij += self.weights[rank] * y[i] * y[j];
                    }
                    let old_c = self.cov[i * n + j];
                    let val = c_decay * old_c
                        + self.c_1 * self.p_c[i] * self.p_c[j]
                        + self.c_mu * rank_mu_ij;
                    let safe_val = if val.is_finite() { val } else { old_c };
                    self.cov[i * n + j] = safe_val;
                    self.cov[j * n + i] = safe_val;
                }
            }

            // Refresh Jacobi eigendecomposition on schedule
            if self.generation % self.eigen_interval == 0 {
                self.refresh_eigen();
            }
        }

        // 6. Step-size update `sigma`
        let exponent =
            ((self.c_sigma / self.d_sigma) * (ps_norm / self.chi_n - 1.0)).clamp(-2.0, 2.0);
        self.sigma = (self.sigma * exponent.exp()).clamp(1e-14, 1e6);

        Ok(())
    }

    /// Recomputes `C = B D² Bᵀ` and `C^{-1/2} = B D^{-1} Bᵀ` with numerical floor guards.
    fn refresh_eigen(&mut self) {
        let n = self.dim;
        let (raw_eigs, b) = jacobi_eigen_symmetric(&self.cov, n);
        let max_eig = raw_eigs
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(1e-24_f64, f64::max)
            .clamp(1e-24, 1e24);
        let min_floor = (max_eig * 1e-14).max(1e-24);

        for i in 0..n {
            let clamped = if raw_eigs[i].is_finite() {
                raw_eigs[i].clamp(min_floor, 1e24)
            } else {
                min_floor
            };
            self.d_diag[i] = clamped.sqrt();
        }
        self.b_mat = b;

        // Recompute C^{-1/2} = B * diag(1 / D) * B^T
        let inv_d: Vec<f64> = self.d_diag.iter().map(|&d| 1.0 / d.max(1e-12)).collect();
        for i in 0..n {
            for j in i..n {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += self.b_mat[i * n + k] * inv_d[k] * self.b_mat[j * n + k];
                }
                self.inv_sqrt_c[i * n + j] = sum;
                self.inv_sqrt_c[j * n + i] = sum;
            }
        }
    }

    /// Runs CMA-ES minimization on an infallible scalar objective `f(x) -> f64`.
    pub fn minimize<F>(&mut self, mut objective: F) -> CmaEsResult
    where
        F: FnMut(&[f64]) -> f64,
    {
        self.minimize_fallible(|x| Ok::<f64, ()>(objective(x)))
            .expect("infallible objective")
    }

    /// Runs CMA-ES minimization on a fallible scalar objective `f(x) -> Result<f64, E>`.
    pub fn minimize_fallible<F, E>(&mut self, mut objective: F) -> Result<CmaEsResult, E>
    where
        F: FnMut(&[f64]) -> Result<f64, E>,
    {
        let init_fit = sanitize_fitness(objective(&self.mean)?);
        self.evals += 1;
        if init_fit < self.best_fitness {
            self.best_fitness = init_fit;
            self.best_params.clone_from(&self.mean);
        }

        let mut stop_reason = CmaEsStopReason::MaxGenerationsReached;
        if self.best_fitness <= self.config.target_fitness {
            return Ok(CmaEsResult {
                best_params: self.best_params.clone(),
                best_fitness: self.best_fitness,
                initial_fitness: init_fit,
                evals: self.evals,
                generations: self.generation,
                final_sigma: self.sigma,
                stop_reason: CmaEsStopReason::TargetFitnessReached,
            });
        }

        for _ in 0..self.config.max_generations {
            if self.evals >= self.config.max_evals {
                stop_reason = CmaEsStopReason::MaxEvalsReached;
                break;
            }
            if self.sigma < self.config.tol_sigma {
                stop_reason = CmaEsStopReason::SigmaConverged;
                break;
            }

            let candidates = self.ask();
            let mut fitnesses = Vec::with_capacity(candidates.len());
            for cand in &candidates {
                let f = sanitize_fitness(objective(cand)?);
                self.evals += 1;
                fitnesses.push(f);
            }

            self.tell(&candidates, &fitnesses)
                .expect("ask/tell population sizes match");

            if self.best_fitness <= self.config.target_fitness {
                stop_reason = CmaEsStopReason::TargetFitnessReached;
                break;
            }
            if self.evals >= self.config.max_evals {
                stop_reason = CmaEsStopReason::MaxEvalsReached;
                break;
            }
            if self.sigma < self.config.tol_sigma {
                stop_reason = CmaEsStopReason::SigmaConverged;
                break;
            }
        }

        Ok(CmaEsResult {
            best_params: self.best_params.clone(),
            best_fitness: self.best_fitness,
            initial_fitness: init_fit,
            evals: self.evals,
            generations: self.generation,
            final_sigma: self.sigma,
            stop_reason,
        })
    }
}

#[inline]
fn sanitize_fitness(f: f64) -> f64 {
    if f.is_finite() {
        f
    } else {
        f64::INFINITY
    }
}
