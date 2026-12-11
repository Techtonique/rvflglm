"""Coverage of the Laplace posterior intervals: well-specified truth vs the motor simulator.

Usage: python benchmarks/bayesian_coverage.py  (about 1 minute on CPU)
"""
import numpy as np, warnings, time
warnings.simplefilter("ignore")
from rvflglm import RVFLPoissonRegressor, RVFLGammaRegressor
from rvflglm.datasets import simulate_motor_portfolio

# ---- 1. Well-specified: truth = RVFL-GLM with coefficients drawn from the prior
def well_specified(family_cls, n, reps=30, prior_sd=0.15):
    coverage, widths = [], []
    for rep in range(reps):
        rng = np.random.default_rng(100 + rep)
        X = rng.normal(size=(n, 6)); X_test = rng.normal(size=(2000, 6))
        template = family_cls(n_hidden=60, alpha=1.0, weight_scale=2.0, hidden_inputs="all", max_inputs_per_unit=2,
                              compute_covariance=False, seed=7).fit(X, np.ones(n))  # fixes the basis
        beta = rng.normal(0, prior_sd, len(template.coefficients_)); beta[-1] = -1.5 if family_cls is RVFLPoissonRegressor else 7.0
        design = lambda A: np.asarray(template._design(A), float)
        mu, mu_test = np.exp(design(X) @ beta), np.exp(design(X_test) @ beta)
        if family_cls is RVFLPoissonRegressor:
            w = rng.uniform(0.2, 1, n); y = rng.poisson(mu * w) / w
        else:
            w = np.ones(n); y = rng.gamma(2.0, mu / 2.0)
        model = family_cls(n_hidden=60, alpha="evidence", weight_scale=2.0, max_inputs_per_unit=2, seed=7).fit(X, y, sample_weight=w)
        lower, upper = model.predict_interval(X_test, 0.95, kind="mean")
        coverage.append(np.mean((mu_test >= lower) & (mu_test <= upper))); widths.append(np.median((upper - lower) / mu_test))
    return np.mean(coverage), np.percentile(coverage, [10, 90]), np.mean(widths)

for cls, n in [(RVFLPoissonRegressor, 20000), (RVFLGammaRegressor, 5000)]:
    t = time.time(); cov, band, width = well_specified(cls, n)
    print(f"well-specified {cls.__name__[4:-9]:<8} n={n}: 95% credible coverage of true mu = {cov:.3f} "
          f"(10-90% over reps {band.round(3)}), median relative width {width:.3f}  [{time.time()-t:.0f}s]")

# ---- 2. Misspecified: motor simulator, nonlinearity 0.5
p = simulate_motor_portfolio(150_000, nonlinearity=0.5, seed=3); X = p.features.to_numpy()
rng = np.random.default_rng(0); idx = rng.permutation(len(X)); train, test = idx[:120_000], idx[120_000:]
sparse = dict(hidden_inputs="continuous", max_inputs_per_unit=2, weight_scale=2.0, alpha="evidence")
rate = p.claim_counts / p.exposure
t = time.time(); freq = RVFLPoissonRegressor(**sparse).fit(X[train], rate[train], sample_weight=p.exposure[train])
lower, upper = freq.predict_interval(X[test], 0.95, kind="mean")
truth = p.true_frequency[test]
print(f"\nmotor frequency: alpha_={freq.alpha_:.2e}, edf={freq.effective_degrees_of_freedom_:.0f}, "
      f"evidence updates={len(freq.evidence_history_)} [{time.time()-t:.0f}s]")
print(f"  95% credible coverage of true mu: {np.mean((truth>=lower)&(truth<=upper)):.3f}; "
      f"median relative width {np.median((upper-lower)/truth):.3f}")
for name, mask in [("youngest decile", X[test, 0] <= np.quantile(X[test, 0], 0.1)),
                   ("riskiest decile", truth >= np.quantile(truth, 0.9))]:
    print(f"  coverage, {name}: {np.mean((truth[mask]>=lower[mask])&(truth[mask]<=upper[mask])):.3f}")

c = p.claim_counts > 0; s_train, s_test = train[c[train]], test[c[test]]
sev = np.where(c, p.claim_amounts / np.maximum(p.claim_counts, 1), 1.0); cnt = p.claim_counts.astype(float)
severity = RVFLGammaRegressor(**sparse).fit(X[s_train], sev[s_train], sample_weight=cnt[s_train])
lo_y, hi_y = severity.predict_interval(X[s_test], 0.9, kind="observation", sample_weight=cnt[s_test], seed=1)
lo_m, hi_m = severity.predict_interval(X[s_test], 0.95, kind="mean")
print(f"\nmotor severity: alpha_={severity.alpha_:.2e}, dispersion={severity.dispersion_:.2f}, n_train={len(s_train)}")
print(f"  90% posterior predictive coverage of observed y: {np.mean((sev[s_test]>=lo_y)&(sev[s_test]<=hi_y)):.3f}")
print(f"  95% credible coverage of true mu: {np.mean((p.true_severity[s_test]>=lo_m)&(p.true_severity[s_test]<=hi_m)):.3f}")
