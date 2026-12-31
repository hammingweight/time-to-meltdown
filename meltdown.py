import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings
from lifelines import KaplanMeierFitter, WeibullFitter
from lifelines.exceptions import ApproximationWarning, StatisticalWarning
from scipy.special import gamma
from sklearn.linear_model import LogisticRegression


np.random.seed(42)

# Fix QT problems when running in a Conda environment
os.environ.pop("SESSION_MANAGER", None)
os.environ["QT_LOGGING_RULES"] = "qt.qpa.theme.gnome=false"

# Suppress both Hessian-related warnings during bootstrap
warnings.filterwarnings("ignore", category=ApproximationWarning)
warnings.filterwarnings("ignore", category=StatisticalWarning)

# fmt: off
# 1. The Data (from Grokking Statistics, Chapter 8)
T = np.array([0.1, 0.5, 0.7, 1.2, 1.2, 1.5, 1.6, 1.9,
              2.5, 2.5, 2.7, 3.2, 3.3, 3.7, 3.8, 4.1,
              4.5, 4.5, 4.5, 5.0, 5.1, 5.6, 5.7, 6.2, 6.3])

E = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
              1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0,
              1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

# fmt: on
# 2. Formulate as Current Status (Interval) Censoring
lower_bound = np.where(E == 1.0, 0.0, T)
upper_bound = np.where(E == 1.0, T, np.inf)

df = pd.DataFrame({
    'lower_bound': lower_bound,
    'upper_bound': upper_bound
})

# Create a timeline that extends to the maximum observed time
timeline = np.linspace(0, max(T) + 0.5, 200)

# 3. Fit the survival analysis models
kmf = KaplanMeierFitter()
kmf.fit_interval_censoring(
    lower_bound=df['lower_bound'], 
    upper_bound=df['upper_bound'],
    timeline=timeline
)

wf = WeibullFitter()
wf.fit_interval_censoring(
    lower_bound=df['lower_bound'], 
    upper_bound=df['upper_bound'],
    timeline=timeline
)

# 4. Fit Nield's logistic regression model
x_lr = T.reshape(-1, 1)  # Reshape for sklearn
y_lr = E
model = LogisticRegression(C=np.inf, solver='lbfgs')
model.fit(x_lr, y_lr)

b1 = model.coef_.flatten()[0]
b0 = model.intercept_.flatten()[0]

# Generate logistic sigmoid curve
x_logistic = np.linspace(0, max(T) + 0.5, 200)
y_logistic = 1.0 / (1.0 + np.exp(-(b0 + b1 * x_logistic)))

# ============================================================
# PLOT 1: Survival Function (Probability of NO meltdown)
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 6))

kmf.plot_survival_function(
    ax=ax1,
    label="Turnbull Estimator (Interval-Censored KM)", 
    color="#1f77b4",
    linewidth=2
)

wf.plot_survival_function(
    ax=ax1,
    label="Weibull Parametric Fit", 
    color="#d62728", 
    linestyle="--",
    linewidth=2,
    ci_show=False
)

ax1.set_title("Time-to-Meltdown: Survival Probability vs. Elapsed Time", fontsize=14)
ax1.set_xlabel("Elapsed Time (hours)", fontsize=12)
ax1.set_ylabel("Probability of No Meltdown (Survival)", fontsize=12)
ax1.legend(loc="lower left", fontsize=11)
ax1.grid(True, alpha=0.3)
fig1.tight_layout()
fig1.savefig("meltdown_survival.png", dpi=150, bbox_inches="tight")

# 5. Print Model Summaries
print("\n--- Weibull Model Summary ---")
wf.print_summary()

print(f"\nWeibull Scale Parameter (λ): {wf.lambda_:,.4f}")
print(f"Weibull Shape Parameter (ρ): {wf.rho_:,.4f}")

print(f"\n--- Logistic Regression Coefficients ---")
print(f"Intercept (b0): {b0:.4f}")
print(f"Coefficient (b1): {b1:.4f}")

# ============================================================
# PLOT 2: Cumulative Distribution Function (CDF)
# ============================================================
fig2, ax2 = plt.subplots(figsize=(10, 6))

kmf.plot_cumulative_density(
    ax=ax2,
    label="Turnbull Estimator (Interval-Censored KM)", 
    linewidth=2
)

wf.plot_cumulative_density(
    ax=ax2,
    label="Weibull Parametric Fit", 
    linestyle="--",
    linewidth=2,
    ci_show=False
)

# Add Nield's logistic regression sigmoid
ax2.plot(x_logistic, y_logistic, 
         color="#2ca02c",
         linestyle=":", 
         linewidth=2,
         label="Logistic Regression (Nield)")

# Add the raw data points (binary observations)
# E=1 (meltdown observed): point at (T, 1)
# E=0 (no meltdown by T): point at (T, 0)
ax2.scatter(T, E, 
            color="black", 
            s=40, 
            alpha=0.6,
            edgecolors="white",
            linewidth=0.5,
            zorder=5,
            label="Observed data (0 = no meltdown, 1 = meltdown)")

# Set colors for the lifelines curves
lines = ax2.get_lines()
if len(lines) >= 2:
    lines[0].set_color("#1f77b4")  # Blue for KM
    lines[1].set_color("#d62728")  # Red for Weibull

ax2.set_title("Time-to-Meltdown: Cumulative Probability of Meltdown", fontsize=14)
ax2.set_xlabel("Elapsed Time (hours)", fontsize=12)
ax2.set_ylabel("Probability of Meltdown by Time t (CDF)", fontsize=12)
ax2.legend(loc="upper left", fontsize=11)
ax2.grid(True, alpha=0.3)
fig2.tight_layout()

# Save fig2 as PNG
fig2.savefig("meltdown_cdf.png", dpi=150, bbox_inches="tight")
print("Saved CDF plot to meltdown_cdf.png")

# ============================================================
# PLOT 3: Hazard Function (Instantaneous Risk)
# ============================================================
fig3, ax3 = plt.subplots(figsize=(10, 6))

# Weibull hazard function: h(t) = (ρ/λ) * (t/λ)^(ρ-1)
t_hazard = np.linspace(0.01, max(T) + 0.5, 200)  # Start at 0.01 to avoid division by zero
hazard_weibull = (wf.rho_ / wf.lambda_) * (t_hazard / wf.lambda_) ** (wf.rho_ - 1)

ax3.plot(t_hazard, hazard_weibull,
         color="#d62728",
         linewidth=2,
         label="Weibull Hazard Rate")

ax3.set_title("Time-to-Meltdown: Instantaneous Hazard Rate", fontsize=14)
ax3.set_xlabel("Elapsed Time (hours)", fontsize=12)
ax3.set_ylabel("Hazard Rate (meltdowns per hour)", fontsize=12)
ax3.legend(loc="upper left", fontsize=11)
ax3.grid(True, alpha=0.3)
fig3.tight_layout()

# Save fig3 as PNG
fig3.savefig("meltdown_hazard.png", dpi=150, bbox_inches="tight")
print("Saved hazard plot to meltdown_hazard.png")

# ============================================================
# Logistic distribution parameters (for PDF calculation)
# ============================================================
# From logistic regression: log(p/(1-p)) = b0 + b1*t
# Convert to logistic CDF: F(t) = 1/(1 + exp(-(t-μ)/s))
# Where: s = 1/b1 and μ = -b0/b1
logistic_scale = 1 / b1
logistic_location = -b0 / b1

# ============================================================
# PLOT 4: Probability Density Functions (PDFs)
# ============================================================
fig4, ax4 = plt.subplots(figsize=(10, 6))

# Weibull PDF: f(t) = (ρ/λ) * (t/λ)^(ρ-1) * exp(-(t/λ)^ρ)
t_pdf = np.linspace(0.01, max(T) + 0.5, 200)
pdf_weibull = ((wf.rho_ / wf.lambda_) * 
               (t_pdf / wf.lambda_) ** (wf.rho_ - 1) * 
               np.exp(-(t_pdf / wf.lambda_) ** wf.rho_))

# Logistic PDF: f(t) = exp(-(t-μ)/s) / (s * (1 + exp(-(t-μ)/s))²)
z = (t_pdf - logistic_location) / logistic_scale
pdf_logistic = np.exp(-z) / (logistic_scale * (1 + np.exp(-z)) ** 2)

ax4.plot(t_pdf, pdf_weibull, 
         color="#d62728",
         linewidth=2,
         label=f"Weibull (ρ={wf.rho_:.2f}, λ={wf.lambda_:.2f})")

ax4.plot(t_pdf, pdf_logistic, 
         color="#2ca02c",
         linestyle=":",
         linewidth=2,
         label=f"Logistic (μ={logistic_location:.2f}, s={logistic_scale:.2f})")

ax4.set_title("Time-to-Meltdown: Probability Density Functions", fontsize=14)
ax4.set_xlabel("Elapsed Time (hours)", fontsize=12)
ax4.set_ylabel("Probability Density", fontsize=12)
ax4.legend(loc="upper left", fontsize=11)
ax4.grid(True, alpha=0.3)
fig4.tight_layout()

# Save fig4 as PNG
fig4.savefig("meltdown_pdf.png", dpi=150, bbox_inches="tight")
print("Saved PDF plot to meltdown_pdf.png")

# ============================================================
# Calculate Mean and Standard Deviation
# ============================================================

# Weibull distribution
# Mean: λ * Γ(1 + 1/ρ)
# Variance: λ² * [Γ(1 + 2/ρ) - (Γ(1 + 1/ρ))²]
weibull_mean = wf.lambda_ * gamma(1 + 1/wf.rho_)
weibull_variance = wf.lambda_**2 * (gamma(1 + 2/wf.rho_) - gamma(1 + 1/wf.rho_)**2)
weibull_std = np.sqrt(weibull_variance)

# Logistic distribution (underlying logistic regression)
# From coefficients: log(p/(1-p)) = b0 + b1*t
# Convert to logistic CDF: F(t) = 1/(1 + exp(-(t-μ)/s))
# Where: s = 1/b1 and μ = -b0/b1
logistic_scale = 1 / b1
logistic_location = -b0 / b1

# Logistic distribution formulas
# Mean: μ
# Variance: (π²/3) * s²
logistic_mean = logistic_location
logistic_variance = (np.pi**2 / 3) * logistic_scale**2
logistic_std = np.sqrt(logistic_variance)

print("\n" + "="*60)
print("MEAN TIME TO MELTDOWN AND STANDARD DEVIATION")
print("="*60)

print(f"\nWeibull Model:")
print(f"  Mean time to meltdown: {weibull_mean:.3f} hours")
print(f"  Standard deviation:    {weibull_std:.3f} hours")

print(f"\nLogistic Regression Model:")
print(f"  Mean time to meltdown: {logistic_mean:.3f} hours")
print(f"  Standard deviation:    {logistic_std:.3f} hours")

print(f"\nDifference in means: {abs(weibull_mean - logistic_mean):.3f} hours")
print("="*60)

# ============================================================
# BOOTSTRAP: Confidence Intervals for Mean Time to Meltdown
# ============================================================
from tqdm import tqdm

n_bootstrap = 1000
weibull_means_boot = []
logistic_means_boot = []

print("\nRunning bootstrap (this may take a moment)...")

for _ in tqdm(range(n_bootstrap)):
    # Resample with replacement
    idx = np.random.choice(len(T), size=len(T), replace=True)
    T_boot = T[idx]
    E_boot = E[idx]

    # Formulate as interval censoring for Weibull
    lb_boot = np.where(E_boot == 1.0, 0.0, T_boot)
    ub_boot = np.where(E_boot == 1.0, T_boot, np.inf)

    # Refit Weibull
    try:
        wf_boot = WeibullFitter()
        wf_boot.fit_interval_censoring(lower_bound=lb_boot, upper_bound=ub_boot)
        weibull_means_boot.append(wf_boot.lambda_ * gamma(1 + 1/wf_boot.rho_))
    except Exception:
        pass  # Skip failed fits

    # Refit logistic
    try:
        model_boot = LogisticRegression(C=np.inf, solver='lbfgs')
        model_boot.fit(T_boot.reshape(-1, 1), E_boot)
        b1_boot = model_boot.coef_.flatten()[0]
        b0_boot = model_boot.intercept_.flatten()[0]
        logistic_means_boot.append(-b0_boot / b1_boot)
    except Exception:
        pass

# Compute 95% CIs
weibull_means_arr = np.array(weibull_means_boot)
logistic_means_arr = np.array(logistic_means_boot)

weibull_ci = np.percentile(weibull_means_arr, [2.5, 97.5])
logistic_ci = np.percentile(logistic_means_arr, [2.5, 97.5])

print(f"\n--- Bootstrap Results (n={len(weibull_means_arr)} successful fits) ---")
print(f"Weibull mean:   {np.mean(weibull_means_arr):.3f} hours "
      f"(95% CI: [{weibull_ci[0]:.3f}, {weibull_ci[1]:.3f}])")
print(f"Logistic mean:  {np.mean(logistic_means_arr):.3f} hours "
      f"(95% CI: [{logistic_ci[0]:.3f}, {logistic_ci[1]:.3f}])")

# ============================================================
# PLOT 5: Bootstrap Distribution of Mean Time to Meltdown
# ============================================================
fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(14, 5))

# Left: Weibull bootstrap distribution
ax5a.hist(weibull_means_arr, bins=30, color="#d62728", alpha=0.7, edgecolor="black")
ax5a.axvline(np.mean(weibull_means_arr), color="black", linestyle="-",
             linewidth=2, label=f"Mean = {np.mean(weibull_means_arr):.2f}h")
ax5a.axvline(weibull_ci[0], color="black", linestyle="--",
             linewidth=1.5, label=f"95% CI [{weibull_ci[0]:.2f}, {weibull_ci[1]:.2f}]")
ax5a.axvline(weibull_ci[1], color="black", linestyle="--", linewidth=1.5)
ax5a.set_title("Weibull Model\nBootstrap Distribution of Mean Time to Meltdown", fontsize=12)
ax5a.set_xlabel("Mean Time to Meltdown (hours)", fontsize=11)
ax5a.set_ylabel("Frequency", fontsize=11)
ax5a.legend(loc="upper right", fontsize=10)
ax5a.grid(True, alpha=0.3)

# Right: Logistic bootstrap distribution
ax5b.hist(logistic_means_arr, bins=30, color="#2ca02c", alpha=0.7, edgecolor="black")
ax5b.axvline(np.mean(logistic_means_arr), color="black", linestyle="-",
             linewidth=2, label=f"Mean = {np.mean(logistic_means_arr):.2f}h")
ax5b.axvline(logistic_ci[0], color="black", linestyle="--",
             linewidth=1.5, label=f"95% CI [{logistic_ci[0]:.2f}, {logistic_ci[1]:.2f}]")
ax5b.axvline(logistic_ci[1], color="black", linestyle="--", linewidth=1.5)
ax5b.set_title("Logistic Regression Model\nBootstrap Distribution of Mean Time to Meltdown", fontsize=12)
ax5b.set_xlabel("Mean Time to Meltdown (hours)", fontsize=11)
ax5b.set_ylabel("Frequency", fontsize=11)
ax5b.legend(loc="upper right", fontsize=10)
ax5b.grid(True, alpha=0.3)

fig5.tight_layout()

# Save fig5 as PNG
fig5.savefig("meltdown_bootstrap.png", dpi=150, bbox_inches="tight")
print("Saved bootstrap plot to meltdown_bootstrap.png")


plt.show()
