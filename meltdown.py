import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, WeibullFitter
from sklearn.linear_model import LogisticRegression

# 1. The Data (from Grokking Statistics, Chapter 8)
T = np.array([0.1, 0.5, 0.7, 1.2, 1.2, 1.5, 1.6, 1.9,
              2.5, 2.5, 2.7, 3.2, 3.3, 3.7, 3.8, 4.1,
              4.5, 4.5, 4.5, 5.0, 5.1, 5.6, 5.7, 6.2, 6.3])

E = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
              1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0,
              1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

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
         color="#2ca02c",  # Green
         linestyle=":", 
         linewidth=2,
         label="Logistic Regression (Nield)")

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
fig2.savefig("meltdown_cdf.png", dpi=150, bbox_inches="tight")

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

plt.show()

# 5. Print Model Summaries
print("\n--- Weibull Model Summary ---")
wf.print_summary()

print(f"\nWeibull Scale Parameter (λ): {wf.lambda_:,.4f}")
print(f"Weibull Shape Parameter (ρ): {wf.rho_:,.4f}")

print(f"\n--- Logistic Regression Coefficients ---")
print(f"Intercept (b0): {b0:.4f}")
print(f"Coefficient (b1): {b1:.4f}")
