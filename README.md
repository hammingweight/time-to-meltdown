# Time-to-Meltdown: A Survival Analysis Approach to Toddler Meltdowns

> *"We should treat all the trivial things of life very seriously."*  
> — Oscar Wilde

## Survival Analysis
Survival analysis is the use of statistical techniques to study survival times. However, the methods of survival analysis are applicable to events other than death and, more generally, it can be 
used for other *time-to-event* studies such as organ failure or customer churn. What makes survival analysis particularly interesting is the need to account for incomplete data such as when a 
patient drops out of a study and is lost to follow-up.

In Chapter 8 of ["Grokking Statistics"](https://www.manning.com/books/grokking-statistics), Thomas Nield develops a fun logistic regression model that relates the probability that his toddler will meltdown
to the number of hours without a nap. For 25 days, Nield selected a random time $t$ (in the approximate range of zero to 6.3 hours) and, then, *t* hours after the toddler had woken from a nap recorded
whether his son had experienced a meltdown in the intervening period. Unsurprisingly, it was more likely that he witnessed a meltdown for larger values of *t*. The imput for the logistic regression
classifier is the time *t* and the ouput is the probability of a meltdown.

Time-to-event models usually use the tools of survival analysis rather than vanilla regression methods. In fact, Nield says precisely that on page 245: "We could get more advanced in our modeling and use 
survival analysis techniques that predict the time to a hazard event." Since, it's a fun example to illustrate logistic regression, this repository shamelessly steals Nield's data to demonstrate
the techniques of survival analysis and to compare the resultant model with Nield's logistic regression model. The new model fits a Weibull curve to approximate the time-to-meltdown events. 


## Dataset

The dataset consists of 25 observations from Thomas Nield's *Grokking Statistics* (Chapter 8).

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Status time t (hours)** | 0.1 | 0.5 | 0.7 | 1.2 | 1.2 | 1.5 | 1.6 | 1.9 | 2.5 | 2.5 | 2.7 | 3.2 | 3.3 | 3.7 | 3.8 | 4.1 | 4.5 | 4.5 | 4.5 | 5.0 | 5.1 | 5.6 | 5.7 | 6.2 | 6.3 |
| **Meltdown observed** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

**Summary:** 16 meltdowns observed (64%), 9 right-censored observations (36%).
## Checking out and running the code
Ideally you'll have [`anaconda`](https://www.anaconda.com/download) installed to run this.

```
git clone https://github.com/hammingweight/time-to-meltdown.git
cd time-to-meltdown/
conda env create -f environment.yml 
conda activate time-to-meltdown
python meltdown.py 
```

If the code runs successfully, five graphs should be displayed.

### Survival Probability (Figure 1)
We have only a single record per day indicating whether an event happened by (not at) a specified time; i.e. even if a meltdown happened we do not have the precise time at which
the event happened. This is known as *current status data* or *case I interval censoring* and we cannot plot Kaplan-Meier survival curves based on the precise time of an event,
instead we need to plot lower and upper estimates of survival probabilities based on the assumption that an event happened at time 0 or that the event happened immediately before we checked
the event status. Figure 1 plots lower and upper bound event probabilities and then assumes that the non-parametric probability can be modelled by a Weibull distribution.

![Probabilty of survival](./meltdown_survival.png)

The Weibull distribution is parameterized by:
- **Scale parameter (λ)**: 3.4956 hours
- **Shape parameter (ρ)**: 4.7563

The probability that a meltdown has **not** occurred by time *t* is $S(t) = e^{-(t/3.4956)^{4.7563}}$

### Cumulative Event Function (Figure 2)
Figure 2 shows the cumulative probability of a meltdown by time $t$ for both the Weibull distribution and Nield's logistic regression distribution.

![Cumulative distribution function](./meltdown_cdf.png)

Visually the Weibull and logistic regression CDFs look similar although the equations defining them are not obviously similar.

The Weibull CDF: $1 - e^{-(t/3.4956)^{4.7563}}$

The logistic regression CDF: $\frac{1}{1 + e^{7.0587 - 2.2047 \cdot t}}$

### Hazard Rate (Figure 3)
The shape parameter ρ > 1 indicates an **increasing hazard rate**: the longer the toddler remains awake, the higher the instantaneous risk of a meltdown.
$h(t) = \frac{\rho}{\lambda} \left(\frac{t}{\lambda}\right)^{\rho - 1} = \frac{4.7563}{3.4956} \left(\frac{t}{3.4956}\right)^{3.7563}$ is shown in figure 3.

![Hazard rate](./meltdown_hazard.png)

### Probability Density Functions (Figure 4)
While the CDFs for the Weibull and logistic regressions appear very similar, the underlying probability density functions are less similar as seen
in figure 4.

![Probability density functions](./meltdown_pdf.png)

### Mean time to Meltdown Confidence Intervals (Figure 5)

![Mean time to Meltdown CI](./meltdown_bootstrap.png)
