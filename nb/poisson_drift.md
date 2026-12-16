---
jupyter:
  jupytext:
    formats: ipynb,md
    split_at_heading: true
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.6
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

# Smoothing That Adapts

Suppose that in each period we observe a count, $x_t$, from a Poisson distribution with rate $\lambda_t$.
And suppose we have reason to think that this rate holds steady for a while, then drifts to a new level, then holds steady again.
After each period, we want an estimate of the current rate.

A common approach to problems like this is exponential smoothing, but that forces a tradeoff: if it responds quickly to drift, it's noisy when the rate is steady; if it's smooth when the rate is steady, it lags during drift. What we want is a smoothing parameter that changes -- small when the rate is steady and large when it's moving. How can we get one?

That's my summary of this [question from Cross Validated](https://stats.stackexchange.com/questions/679995), the statistics Q&A site:

> Consider a Poisson process where the parameter experiences periods of relatively steady-state followed by periods of drift, with the requirement to estimate this parameter after regular time periods. For parameter estimation I first considered double exponential smoothing, however I was not impressed with the performance for this particular application. My primary dissatisfaction with this method was that if the parameters are set to encourage a quick response during transition periods then the periods of steady-state are noisy, and vice versa.
>
> Next I considered a Bayesian approach where a gamma conjugate prior with hyperparameters $\alpha$ and $\beta$ was used to model the Poisson rate parameter $\lambda_t$. [...] If one defines the mean of the prior distribution to equal the parameter value in the previous time step, then $\alpha/\beta = \lambda_{t-1}$. [...] If $\beta$ is a positive constant then one sees this is exponential smoothing for the mean of the posterior distribution, i.e. back to step one.
>
> However, this naturally leads one to consider if one can put a distribution on the hyperparameter(s) to reflect a changing value for the "exponential smoothing parameter". [...]
>
> Bottom line, is there a way to use the information in the Poisson distribution and the sample $x_t$ to update the exponential smoothing parameter using a Bayesian or other (preferably analytical) approach?

OP's derivation is correct; it shows why their Bayesian update turned back into exponential smoothing. In this notebook, I'll show:

1. What the hyperparameter $\beta$ means, and why a gamma prior alone can't make the smoothing weight respond to the data.
2. A model where the amount of change is itself uncertain, which makes the weight adapt.
3. How much better that does than exponential smoothing on simulated data.

To get a weight that adapts, the model has to say that the amount of change is itself uncertain -- in OP's terms, a distribution over $\beta$ rather than a fixed value. The model I'll use allows for two kinds of periods, steady and drifting, and works out from the data which kind we're in. With this model, the weight is small when the rate is steady and goes up when a drift starts. In the simulation, its errors in steady periods are about 35% smaller than those of the best-tuned exponential smoothing, and close to those of an oracle that knows when each steady stretch began. During drifts it does about as well.

<!-- #region tags=["remove-print"] -->
[Click here to run this notebook on Colab](https://colab.research.google.com/github/AllenDowney/DataQnA/blob/main/nb/poisson_drift.ipynb).
<!-- #endregion -->

<!-- #region tags=["remove-print"] -->
I'll download a utilities module with some of my frequently-used functions, and then import the libraries we'll need.
<!-- #endregion -->

```python tags=["remove-print", "hide-cell"]
from os.path import basename, exists

def download(url):
    filename = basename(url)
    if not exists(filename):
        from urllib.request import urlretrieve

        local, _ = urlretrieve(url, filename)
        print("Downloaded " + str(local))
    return filename

download('https://github.com/AllenDowney/DataQnA/raw/main/nb/utils.py');
```

```python tags=["remove-print", "hide-cell"]
import numpy as np
np.set_printoptions(legacy='1.25')
import matplotlib.pyplot as plt
import pandas as pd

from utils import decorate
```

## The simulation

OP didn't provide data, so I'll simulate series where we know the true rate. Each series has 400 periods. The rate starts at 100 counts per period and alternates between steady stretches of 40 to 100 periods and drifts of 10 to 30 periods. Each drift multiplies or divides the rate by a factor between 1.3 and 2, moving linearly from the old level to the new one; if that would take the rate outside the range from 40 to 300, it goes the other way.

```python
T = 400
LAM0, LAM_MIN, LAM_MAX = 100.0, 40.0, 300.0
STEADY, DRIFT, FACTOR = (40, 100), (10, 30), (1.3, 2.0)


def simulate(rng):
    """Return the true rate, a boolean array marking drift periods, and the counts."""
    lam = np.empty(T)
    drifting = np.zeros(T, dtype=bool)
    t, level = 0, LAM0
    while t < T:
        n = rng.integers(STEADY[0], STEADY[1] + 1)
        lam[t : t + n] = level
        t += n
        if t >= T:
            break
        n = rng.integers(DRIFT[0], DRIFT[1] + 1)
        factor = rng.uniform(*FACTOR)
        target = level * factor if rng.random() < 0.5 else level / factor
        if not LAM_MIN <= target <= LAM_MAX:
            target = level / factor if target > level else level * factor
        path = level + (target - level) * np.arange(1, n + 1) / n
        m = min(n, T - t)
        lam[t : t + m] = path[:m]
        drifting[t : t + m] = True
        t += n
        level = target
    return lam, drifting, rng.poisson(lam)
```

I'll make 20 series for choosing the parameters of each method, and 100 more for comparing them. A single series has only about four drifts, so comparing methods on one series would be mostly noise.

```python
def make_set(seed_seq, n):
    series = [simulate(np.random.default_rng(s)) for s in seed_seq.spawn(n)]
    lam, drifting, x = (np.array(a) for a in zip(*series))
    return lam, drifting, x


train_ss, test_ss = np.random.SeedSequence(679995).spawn(2)
lam_train, drift_train, x_train = make_set(train_ss, 20)
lam_test, drift_test, x_test = make_set(test_ss, 100)
```

Here's the first test series, which I'll use for the examples. The shaded regions are the drifts.

```python
lam0, drift0, x0 = lam_test[0], drift_test[0], x_test[0]
periods = np.arange(T)


def shade_drift(drifting=drift0):
    for t in np.flatnonzero(drifting):
        plt.axvspan(t - 0.5, t + 0.5, color="C1", alpha=0.12, lw=0)


def plot_truth():
    shade_drift()
    plt.plot(periods, x0, ".", ms=3, color="0.6", label="counts")
    plt.plot(periods, lam0, color="k", lw=1, label="true rate")
```

```python
plt.figure(figsize=(8, 3.5))
plot_truth()
decorate(xlabel="Period", ylabel="Count")
```

The rate drifts down twice and then up once. Within the steady stretches the counts vary a lot -- the standard deviation of a Poisson count with mean 100 is 10 -- so a single count is not a precise estimate of the rate.

## Exponential smoothing and the tradeoff

Exponential smoothing estimates the rate with a weighted average of the latest count and the previous estimate:

$$\hat\lambda_t = \alpha x_t + (1 - \alpha) \hat\lambda_{t-1}$$

Double exponential smoothing (Holt's method) adds a trend that is updated the same way, with a second parameter. StatsModels provides both, as `SimpleExpSmoothing` and `Holt`. I'll start each one at the first count.

```python
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt


def ses(x, alpha):
    """Simple exponential smoothing of one series; returns the estimates."""
    model = SimpleExpSmoothing(x.astype(float), initialization_method="known", initial_level=x[0])
    return model.fit(smoothing_level=alpha, optimized=False).level
```

Here are the results with a small and a large value of $\alpha$.

```python
plt.figure(figsize=(8, 3.5))
plot_truth()
for alpha in [0.05, 0.4]:
    plt.plot(periods, ses(x0, alpha), label=f"α = {alpha}")
decorate(xlabel="Period", ylabel="Count")
```

That's OP's complaint. With $\alpha = 0.05$ the estimates are smooth during steady stretches, but they lag far behind during drifts. With $\alpha = 0.4$ they keep up with drifts, but during steady stretches they wander by 5 or 10 percent.

## The conjugate update

Now let's look at OP's Bayesian version. If the prior distribution of $\lambda_t$ is a gamma distribution with shape $\alpha$ and rate $\beta$, and we observe one count $x_t$, the posterior is a gamma distribution with shape $\alpha + x_t$ and rate $\beta + 1$, so the posterior mean is

$$\frac{\alpha + x_t}{\beta + 1}$$

If we choose the prior so its mean is the previous estimate, $\alpha / \beta = \lambda_{t-1}$, the posterior mean is

$$\frac{\beta}{\beta + 1} \lambda_{t-1} + \frac{1}{\beta + 1} x_t$$

which is exponential smoothing with weight $1 / (\beta + 1)$.

So what is $\beta$? Each observation adds 1 to the rate parameter, so $\beta$ is the number of observations' worth of information the prior contains. With the mean fixed, it controls how sure we are about $\lambda_t$ before we see $x_t$: the prior variance is $\lambda_{t-1} / \beta$. That's the key to OP's question. How much weight the new count should get depends on how sure we are about the rate before we see it, and that depends on how much the rate might have changed since the last period.

OP's update keeps the mean of the previous posterior but throws away its precision, replacing it with a fixed $\beta$. A better approach carries the posterior forward through a model of how the rate changes. A classic way to do that with the gamma distribution is a **discount filter** ([Smith and Miller, 1986](https://doi.org/10.1111/j.2517-6161.1986.tb01392.x); [Harvey and Fernandes, 1989](https://doi.org/10.1080/07350015.1989.10509750)): if the posterior after period $t-1$ has shape $a$ and rate $b$, the prior for period $t$ has shape $\omega a$ and rate $\omega b$, where $\omega$ is between 0 and 1. That keeps the mean the same and inflates the variance by a factor of $1/\omega$, to reflect our uncertainty about how much the rate has changed. Then we update with the new count as before. In OP's notation, the prior for period $t$ has $\alpha = \omega a$ and $\beta = \omega b$: the same mean as OP's prior, but with $\beta$ carried forward from the previous posterior instead of fixed.

```python
from scipy import stats
from scipy.special import digamma, gammaln


def nb_logpmf(x, a, b):
    """Log probability of x if x ~ Poisson(lam) and lam ~ Gamma(a, rate b)."""
    return (gammaln(a + x) - gammaln(a) - gammaln(x + 1)
            + a * np.log(b / (b + 1)) - x * np.log(b + 1))


def discount_filter(x, omega, level=0.9):
    """Run the discount filter on a series or a batch of series.

    Returns a dict of arrays: est, lo, hi, forecast, logpred, weight.
    """
    x = np.atleast_2d(x).astype(float)
    n = len(x)
    a, b = np.full(n, 0.01), np.full(n, 0.01)    # nearly flat starting prior
    keys = ["est", "lo", "hi", "forecast", "logpred", "weight"]
    out = {k: np.full(x.shape, np.nan) for k in keys}
    q = (1 - level) / 2
    for t in range(x.shape[1]):
        a, b = omega * a, omega * b    # carry the posterior forward
        if t > 0:
            out["forecast"][:, t] = a / b
        out["weight"][:, t] = 1 / (b + 1)
        out["logpred"][:, t] = nb_logpmf(x[:, t], a, b)
        a, b = a + x[:, t], b + 1    # update with the new count
        out["est"][:, t] = np.exp(digamma(a) - np.log(b))    # exp of the posterior mean of log(lam), see below
        out["lo"][:, t] = stats.gamma.ppf(q, a, scale=1 / b)
        out["hi"][:, t] = stats.gamma.ppf(1 - q, a, scale=1 / b)
    return out
```

The function returns the estimates and 90% credible intervals, along with the forecast for each period, the probability of each count under the prior predictive distribution, and the smoothing weight, $1 / (\beta + 1)$, where $\beta = \omega b$ is the rate parameter of the prior. For the estimate, I use the exponential of the posterior mean of $\log \lambda$, rather than the posterior mean of $\lambda$, because later I'll measure errors on a log scale, and this is the estimate that minimizes the expected squared error of $\log \lambda$.

That weight is the answer to OP's question about $\beta$. After each period, the rate parameter becomes $b_t = \omega b_{t-1} + 1$, which doesn't depend on the data at all. It converges to $1 / (1 - \omega)$, so the smoothing weight converges to $1 - \omega$. Whatever the counts are, the weight follows the same schedule: once it settles down, this is exponential smoothing again, with weight $1 - \omega$, and OP's fixed $\beta$ corresponds to $\omega / (1 - \omega)$.

We can confirm that by running the filter with $\omega = 0.7$ and comparing it with exponential smoothing with $\alpha = 0.3$.

```python
disc = discount_filter(x0, 0.7)
es = ses(x0, 0.3)
np.abs(disc["est"][0] - es)[20:].max() / es.mean()
```

After the first few periods, they differ by at most 0.2 percent (the small difference is between the posterior mean of the rate and the exponential of the posterior mean of its log).

What the Bayesian version adds is a way to learn the smoothing parameter from the data. The prior predictive distribution of each count is a negative binomial distribution, so the product of these probabilities is the likelihood of $\omega$. Here's the posterior distribution of $\omega$ for the example series, with a uniform prior.

```python
omegas = np.linspace(0.5, 0.995, 100)
loglike = np.array([discount_filter(x0, w)["logpred"][0, 1:].sum() for w in omegas])
posterior = np.exp(loglike - loglike.max())
posterior /= posterior.sum()

plt.plot(omegas, posterior)
decorate(xlabel="ω", ylabel="Posterior probability")
```

```python
omegas[np.argmax(posterior)]
```

The most likely value is about 0.79, which corresponds to a smoothing weight of 0.21. This is one answer to OP's question: it uses the Poisson likelihood and the data to choose the smoothing parameter, all analytically. But it chooses one value for the whole series. A model that says the rate changes by about the same amount every period can only produce a fixed weight. To get a weight that is small when the rate is steady and large when it's moving, we need a model where the amount of change is itself uncertain.

That also answers OP's question about which hyperparameter should vary. With the prior mean fixed at $\lambda_{t-1}$, the one to vary is $\beta$, with $\alpha = \beta \lambda_{t-1}$. If we put a distribution on $\beta$, the prior is a mixture of gamma distributions with the same mean and different precisions. That's not a conjugate prior in the usual sense, because the posterior is not a single gamma distribution, but the update is still simple: each component gets the usual gamma update, and its mixture weight is multiplied by the probability it assigned to the count. A count that surprises the precise components shifts weight toward the vague ones, which move further toward the count -- so the smoothing weight responds to the data. Bayesian online changepoint detection, described in the Discussion, is an exact, analytic version of this idea. Here I'll take a different route, with a model of change that follows OP's description.

## A filter that adapts

The discount filter assumes the rate changes by about the same amount every period. OP's description suggests something different: in some periods the rate doesn't change at all, and in others it moves steadily in one direction -- and we don't know which kind of period we're in. So I'll use a model with two states, steady and drifting, and let the filter infer from the counts which state the rate is in:

- In the steady state, the rate stays the same, except for a small wobble: a random walk in $\log \lambda$ with standard deviation 0.002 per period.
- In the drift state, the log of the rate changes by a slope $s$ each period, plus the same wobble, and the slope can change a little from one period to the next.
- Each period, a steady rate starts drifting with probability $p_{sd}$, with a slope chosen from a normal distribution with standard deviation $\tau$ -- excluding slopes smaller than 0.01 per period, so a drift is distinguishable from a steady rate. A drifting rate becomes steady with probability $p_{ds}$.

The simulated drifts are linear in $\lambda$ rather than $\log \lambda$, but the drifts are short, and the slope can change during a drift, so the difference doesn't matter much. I set the wobble, the minimum slope, and the resolution of the grid by judgment, without tuning them; $\tau$, $p_{sd}$ and $p_{ds}$ are chosen with the training data, below.

Under this model, the posterior distribution is not a gamma distribution, or any other distribution with a formula we can update analytically -- it's a mixture of possibilities for the state and the slope. So we have to compute it numerically.

Since there are only three unknowns -- the state, the log-rate, and the slope -- we can use a grid: for each period, an array with the probability of each combination.

Each period has two steps: a prediction, which moves the probabilities according to the model of change, and an update, which multiplies by the Poisson likelihood of the new count. This is the same idea as the discount filter, with a more flexible model of change.

To make the prediction step simple, I'll make the slopes whole multiples of the spacing of the log-rate grid, so a slope moves probability by a whole number of grid cells.

```python
from scipy.ndimage import convolve1d

DL = 0.005    # grid spacing of log(lam)
LOG_LAM = np.arange(np.log(15), np.log(600) + DL / 2, DL)    # grid of log(lam)
SLOPE_STEPS = np.arange(-24, 25)    # slopes are SLOPE_STEPS * DL, up to about 0.12 per period
SIGMA = 0.002    # sd of the wobble in log(lam) each period
P_STEP = 0.05    # probability the slope moves one grid step up (or down) each period
```

```python
def shift(arr, k):
    """Shift arr along its last axis by k cells, filling with zeros."""
    out = np.zeros_like(arr)
    if k > 0:
        out[..., k:] = arr[..., :-k]
    elif k < 0:
        out[..., :k] = arr[..., -k:]
    else:
        out[:] = arr
    return out


def wobble_kernel():
    """Probabilities of moving m cells, for a normal wobble with sd SIGMA."""
    m = max(1, int(np.ceil(4 * SIGMA / DL)))
    edges = (np.arange(-m, m + 2) - 0.5) * DL    # cell boundaries, halfway between cells -m..m
    kernel = np.diff(stats.norm.cdf(edges, 0, SIGMA))
    return kernel / kernel.sum()
```

The filter works on a batch of series at once, so each array has a leading dimension for the series. The posterior is stored in two arrays: `steady` has the probability of the steady state for each value of log-rate, and `drift` has the probability of the drift state for each slope and log-rate. After each step, the probabilities are normalized to add up to 1.

```python
LAM = np.exp(LOG_LAM)    # grid of lam
KERNEL = wobble_kernel()


def normalize(steady, drift):
    """Scale the probabilities so they add up to 1 for each series."""
    total = steady.sum(axis=-1) + drift.sum(axis=(1, 2))
    return steady / total[:, None], drift / total[:, None, None]


def slope_entry(tau):
    """Distribution of the slope when a drift starts: normal, but at least 2 grid steps."""
    entry = stats.norm.pdf(SLOPE_STEPS * DL, 0, tau)
    entry[np.abs(SLOPE_STEPS) < 2] = 0
    return entry / entry.sum()
```

The prediction step applies the model of change. In the drift state, the slope might move one step up or down. Then each state might switch to the other, and in the drift state the log-rate moves by the slope. Finally, the log-rate in both states gets a small wobble.

```python
def predict(steady, drift, p_sd, p_ds, entry):
    # the slope may move one grid step up or down
    # (at the ends of the slope range, a little probability is lost; normalize restores it)
    moved = (1 - 2 * P_STEP) * drift
    moved[:, 1:] += P_STEP * drift[:, :-1]
    moved[:, :-1] += P_STEP * drift[:, 1:]

    # switch states; in the drift state, log(lam) moves by the slope
    new_steady = (1 - p_sd) * steady + p_ds * drift.sum(axis=1)
    new_drift = np.empty_like(drift)
    for i, j in enumerate(SLOPE_STEPS):
        new_drift[:, i] = shift((1 - p_ds) * moved[:, i] + p_sd * entry[i] * steady, j)

    # the wobble
    new_steady = convolve1d(new_steady, KERNEL, axis=-1, mode="constant")
    new_drift = convolve1d(new_drift, KERNEL, axis=-1, mode="constant")
    return normalize(new_steady, new_drift)
```

The update step multiplies by the Poisson likelihood of the new count, for each value of the rate.

```python
def update(steady, drift, x):
    loglike = x[:, None] * LOG_LAM - LAM
    like = np.exp(loglike - loglike.max(axis=-1, keepdims=True))
    return normalize(steady * like, drift * like[:, None, :])
```

After each step, we summarize the distribution. From the prior (after the prediction step), we get the forecast. From the posterior (after the update), we get the estimate, a credible interval, and the probability that the rate is drifting.

```python
def summarize_prior(steady, drift):
    """Return the forecast, the mean of the prior distribution of lam."""
    prior = steady + drift.sum(axis=1)
    return prior @ LAM


def estimate(steady, drift):
    """Return the exponential of the posterior mean of log(lam)."""
    post = steady + drift.sum(axis=1)
    return np.exp(post @ LOG_LAM)


def summarize_posterior(steady, drift, level):
    """Return the estimate, a credible interval, and the probability of the drift state."""
    post = steady + drift.sum(axis=1)
    cdf = np.cumsum(post, axis=-1)
    q = (1 - level) / 2
    lo = LAM[np.argmax(cdf >= q, axis=-1)]
    hi = LAM[np.argmax(cdf >= 1 - q, axis=-1)]
    return estimate(steady, drift), lo, hi, drift.sum(axis=(1, 2))
```

To compare with the discount filter, we also want the smoothing weight: how much the estimate moves for each unit of change in the count. Because the posterior is a mixture, the weight isn't a simple function of the prior, so I'll measure it directly: starting from the same prior, update with a count one higher and one lower than the one we saw, and see how much the estimate changes.

```python
def smoothing_weight(steady, drift, x):
    """Change in the estimate per unit change in the count, from the same prior."""
    up = estimate(*update(steady, drift, x + 1))
    down = estimate(*update(steady, drift, x - 1))
    return (up - down) / 2
```

Here's the filter, which puts these steps together. It starts in the steady state, with a uniform distribution of log-rate.

```python
def grid_filter(x, tau, p_sd, p_ds, level=0.9):
    """Run the grid filter on a series or a batch of series.

    Returns a dict of arrays: forecast, weight, est, lo, hi, p_drift.
    """
    x = np.atleast_2d(x).astype(float)
    n = len(x)
    entry = slope_entry(tau)
    steady = np.full((n, len(LOG_LAM)), 1 / len(LOG_LAM))
    drift = np.zeros((n, len(SLOPE_STEPS), len(LOG_LAM)))

    keys = ["forecast", "weight", "est", "lo", "hi", "p_drift"]
    out = {k: np.full(x.shape, np.nan) for k in keys}
    for t in range(x.shape[1]):
        if t > 0:
            steady, drift = predict(steady, drift, p_sd, p_ds, entry)
            out["forecast"][:, t] = summarize_prior(steady, drift)
            out["weight"][:, t] = smoothing_weight(steady, drift, x[:, t])
        steady, drift = update(steady, drift, x[:, t])
        est, lo, hi, p_drift = summarize_posterior(steady, drift, level)
        out["est"][:, t], out["lo"][:, t], out["hi"][:, t], out["p_drift"][:, t] = est, lo, hi, p_drift
    return out
```

## Choosing the parameters

Each method has parameters: $\alpha$ for exponential smoothing, a level and a trend parameter for Holt's method, $\omega$ for the discount filter, and $\tau$, $p_{sd}$ and $p_{ds}$ for the grid filter. To treat them the same way, I'll choose each method's parameters to make its one-step forecasts as good as possible for the 20 training series. To measure the quality of a forecast, I'll use the Poisson deviance, which measures how far each count is from its forecast, taking into account that larger counts vary more. The first 20 periods of each series are left out of all the measurements, because every method needs a few periods to get started.

```python
BURN = 20


def deviance(x, forecast):
    """Mean Poisson deviance of one-step forecasts."""
    x, mu = x[:, BURN:].astype(float), forecast[:, BURN:]
    xlogx = np.where(x > 0, x * np.log(np.maximum(x, 1) / mu), 0.0)
    return np.mean(2 * (xlogx - (x - mu)))
```

To choose the parameters, and later to trace the whole tradeoff, we'll run exponential smoothing and Holt's method thousands of times on 120 series. StatsModels fits one series at a time, which would take several minutes, so here are versions that run a batch of series at once. Each returns the estimates and the one-step forecasts; Holt's estimates are floored at 0.5 so we can take logs.

```python
def exp_smooth(x, alpha):
    """Simple exponential smoothing. Returns the estimates and the one-step forecasts."""
    x = np.atleast_2d(x).astype(float)
    est = np.empty_like(x)
    forecast = np.full_like(x, np.nan)
    s = x[:, 0].copy()
    est[:, 0] = s
    for t in range(1, x.shape[1]):
        forecast[:, t] = s
        s = alpha * x[:, t] + (1 - alpha) * s
        est[:, t] = s
    return est, forecast


def holt(x, alpha, smoothing_trend):
    """Holt's method, starting with level x[0] and trend 0."""
    x = np.atleast_2d(x).astype(float)
    est = np.empty_like(x)
    forecast = np.full_like(x, np.nan)
    level, trend = x[:, 0].copy(), np.zeros(len(x))
    est[:, 0] = level
    for t in range(1, x.shape[1]):
        forecast[:, t] = level + trend
        new = alpha * x[:, t] + (1 - alpha) * (level + trend)
        trend = smoothing_trend * (new - level) + (1 - smoothing_trend) * trend
        level = new
        est[:, t] = level
    floor = 0.5    # keep the estimates positive so we can take logs
    return np.maximum(est, floor), np.maximum(forecast, floor)
```

They give the same results as StatsModels:

```python
fit = Holt(x0.astype(float), initialization_method="known", initial_level=x0[0], initial_trend=0.0)
fit = fit.fit(smoothing_level=0.2, smoothing_trend=0.05, optimized=False)
np.allclose(fit.level, holt(x0, 0.2, 0.05)[0][0]), np.allclose(ses(x0, 0.3), exp_smooth(x0, 0.3)[0][0])
```

Now the parameters. Exponential smoothing and the discount filter are fast, so we can try a lot of values.

```python
alphas = np.linspace(0.01, 0.5, 50)
dev = [deviance(x_train, exp_smooth(x_train, a)[1]) for a in alphas]
alpha_best = alphas[np.argmin(dev)]

dev = [deviance(x_train, discount_filter(x_train, w)["forecast"]) for w in omegas]
omega_best = omegas[np.argmin(dev)]

holt_alphas = np.linspace(0.02, 0.6, 30)
holt_trends = np.concatenate([[0, 0.001, 0.002, 0.003, 0.004], np.linspace(0.005, 0.3, 30)])
holt_params = [(a, tr) for a in holt_alphas for tr in holt_trends]
dev = [deviance(x_train, holt(x_train, a, tr)[1]) for a, tr in holt_params]
holt_best = holt_params[np.argmin(dev)]

alpha_best, omega_best, holt_best
```

The best value of $\alpha$ for exponential smoothing is 0.33, and the best value of $\omega$ is 0.675, which corresponds to almost the same weight, $1 - \omega = 0.325$. For Holt's method, the best trend parameter is 0: the trend doesn't improve the forecasts, so the best version of Holt's method is simple exponential smoothing.

The best value of $\omega$ by this criterion, 0.675, is lower than the most likely value for the example series, 0.79. I use the same criterion for all methods, including exponential smoothing, which has no likelihood. And the best value of $\omega$ varies from one series to another, depending on how often the rate changes -- which is another sign that one fixed weight doesn't fit this kind of data.

The grid filter is slower, so I'll try a smaller set of values. I'll fix $\tau$ at 0.03; in a larger search, other values made little difference, and the best values of the switching probabilities were in the interior of a wider range.

```python
import itertools

grid_params = list(itertools.product([0.03], [0.01, 0.02, 0.04], [0.05, 0.1]))
dev = [deviance(x_train, grid_filter(x_train, *p)["forecast"]) for p in grid_params]
grid_best = grid_params[np.argmin(dev)]
grid_best
```

The best values are $p_{sd} = 0.02$ and $p_{ds} = 0.05$. Those are about what we would expect: in the simulation, steady stretches last 70 periods on average and drifts last 20, which correspond to switching probabilities of 0.014 and 0.05.

Now let's see what the grid filter does with the example series.

```python
grid0 = grid_filter(x0, *grid_best)
disc0 = discount_filter(x0, omega_best)
```

```python
plt.figure(figsize=(8, 3.5))
plot_truth()
plt.plot(periods, grid0["est"][0], color="C3", label="grid filter")
plt.fill_between(periods, grid0["lo"][0], grid0["hi"][0], color="C3", alpha=0.2, lw=0)
plt.plot(periods, disc0["est"][0], color="C2", alpha=0.6, label="discount filter")
decorate(xlabel="Period", ylabel="Count")
```

During the steady stretches, the estimates from the grid filter are much smoother than the estimates from the discount filter (which are nearly the same as exponential smoothing). During drifts, they are about as quick to respond. The shaded region shows the 90% credible interval from the grid filter.

The following figure shows why. The top panel shows the smoothing weight for each filter -- for the grid filter, the measured change in the estimate per unit change in the count. The bottom panel shows the posterior probability that the rate is drifting, according to the grid filter.

```python
fig, axes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)

plt.sca(axes[0])
shade_drift()
plt.plot(periods, grid0["weight"][0], color="C3", label="grid filter")
plt.plot(periods, disc0["weight"][0], color="C2", label="discount filter")
decorate(ylabel="Smoothing weight", ylim=[0, 0.8])

plt.sca(axes[1])
shade_drift()
plt.plot(periods, grid0["p_drift"][0], color="C3")
decorate(xlabel="Period", ylabel="P(drifting)", ylim=[0, 1])
```

The weight from the discount filter settles at 0.325 and stays there. The weight from the grid filter is below 0.1 during most of each steady stretch, so each new count moves the estimate less, and it jumps to 0.4 or 0.5 when a drift starts, because the filter sees counts that are inconsistent with a steady rate. That's the adaptive smoothing parameter OP was looking for, and it comes from the model, not from a prior on $\beta$.

It's not perfect. It takes a few periods to recognize that a drift has started, so the estimates lag a little at the beginning of each drift. And there are a few false alarms, like the ones near periods 30 and 340, where a run of high or low counts makes a drift look likely for a few periods. During a false alarm the weight briefly rises to 0.5 or more, so for a few periods the estimates are noisier than exponential smoothing.

## Comparison

Now let's compare the methods on the 100 test series. I'll measure the error of each estimate on a log scale, so that a 5% error counts the same whether the rate is 50 or 250, and compute the root mean squared error separately for steady and drift periods. The steady stretches right after drifts count as steady, so a method that overshoots at the end of a drift is penalized.

```python
def log_rmse(est, lam=lam_test, drifting=drift_test):
    """RMSE of log(est) - log(lam), for steady and drift periods."""
    err = (np.log(est) - np.log(lam))[:, BURN:]
    d = drifting[:, BURN:]
    return np.sqrt(np.mean(err[~d] ** 2)), np.sqrt(np.mean(err[d] ** 2))


def coverage(out, lam=lam_test, drifting=drift_test):
    """Fraction of 90% credible intervals that contain the true rate, for steady and drift periods."""
    inside = ((out["lo"] <= lam) & (lam <= out["hi"]))[:, BURN:]
    d = drifting[:, BURN:]
    return inside[~d].mean(), inside[d].mean()
```

```python
disc_test = discount_filter(x_test, omega_best)
grid_test = grid_filter(x_test, *grid_best)
```

```python
results = pd.DataFrame(
    {
        "exponential smoothing": log_rmse(exp_smooth(x_test, alpha_best)[0]),
        "Holt": log_rmse(holt(x_test, *holt_best)[0]),
        "discount filter": log_rmse(disc_test["est"]),
        "grid filter": log_rmse(grid_test["est"]),
    },
    index=["steady", "drift"],
).T
results.round(3)
```

The first three are nearly identical, as we expect, since they are all doing exponential smoothing with about the same weight. In drift periods, the grid filter is about as good as the others; in steady periods, its errors are about 35% smaller.

That comparison uses the parameters chosen with the training data. To see the whole tradeoff, let's run exponential smoothing and Holt's method with every combination of parameters on the test series, and plot the error in steady periods against the error in drift periods. This gives them every advantage, since we're choosing the best settings with the data we use to evaluate them. For reference, I'll also compute the error of an estimator we can't actually use: an oracle that knows when each steady stretch began, and estimates the rate by averaging the counts since then. It's not a strict lower bound, since a filter can also use counts from the end of the previous drift, but it's a hard benchmark, because it uses information no real filter has.

```python
def pareto(points):
    """The points that aren't beaten on both coordinates by any other point, sorted."""
    points = np.asarray(points)
    keep = []
    for p in points:
        dominated = np.all(points <= p, axis=1) & np.any(points < p, axis=1)
        if not dominated.any():
            keep.append(tuple(p))
    return np.array(sorted(keep))


es_points = pareto([log_rmse(exp_smooth(x_test, a)[0]) for a in alphas])
holt_points = pareto([log_rmse(holt(x_test, a, tr)[0]) for a, tr in holt_params])
```

```python
def oracle_steady_rmse(x=x_test, lam=lam_test, drifting=drift_test):
    """Error in steady periods of the mean of the counts since the steady stretch began."""
    errors = []
    for xi, lami, di in zip(x, lam, drifting):
        start = 0
        for t in range(T):
            if di[t]:
                start = t + 1
            elif t >= BURN:
                errors.append(np.log(xi[start : t + 1].mean()) - np.log(lami[t]))
    return np.sqrt(np.mean(np.square(errors)))


oracle = oracle_steady_rmse()
oracle
```

```python
plt.figure(figsize=(9, 4.5))
plt.plot(*es_points.T, color="C0", label="exponential smoothing, all α")
plt.plot(*holt_points.T, color="C1", label="Holt, all settings")
plt.axvline(oracle, color="0.5", ls=":", label="oracle, steady periods")
plt.plot(*results.loc["exponential smoothing"], "o", color="C0", label="exponential smoothing, tuned")
plt.plot(*results.loc["discount filter"], "^", color="C2", label="discount filter, tuned")
plt.plot(*results.loc["grid filter"], "*", ms=14, color="C3", label="grid filter, tuned")
decorate(xlabel="RMSE of log rate, steady periods", ylabel="RMSE of log rate, drift periods", legend=False)
plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
plt.tight_layout()
```

The curves show the tradeoff OP described: with exponential smoothing or Holt's method, we can reduce the error in steady periods only by increasing the error during drifts. The grid filter is well to the left of the curves. At the same error in drift periods, its error in steady periods is much smaller than what any setting of exponential smoothing can achieve, and not much more than the oracle's.

Holt's method can do better than exponential smoothing during drifts: the lower end of its curve gets down to about 0.055. But it does that only with larger errors in steady periods, about 0.052. By the one-step deviance, that trade isn't worth making, which is why the tuned trend parameter is 0.

Finally, let's see whether the credible intervals are right.

```python
pd.DataFrame(
    {"discount filter": coverage(disc_test), "grid filter": coverage(grid_test)},
    index=["steady", "drift"],
).T.round(2)
```

In steady periods, the 90% intervals contain the true rate about 96% of the time, so they are a little too wide. During drifts they contain it only 83% (discount filter) and 78% (grid filter) of the time, so they are too narrow: both filters lag during drifts, so their intervals are centered on a level the rate has already left.

## Discussion

To answer OP's questions:

The hyperparameter $\beta$ is the prior's effective sample size: with the prior mean set to the previous estimate, it says how many observations' worth of information we carry forward, and the smoothing weight is $1 / (\beta + 1)$. So choosing the smoothing parameter is the same as deciding how sure we are about the rate before we see the next count, which depends on how much it might have changed.

With a single gamma distribution, the weight can't respond to the data. The discount filter carries the posterior forward, and we can learn the best value of $\omega$ from the data, but the weight follows a fixed schedule and converges to $1 - \omega$, so it is exponential smoothing again.

A weight that responds to the data needs a model where the amount of change is uncertain, so the posterior is a mixture: probably steady, possibly drifting. Then a surprising count moves probability toward the drift state, which increases the weight, and a run of unsurprising counts moves it back. The grid filter here does that. In the simulation, it beats the tradeoff: it is almost as precise as an oracle when the rate is steady and as responsive as tuned exponential smoothing when it drifts.

OP asked for an analytic approach. The grid filter isn't analytic, but it is exact up to the resolution of the grid, and fast enough for one series. There are two analytic alternatives:

- Bayesian online changepoint detection ([Adams and MacKay, 2007](https://doi.org/10.48550/arXiv.0710.3742)) assumes the rate is constant between changepoints. With the Poisson-gamma pair, it is exact and analytic: it keeps a posterior distribution over the time since the last change, and for each possible time, a gamma posterior computed from the counts since then. Since $\beta$ is the number of counts in that gamma posterior, the distribution of time since the last change is a distribution over $\beta$, updated after each period -- which is what OP asked for. The exact version keeps one gamma distribution for each possible time since the last change, so the cost grows with the length of the series unless unlikely ones are pruned. It is well suited to abrupt changes; it treats a gradual drift as a series of small changes, so it may lag.

- Running several discount filters with different values of $\omega$ and averaging their estimates, weighted by how well each has predicted the recent counts Each step is analytic. [West and Harrison (1997)](https://doi.org/10.1007/b98971) call these multi-process models; [Raftery, Kárný and Ettler (2010)](https://doi.org/10.1198/TECH.2009.08104) call the approach dynamic model averaging.

A few other things to consider:

- The trend. Holt's method can track a drift because it has a trend term. In this simulation, the trend reduced the errors during drifts, but it increased them more in steady periods, so the forecast error was smallest with no trend at all. The grid filter has a trend too, in the drift state, but it can turn it off when the rate is steady.

- How much there is to gain depends on how noisy the counts are. With counts around 100, a drift of 30% stands out from the noise within a few periods. With counts around 20, the noise hides the drifts longer; I tried that version of the simulation, and exponential smoothing was closer to the best possible estimates, so there was less to gain from adapting.

- How closely the model matches the process. The grid filter's model -- steady stretches and drifts that start and stop at random -- is close to the way I generated the data, and exponential smoothing has no such advantage. So I tried two other simulations, with 40 series each, keeping the parameters of the grid filter as tuned. When the changes were abrupt, with drifts of 1 or 2 periods, the grid filter's error in steady periods was 0.042, compared with 0.058 for exponential smoothing with $\alpha = 0.33$; during the changes, both had errors around 0.3. When the drifts were slow, lasting 40 to 80 periods, the advantage was smaller: the grid filter's errors were 0.030 in steady periods and 0.052 during drifts, compared with 0.035 and 0.050 for exponential smoothing with $\alpha = 0.2$. With $\alpha = 0.1$, exponential smoothing matched the grid filter in steady periods, but its error during drifts was 0.073. A slow drift is harder to tell apart from a steady rate, so there is less for the filter to work with.

- Overdispersion. If the counts vary more than a Poisson distribution predicts, even when the rate is steady, every filter here will mistake noise for change. Replacing the Poisson likelihood with a negative binomial, with a dispersion parameter estimated from the data, would address that.

- If the estimates don't have to be made in real time, using the counts after each period as well as before -- smoothing rather than filtering -- gives better estimates of past rates, especially around the beginning and end of each drift.

*A note on the discount filter: it works well as a filter, but as a model of how rates change it has a strange property -- the rates it generates converge to 0 ([Grunwald, Hamza and Hyndman, 1997](https://doi.org/10.1111/1467-9868.00086)). That's one more reason to think of it as a way to compute a weighted average, rather than as a description of the process.*

*A note on AI use: This notebook was developed primarily by Claude Code, with guidance and revisions by Allen Downey.*

[*Data Q&A: Answering the real questions with Python*](https://allendowney.github.io/DataQnA/index.html)

Copyright 2026 [Allen B. Downey](https://allendowney.com)

License: [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/)
