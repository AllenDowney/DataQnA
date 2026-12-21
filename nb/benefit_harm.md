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

# Regions of Benefit and Harm

When a new treatment works better than the old one but also causes more harm, we have to decide whether the benefit is worth the harm. Testing the two outcomes separately doesn't answer that question: it gives one answer about benefit and another about harm. If we estimate the two effects jointly, we can compute the probability that the pair of effects falls in a region where the benefit outweighs the harm -- for example, the region where each additional harm is offset by at least one additional benefit.

That's my summary of this [question from Cross Validated](https://stats.stackexchange.com/questions/680020), the statistics Q&A site:

> I am looking for examples of Bayesian analyses (ideally RCTs) where two outcomes are evaluated jointly ($\theta_1$ effect on $X_1$ and $\theta_2$ effect on $X_2$) and some region of harm or region of benefit is defined. Ideally not separately but in a 2-dimensional way [...] where a larger positive effect on one outcome can be balanced with a lower one on the other outcome.
>
> To clarify, a concrete example: $\theta_1$ is the difference in proportion of toxicities between two treatments. $\theta_2$ is the difference in proportion of some type of response. Now we might accept somewhat higher toxicity ($\theta_1>0$) if it also comes with better efficacy ($\theta_2>0$). E.g. if for each additional positive response, we would also allow an additional toxicity-event, we would evaluate something like $P(\theta_2 - \theta_1 > 0)$.
>
> [...] I do understand the basic thinking behind this and how a joint Bayesian analysis on $X_1$ and $X_2$ allows the evaluation of e.g. a posterior probability $P(\theta_1 + \theta_2 > 0)$, but I need some firmer theoretical guidance on such joint analyses and some examples in later stage RCTs.

OP asked for published examples and theory, and I'll provide some in the discussion at the end. But it's also useful to work through an example, so in this notebook I'll:

1. Use data from a published randomized trial, where the treatment improved one outcome and worsened another.
2. Compute the posterior distribution of the two treatment effects, and the probability of several regions, including OP's.
3. Show how the probability of net benefit depends on the weight we give the harm, and how this analysis relates to choosing the treatment with the highest expected utility.

The example comes from [Shaffer and Watterberg (2006)](https://doi.org/10.1186/1471-2288-6-48), which does almost exactly what OP describes. They report a 72% probability of net benefit if one additional harm is offset by one additional benefit. I'll get about the same number with an exact posterior distribution, and their normal approximation turns out to be good for this region, but not as good for regions defined by the harm alone.

<!-- #region tags=["remove-print"] -->
[Click here to run this notebook on Colab](https://colab.research.google.com/github/AllenDowney/DataQnA/blob/main/nb/benefit_harm.ipynb).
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

## The data

The PROPHET study was a multicenter randomized trial that compared low-dose hydrocortisone with placebo in extremely low birth weight infants, to prevent chronic lung disease ([Watterberg et al. 2004](https://doi.org/10.1542/peds.2004-1159)).
The benefit outcome was survival without supplemental oxygen at 36 weeks postmenstrual age.
Enrollment stopped at 360 infants because of an increase in spontaneous gastrointestinal (GI) perforation with hydrocortisone.

Shaffer and Watterberg analyze the subgroup of infants exposed to chorioamnionitis, which the trial identified in advance as a subgroup of interest, where the benefit was larger.
Their Table 1 reports the number of infants in each group who survived without supplemental oxygen, the number who had a GI perforation, and the number who had both.
From those numbers, we can sort each infant into one of four outcomes.

```python
outcomes = ['benefit only', 'harm only', 'both', 'neither']

counts = pd.DataFrame(
    [[18, 1, 0, 57], [25, 5, 3, 40]],
    index=['placebo', 'hydrocortisone'],
    columns=outcomes,
)
counts['total'] = counts.sum(axis=1)
counts
```

In each group, the proportion with the benefit includes the "benefit only" and "both" outcomes, and the proportion with the harm includes "harm only" and "both".

```python
summary = pd.DataFrame({
    'benefit': (counts['benefit only'] + counts['both']) / counts['total'],
    'harm': (counts['harm only'] + counts['both']) / counts['total'],
})
summary.round(3)
```

With hydrocortisone, 38% of infants survived without supplemental oxygen, compared with 24% with placebo.
But 11% had a GI perforation, compared with 1%.
So one outcome favors hydrocortisone and the other favors placebo, and to decide whether the treatment is better overall, we have to consider them together.

These data are a small subgroup of a trial that was stopped early, so I'm using them to demonstrate the method, not to draw a clinical conclusion.

## The model

I'll use $\theta_E$ for the difference in the probability of benefit (hydrocortisone minus placebo) and $\theta_T$ for the difference in the probability of harm.
To estimate them jointly, I'll model the four outcomes in each group: each infant has one of the four outcomes, with probabilities $\pi_1, \pi_2, \pi_3, \pi_4$ that we want to estimate.
With a Dirichlet prior on these probabilities, the posterior distribution is also Dirichlet, with parameters equal to the prior parameters plus the counts.

Modeling the four outcomes, rather than the two proportions separately, keeps track of the infants who had both outcomes, so the model can capture any association between benefit and harm within an infant.
And in the last section, we'll see an example where the "both" outcome matters.

For the prior, I'll use a uniform Dirichlet distribution, with all parameters equal to 1.
Shaffer and Watterberg's analysis assumes a flat prior, so this choice makes it easier to compare our results with theirs.

The following function draws a sample from the posterior distribution of the four probabilities in one group, and returns the probabilities of benefit and harm.

```python
def sample_posterior(row, rng, n, alpha=1):
    """Sample the probabilities of benefit and harm in one group."""
    pi = rng.dirichlet(row[outcomes].to_numpy() + alpha, n)
    p_benefit = pi[:, 0] + pi[:, 2]
    p_harm = pi[:, 1] + pi[:, 2]
    return p_benefit, p_harm
```

Now we can draw a sample from each group and compute the differences.

```python
rng = np.random.default_rng(680020)
n = 100_000

p_P, q_P = sample_posterior(counts.loc['placebo'], rng, n)
p_H, q_H = sample_posterior(counts.loc['hydrocortisone'], rng, n)

theta_E = p_H - p_P
theta_T = q_H - q_P
```

Here are the posterior means and 90% credible intervals for the two effects.

```python
def summarize(sample):
    low, high = np.percentile(sample, [5, 95])
    return pd.Series({'mean': np.mean(sample), '5%': low, '95%': high})

pd.DataFrame({
    'theta_E (benefit)': summarize(theta_E),
    'theta_T (harm)': summarize(theta_T),
}).T.round(3)
```

Hydrocortisone probably increases the benefit by about 14 percentage points, but the credible interval is wide, from about 2 to 26.
It increases the risk of GI perforation by about 9 percentage points, from about 2 to 17.

The correlation between the two effects in the posterior distribution is close to zero, which means that the association between benefit and harm within an infant is weak in these data.

```python
np.corrcoef(theta_E, theta_T)[0, 1].round(3)
```

## The benefit-harm plane

The following figure shows a random subset of the posterior sample, with the benefit difference on the horizontal axis and the harm difference on the vertical axis.

```python
def plot_plane(theta_E, theta_T, n_points=4000):
    plt.plot(theta_E[:n_points], theta_T[:n_points], '.', ms=2, alpha=0.3)
    plt.axhline(0, color='gray', lw=0.5)
    plt.axvline(0, color='gray', lw=0.5)
```

```python
plot_plane(theta_E, theta_T)

xs = np.linspace(-0.15, 0.45)
plt.plot(xs, xs, color='C1', label='w = 1')

plt.axhline(0.10, color='C2', ls='--', label='region boundaries')
plt.plot([0.10, 0.10], [-0.05, 0.10], color='C2', ls='--')
plt.plot([0.20, 0.20], [-0.05, 0.10], color='C2', ls='--')

plt.xlim(-0.15, 0.45)
plt.ylim(-0.05, 0.25)
decorate(xlabel='Difference in benefit ($\\theta_E$)',
         ylabel='Difference in harm ($\\theta_T$)')
```

Almost all of the posterior distribution is in the upper right quadrant, where hydrocortisone is better and riskier, so to decide whether it's better overall, we have to trade benefit against harm.
The lines in the figure show two ways to do that, which are the subject of the next section.

## Regions

Shaffer and Watterberg use the dashed lines to divide the plane into four regions, which they describe as a hypothetical example:

- Appreciable risk: $\theta_T > 0.10$.
- If the risk is acceptable ($\theta_T \le 0.10$), hydrocortisone is superior if $\theta_E > 0.20$, there's no conclusion if $0.10 \le \theta_E \le 0.20$, and there's no appreciable benefit if $\theta_E < 0.10$.

These regions set separate thresholds for benefit and harm, so a large benefit can't make up for a harm above the threshold.
The following function computes the probability of each region from a sample.

```python
def region_probs(theta_E, theta_T):
    risk = theta_T > 0.10
    return pd.Series({
        'appreciable risk': np.mean(risk),
        'superior': np.mean(~risk & (theta_E > 0.20)),
        'no conclusion': np.mean(~risk & (theta_E >= 0.10) & (theta_E <= 0.20)),
        'no appreciable benefit': np.mean(~risk & (theta_E < 0.10)),
    })
```

To compare with their results, I'll also implement their approximation: a bivariate normal distribution centered at the observed differences, with the variances and covariance from [Willan, O'Brien and Cook (1997)](https://doi.org/10.1016/S0197-2456(96)00092-X) (the covariance depends on the proportion of infants with both outcomes in each group).

```python
def normal_approx(counts):
    """Mean and covariance matrix of (theta_E, theta_T), as in Shaffer and Watterberg."""
    total = counts['total']
    p = (counts['benefit only'] + counts['both']) / total
    q = (counts['harm only'] + counts['both']) / total
    b = counts['both'] / total

    mean = np.array([p['hydrocortisone'] - p['placebo'],
                     q['hydrocortisone'] - q['placebo']])
    var_E = (p * (1 - p) / total).sum()
    var_T = (q * (1 - q) / total).sum()
    cov = ((b - p * q) / total).sum()
    return mean, np.array([[var_E, cov], [cov, var_T]])
```

```python
mean, cov = normal_approx(counts)
normal_sample = rng.multivariate_normal(mean, cov, n)
```

Here are the region probabilities from the normal approximation, from the Dirichlet posterior, and as reported in the paper (their Table 2).

```python
regions = pd.DataFrame({
    'paper': [0.46, 0.13, 0.27, 0.14],
    'normal approx': region_probs(*normal_sample.T),
    'Dirichlet': region_probs(theta_E, theta_T),
})
regions.round(3)
```

The normal approximation reproduces the paper's numbers, which confirms that I've implemented their method correctly.
The Dirichlet posterior gives a lower probability of appreciable risk, 0.41 compared with 0.46.
The difference comes from the harm outcome: with only 1 perforation in the placebo group and 8 in the hydrocortisone group, the posterior distribution of $\theta_T$ is skewed, which the normal approximation doesn't capture, and the uniform prior pulls the placebo rate up a little.

Now let's consider OP's region, where a larger benefit can compensate for a larger harm.
If one additional harm is offset by $w$ additional benefits, the net benefit is $\theta_E - w \theta_T$, and the region of net benefit is where that's positive.
With $w = 1$ -- one GI perforation for each additional infant who survives without oxygen -- this is OP's $P(\theta_2 - \theta_1 > 0)$, and the region is below the solid line in the figure.

```python
def prob_net_benefit(theta_E, theta_T, w):
    return np.mean(theta_E - w * theta_T > 0)
```

```python
prob_net_benefit(theta_E, theta_T, 1), prob_net_benefit(*normal_sample.T, 1)
```

The Dirichlet posterior gives 0.71 and the normal approximation 0.72, which matches the paper.
So for this region, the normal approximation is good. The net benefit is a linear combination of the two effects, so it is closer to normal than either effect, and the skew in $\theta_T$ matters less.

## The acceptability curve

The weight $w$ is a value judgment, not something we can estimate from the trial, and different people might choose different values.
So rather than report the probability for one value of $w$, we can compute it for a range of values.
For the normal approximation, the net benefit is normal, so we can compute the probability directly.

```python
from scipy.stats import norm

def prob_net_benefit_normal(mean, cov, w):
    a = np.array([1, -w])
    return norm.sf(0, a @ mean, np.sqrt(a @ cov @ a))
```

```python
ws = np.linspace(0, 4, 201)
curve = [prob_net_benefit(theta_E, theta_T, w) for w in ws]
curve_normal = [prob_net_benefit_normal(mean, cov, w) for w in ws]
```

```python
plt.plot(ws, curve, label='Dirichlet posterior')
plt.plot(ws, curve_normal, ls='--', label='Normal approximation')
plt.axhline(0.5, color='gray', lw=0.5)
decorate(xlabel='Benefits needed to offset one harm (w)',
         ylabel='Probability of net benefit',
         ylim=[0, 1])
```

At $w = 0$, the harm doesn't count, so the curve starts at the probability that hydrocortisone increases the benefit.

```python
prob_net_benefit(theta_E, theta_T, 0)
```

As $w$ increases, the probability decreases, and it drops below 0.5 when $w$ is about 1.5, as Shaffer and Watterberg found.
The two curves are close everywhere.

```python
index = np.argmax(np.array(curve) < 0.5)
ws[index]
```

In cost-effectiveness analysis, where the two dimensions are cost and health effect, this kind of curve is called a cost-effectiveness acceptability curve, introduced by [van Hout et al. (1994)](https://doi.org/10.1002/hec.4730030505).
[Stinnett and Mullahy (1998)](https://doi.org/10.1177/0272989X98018002S09) showed that it's the probability that the "net health benefit" is positive -- the same linear combination as OP's -- and recommended reporting results as a function of the weight, rather than putting a distribution on it, because the weight belongs to the decision maker, not the data.

## Probability or expected utility?

The probability of net benefit tells us how sure we can be that the treatment is better, for a given weight.
But it doesn't tell us how much better, and it isn't the same as choosing the treatment with the highest expected utility, which is what Bayesian decision theory recommends.
How are they related?

Suppose we assign a utility to each of the four outcomes: 1 for benefit only, $-w$ for harm only, $1 - w$ for both, and 0 for neither.
Then the utilities are additive -- the value of having both outcomes is the sum of the values of each -- and the expected utility per infant is $p - w q$, where $p$ and $q$ are the probabilities of benefit and harm.
So the difference in expected utility between the treatments is $\theta_E - w \theta_T$, the same net benefit as before.

In that case, OP's region is exactly the set of parameters where hydrocortisone has the higher expected utility.
To choose the treatment with the higher expected utility, we check whether the posterior mean of the net benefit is positive; the probability of the region tells us how confident we can be in that choice.

```python
net_benefit = theta_E - theta_T
np.mean(net_benefit)
```

With $w = 1$, the posterior mean is about 0.05: for every 100 infants treated, about 5 more survive without supplemental oxygen, after subtracting the additional perforations.
And the probability that it is positive is 0.71.

In this example, the posterior distribution of the net benefit is nearly symmetric, so its mean is positive when the probability is greater than 0.5, and the two criteria lead to the same decision.
They differ if we require more certainty before adopting the treatment -- for example, a probability of net benefit greater than 0.9.
A rule like that is reasonable if switching treatments is costly or wrong decisions are worse in one direction than the other, but then those costs should be part of the utility function.

What if the utilities are not additive?
For example, suppose a GI perforation is less serious in an infant who survives without supplemental oxygen, so the utility of having both outcomes is $1 - w/2$ rather than $1 - w$.
Then the expected utility depends on the probability of having both outcomes, not just on $p$ and $q$, so we can't compute it from $\theta_E$ and $\theta_T$ alone.
That's one reason to model the four outcomes.

The following function computes the difference in expected utility, given the utility of each outcome.

```python
def expected_utility_diff(counts, utility, rng, n, alpha=1):
    """Posterior sample of the difference in expected utility."""
    eu = {}
    for group in ['placebo', 'hydrocortisone']:
        pi = rng.dirichlet(counts.loc[group, outcomes].to_numpy() + alpha, n)
        eu[group] = pi @ utility
    return eu['hydrocortisone'] - eu['placebo']
```

Now let's compare additive and non-additive utilities over a range of weights, and find where the posterior mean of the utility difference crosses 0 -- that is, the largest weight for which hydrocortisone is the better choice.

```python
def break_even(utility_func, ws):
    means = [np.mean(expected_utility_diff(counts, utility_func(w), rng, 20_000))
             for w in ws]
    return ws[np.argmax(np.array(means) < 0)]

additive = lambda w: np.array([1, -w, 1 - w, 0])
non_additive = lambda w: np.array([1, -w, 1 - w / 2, 0])

ws2 = np.linspace(0.5, 3, 126)
break_even(additive, ws2), break_even(non_additive, ws2)
```

With additive utilities, hydrocortisone is the better choice for weights up to about 1.5.
With the non-additive utility, it's the better choice up to about 1.9.
So for weights between those values, the decision depends on the utility of the "both" outcome, which the benefit-harm plane doesn't show.

This is the approach of [Lee, Thall, Lim and Msaouel (2022)](https://doi.org/10.1111/rssc.12582), discussed below: instead of defining a region in the space of treatment effects, they define a utility for each combination of outcomes a patient might have, and choose the treatment with the higher expected utility.

## Checking the assumptions

I chose the uniform prior and the four-outcome model before computing anything, but it's useful to check how much the results depend on them.
First, with a Jeffreys prior, which is a Dirichlet distribution with all parameters equal to 1/2:

```python
p_P2, q_P2 = sample_posterior(counts.loc['placebo'], rng, n, alpha=0.5)
p_H2, q_H2 = sample_posterior(counts.loc['hydrocortisone'], rng, n, alpha=0.5)
theta_E2, theta_T2 = p_H2 - p_P2, q_H2 - q_P2

prob_net_benefit(theta_E2, theta_T2, 1), region_probs(theta_E2, theta_T2)['appreciable risk']
```

Second, with separate beta distributions for the probabilities of benefit and harm, which ignores the association between them within an infant:

```python
def sample_separate(row, rng, n):
    total = row['total']
    k_benefit = row['benefit only'] + row['both']
    k_harm = row['harm only'] + row['both']
    p = rng.beta(k_benefit + 1, total - k_benefit + 1, n)
    q = rng.beta(k_harm + 1, total - k_harm + 1, n)
    return p, q

p_P3, q_P3 = sample_separate(counts.loc['placebo'], rng, n)
p_H3, q_H3 = sample_separate(counts.loc['hydrocortisone'], rng, n)
theta_E3, theta_T3 = p_H3 - p_P3, q_H3 - q_P3

prob_net_benefit(theta_E3, theta_T3, 1), region_probs(theta_E3, theta_T3)['appreciable risk']
```

Neither choice changes the results much: in both cases, the probability of net benefit with $w = 1$ is about 0.72, compared with 0.71, and the probability of appreciable risk is about 0.42, compared with 0.41.
The association between benefit and harm within an infant is weak in these data, so modeling the four outcomes hardly matters here; it would matter more if the harm were more common (or less) among patients who also benefit.

## Discussion

OP asked for examples and theoretical guidance.
Here are the examples I found:

- [Shaffer and Watterberg (2006)](https://doi.org/10.1186/1471-2288-6-48) is the source of the example in this notebook, and it does almost exactly what OP describes, with data from a randomized trial. They plot the joint distribution of the benefit and harm differences, compute the probability of regions in the plane, and compute the probability of positive net benefit as a function of the weight. Their analysis is Bayesian, but minimally: they use a normal approximation to the posterior distribution with a flat prior. As we've seen, the approximation is good for the net benefit, but not as good for regions defined by the harm alone, when the harm is rare.

- [Lee, Thall, Lim and Msaouel (2022)](https://doi.org/10.1111/rssc.12582) reanalyze a Phase III randomized trial (CALGB 40503) comparing letrozole plus bevacizumab with letrozole alone in advanced breast cancer: the combination improved progression-free survival but caused more toxicity. They fit a Bayesian model to both outcomes and choose the treatment with the higher expected utility, using a utility function elicited from oncologists that depends on the patient's age. They find that the combination is preferable for patients up to about age 70, and letrozole alone for older patients. This example uses expected utility rather than regions, but it is about the same trade-off, in a later-stage trial.

For theory, the most developed literature on this kind of analysis is in health economics, where the two dimensions are cost and health effect, rather than harm and benefit:

- [van Hout et al. (1994)](https://doi.org/10.1002/hec.4730030505) introduced the cost-effectiveness plane and the acceptability curve: the probability that the pair of effects falls below a line through the origin, as a function of the line's slope. Their example is a randomized Phase II trial.

- [Stinnett and Mullahy (1998)](https://doi.org/10.1177/0272989X98018002S09) proposed net health benefit, a linear combination like OP's, and explained why it is easier to work with than a ratio of the two effects: the meaning of a ratio depends on the quadrant the effects are in, so its distribution is hard to interpret when the effects might have either sign.

In this notebook, I computed the probability of the region and the expected utility from the same posterior distribution, but they answer different questions:

- For a given weight, the probability of net benefit tells us how confident we can be that the treatment is better. The acceptability curve shows how that confidence depends on the weight.

- The expected utility tells us which treatment to choose, given a utility function. If the utilities are additive, the two approaches agree about the sign of the net benefit; if not, the region in the benefit-harm plane can't capture the trade-off, and we have to model the joint outcomes.

A few other points:

- The thresholds and weights should be chosen before seeing the data. van Hout et al. make this point about the acceptability curve: otherwise, it is too easy to find a weight that gives the desired answer after the fact. Reporting the whole curve avoids choosing one.

- Modeling the four outcomes keeps the association between benefit and harm within patients. It hardly mattered in this example, but it's needed to compute expected utility when the utilities aren't additive.

*A note on AI use: This notebook was developed primarily by Claude Code, with guidance and revisions by Allen Downey.*

[*Data Q&A: Answering the real questions with Python*](https://allendowney.github.io/DataQnA/index.html)

Copyright 2026 [Allen B. Downey](https://allendowney.com)

License: [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/)
