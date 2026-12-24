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

# Are Those Clusters Real?

A clustering algorithm always finds clusters, so when we apply one to real data, we have to ask whether the groups it finds tell us something about the world or only something about the algorithm. The usual way to check is to compare the clustering with clusterings of simulated data that have no groups. But that test is only as good as its power: if it can't detect groups we know are there, failing to find any doesn't mean much.

That's my summary of this [question from Cross Validated](https://stats.stackexchange.com/questions/680050), the statistics Q&A site:

> I have street flood sensor data for 179 sites in New York City (each site has 3 or more recorded floods, 3,477 floods in total). I want to group the sites by *how* they flood, for a descriptive dashboard (not predicting anything). Basically I am trying to see whether any grouping gives distinct, stable, and physically meaningful insight beyond slicing a narrow continuum.
>
> [...] I clustered the flood events first, then group the sites by their mix of flood types [...] coastal-storm floods [...] summer rain floods [...] dry-weather floods [...] I counted each site's floods of each type [...] Then I shrank the shares toward the citywide mix with 3 pseudo-floods [...] took centered log ratios, and standardized. [...] k-means with k = 3 on that [...]
>
> Does the second approach give real grouping, or is it a side effect of the two-step design? [...] Should I report soft memberships instead of hard labels?

OP did a careful job, and in comments after the first answers, they reported more tests. 
In the most important one, OP simulated sites with no groups: each simulated site has as many floods as the real one, and its mix of flood types is drawn from a single Dirichlet distribution. 
When the whole process is replayed, including the choice of method and number of clusters, the observed clustering is not unusual (p = 0.13). They concluded that neither approach shows groups beyond one smooth population.

I agree with most of that, but I think the null test can't support the last step. In this notebook I'll:

1. Reproduce OP's site clusters from the data they posted, and show that they mostly sort sites by which flood types have zero counts.
2. Use simulation to check whether OP's pipeline can detect a grouping that we know is real: tidal and non-tidal sites, with different mixes of flood types.
3. Model the counts directly, which detects that grouping easily, and use the model to estimate each site's mix with its uncertainty, which answers the question about soft memberships.

<!-- #region tags=["remove-print"] -->
[Click here to run this notebook on Colab](https://colab.research.google.com/github/AllenDowney/DataQnA/blob/main/nb/flood_clusters.ipynb).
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

OP posted a dataset with one row per site. The columns we'll use are `tidal`, which is 1 if the site is on the tidal shoreline, and the number of floods of each type, `n_coast`, `n_rain` and `n_dry`.

```python
download('https://github.com/AllenDowney/DataQnA/raw/main/data/flood_sites.csv');
```

```python
sites = pd.read_csv('flood_sites.csv')
type_cols = ['n_coast', 'n_rain', 'n_dry']
counts = sites[type_cols].values
n = counts.sum(axis=1)
tidal = sites['tidal'].values
sites[['tidal', 'n'] + type_cols].head()
```

The number of floods per site varies a lot. Half of the sites have 6 or fewer, and the two sites with the most have 412 and 657.

```python
pd.Series(n).describe()
```

That matters because a site's share of each flood type is estimated from its own floods. With 3 floods, the estimated shares can only be 0, 1/3, 2/3 or 1, which is why so many sites end up at exactly the same point (OP reports that 93 of the 179 rows are tied with another row).

## Reproducing the clusters

Here's OP's second approach, translated from R. It shrinks each site's shares toward the citywide mix with 3 pseudo-floods, computes centered log ratios, standardizes them, and runs k-means with 3 clusters.

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

def cluster_sites(counts, a=3, k=3, seed=1):
    """Run OP's approach B; return the silhouette and the labels."""
    g = counts.sum(axis=0) / counts.sum()
    p = (counts + a * g) / (counts.sum(axis=1, keepdims=True) + a)
    clr = np.log(p) - np.log(p).mean(axis=1, keepdims=True)
    X = (clr - clr.mean(axis=0)) / clr.std(axis=0, ddof=1)
    labels = KMeans(k, n_init=25, random_state=seed).fit(X).labels_
    return silhouette_score(X, labels), labels
```

```python
obs_sil, labels = cluster_sites(counts)
obs_sil, np.bincount(labels)
```

The group sizes and silhouette match OP's results: groups of 98, 52 and 29 sites, with average silhouette 0.48 (k-means labels the groups arbitrarily, so the order might differ).
Here's the mix of flood types in each group, pooling the floods of the sites in the group, and the fraction of sites in each group that are tidal.

```python
def summarize(labels):
    table = pd.DataFrame(counts, columns=['coast', 'rain', 'dry'])
    table['group'] = labels
    mix = table.groupby('group').sum()
    mix = mix.div(mix.sum(axis=1), axis=0)
    mix['sites'] = np.bincount(labels)
    mix['median n'] = pd.Series(n).groupby(labels).median()
    mix['tidal'] = pd.Series(tidal).groupby(labels).mean()
    return mix.round(2)

summarize(labels)
```

One group is mostly dry-weather floods, and most of its sites are tidal. This is the group OP noticed is close to the shoreline. In the other two groups, almost none of the floods are dry-weather floods in one, and almost none are coastal in the other. That pattern suggests that the groups depend on which counts are zero.

## What the clusters are made of

To check, I'll label each site with the flood types it has at least one of: `C` for coastal and `D` for dry-weather (almost every site has at least one rain flood).

```python
coast_part = np.where(counts[:, 0] > 0, 'C', '-')
dry_part = np.where(counts[:, 2] > 0, 'D', '-')
zero_pattern = np.char.add(coast_part, dry_part)
pd.crosstab(zero_pattern, labels, margins=True)
```

The zero pattern predicts the group for most sites: one group has the sites with coastal floods but no dry ones, one has the sites with no coastal floods, and one has the sites with both. The adjusted Rand index (ARI) between the groups and the zero patterns is 0.66. For comparison, here's the ARI between the groups and the tidal indicator.

```python
adjusted_rand_score(labels, zero_pattern), adjusted_rand_score(labels, tidal)
```

The problem is that at sites with few floods, a zero is often a matter of chance. If 20% of a site's floods are coastal, the probability that 4 floods include no coastal floods is 0.8⁴ ≈ 0.41.

```python
0.8**3, 0.8**4, 0.8**6
```

The shrinkage keeps the zeros from producing infinite log ratios, but it doesn't change the fact that they separate the sites into groups. And it shrinks toward a mix that represents few of the sites. OP computes the citywide mix by pooling all floods, so it's dominated by the two sites with the most floods, which are mostly dry-weather floods.

```python
g = counts.sum(axis=0) / counts.sum()
g.round(3)
```

According to the pooled mix, 43% of floods are dry-weather floods, but at a typical site the share is closer to 10%, as we'll see in the next section. So the shrinkage gives a site with 3 floods, none of them dry-weather, a dry share of 0.21.

```python
3 * g[2] / (3 + 3)
```

## A model of the counts

To find out whether the sites form groups, we need a model of how each site's counts are generated. A simple one is the Dirichlet-multinomial model, which OP also used for their null model: each site has its own mix of flood types, drawn from a Dirichlet distribution, and its counts are a multinomial sample from its mix, with its own number of floods.

The following function computes the log-likelihood of a set of counts under this model with Dirichlet parameters `alpha`, and finds the maximum-likelihood estimate of `alpha`.

```python
from scipy.special import gammaln
from scipy.optimize import minimize

def dm_loglik(alpha, counts):
    """Log-likelihood of the counts under a Dirichlet-multinomial model,
    leaving out the multinomial coefficients, which don't depend on alpha."""
    A = alpha.sum()
    n = counts.sum(axis=1)
    terms = gammaln(counts + alpha) - gammaln(alpha)
    return np.sum(gammaln(A) - gammaln(n + A) + terms.sum(axis=1))

def fit_dm(counts):
    """Find the maximum-likelihood alpha; return alpha and the log-likelihood."""
    res = minimize(lambda theta: -dm_loglik(np.exp(theta), counts), np.zeros(3))
    return np.exp(res.x), -res.fun
```

Here are the estimates if all sites share one Dirichlet distribution (I'll call this model M0), and if tidal and non-tidal sites each have their own (model M1).

```python
alpha_all, ll_all = fit_dm(counts)
alpha_non, ll_non = fit_dm(counts[tidal == 0])
alpha_tid, ll_tid = fit_dm(counts[tidal == 1])

def describe_alpha(alpha):
    return pd.Series(np.append(alpha / alpha.sum(), alpha.sum()),
                     index=['coast', 'rain', 'dry', 'concentration'])

pd.DataFrame({'M0 all': describe_alpha(alpha_all),
              'M1 non-tidal': describe_alpha(alpha_non),
              'M1 tidal': describe_alpha(alpha_tid)}).round(3)
```

The first three rows are the mean mix at a typical site, and the concentration is the sum of the parameters, which we can think of as a number of pseudo-floods. For all sites, the estimated concentration is 3.4, so OP's choice of 3 pseudo-floods is about the right strength of shrinkage. But the mean mix is different from the pooled mix: at a typical site, about 11% of floods are dry-weather floods, not 43%.

The two kinds of sites are different. At a typical non-tidal site, about 5% of floods are dry-weather floods; at a typical tidal site, about 29% are. The likelihood ratio statistic shows that this difference is much too large to be due to chance: M1 has three more parameters than M0, and the statistic is about 69, compared with a 95th percentile of 7.8 for a chi-squared distribution with 3 degrees of freedom.

```python
from scipy.stats import chi2

lr_obs = 2 * (ll_non + ll_tid - ll_all)
lr_obs, chi2(3).ppf(0.95)
```

So the sites are not one homogeneous population: tidal and non-tidal sites flood differently. This grouping is not a discovery, since tidal exposure is known in advance and the dry-weather floods are mostly tidal. But it gives us a test case: a real grouping, with plenty of variation within each group. Can OP's pipeline detect it?

## Can the pipeline detect a real grouping?

To find out, I'll simulate data from three models. In each one, a simulated site has as many floods as the real one.

- M0: the mix at every site is drawn from the Dirichlet distribution fitted to all sites. There are no groups, so this is OP's null model.

- M1: the mixes at tidal and non-tidal sites are drawn from separate Dirichlet distributions, each fitted to one kind of site. There are two real groups.

- M2: an easier case for comparison, with three well-separated groups. Each site is assigned to a group with probability proportional to OP's group sizes, and its mix is drawn from a Dirichlet distribution centered on that group's mix, with concentration 20.

```python
rng = np.random.default_rng(17)

def simulate(alphas):
    """Draw each site's mix from its row of alphas, then its counts."""
    return np.array([rng.multinomial(k, rng.dirichlet(alpha))
                     for k, alpha in zip(n, alphas)])

def simulate_M0():
    alphas = np.tile(alpha_all, (len(n), 1))
    return simulate(alphas), None

def simulate_M1():
    alphas = np.where(tidal[:, None] == 1, alpha_tid, alpha_non)
    return simulate(alphas), tidal

group_mixes = np.array([[0.30, 0.65, 0.05],
                        [0.05, 0.90, 0.05],
                        [0.20, 0.20, 0.60]])
group_probs = np.array([98, 52, 29]) / 179

def simulate_M2(concentration=20):
    groups = rng.choice(3, size=len(n), p=group_probs)
    return simulate(concentration * group_mixes[groups]), groups
```

For each simulated dataset, I'll run OP's pipeline and record the silhouette and the ARI between the clusters and the true groups. I'll also fit M0 and M1 to the simulated data and record the likelihood ratio statistic, which tests for the tidal grouping directly.

I'll use k-means with k = 3 every time, rather than replaying OP's choice of method and k. Replaying the search widens the distribution of silhouettes under the null model, which generally makes the test less powerful. So fixing k gives the pipeline its best chance: if this version of the test can't detect a grouping, OP's full procedure probably can't either.

```python
def run_trial(simulator):
    sim_counts, truth = simulator()
    sil, sim_labels = cluster_sites(sim_counts)
    ari = np.nan if truth is None else adjusted_rand_score(sim_labels, truth)
    ll0 = fit_dm(sim_counts)[1]
    ll1 = fit_dm(sim_counts[tidal == 0])[1] + fit_dm(sim_counts[tidal == 1])[1]
    return sil, ari, 2 * (ll1 - ll0)

def run_trials(simulator, iters=300):
    rows = [run_trial(simulator) for _ in range(iters)]
    return pd.DataFrame(rows, columns=['silhouette', 'ARI', 'LR'])
```

```python
results = {name: run_trials(simulator) for name, simulator in
           [('M0', simulate_M0), ('M1', simulate_M1), ('M2', simulate_M2)]}
```

Here are the distributions of silhouette scores under the three models, with the observed value.

```python
for name, df in results.items():
    plt.hist(df['silhouette'], bins=30, alpha=0.5, label=name)
plt.axvline(obs_sil, color='gray', ls='--', label='observed')
decorate(xlabel='Average silhouette, k-means with k = 3', ylabel='Count')
```

The silhouette scores for M0 and M1 are almost the same. In fact M1, which has real groups, tends to produce slightly lower scores than M0, which has none. The scores for M2, with three well-separated groups, are higher, but they overlap with the others.

To quantify that, I'll use the 95th percentile of the silhouette scores under M0 as the critical value, and compute the fraction of datasets from each model that exceed it, which is the power of the test. I'll do the same for the likelihood ratio test, with the chi-squared critical value.

```python
sil_crit = results['M0']['silhouette'].quantile(0.95)
lr_crit = chi2(3).ppf(0.95)

summary = pd.DataFrame({
    name: {'silhouette test': (df['silhouette'] > sil_crit).mean(),
           'LR test': (df['LR'] > lr_crit).mean(),
           'ARI with truth': df['ARI'].median()}
    for name, df in results.items()}).T
summary.round(2)
```

The first column shows that the silhouette test rejects M0 at the expected 5% rate when M0 is true, but it detects the tidal grouping no more often than that. Even with three well-separated groups, it rejects only part of the time, and k-means recovers the groups poorly (median ARI well below 1). The likelihood ratio test detects the tidal grouping every time.

What does the observed silhouette tell us? Here's where it falls in the distributions under M0 and M1.

```python
pd.Series({name: (df['silhouette'] < obs_sil).mean()
           for name, df in results.items()}).round(3)
```

With k fixed at 3, the observed silhouette is near the top of both distributions, so the data have some structure that neither model produces. One candidate is the relationship between the number of floods and the mix: in the models they are independent, but in the data, the sites with the most floods are mostly dry-weather floods.

```python
dry_share = counts[:, 2] / n
pd.Series(dry_share).groupby(pd.cut(n, [2, 5, 10, 30, 1000])).mean().round(2)
```

But OP found that when they replay their choice of method and k in the simulations, the observed clustering is not unusual. Either way, the simulations show that the silhouette test has almost no power to detect a grouping like this one, so failing is not evidence that the sites form one smooth population.

## Each site's own mix

Instead of assigning sites to groups, we can use the model to estimate each site's mix of flood types, with its uncertainty. Under M1, the posterior distribution of a site's mix, given the fitted Dirichlet parameters for its kind of site, is another Dirichlet distribution, with the site's counts added to the parameters. Because the parameters are estimated from many sites, I'll treat them as known, which is an empirical Bayes approximation; a hierarchical model, fitted with PyMC, would also account for the uncertainty in the parameters.

```python
alphas_M1 = np.where(tidal[:, None] == 1, alpha_tid, alpha_non)
posterior_params = counts + alphas_M1
posterior_mean = posterior_params / posterior_params.sum(axis=1, keepdims=True)
```

To show the mixes, I'll plot them in a triangle, with one corner for each type of flood.

```python
def to_xy(p):
    """Map mixes of (coast, rain, dry) to points in a triangle."""
    p = np.atleast_2d(p)
    return p[:, 1] + p[:, 2] / 2, p[:, 2] * np.sqrt(3) / 2

def draw_triangle():
    corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2], [0, 0]])
    plt.plot(corners[:, 0], corners[:, 1], color='gray', lw=1)
    for (x, y), label, va in [((0, 0), 'coastal', 'top'), ((1, 0), 'rain', 'top'),
                              ((0.5, np.sqrt(3) / 2), 'dry weather', 'bottom')]:
        plt.text(x, y, label, ha='center', va=va)
    plt.axis('equal')
    plt.axis('off')
```

Here are the posterior means, with marker area proportional to the number of floods. For three sites, with 3, 15 and 657 floods, the clouds of points are samples from the posterior distribution of their mixes.

```python
plt.figure(figsize=(6, 5.5))
draw_triangle()
for t, color, label in [(0, 'C0', 'non-tidal'), (1, 'C1', 'tidal')]:
    x, y = to_xy(posterior_mean[tidal == t])
    plt.scatter(x, y, s=n[tidal == t] / 2 + 5, color=color, alpha=0.5, label=label)

examples = [np.flatnonzero(n == 3)[0], np.flatnonzero(n == 15)[0], np.argmax(n)]
for i, color in zip(examples, ['C2', 'C4', 'C3']):
    x, y = to_xy(rng.dirichlet(posterior_params[i], size=300))
    plt.scatter(x, y, s=3, color=color, alpha=0.4, label=f'posterior, {n[i]} floods')
plt.legend(loc='upper right', markerscale=0, handletextpad=0, labelcolor='linecolor')
for text, color in zip(plt.gca().get_legend().get_texts(), ['C0', 'C1', 'C2', 'C4', 'C3']):
    text.set_color(color)
```

The sites form a continuum. Most are near the rain corner or along the edge toward the coastal corner, and tidal sites extend toward the dry-weather corner. The posterior distribution for the site with 3 floods, which is non-tidal, stretches along the bottom edge from the rain corner most of the way to the coastal corner, and even the site with 15 floods, also non-tidal, has a posterior distribution that spans much of the triangle. Assigning sites like these to groups, hard or soft, would say more than the data can support. For the site with 657 floods, the posterior distribution is a small cloud near the dry-weather corner.

To report this uncertainty in the dashboard, we could show each site's estimated share of each type with an interval. Here's the width of the 90% interval for the dry-weather share, as a function of the number of floods.

```python
from scipy.stats import beta

a = posterior_params[:, 2]
b = posterior_params.sum(axis=1) - a
width = beta(a, b).ppf(0.95) - beta(a, b).ppf(0.05)

for t, color, label in [(0, 'C0', 'non-tidal'), (1, 'C1', 'tidal')]:
    plt.scatter(n[tidal == t], width[tidal == t], s=10, alpha=0.5, color=color, label=label)
plt.xscale('log')
decorate(xlabel='Number of floods (log scale)', ylabel='Width of 90% interval',
         title='Uncertainty in the dry-weather share')
```

For tidal sites with fewer than 10 floods, the intervals are wide, typically more than 0.3. For non-tidal sites with no dry-weather floods, the intervals are narrow even with 3 floods, because the model borrows strength from the other non-tidal sites, where dry-weather floods are rare. So the intervals could replace OP's plan to mark sites with fewer than 6 floods as too few to tell: how many floods are enough depends on the site.

## Discussion

OP asked three questions; Christian Hennig's answer addresses the first, about the copula null model for the site features. Here's how this analysis bears on the other two.

Does the second approach give real groups, or is it a side effect of the two-step design? Mostly a side effect, though not quite of the two steps OP worried about.
The groups are mostly defined by which flood types are missing: one group has the sites with no dry-weather floods, one has the sites with no coastal floods, and one has the sites with at least one of each.
But at a site with few floods, a type can be missing by chance, even if it accounts for a substantial share of the site's mix.
Half of the sites have 6 or fewer floods, so for many sites, the group they are assigned to is partly a matter of chance.
The shrinkage doesn't remove that effect, and it shrinks toward a mix dominated by two sites.

Should the null model go back to the flood level? OP's count-level null, in which each simulated site has as many floods as the real one, already captures the main problem, which is sampling variation at sites with few floods. But the simulations here show that comparing silhouettes with this null has almost no power: the pipeline could not detect the tidal grouping, which we know is real, and it did poorly even with well-separated groups. So failing the test does not show that the sites form one smooth population. In fact, they don't: tidal and non-tidal sites have different mixes, and a model of the counts detects the difference easily.

Should OP report soft memberships instead of hard labels? I would report neither. The posterior distribution of each site's mix shows what the data say about the site, including how little we know about sites with few floods. If the dashboard needs groups, tidal and non-tidal sites are a natural division, known in advance and supported by the counts, with continuous variation within each.

A few caveats:

- The flood types come from a clustering of events, and the uncertainty in classifying each flood isn't propagated into the site-level analysis. With the event-level data, a model could classify floods and estimate site mixes jointly.

- The Dirichlet-multinomial models leave out the relationship between the number of floods and the mix. A model where the mix depends on the flood rate as well as tidal exposure might fit better.

- I haven't tried to fit a mixture model with an unknown number of groups. The question it answers is whether the mixes come from discrete groups or a continuum, and with so few floods at most sites, the data contain little information about that distinction.

*A note on AI use: This notebook was developed primarily by Claude Code, with guidance and revisions by Allen Downey.*

[*Data Q&A: Answering the real questions with Python*](https://allendowney.github.io/DataQnA/index.html)

Copyright 2026 [Allen B. Downey](https://allendowney.com)

License: [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/)
