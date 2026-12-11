###### Your ID ######
# ID1:
# ID2:
#####################

# imports
import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib.pyplot as plt
from itertools import product
import math


# IMPORTANT - read before you start
# * Do NOT change the names of the functions or the names/order of their parameters.
#   The grader calls every function with keyword arguments and with OTHER values than the defaults.
# * Every function must RETURN its answer (printing is not enough) in the exact type described.
# * Do not run code at the top level of this file (only imports and definitions).
#   You may add helper functions and extra parameters, as long as extra parameters have default values.
# * Allowed packages: numpy, pandas, scipy, matplotlib and the Python standard library.


### Question 1 ###

def exempt_bills(mu=225, sigma=55, threshold=60, households=18000, months=12):
    """
    Monthly bills are N(mu, sigma^2), independently. A bill below `threshold` is exempt from payment.

    Returns:
    - a float: the expected number of exempt bills (over all households and months).
    """
    p_exempt = stats.norm.cdf((threshold - mu) / sigma)
    exempt = p_exempt * households * months
    return exempt


def exemption_cost(mu=225, sigma=55, threshold=60, households=18000, months=12):
    """
    Returns:
    - a float: the expected total amount (in RCU) of the exempt bills, i.e. households * months * E[X * 1{0 < X < threshold}]
      (under the normal model a bill can be negative; a negative bill costs nothing).
    """
    if threshold <= 0:
        return 0.0

    a, b = 0.0, threshold

    cdf_diff = stats.norm.cdf(b, mu, sigma) - stats.norm.cdf(a, mu, sigma)
    pdf_diff = stats.norm.pdf(b, mu, sigma) - stats.norm.pdf(a, mu, sigma)

    partial = mu * cdf_diff - sigma ** 2 * pdf_diff

    return float(partial * households * months)


def clt_error(n=10, c=1.0):
    """
    S_n is the sum of n independent Exp(1) random variables.

    Returns:
    - a float: | P(S_n <= n + c * sqrt(n)) - Phi(c) |, computed exactly (Phi = standard normal CDF).
    """
    p_sn = 1 - stats.poisson.cdf(n - 1, n + c * (n ** 0.5))
    phi = stats.norm.cdf(c)
    error = abs(p_sn - phi)

    return error


def clt_min_n(c=1.0, eps=0.01):
    """
    Returns:
    - an int: the smallest n >= 1 with clt_error(n, c) <= eps.
    """
    n = 1
    while clt_error(n, c) > eps:
        n = n + 1
    return int(n)


### Question 2 ###

def lognormal_params(mean=100.0, median=60.0):
    """
    Returns:
    - a tuple of 2 floats (mu, sigma): the parameters of the log-normal distribution with this mean and median.
    """
    mu = np.log(median)
    sigma = (2 * (np.log(mean) - mu)) ** 0.5
    return (mu, sigma)


def top_share(mean=100.0, median=60.0, q=0.2):
    """
    Y is log-normal with the given mean and median (e.g. the length of comments in a forum).

    Returns:
    - a float: the fraction of the total expected mass E[Y] that comes from the top q fraction of the population,
      i.e. E[Y * 1{Y > y_q}] / E[Y] where P(Y > y_q) = q.
    """
    (mu, sigma) = lognormal_params(mean, median)

    z_q = stats.norm.ppf(1 - q)  # where the q and 1-q splits
    FRA = 1 - stats.norm.cdf(z_q - sigma)
    return float(FRA)


def g_x(x, mu, sigma, lam):
    lognormal_x = stats.norm.logsf(
        (np.log(x) - mu) / sigma)  # logsf(z) = ln(1 - CDF(z)), z = (np.log(x)-mu)/sigma the standaed normal
    exp_x = -lam * x  # exp_x =np.exp(-(lam*x))
    g_x = lognormal_x - exp_x  # after ln on each function
    return g_x


def h_neg(t, mu, sigma):  # this is wehre g_x=0 so we isolted the lam and now we only compare our graph to lam.
    z = (t - mu) / sigma  # t=e^x
    h_x = stats.norm.logsf(z) / np.exp(t)
    return h_x


def tail_crossing(mu=0.0, sigma=1.0, lam=1.0):
    """
    Returns:
    - a float: the LARGEST x > 0 with P(Y > x) = P(Z > x), where Y ~ LogNormal(mu, sigma) and Z ~ Exp(lam)
      (rate lam). Return 0.0 if P(Y > x) > P(Z > x) for every x > 0.
      Relative error below 1e-6, also when the crossing is so far in the tails that the probabilities are below 1e-300.
    """
    result = optimize.minimize_scalar(h_neg, args=(mu, sigma), method="brent")

    pass


### Question 3 ###

def hypoexp_cdf(rates=(1.0, 2.0, 3.0), t=1.0):
    """
    X_1, ..., X_k are independent, X_i ~ Exp(rates[i - 1]), i.e. rates = (lambda_1, ..., lambda_k).
    The rates may be equal to each other or very close.

    Returns:
    - a float: P(X_1 + ... + X_k <= t), with an absolute error below 1e-10.
    """
    L = max(rates)
    new_rates = np.array(rates) / L

    M_ub = int(stats.poisson.ppf(1 - 1e-12,
                                 L * t))  # M is upper bound such that, probability is negligible (below the required error of 1e-10).

    index = np.arange(0, M_ub + 1)
    sum_pmf = stats.geom.pmf(index, new_rates[0])  # PMF of the first geometric variable

    # Convolution of all geometric variables
    for i in range(1, len(new_rates)):
        pmf = stats.geom.pmf(index, new_rates[i])
        sum_pmf = np.convolve(sum_pmf, pmf)[:M_ub + 1]  # slicing only the relevent..

    # Convert PMF to CDF
    sum_cdf = np.cumsum(sum_pmf)  # CUMULUTIVE ARRAY

    # Poisson probabilities
    poisson_pmf = stats.poisson.pmf(index, L * t)

    # Total probability
    prob = np.sum(poisson_pmf * sum_cdf)

    return float(prob)


def first_to_k(rates=(1.0, 2.0, 3.0), k=5):
    """
    Independent Poisson processes with the given rates run at the same time.

    Returns:
    - a float: the probability that process 0 (rate rates[0]) is the first process to accumulate k events.
    """
    prob = np.array(rates) / sum(rates)
    total_prob = 0.0

    for combination in product(range(k), repeat=len(rates) - 1):
        counts = [k - 1] + list(combination)
        n = sum(counts)

        p = stats.multinomial.pmf(counts, n, prob)
        total_prob += p * prob[0]

    return float(total_prob)


### Question 4 ###

def prob_in_ellipse(mu, Sigma, x):
    """
    Returns:
    - a float: P(X is inside the probability ellipse (ellipsoid) of X ~ N(mu, Sigma) that passes through the point x),
      i.e. the probability that the Mahalanobis distance of X from mu is at most that of x.
    """
    d_sq = (x - mu).T @ np.linalg.inv(Sigma) @ (x - mu)
    prob = stats.chi2.cdf(d_sq, len(mu))
    return float(prob)


def prob_linear_exceeds(mu, Sigma, a, c):
    """
    Returns:
    - a float: P(a . X > c) for X ~ N(mu, Sigma) (a is a 1-d array of length d, c is a number, '.' is the dot product).
    """
    a = np.array(a)
    mu = np.array(mu)
    Sigma = np.array(Sigma)

    mean = a.T @ mu
    var = a.T @ Sigma @ a
    std = var ** 0.5

    if var == 0:
        if mean > c:
            return 1.0
        else:
            return 0.0

    prob = stats.norm.sf(c, loc=mean, scale=std)

    return float(prob)


### Question 5 ###

def mle_censored_exponential(times, censored):
    """
    Input:
    - times: 1-d numpy array. For an uncensored observation it is the observed waiting time; for a censored one the
      waiting time is only known to be LARGER than times[i] (e.g. the experiment ended before the event happened).
    - censored: 1-d boolean numpy array.

    Returns:
    - a float: the maximum likelihood estimate of the rate lambda of an exponential distribution.
    """

    uncensored = np.sum(censored == False)
    ## L(lam)= lam**len(uncensored)*np.exp(-lam*(sum(times)))
    ##ln(L) = len*ln(lam)-lam*sumt
    ##dlnL/dlam = len/lam - sumt
    ##we will compare to zero, therefore -> lam = len/sumt
    lam = uncensored / sum(times)

    return float(lam)


def e_step(sequences, p_init, w_init):
    p_new = np.zeros(len(p_init))
    response = np.zeros((len(sequences), len(w_init)))
    for seq in range(len(sequences)):
        H = sequences[seq].count("H")
        T = sequences[seq].count("T")

        for i in range(len(w_init)):
            p_new[i] = (w_init[i] * ((p_init[i]) ** H) * ((1 - p_init[i]) ** T))
        for j in range(len(w_init)):
            response[seq, j] = p_new[j] / p_new.sum()
    return response


def m_step(sequences, response):
    w_new = np.mean(response, axis=0)

    weighted_heads = np.zeros(response.shape)
    weighted_lengths = np.zeros(response.shape)

    for seq in range(len(sequences)):
        H = sequences[seq].count("H")
        len_seq = len(sequences[seq])

        for i in range(response.shape[1]):
            weighted_heads[seq, i] = response[seq, i] * H
            weighted_lengths[seq, i] = response[seq, i] * len_seq
    p_new = weighted_heads.sum(axis=0) / weighted_lengths.sum(axis=0)

    return (p_new, w_new)


def em_coins(sequences, p_init=(0.6, 0.5), w_init=(0.5, 0.5), n_iter=10):
    """
    A mixture of coins: each sequence (a string of 'H' and 'T', possibly of different lengths) was tossed with
    one coin, chosen at random (coin j with probability w[j]).

    Run EXACTLY n_iter iterations of EM, starting from p = p_init (heads probabilities) and w = w_init.

    Returns:
    - a tuple (p, w) of two 1-d numpy arrays (same order of coins as p_init).
    """
    p = np.array(p_init, dtype=float)
    w = np.array(w_init, dtype=float)
    for n in range(n_iter):
        response = e_step(sequences, p, w)
        (p, w) = m_step(sequences, response)

    return (p, w)


def e_step(sequences, p_init, w_init):
    p = np.array(p_init, dtype=float)
    w = np.array(w_init, dtype=float)
    response = np.zeros((len(sequences), len(w)))

    for seq_index, seq in enumerate(sequences):
        H = seq.count("H")
        T = seq.count("T")
        # log of  w * p^H * (1-p)^T,  for all coins at once
        log_likelihoods = np.log(w) + H * np.log(p) + T * np.log(1 - p)
        log_likelihoods = log_likelihoods - np.max(log_likelihoods)
        likelihoods = np.exp(log_likelihoods)
        response[seq_index] = likelihoods / likelihoods.sum()

    return response


def m_step(sequences, response):
    heads = np.array([seq.count("H") for seq in sequences])
    lengths = np.array([len(seq) for seq in sequences])

    # expected heads and expected tosses of each coin
    expected_heads = response.T @ heads
    expected_tosses = response.T @ lengths

    p_new = expected_heads / expected_tosses
    w_new = response.mean(axis=0)
    return p_new, w_new


def em_coins(sequences, p_init=(0.6, 0.5), w_init=(0.5, 0.5), n_iter=10):
    """
    A mixture of coins: each sequence (a string of 'H' and 'T', possibly of different lengths) was tossed with
    one coin, chosen at random (coin j with probability w[j]).

    Run EXACTLY n_iter iterations of EM, starting from p = p_init (heads probabilities) and w = w_init.

    Returns:
    - a tuple (p, w) of two 1-d numpy arrays (same order of coins as p_init).
    """
    p = np.array(p_init, dtype=float)
    w = np.array(w_init, dtype=float)
    for n in range(n_iter):
        response = e_step(sequences, p, w)
        (p, w) = m_step(sequences, response)

    return p, w


def e_step_gmm(x, mus_init, sigma_init, ws_init):
    x = np.asarray(x, dtype=float)
    response = np.zeros((len(x), len(ws_init)))

    # one column per component: log of  w_j * N(x | mu_j, sigma)  for every point
    for j in range(len(ws_init)):
        response[:, j] = np.log(ws_init[j]) + stats.norm.logpdf(x, loc=mus_init[j], scale=sigma_init)

    # same trick as in the coins: subtract each row's max, exp, normalize
    response = np.exp(response - response.max(axis=1, keepdims=True))
    return response / response.sum(axis=1, keepdims=True)


def m_step_gmm(x, response):
    x = np.asarray(x, dtype=float)
    n_points, n_components = response.shape

    ws_new = response.mean(axis=0)
    mus_new = np.zeros(n_components)
    total_squared_error = 0.0

    for j in range(n_components):
        r_j = response[:, j]
        mus_new[j] = np.sum(r_j * x) / np.sum(r_j)
        total_squared_error += np.sum(r_j * (x - mus_new[j]) ** 2)

    # shared sigma: one pooled variance over all points and all components
    new_sigma = float(np.sqrt(total_squared_error / n_points))
    return mus_new, new_sigma, ws_new


def em_gmm_shared_sigma(x, mus_init=(0.0, 5.0), sigma_init=1.0, ws_init=(0.5, 0.5), n_iter=20):
    """
    EM for a 1-d Gaussian mixture in which ALL components have the same standard deviation sigma.
    Run EXACTLY n_iter iterations of EM, starting from the given values.

    Returns:
    - a tuple (mus, sigma, ws): mus and ws are 1-d numpy arrays, sigma is a float.
    """
    mu = np.array(mus_init, dtype=float)
    ws = np.array(ws_init, dtype=float)
    sigma = sigma_init
    for n in range(n_iter):
        response = e_step_gmm(x, mu, sigma, ws)
        (mu, sigma, ws) = m_step_gmm(x, response)

    return (mu, sigma, ws)


##need to improve time


### Question 6 ###

def names_correction(df):
    df["server"] = df["server"].str.strip().str.lower()
    df = df[df["server"].isin(["alpha", "beta", "gamma", "delta"])]
    return df


def delete_zero_bytes(df):
    # Zero-byte requests follow a periodic 15-minute pattern 00:07,15:07,30:07,45:07
    # across servers, indicating synthetic health checks.
    df = df[df["bytes"] != 0]
    return df


## I have a probelm - i cannot say if I need to delete 5.2.0
## or do i need to multiple by 1000, to correct the data??
## and do i need to assume this 5.2.0 gateway is not good or it can be on other data another gateway...
def version_520_multiple(df):
    df.loc[df["gw_version"] == "5.2.0", "latency_ms"] *= 1000
    return df


##2500 ms its the upper bound of the latency, while bytes spousse to be whole number,
# therefore, I am going to find where it is happaning -> we will swap them.

def swap(df):
    mask = (df["bytes"] % 1 != 0) & (df["latency_ms"] > 2500)

    temp = df.loc[mask, "latency_ms"].copy()
    df.loc[mask, "latency_ms"] = df.loc[mask, "bytes"]
    df.loc[mask, "bytes"] = temp
    return df


def delete_2500_latency(df):
    df = df[df["latency_ms"] != 2500]
    return df


def clean_log(df):
    """
    Input:
    - df: a raw gateway log (pandas DataFrame, as returned by pd.read_csv on a log file).

    Returns:
    - a pandas DataFrame with ONE row per real request whose exact latency is known, and (at least) the columns
      request_id, server, latency_ms holding the TRUE values. Server names must be exactly 'alpha', 'beta', 'gamma', 'delta'.
    """
    df = df.copy()
    df = names_correction(df)
    df = swap(df)
    df = delete_zero_bytes(df)
    df = version_520_multiple(df)
    # df = delete_2500_latency(df)

    return df


def log_likelihood(para, uncensored, censored):
    mu2, sigma2 = para
    likley_uncen = stats.norm.logpdf(uncensored["log_latency"], loc=mu2, scale=sigma2)
    sum_uncen = likley_uncen.sum()

    likley_cen = stats.norm.logsf(np.log(2500), loc=mu2, scale=sigma2)
    multiple_cen = likley_cen * len(censored)

    final = sum_uncen + multiple_cen

    return -final


def fit_lognormal(df):
    """
    Input:
    - df: a raw gateway log.

    Returns:
    - a dict {server: (mu, sigma)} with the maximum likelihood estimates of the log-normal distribution of the latency
      of real requests to each server. Use ALL the information in the log about real requests (see the notebook).
    """
    clean = clean_log(df)

    mu = clean.groupby("server")["log_latency"].mean()
    sigma = clean.groupby("server")["log_latency"].std(ddof=0)

    results = {}

    for server in ["alpha", "beta", "delta", "gamma"]:
        server_data = clean[clean["server"] == server]

        uncensored = server_data[server_data["latency_ms"] < 2500]
        censored = server_data[server_data["latency_ms"] == 2500]

        mu2 = mu[server]
        sigma2 = sigma[server]

        result = optimize.minimize(log_likelihood, x0=[mu2, sigma2], args=(uncensored, censored),
                                   bounds=[(None, None), (1e-8, None)])

        results[server] = tuple(result.x)

    return results


def slow_probability(df, server='gamma', t=1000.0):
    """
    Returns:
    - a float: P(latency > t) for a request to this server, under the fitted log-normal model (fit_lognormal).
    """
    clean = clean_log(df)
    lognormal_mu_sigma = fit_lognormal(clean)
    mu_server, sigma_server = lognormal_mu_sigma.get(server)
    higer_than_t = stats.norm.sf(np.log(t), loc=mu_server, scale=sigma_server)
    return float(higer_than_t)


def mean_latency(df, server='gamma'):
    """
    Returns:
    - a float: the expected latency (ms) of a request to this server, under the fitted log-normal model.
    """
    clean = clean_log(df)
    mu_server, sigma_server = fit_lognormal(clean).get(server)
    expected = np.exp(mu_server + ((sigma_server) ** 2) / 2)
    return float(expected)
