###### Your ID ######
# ID1:
# ID2:
#####################

# imports
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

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
    pass


def exemption_cost(mu=225, sigma=55, threshold=60, households=18000, months=12):
    """
    Returns:
    - a float: the expected total amount (in RCU) of the exempt bills, i.e. households * months * E[X * 1{0 < X < threshold}]
      (under the normal model a bill can be negative; a negative bill costs nothing).
    """
    pass


def clt_error(n=10, c=1.0):
    """
    S_n is the sum of n independent Exp(1) random variables.

    Returns:
    - a float: | P(S_n <= n + c * sqrt(n)) - Phi(c) |, computed exactly (Phi = standard normal CDF).
    """
    pass


def clt_min_n(c=1.0, eps=0.01):
    """
    Returns:
    - an int: the smallest n >= 1 with clt_error(n, c) <= eps.
    """
    pass


### Question 2 ###

def lognormal_params(mean=100.0, median=60.0):
    """
    Returns:
    - a tuple of 2 floats (mu, sigma): the parameters of the log-normal distribution with this mean and median.
    """
    pass


def top_share(mean=100.0, median=60.0, q=0.2):
    """
    Y is log-normal with the given mean and median (e.g. the length of comments in a forum).

    Returns:
    - a float: the fraction of the total expected mass E[Y] that comes from the top q fraction of the population,
      i.e. E[Y * 1{Y > y_q}] / E[Y] where P(Y > y_q) = q.
    """
    pass


def tail_crossing(mu=0.0, sigma=1.0, lam=1.0):
    """
    Returns:
    - a float: the LARGEST x > 0 with P(Y > x) = P(Z > x), where Y ~ LogNormal(mu, sigma) and Z ~ Exp(lam)
      (rate lam). Return 0.0 if P(Y > x) > P(Z > x) for every x > 0.
      Relative error below 1e-6, also when the crossing is so far in the tails that the probabilities are below 1e-300.
    """
    pass


### Question 3 ###

def hypoexp_cdf(rates=(1.0, 2.0, 3.0), t=1.0):
    """
    X_1, ..., X_k are independent, X_i ~ Exp(rates[i - 1]), i.e. rates = (lambda_1, ..., lambda_k).
    The rates may be equal to each other or very close.

    Returns:
    - a float: P(X_1 + ... + X_k <= t), with an absolute error below 1e-10.
    """
    pass


def first_to_k(rates=(1.0, 2.0, 3.0), k=5):
    """
    Independent Poisson processes with the given rates run at the same time.

    Returns:
    - a float: the probability that process 0 (rate rates[0]) is the first process to accumulate k events.
    """
    pass


### Question 4 ###

def prob_in_ellipse(mu, Sigma, x):
    """
    Returns:
    - a float: P(X is inside the probability ellipse (ellipsoid) of X ~ N(mu, Sigma) that passes through the point x),
      i.e. the probability that the Mahalanobis distance of X from mu is at most that of x.
    """
    pass


def prob_linear_exceeds(mu, Sigma, a, c):
    """
    Returns:
    - a float: P(a . X > c) for X ~ N(mu, Sigma) (a is a 1-d array of length d, c is a number, '.' is the dot product).
    """
    pass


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
    pass


def em_coins(sequences, p_init=(0.6, 0.5), w_init=(0.5, 0.5), n_iter=10):
    """
    A mixture of coins: each sequence (a string of 'H' and 'T', possibly of different lengths) was tossed with
    one coin, chosen at random (coin j with probability w[j]).

    Run EXACTLY n_iter iterations of EM, starting from p = p_init (heads probabilities) and w = w_init.

    Returns:
    - a tuple (p, w) of two 1-d numpy arrays (same order of coins as p_init).
    """
    pass


def em_gmm_shared_sigma(x, mus_init=(0.0, 5.0), sigma_init=1.0, ws_init=(0.5, 0.5), n_iter=20):
    """
    EM for a 1-d Gaussian mixture in which ALL components have the same standard deviation sigma.
    Run EXACTLY n_iter iterations of EM, starting from the given values.

    Returns:
    - a tuple (mus, sigma, ws): mus and ws are 1-d numpy arrays, sigma is a float.
    """
    pass


### Question 6 ###

def clean_log(df):
    """
    Input:
    - df: a raw gateway log (pandas DataFrame, as returned by pd.read_csv on a log file).

    Returns:
    - a pandas DataFrame with ONE row per real request whose exact latency is known, and (at least) the columns
      request_id, server, latency_ms holding the TRUE values. Server names must be exactly 'alpha', 'beta', 'gamma', 'delta'.
    """
    pass


def fit_lognormal(df):
    """
    Input:
    - df: a raw gateway log.

    Returns:
    - a dict {server: (mu, sigma)} with the maximum likelihood estimates of the log-normal distribution of the latency
      of real requests to each server. Use ALL the information in the log about real requests (see the notebook).
    """
    pass


def slow_probability(df, server='gamma', t=1000.0):
    """
    Returns:
    - a float: P(latency > t) for a request to this server, under the fitted log-normal model (fit_lognormal).
    """
    pass


def mean_latency(df, server='gamma'):
    """
    Returns:
    - a float: the expected latency (ms) of a request to this server, under the fitted log-normal model.
    """
    pass
