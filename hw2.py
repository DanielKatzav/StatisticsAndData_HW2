###### Your ID ######
# ID1: 207299181
# ID2: 203389770
#####################
import itertools
import math

# imports
import numpy as np
import pandas as pd
from scipy import stats, optimize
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

    randomistan_electric_bills_dist = stats.norm(loc=mu, scale=sigma)
    p_exempted = randomistan_electric_bills_dist.cdf(threshold)

    expected_exempted_bills = p_exempted * households * months
    return expected_exempted_bills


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
    rate = n + c * np.sqrt(n)
    # t = n + c*sqrt(n)
    # P(S_n <= t) == P(N(t) >= n) == 1 - P(N(t) < n-1)
    prob_n_events = stats.poisson.sf(n - 1, mu=rate)

    std_norm = stats.norm(0, 1)
    phi_c = float(std_norm.cdf(c))

    clt_error = float(abs(prob_n_events - phi_c))
    return clt_error


def clt_min_n(c=1.0, eps=0.01):
    """
    Returns:
    - an int: the smallest n >= 1 with clt_error(n, c) <= eps.
    """
    # Step 1: Double n until error drops below tolerance (Exponential Search)
    low = 1
    high = 1
    while clt_error(high, c) >= eps:
        low = high
        high *= 2
        if high > 10 ** 15:  # Safety cap for floating-point limits
            raise ValueError("n exceeds 64-bit float precision limits")

    # Step 2: Binary search between low and high
    while low < high:
        mid = (low + high) // 2
        if clt_error(mid, c) < eps:
            high = mid
        else:
            low = mid + 1

    return low


### Question 2 ###

def lognormal_params(mean=100.0, median=60.0):
    """
    Returns:
    - a tuple of 2 floats (mu, sigma): the parameters of the log-normal distribution with this mean and median.
    """

    # median = e^mu
    mu = np.log(median)

    # mean = e^(mu + (sigma^2)/2)
    sigma = np.sqrt((np.log(mean) - mu) * 2)
    return mu, sigma


def top_share(mean=100.0, median=60.0, q=0.2):
    """
    Y is log-normal with the given mean and median (e.g. the length of comments in a forum).

    Returns:
    - a float: the fraction of the total expected mass E[Y] that comes from the top q fraction of the population,
      i.e. E[Y * 1{Y > y_q}] / E[Y] where P(Y > y_q) = q.
    """
    mu, sigma = lognormal_params(mean, median)
    Y = stats.lognorm(s=sigma, loc=0, scale=np.exp(mu))
    X = stats.norm()

    top_20_percent_comments_length_cutoff = Y.isf(q)

    # E[Y1{Y>y_q}] = integral from y_q to infinity of y * Y.pdf(y) dy = weighted sum of the interval y_q to infinity
    # that is equal to => mean * [1-X.cdf((log(t) - (mu + pow(sigma,2)))/sigma)) after calculating the integral
    z_t = (np.log(top_20_percent_comments_length_cutoff) - (mu + pow(sigma, 2))) / sigma
    expected_value_top_percentile = X.sf(z_t)
    return expected_value_top_percentile


def find_root(func, left, right, rel_tol=1e-14):
    left_is_positive = func(left) > 0
    while right - left > rel_tol * right:
        middle = (left + right) / 2
        # floats can't split the interval any further
        if middle in (left, right):
            break
        if (func(middle) > 0) == left_is_positive:
            # same sign as left end: root is in the right half
            left = middle
        else:
            # sign flipped: root is in the left half
            right = middle
    return (left + right) / 2


def tail_crossing(mu=0.0, sigma=1.0, lam=1.0):
    """
    Returns:
    - a float: the LARGEST x > 0 with P(Y > x) = P(Z > x), where Y ~ LogNormal(mu, sigma) and Z ~ Exp(lam)
      (rate lam). Return 0.0 if P(Y > x) > P(Z > x) for every x > 0.
      Relative error below 1e-6, also when the crossing is so far in the tails that the probabilities are below 1e-300.
    """
    exponential = stats.expon(scale=1 / lam)  # scale is the mean when loc=0
    lognormal = stats.lognorm(s=sigma, loc=0, scale=np.exp(mu))

    h_of_x = lambda x: lognormal.logsf(x) - exponential.logsf(x)
    hazard_lognorm = lambda x: np.exp(lognormal.logpdf(x) - lognormal.logsf(x))
    h_tag_of_x = lambda x: lam - hazard_lognorm(x)

    t = np.linspace(-sigma - 5, 1 / sigma + 5, 20001)
    xs = np.exp(mu + sigma * t)
    grid = np.exp(lognormal.logpdf(xs) - lognormal.logsf(xs))
    hazard_peak_x = xs[np.argmax(grid)]
    if hazard_lognorm(hazard_peak_x) <= lam:
        return 0.0

    slope_positive_x = 2 * hazard_peak_x
    while h_tag_of_x(slope_positive_x) <= 0:
        slope_positive_x *= 2

    x_slope_sign_changed = find_root(h_tag_of_x, hazard_peak_x, slope_positive_x)

    if h_of_x(x_slope_sign_changed) >= 0:
        return 0.0

    h_positive_x = 2 * x_slope_sign_changed
    while h_of_x(h_positive_x) <= 0:
        h_positive_x *= 2
    x_last = find_root(h_of_x, x_slope_sign_changed, h_positive_x)
    return x_last


### Question 3 ###

def convoluted_geometric_cdf(rates, L, M):
    steps = np.arange(M + 1)

    # Starting with 1.0 chance that we have 0 jobs finished before moving a station
    chances = np.array([1.0])

    for rate in rates:
        station = stats.geom(rate / L).pmf(steps)
        # print(f"Station {rate}: {station}")
        chances = np.convolve(chances, station)[:M + 1]

    # Create a CDF vector for all stations
    chance_by_each_station = np.cumsum(chances)
    # print(chance_by_each_station)

    # Return the CDF of the chances of up to station M
    return chance_by_each_station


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
    p_process = rates / np.sum(rates)

    not_first_process_events = 0
    n_processes = len(rates)
    first_process_events_occurred = k - 1
    # For any order of up to k-1 events that were NOT the first process (len(rates) - 1 processes)
    # We iterate over 0 other processes events occurred (no others), up to N-1*K-1 events occurred (all events were others)
    # to get the probability of those, and then we will multiply by the chance that there were K-1 events of the First.

    # All possible OTHER processes tha can have 0 to k-1 events occurred
    for others_counts in itertools.product(range(k), repeat=n_processes - 1):
        # print("others counts ", others_counts)
        total_possible_others_events = sum(others_counts)
        total_events_before_first_wins = first_process_events_occurred + total_possible_others_events
        # print("events before win:", total_events_before_first_wins)
        # All possible events of first process
        denominator = math.factorial(first_process_events_occurred)
        # Now we add all others processes possible events
        for others_possible_count in others_counts:
            # print("Others possible count", others_possible_count)
            denominator *= math.factorial(others_possible_count)

        # print("denom:", denominator)
        number_of_orders = math.factorial(total_events_before_first_wins) // denominator
        # print("orders:", number_of_orders)

        probability_of_these_other_events = np.prod(p_process[1:] ** np.asarray(others_counts))

        not_first_process_events += number_of_orders * probability_of_these_other_events

    # N choose K * k-1 events of first * not the first process had k-1 events or less
    p_next_event_first_must_win = pow(p_process[0], first_process_events_occurred) * not_first_process_events

    # p_first_next_wins = *pow(p_first_process, k - 1) *
    p_first_to_k = p_next_event_first_must_win * p_process[0]
    return p_first_to_k


### Question 4 ###
def mahalanobis_distance(centroid, data_point, covariance_matrix):
    centroid = np.asarray(centroid)
    data_point = np.asarray(data_point)
    cov_mat = np.asarray(covariance_matrix)

    cov_mat_inverse = np.linalg.inv(np.matrix(cov_mat))
    diff_vec = data_point - centroid

    product = diff_vec.T @ cov_mat_inverse @ diff_vec

    return np.sqrt(product).item()


def prob_in_ellipse(mu, Sigma, x):
    """
    Returns:
    - a float: P(X is inside the probability ellipse (ellipsoid) of X ~ N(mu, Sigma) that passes through the point x),
      i.e. the probability that the Mahalanobis distance of X from mu is at most that of x.
    """
    std_units = mahalanobis_distance(mu, x, Sigma)
    return stats.chi2(len(x)).cdf(pow(std_units, 2))


def prob_linear_exceeds(mu, Sigma, a, c):
    """
    Returns:
    - a float: P(a . X > c) for X ~ N(mu, Sigma) (a is a 1-d array of length d, c is a number, '.' is the dot product).
    """
    weights = np.asarray(a)

    new_mean = np.dot(weights, mu)

    new_std = np.sqrt(weights.transpose() @ Sigma @ weights)

    if new_std == 0:
        if new_mean > c:
            return 1.0
        else:
            return 0.0

    X_vector = stats.norm(loc=new_mean, scale=new_std)

    P_linear = X_vector.sf(c)
    return P_linear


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
    time_data = times
    censored_data = censored
    indices_of_censored_data = [i for i, censored in enumerate(censored_data) if censored]
    filtered_data = np.delete(time_data, indices_of_censored_data)

    # Statquest development of the derivative of exponent LL equation to find the maximum LL
    estimated_lambda = len(filtered_data) / sum(time_data)
    return estimated_lambda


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


### Question 6 ###

def fix_server_names(df: pd.DataFrame):
    df = df.copy()
    df['server'] = df['server'].str.strip().str.lower()
    return df


def drop_synthetic_requests(df: pd.DataFrame):
    # allowed_clients = ['ios', 'android', 'web', 'partner']
    # df = df.loc[df['client'].isin(allowed_clients)]

    # Filter out non-positive values for bytes received
    df = df[df['bytes'] > 0]

    return df


def change_request_ids_for_numbers_only(df: pd.DataFrame):
    df = df.copy()
    df['request_num'] = df['request_id'].str.extract(r'(\d+)').astype(int)
    return df


def find_recording_problem_of_latency_by_gw_version(df: pd.DataFrame):
    df = df.copy()
    server_median_across_all_versions = df.groupby('server')['latency_ms'].median()

    # Get medians of each server with the specific gw_version into a table
    median_table = df.groupby(['server', 'gw_version'])['latency_ms'].median().unstack()

    for version in median_table.columns:
        version_median_across_all_servers = median_table[version]

        # Guaranteed to be median > 0 since there are no 0 latency in the tables, hence, median is strictly bigger than 0
        # version_ratio_per_server = (server_median_across_all_versions / version_median_across_all_servers).dropna()

        # Check against possibility that there are many rows of incorrect recording problem, so we will not change the incorrect ones
        version_ratio_per_server = (median_table.max(axis=1) / version_median_across_all_servers).dropna()

        # Latency distributes as lognorm, so log of latency distributes normal.
        log_ratio = np.log10(version_ratio_per_server)
        power_of_ten_per_server = np.round(log_ratio)

        all_servers_agree = power_of_ten_per_server.nunique() == 1
        power_of_ten = power_of_ten_per_server.iloc[0]

        # if all_servers_agree and power_of_ten != 0:
        if all_servers_agree and power_of_ten > 0:
            is_this_version = df['gw_version'] == version
            df.loc[is_this_version, 'latency_ms'] *= 10 ** power_of_ten

    return df


def handle_fractional_bytes_rows(df: pd.DataFrame):
    df = df.copy()

    latency_cap_in_ms = 2500

    latency_impossible = df['latency_ms'] > latency_cap_in_ms
    bytes_fits_latency = df['bytes'] <= latency_cap_in_ms
    is_swapped = latency_impossible & bytes_fits_latency
    is_unrecoverable = latency_impossible & ~bytes_fits_latency

    df.loc[is_swapped, ['bytes', 'latency_ms']] = df.loc[is_swapped, ['latency_ms', 'bytes']].to_numpy()
    return df[~is_unrecoverable]


def clean_recording_issues_from_log(df):
    processed_df = df.dropna(subset=['latency_ms', 'bytes', 'server', 'gw_version'])
    processed_df = processed_df[processed_df['latency_ms'] > 0]
    for text_column in ['server', 'gateway', 'gw_version', 'client']:
        processed_df[text_column] = processed_df[text_column].str.strip().str.lower()
    processed_df = processed_df.drop_duplicates(subset='request_id')

    processed_df = drop_synthetic_requests(processed_df)
    processed_df = change_request_ids_for_numbers_only(processed_df)
    processed_df = handle_fractional_bytes_rows(processed_df)
    processed_df = find_recording_problem_of_latency_by_gw_version(processed_df)
    return processed_df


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

    processed_df = clean_recording_issues_from_log(df)
    processed_df = delete_2500_latency(processed_df)

    return processed_df


def negative_log_likelihood(params, exact_latencies, num_censored, cap):
    mu, log_sigma = params
    sigma = np.exp(log_sigma)
    log_exact = np.log(exact_latencies)
    # exact rows: lognormal log-density = normal log-density of log(x), minus log(x)
    exact_part = stats.norm.logpdf(log_exact, loc=mu, scale=sigma).sum() - log_exact.sum()
    # censored rows: each one adds log P(X >= cap)
    censored_part = num_censored * stats.norm.logsf((np.log(cap) - mu) / sigma)
    return -(exact_part + censored_part)


def fit_lognormal(df):
    """
    Input:
    - df: a raw gateway log.

    Returns:
    - a dict {server: (mu, sigma)} with the maximum likelihood estimates of the log-normal distribution of the latency
      of real requests to each server. Use ALL the information in the log about real requests (see the notebook).
    """
    clean = clean_recording_issues_from_log(df)
    latency_cap = 2500

    server_params_hat = {}
    for server_name, rows in clean.groupby('server'):
        latencies = rows['latency_ms'].to_numpy(dtype=float)
        censored_data = latencies >= latency_cap
        relevant_data = latencies[~censored_data]
        num_censored = int(censored_data.sum())

        log_relevant = np.log(relevant_data)
        start = [log_relevant.mean(), np.log(log_relevant.std())]
        result = optimize.minimize(negative_log_likelihood, x0=start,
                                   args=(relevant_data, num_censored, latency_cap))
        server_params_hat[server_name] = (float(result.x[0]), float(np.exp(result.x[1])))

    return server_params_hat


def slow_probability(df, server='gamma', t=1000.0):
    """
    Returns:
    - a float: P(latency > t) for a request to this server, under the fitted log-normal model (fit_lognormal).
    """
    fitted_lognorm = fit_lognormal(df)
    mu, sigma = fitted_lognorm[server]
    return stats.lognorm(s=sigma, loc=0, scale=np.exp(mu)).sf(t)


def mean_latency(df, server='gamma'):
    """
    Returns:
    - a float: the expected latency (ms) of a request to this server, under the fitted log-normal model.
    """
    fitted_lognorm = fit_lognormal(df)
    mu, sigma = fitted_lognorm[server]
    return stats.lognorm(s=sigma, loc=0, scale=np.exp(mu)).mean()
