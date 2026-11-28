# Quantum_Compositional_Consistency



from pathlib import Path
from itertools import combinations
from math import comb
import csv
import heapq
import random
import time

import numpy as np
from numba import njit, prange, set_num_threads
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)
set_num_threads(4)

 

FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_2986.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_plus_1742.csv"),
)



N = 39
K = 7
REGULARIZATIONS = (0.01, 0.001)
GRAD_TOL = 2e-5
MAX_ITER = 300
DETAILS = False


def read_csv(path):
    rows = []

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)

        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
        except csv.Error:
            dialect = csv.excel

        for line_number, row in enumerate(csv.reader(stream, dialect), 1):
            row = [cell.strip() for cell in row if cell.strip()]
            if not row:
                continue

            if len(row) != K:
                raise ValueError(
                    f"Red {line_number}: potrebno je sedam brojeva."
                )

            try:
                values = [int(cell) for cell in row]
            except ValueError as exc:
                raise ValueError(
                    f"Red {line_number}: CSV mora biti bez zaglavlja."
                ) from exc

            if (
                len(set(values)) != K
                or min(values) < 1
                or max(values) > N
            ):
                raise ValueError(
                    f"Red {line_number}: neispravna kombinacija."
                )

            rows.append(sorted(value - 1 for value in values))

    draws = np.asarray(rows, dtype=np.int64)
    if len(draws) < 150:
        raise ValueError("Potrebno je najmanje 150 istorijskih kola.")

    return draws


def indicators(draws, n):
    result = np.zeros((len(draws), n), dtype=np.float64)
    result[np.arange(len(draws))[:, None], draws] = 1.0
    return result


def tree_sizes(children, n):
    sizes = np.ones(2 * n - 1, dtype=np.int64)
    for index, (left, right) in enumerate(children):
        sizes[n + index] = sizes[left] + sizes[right]
    return sizes


def learn_tree(training_draws):
    """
    Hijerarhija se uci iz vremenskih povezanosti.
    Numericka blizina oznaka nije kriterijum grupisanja.
    """
    observations = indicators(training_draws, N)
    left = observations[:-1].copy()
    right = observations[1:].copy()

    left -= left.mean(axis=0, keepdims=True)
    right -= right.mean(axis=0, keepdims=True)

    covariance = left.T @ right / len(left)
    denominator = np.sqrt(
        np.mean(left * left, axis=0)[:, None]
        * np.mean(right * right, axis=0)[None, :]
    )
    correlation = np.divide(
        covariance,
        denominator,
        out=np.zeros_like(covariance),
        where=denominator > 1e-14,
    )

    strength = 0.5 * (
        np.abs(correlation) + np.abs(correlation.T)
    )
    np.fill_diagonal(strength, 0.0)

    if np.max(strength) <= 1e-12:
        raise ValueError("Nema razlucivih veza za ucenje hijerarhije.")

    distance = 1.0 - np.clip(strength, 0.0, 1.0)
    np.fill_diagonal(distance, 0.0)

    hierarchy = linkage(
        squareform(distance, checks=True),
        method="average",
        optimal_ordering=False,
    )
    children = np.ascontiguousarray(hierarchy[:, :2], dtype=np.int64)
    sizes = tree_sizes(children, N)

    return children, sizes


def make_tables(children, sizes, n, kmax):
    """
    Referentne kombinatorne tezine uklanjaju prednost oblika stabla.

    Kada su svi uceni parametri nula, svaka k-kombinacija ima
    istu tezinu, nezavisno od hijerarhije. Konacna raspodela
    odredjena je ucenim uslovnim prelazima.
    """
    m = len(children)
    shape = (m, kmax + 1, kmax + 1)

    base = np.full(shape, -np.inf, dtype=np.float64)
    balance = np.zeros(shape, dtype=np.float64)
    pairing = np.zeros(shape, dtype=np.float64)
    scales = np.empty(m, dtype=np.float64)

    for index, (left, right) in enumerate(children):
        nl = int(sizes[left])
        nr = int(sizes[right])
        total_size = nl + nr
        fraction = nl / total_size
        scales[index] = np.log(total_size) / np.log(n)

        for total in range(min(kmax, total_size) + 1):
            low = max(0, total - nr)
            high = min(total, nl)
            choices = np.arange(low, high + 1)

            probabilities = np.array([
                comb(nl, int(value))
                * comb(nr, total - int(value))
                / comb(total_size, total)
                for value in choices
            ], dtype=np.float64)
            probabilities /= probabilities.sum()

            variance = (
                total * fraction * (1.0 - fraction)
                * (total_size - total) / (total_size - 1)
            )
            cross_pairs = choices * (total - choices)
            mean_pairs = float(probabilities @ cross_pairs)
            pair_scale = max(1.0, total * (total - 1) / 2.0)

            for position, selected_left in enumerate(choices):
                base[index, total, selected_left] = np.log(
                    probabilities[position]
                )
                balance[index, total, selected_left] = (
                    selected_left - total * fraction
                ) / np.sqrt(variance + 0.25)

                pairing[index, total, selected_left] = (
                    selected_left * (total - selected_left) - mean_pairs
                ) / pair_scale

    return base, balance, pairing, scales


def history_context(draws, children, sizes, n):
    """
    Red t sadrzi samo informacije dostupne posle kola t.
    Brojnosti ciljnog kola koriste se posebno, u funkciji gubitka.
    """
    counts = np.zeros((len(draws), 2 * n - 1), dtype=np.int64)
    counts[:, :n] = indicators(draws, n).astype(np.int64)

    for index, (left, right) in enumerate(children):
        counts[:, n + index] = counts[:, left] + counts[:, right]

    left_nodes = children[:, 0]
    right_nodes = children[:, 1]
    left_sizes = sizes[left_nodes]
    right_sizes = sizes[right_nodes]

    contexts = np.empty((len(draws), len(children), 4), dtype=np.float64)

    fast_rate = 1.0 - np.exp(-np.log(2.0) / 8.0)
    slow_rate = 1.0 - np.exp(-np.log(2.0) / 32.0)
    pair_rate = 1.0 - np.exp(-np.log(2.0) / 16.0)

    fast = None
    slow = None
    previous = None
    pair_mean = None

    for t in range(len(draws)):
        left_fraction = counts[t, left_nodes] / left_sizes
        right_fraction = counts[t, right_nodes] / right_sizes
        difference = left_fraction - right_fraction
        coactivation = left_fraction * right_fraction

        if t == 0:
            fast = difference.copy()
            slow = difference.copy()
            previous = difference.copy()
            pair_mean = coactivation.copy()
        else:
            fast += fast_rate * (difference - fast)
            slow += slow_rate * (difference - slow)
            pair_mean += pair_rate * (coactivation - pair_mean)

        contexts[t, :, 0] = np.tanh(2.0 * difference)
        contexts[t, :, 1] = np.tanh(6.0 * (fast - slow))
        contexts[t, :, 2] = np.tanh(2.0 * (difference - previous))
        contexts[t, :, 3] = np.tanh(
            8.0 * (coactivation - pair_mean)
        )

        previous = difference.copy()

    return np.ascontiguousarray(contexts), np.ascontiguousarray(counts)


def prepare_model(draws, training_pairs):
    children, sizes = learn_tree(draws[:training_pairs + 1])
    base, balance, pairing, scales = make_tables(
        children, sizes, N, K
    )
    contexts, counts = history_context(draws, children, sizes, N)

    return {
        "children": children,
        "sizes": sizes,
        "base": base,
        "balance": balance,
        "pairing": pairing,
        "scales": scales,
        "contexts": contexts,
        "counts": counts,
        "n": N,
    }


@njit
def sample_statistics(
    theta, context, target_counts,
    children, sizes, base, balance, pairing, scales, n
):
    """
    Tacan NLL cele kombinacije je zbir log-gubitaka duz stabla.

    Svaki prelaz deli poznatu ukupnu brojnost izmedju dva deteta.
    Normalizacija svih prelaza implicira normalizaciju cele raspodele.
    """
    loss = 0.0
    gradient = np.zeros(6, dtype=np.float64)
    values = np.empty(base.shape[2], dtype=np.float64)

    for index in range(len(children)):
        left = children[index, 0]
        right = children[index, 1]

        total = target_counts[n + index]
        selected_left = target_counts[left]

        low = max(0, total - sizes[right])
        high = min(total, sizes[left])

        if low == high:
            continue

        x0 = context[index, 0]
        x1 = context[index, 1]
        x2 = context[index, 2]
        x3 = context[index, 3]

        direction = (
            theta[0] * x0
            + theta[1] * x1
            + theta[2] * x2
            + theta[5] * x1 * scales[index]
        )
        interaction = theta[3] * x3 + theta[4] * x0 * x0

        maximum = -np.inf

        for selected in range(low, high + 1):
            value = (
                base[index, total, selected]
                + direction * balance[index, total, selected]
                + interaction * pairing[index, total, selected]
            )
            values[selected] = value
            if value > maximum:
                maximum = value

        normalizer = 0.0
        mean_balance = 0.0
        mean_pairing = 0.0

        for selected in range(low, high + 1):
            weight = np.exp(values[selected] - maximum)
            normalizer += weight
            mean_balance += weight * balance[index, total, selected]
            mean_pairing += weight * pairing[index, total, selected]

        mean_balance /= normalizer
        mean_pairing /= normalizer

        loss += (
            maximum + np.log(normalizer) - values[selected_left]
        )

        difference_balance = (
            mean_balance - balance[index, total, selected_left]
        )
        difference_pairing = (
            mean_pairing - pairing[index, total, selected_left]
        )

        gradient[0] += x0 * difference_balance
        gradient[1] += x1 * difference_balance
        gradient[2] += x2 * difference_balance
        gradient[3] += x3 * difference_pairing
        gradient[4] += x0 * x0 * difference_pairing
        gradient[5] += x1 * scales[index] * difference_balance

    return loss, gradient


@njit(parallel=True)
def batch_statistics(
    theta, contexts, targets,
    children, sizes, base, balance, pairing, scales, n
):
    losses = np.empty(len(targets), dtype=np.float64)
    gradients = np.empty((len(targets), 6), dtype=np.float64)

    for row in prange(len(targets)):
        loss, gradient = sample_statistics(
            theta, contexts[row], targets[row],
            children, sizes, base, balance, pairing, scales, n
        )
        losses[row] = loss
        gradients[row] = gradient

    return losses, gradients


def objective(
    theta, contexts, targets,
    children, sizes, base, balance, pairing, scales, n, regularization
):
    losses, gradients = batch_statistics(
        theta, contexts, targets,
        children, sizes, base, balance, pairing, scales, n
    )
    value = (
        float(losses.mean())
        + 0.5 * regularization * float(theta @ theta) / len(theta)
    )
    gradient = (
        gradients.mean(axis=0)
        + regularization * theta / len(theta)
    )

    if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
        raise FloatingPointError("Nefinitan cilj ili gradijent.")

    return value, gradient


def model_arguments(data):
    return (
        data["children"],
        data["sizes"],
        data["base"],
        data["balance"],
        data["pairing"],
        data["scales"],
        data["n"],
    )


def fit_parameters(data, stop, regularization):
    theta = np.zeros(6, dtype=np.float64)
    args = (
        data["contexts"][:stop],
        data["counts"][1:stop + 1],
        *model_arguments(data),
        regularization,
    )

    last_report = [time.monotonic()]
    iterations = [0]

    def callback(current):
        iterations[0] += 1
        now = time.monotonic()
        if now - last_report[0] >= 30.0:
            _, gradient = objective(current, *args)
            print(
                f"Ucenje: iteracija {iterations[0]} | "
                f"gradijent: {np.max(np.abs(gradient)):.6g}",
                flush=True,
            )
            last_report[0] = now

    for attempt in range(2):
        result = minimize(
            objective,
            theta,
            args=args,
            method="BFGS",
            jac=True,
            callback=callback,
            options={"gtol": GRAD_TOL, "maxiter": MAX_ITER},
        )
        theta = np.asarray(result.x, dtype=np.float64)
        _, gradient = objective(theta, *args)
        norm = float(np.max(np.abs(gradient)))

        if norm <= GRAD_TOL:
            return theta

        if attempt == 0:
            print(
                f"Nastavak optimizacije: gradijent={norm:.6g}.",
                flush=True,
            )

    raise RuntimeError(
        f"Optimizacija nije konvergirala; gradijent={norm:.6g}."
    )


def evaluate(data, theta, start, stop):
    losses, _ = batch_statistics(
        theta,
        data["contexts"][start:stop],
        data["counts"][start + 1:stop + 1],
        *model_arguments(data),
    )
    return float(losses.mean())


@njit
def log_kernels(
    theta, context, children, sizes, base, balance, pairing, scales
):
    result = np.full(base.shape, -np.inf)
    kmax = base.shape[1] - 1

    for index in range(len(children)):
        left, right = children[index]
        direction = (
            theta[0] * context[index, 0]
            + theta[1] * context[index, 1]
            + theta[2] * context[index, 2]
            + theta[5] * context[index, 1] * scales[index]
        )
        interaction = (
            theta[3] * context[index, 3]
            + theta[4] * context[index, 0] ** 2
        )

        for total in range(min(kmax, sizes[left] + sizes[right]) + 1):
            low = max(0, total - sizes[right])
            high = min(total, sizes[left])

            if low == high:
                result[index, total, low] = 0.0
                continue

            maximum = -np.inf
            for selected in range(low, high + 1):
                value = (
                    base[index, total, selected]
                    + direction * balance[index, total, selected]
                    + interaction * pairing[index, total, selected]
                )
                result[index, total, selected] = value
                if value > maximum:
                    maximum = value

            denominator = 0.0
            for selected in range(low, high + 1):
                denominator += np.exp(
                    result[index, total, selected] - maximum
                )

            normalizer = maximum + np.log(denominator)
            for selected in range(low, high + 1):
                result[index, total, selected] -= normalizer

    return result


@njit
def constrained_map(kernels, children, sizes, n, k, forced_one, forced_zero):
    """
    Tacan maksimum pod zadatim ukljucenjima i iskljucenjima listova.
    """
    if forced_one & forced_zero:
        return np.int64(0), -np.inf

    node_count = 2 * n - 1
    scores = np.full((node_count, k + 1), -np.inf)
    choices = np.full((node_count, k + 1), -1, dtype=np.int64)

    for leaf in range(n):
        bit = np.int64(1) << leaf
        if not (forced_one & bit):
            scores[leaf, 0] = 0.0
        if k >= 1 and not (forced_zero & bit):
            scores[leaf, 1] = 0.0

    for index in range(len(children)):
        node = n + index
        left, right = children[index]

        for total in range(min(k, sizes[node]) + 1):
            low = max(0, total - sizes[right])
            high = min(total, sizes[left])

            for selected_left in range(low, high + 1):
                value = (
                    kernels[index, total, selected_left]
                    + scores[left, selected_left]
                    + scores[right, total - selected_left]
                )
                if value > scores[node, total]:
                    scores[node, total] = value
                    choices[node, total] = selected_left

    best_score = scores[node_count - 1, k]
    if not np.isfinite(best_score):
        return np.int64(0), -np.inf

    stack_nodes = np.empty(node_count, dtype=np.int64)
    stack_counts = np.empty(node_count, dtype=np.int64)
    stack_nodes[0] = node_count - 1
    stack_counts[0] = k
    length = 1
    mask = np.int64(0)

    while length:
        length -= 1
        node = stack_nodes[length]
        total = stack_counts[length]

        if node < n:
            if total == 1:
                mask |= np.int64(1) << node
            continue

        selected_left = choices[node, total]
        left, right = children[node - n]

        stack_nodes[length] = left
        stack_counts[length] = selected_left
        length += 1

        stack_nodes[length] = right
        stack_counts[length] = total - selected_left
        length += 1

    return mask, best_score


def forbidden_start(mask, n):
    for start in range(n - 4):
        window = 31 << start
        if mask & window == window:
            return start
    return None


def exact_next(kernels, children, sizes, n, k, verbose=True):
    """
    Najpre resava tacan maksimum na stablu.

    Ako kandidat sadrzi pet uzastopnih, prostor se deli na disjunktne
    grane: prvi izostavljeni broj tog niza. Svaka grana ponovo ima
    tacno izracunatu gornju granicu. Prvi legalni maksimum iz reda
    prioriteta zato je globalni maksimum pod dogovorenim ogranicenjem.
    """
    mask, score = constrained_map(
        kernels, children, sizes, n, k, np.int64(0), np.int64(0)
    )
    if not np.isfinite(score):
        raise RuntimeError("Model nema dozvoljenu kombinaciju.")

    queue = [(-float(score), 0, 0, 0, int(mask))]
    serial = 1
    solved = 1
    last_report = time.monotonic()

    while queue:
        negative_score, _, ones, zeros, mask = heapq.heappop(queue)
        start = forbidden_start(mask, n)

        if start is None:
            return mask, -negative_score, solved

        prefix_ones = ones

        for number in range(start, start + 5):
            bit = 1 << number

            if not (ones & bit):
                child_ones = prefix_ones
                child_zeros = zeros | bit

                candidate, bound = constrained_map(
                    kernels, children, sizes, n, k,
                    np.int64(child_ones), np.int64(child_zeros),
                )
                solved += 1

                if np.isfinite(bound):
                    heapq.heappush(
                        queue,
                        (
                            -float(bound), serial,
                            child_ones, child_zeros, int(candidate),
                        ),
                    )
                    serial += 1

            prefix_ones |= bit

        now = time.monotonic()
        if verbose and now - last_report >= 30.0:
            print(
                f"NEXT pretraga: reseno podproblema {solved}.",
                flush=True,
            )
            last_report = now

    raise RuntimeError("Nema kombinacije sa najvise cetiri uzastopna broja.")


def subset_counts(candidate, children, n):
    result = np.zeros(2 * n - 1, dtype=np.int64)
    result[list(candidate)] = 1
    for index, (left, right) in enumerate(children):
        result[n + index] = result[left] + result[right]
    return result


def subset_log_probability(kernels, counts, children, n):
    return float(sum(
        kernels[index, counts[n + index], counts[left]]
        for index, (left, _) in enumerate(children)
    ))


def qiskit_check(kernels, node_index):
    """
    Lokalna izometrija cuva roditeljsku brojnost i priprema
    amplitudu njene podele:

        |k>|0> -> |k> suma_l sqrt(P(l|k)) |l>.

    Desna brojnost je k-l. Razlicite roditeljske brojnosti ostaju
    ortogonalne, pa se blokovi mogu komponovati bez postselekcije.
    """
    circuit = QuantumCircuit(6)
    for qubit in range(3):
        circuit.h(qubit)

    expected = np.zeros(64, dtype=np.complex128)

    for total in range(8):
        amplitude = np.zeros(8, dtype=np.complex128)

        if total < kernels.shape[1]:
            row = kernels[node_index, total, :8]
            probabilities = np.exp(row)

            if probabilities.sum() > 0:
                probabilities /= probabilities.sum()
                amplitude = np.sqrt(probabilities).astype(np.complex128)
            else:
                amplitude[0] = 1.0
        else:
            amplitude[0] = 1.0

        for bit in range(3):
            if not ((total >> bit) & 1):
                circuit.x(bit)

        circuit.append(
            StatePreparation(amplitude).control(3),
            list(range(6)),
        )

        for bit in range(3):
            if not ((total >> bit) & 1):
                circuit.x(bit)

        for selected_left in range(8):
            expected[total + 8 * selected_left] = (
                amplitude[selected_left] / np.sqrt(8.0)
            )

    actual = Statevector.from_instruction(circuit).data

    if not np.allclose(actual, expected, atol=3e-10, rtol=3e-10):
        raise AssertionError("Qiskit izometrija nije prosla proveru.")


def product_kernels_for_check(h, children, sizes, n, kmax):
    """
    Pomocni model samo za nezavisnu proveru NEXT algoritma.
    Nije deo prediktivnog modela.
    """
    elementary = np.zeros((2 * n - 1, kmax + 1))
    elementary[:, 0] = 1.0
    elementary[:n, 1] = np.exp(h)

    result = np.full((n - 1, kmax + 1, kmax + 1), -np.inf)

    for index, (left, right) in enumerate(children):
        node = n + index
        for total in range(min(kmax, sizes[node]) + 1):
            low = max(0, total - sizes[right])
            high = min(total, sizes[left])

            weights = np.array([
                elementary[left, selected]
                * elementary[right, total - selected]
                for selected in range(low, high + 1)
            ])
            elementary[node, total] = weights.sum()

            for offset, selected in enumerate(range(low, high + 1)):
                result[index, total, selected] = np.log(
                    weights[offset] / weights.sum()
                )

    return result


def internal_checks():
    n = 9
    k = 3
    children = np.array([
        [0, 4],
        [1, 7],
        [2, 8],
        [3, 5],
        [9, 6],
        [10, 11],
        [12, 13],
        [14, 15],
    ], dtype=np.int64)

    sizes = tree_sizes(children, n)
    base, balance, pairing, scales = make_tables(children, sizes, n, n)

    context = np.sin(
        np.arange((n - 1) * 4).reshape(n - 1, 4) * 0.19
    ).astype(np.float64)
    theta = np.array([0.21, -0.17, 0.13, 0.26, -0.11, 0.18])

    kernels = log_kernels(
        theta, context, children, sizes, base, balance, pairing, scales
    )

    candidates = list(combinations(range(n), k))
    counts = [
        subset_counts(candidate, children, n)
        for candidate in candidates
    ]
    log_probabilities = np.array([
        subset_log_probability(kernels, value, children, n)
        for value in counts
    ])
    probabilities = np.exp(log_probabilities)

    if not np.isclose(probabilities.sum(), 1.0, atol=2e-11):
        raise AssertionError("Zajednicka raspodela nije normalizovana.")

    # Saglasnost direktnog marginalizovanja i hijerarhijskih prelaza.
    marginals = np.zeros((n - 1, k + 1, k + 1))

    for probability, value in zip(probabilities, counts):
        for index, (left, _) in enumerate(children):
            marginals[index, value[n + index], value[left]] += probability

    for index in range(n - 1):
        for total in range(k + 1):
            mass = marginals[index, total].sum()
            if mass <= 1e-13:
                continue

            actual = marginals[index, total] / mass
            expected = np.exp(kernels[index, total, :k + 1])

            if not np.allclose(actual, expected, atol=2e-11):
                raise AssertionError("Kompozicija nije marginalno saglasna.")

    target = counts[17]
    loss, gradient = sample_statistics(
        theta, context, target,
        children, sizes, base, balance, pairing, scales, n,
    )

    if not np.isclose(loss, -log_probabilities[17], atol=2e-11):
        raise AssertionError("NLL ne odgovara zajednickoj raspodeli.")

    epsilon = 1e-5
    for parameter in range(len(theta)):
        plus = theta.copy()
        minus = theta.copy()
        plus[parameter] += epsilon
        minus[parameter] -= epsilon

        lp = sample_statistics(
            plus, context, target,
            children, sizes, base, balance, pairing, scales, n,
        )[0]
        lm = sample_statistics(
            minus, context, target,
            children, sizes, base, balance, pairing, scales, n,
        )[0]

        if not np.isclose(
            (lp - lm) / (2.0 * epsilon),
            gradient[parameter],
            atol=2e-7,
            rtol=2e-5,
        ):
            raise AssertionError(
                f"Neispravan gradijent: parametar {parameter}."
            )

    neutral = log_kernels(
        np.zeros(6), context,
        children, sizes, base, balance, pairing, scales,
    )
    neutral_scores = np.array([
        subset_log_probability(neutral, value, children, n)
        for value in counts
    ])
    if not np.allclose(neutral_scores, -np.log(comb(n, k)), atol=2e-11):
        raise AssertionError("Oblik stabla stvara pocetnu pristrasnost.")

    for boundary_k in (0, n):
        boundary = subset_counts(range(boundary_k), children, n)
        boundary_loss, boundary_gradient = sample_statistics(
            theta, context, boundary,
            children, sizes, base, balance, pairing, scales, n,
        )
        if (
            abs(boundary_loss) > 2e-11
            or np.max(np.abs(boundary_gradient)) > 2e-11
        ):
            raise AssertionError("Granicni slucaj nije ispravan.")

    _, maximum, _ = exact_next(
        kernels, children, sizes, n, k, verbose=False
    )
    if not np.isclose(maximum, log_probabilities.max(), atol=2e-11):
        raise AssertionError("NEXT maksimum nije tacan.")

    # Forsira nedozvoljeni neoptereceni maksimum 1,2,3,4,5.
    test_h = np.array([2.0] * 5 + [-1.0] * 4)
    test_kernels = product_kernels_for_check(
        test_h, children, sizes, n, 5
    )
    legal_scores = []

    for candidate in combinations(range(n), 5):
        mask = sum(1 << number for number in candidate)
        if forbidden_start(mask, n) is not None:
            continue
        value = subset_counts(candidate, children, n)
        legal_scores.append(
            subset_log_probability(test_kernels, value, children, n)
        )

    mask, maximum, solved = exact_next(
        test_kernels, children, sizes, n, 5, verbose=False
    )
    if (
        forbidden_start(mask, n) is not None
        or solved <= 1
        or not np.isclose(maximum, max(legal_scores), atol=2e-11)
    ):
        raise AssertionError("Ogranicena NEXT pretraga nije tacna.")

    toy_draws = np.array([
        sorted((t + 2 * j) % n for j in range(k))
        for t in range(50)
    ], dtype=np.int64)

    full_context, _ = history_context(toy_draws, children, sizes, n)
    prefix_context, _ = history_context(
        toy_draws[:30], children, sizes, n
    )
    if not np.array_equal(full_context[:30], prefix_context):
        raise AssertionError("Kontekst narusava hronologiju.")

    qiskit_check(kernels, len(children) - 1)
    qiskit_check(kernels, 0)


def process_csv(path):
    draws = read_csv(path)
    pair_count = len(draws) - 1
    training_end = int(0.70 * pair_count)
    validation_end = int(0.85 * pair_count)

    print()
    print(f"CSV: {path.name}", flush=True)

    data = prepare_model(draws, training_end)
    candidates = []

    for regularization in REGULARIZATIONS:
        print(
            f"Ucenje kompozicionih prelaza: reg={regularization:g}.",
            flush=True,
        )
        try:
            theta = fit_parameters(data, training_end, regularization)
            validation_nll = evaluate(
                data, theta, training_end, validation_end
            )
            candidates.append((validation_nll, regularization))
        except (RuntimeError, FloatingPointError) as exc:
            print(f"PROVERA: kandidat odbacen: {exc}", flush=True)

    if not candidates:
        raise RuntimeError("Nijedan validacioni kandidat nije prosao.")

    validation_nll, regularization = min(candidates)
    print(
        f"Validacija NLL: {validation_nll:.6f} | "
        f"reg: {regularization:g}",
        flush=True,
    )

    print("Ucenje modela za test.", flush=True)
    data = prepare_model(draws, validation_end)
    theta = fit_parameters(data, validation_end, regularization)

    test_nll = evaluate(data, theta, validation_end, pair_count)
    print(f"Test NLL: {test_nll:.6f}", flush=True)

    print("Zavrsno ucenje: svi istorijski prelazi.", flush=True)
    data = prepare_model(draws, pair_count)
    theta = fit_parameters(data, pair_count, regularization)

    kernels = log_kernels(
        theta,
        data["contexts"][-1],
        data["children"],
        data["sizes"],
        data["base"],
        data["balance"],
        data["pairing"],
        data["scales"],
    )

    neutral = log_kernels(
        np.zeros(6),
        data["contexts"][-1],
        data["children"],
        data["sizes"],
        data["base"],
        data["balance"],
        data["pairing"],
        data["scales"],
    )
    finite = np.isfinite(kernels) & np.isfinite(neutral)

    if np.max(np.abs(kernels[finite] - neutral[finite])) <= 1e-12:
        raise RuntimeError(
            "NEXT prelazi su neutralni; model ne razdvaja kombinacije."
        )

    print("NEXT: tacna hijerarhijska pretraga.", flush=True)
    mask, log_probability, solved = exact_next(
        kernels, data["children"], data["sizes"], N, K
    )

    selected = np.array(
        [number for number in range(N) if mask & (1 << number)],
        dtype=np.int64,
    )
    if len(selected) != K:
        raise RuntimeError("NEXT nema sedam razlicitih brojeva.")

    result = (selected + 1).tolist()
    print(f"NEXT: {result}", flush=True)

    if np.array_equal(selected, draws[-1]):
        print("PROVERA: NEXT se poklapa sa poslednjim kolom.", flush=True)

    lower = sum(value <= 19 for value in result)
    if lower >= 6 or lower <= 1:
        print(
            "PROVERA: najmanje sest brojeva je u istoj polovini.",
            flush=True,
        )

    if DETAILS:
        print(f"Parametri: {theta.tolist()}")
        print(f"NEXT log-verovatnoca: {log_probability:.8f}")
        print(f"Reseno podproblema: {solved}")

    return {
        "path": path,
        "draws": draws,
        "next": tuple(result),
        "theta": theta,
        "children": data["children"],
        "kernels": kernels,
    }


def main():
    print("Quantum Compositional Consistency V1.")
    print("Ucena hijerarhija i kompozicija normalizovanih kvantnih prelaza.")
    print("Tacna saglasnost grupnih i pojedinacnih marginalnih raspodela.")
    print("Sedam 6-qubitnih izlaznih registara; lokalni izometrijski blokovi.")
    print("Analiticka simulacija zajednickih amplituda; blokove proverava Qiskit.")
    print("Ucenje i NEXT optimizacija su klasicni.")
    print("Tacan NLL cele sedmorke; konveksno ucenje sest parametara.")
    print("NEXT: najvise cetiri uzastopna broja.")
    print("Pokretanje internih provera.", flush=True)

    try:
        internal_checks()
    except KeyboardInterrupt:
        print()
        print("Provera prekinuta korisnickim zahtevom.")
        return 130
    except Exception as exc:
        print(f"STOP: interna provera nije prosla: {exc}", flush=True)
        return 1

    print("Interne provere: prosle.", flush=True)

    results = []
    failed = False

    for path in FILES:
        try:
            results.append(process_csv(path))
        except KeyboardInterrupt:
            print()
            print("Obrada prekinuta korisnickim zahtevom.", flush=True)
            return 130
        except Exception as exc:
            failed = True
            print(f"STOP za ovaj CSV: {exc}", flush=True)

    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            left = results[i]
            right = results[j]

            if left["next"] != right["next"]:
                continue

            same_input = np.array_equal(left["draws"], right["draws"])
            same_tree = np.array_equal(
                left["children"], right["children"]
            )
            parameter_difference = np.linalg.norm(
                left["theta"] - right["theta"]
            )

            print()
            print(
                f"PROVERA: isti NEXT za {left['path'].name} "
                f"i {right['path'].name}.",
                flush=True,
            )
            print(
                f"Isti CSV sadrzaj: {same_input} | "
                f"ista hijerarhija: {same_tree} | "
                f"razlika parametara: {parameter_difference:.6g}",
                flush=True,
            )

            if same_tree:
                valid = (
                    np.isfinite(left["kernels"])
                    & np.isfinite(right["kernels"])
                )
                transition_difference = np.max(np.abs(
                    left["kernels"][valid] - right["kernels"][valid]
                ))
                print(
                    f"Razlika NEXT prelaza: {transition_difference:.6g}",
                    flush=True,
                )

    if failed:
        print()
        print("Obrada nije kompletna: neki CSV-ovi nisu prosli provere.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Quantum Compositional Consistency V1.
Ucena hijerarhija i kompozicija normalizovanih kvantnih prelaza.
Tacna saglasnost grupnih i pojedinacnih marginalnih raspodela.
Sedam 6-qubitnih izlaznih registara; lokalni izometrijski blokovi.
Analiticka simulacija zajednickih amplituda; blokove proverava Qiskit.
Ucenje i NEXT optimizacija su klasicni.
Tacan NLL cele sedmorke; konveksno ucenje sest parametara.
NEXT: najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4728_k95.csv
Ucenje kompozicionih prelaza: reg=0.01.
Ucenje kompozicionih prelaza: reg=0.001.
Validacija NLL: 16.548867 | reg: 0.01
Ucenje modela za test.
Test NLL: 16.548463
Zavrsno ucenje: svi istorijski prelazi.
NEXT: tacna hijerarhijska pretraga.
NEXT: [5, 9, 12, 21, 28, 29, 36]

CSV: loto7_4728_k95_loto_2986.csv
Ucenje kompozicionih prelaza: reg=0.01.
Ucenje kompozicionih prelaza: reg=0.001.
Validacija NLL: 16.551264 | reg: 0.01
Ucenje modela za test.
Test NLL: 16.549482
Zavrsno ucenje: svi istorijski prelazi.
NEXT: tacna hijerarhijska pretraga.
NEXT: [5, 10, 12, 13, 24, 27, 28]

CSV: loto7_4728_k95_loto_plus_1742.csv
Ucenje kompozicionih prelaza: reg=0.01.
Ucenje kompozicionih prelaza: reg=0.001.
Validacija NLL: 16.549102 | reg: 0.001
Ucenje modela za test.
Test NLL: 16.545166
Zavrsno ucenje: svi istorijski prelazi.
NEXT: tacna hijerarhijska pretraga.
NEXT: [6, 19, 23, 24, 27, 28, 33]
"""



"""
Učenje transformacija uz očuvanje njihove međusobne saglasnosti. Riehlina teorija kategorija proučava odnose između objekata, slaganje preslikavanja i veze između različitih matematičkih prikaza. 

Model predstavlja istoriju na nivou pojedinačnih brojeva, parova i cele kombinacije, a zatim uči prelaze koji daju saglasne rezultate između tih prikaza. To bi moglo smanjiti protivrečne obrasce i preprilagođavanje.

V1 sa hijerarhijom kvantnih preslikavanja: prelaz od cele sedmorke ka grupama i pojedinačnim brojevima mora čuvati saglasnost verovatnoća. 
Verovatnoće grupa i pojedinačnih brojeva ostaju saglasne sa raspodelom cele sedmorke. NEXT maksimum računa se tačno.
"""
