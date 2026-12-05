"""Candidate cells (Eq. 5) and the genetic algorithm that places the sensors (Eqs. 6-14)."""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit


def candidate_mask(grid, svf, classes=(2, 3, 6), svf_min=0.85, slope_max_deg=5.0,
                   boundary=25.0):
    """Cells where a sensor may go (Eq. 5).

    A cell qualifies if the DSM has data there, its class is one of `classes` (ASPRS:
    2 ground, 3 low vegetation, 6 building; only checked if the grid has classes), its
    SVF is above `svf_min`, its slope is below `slope_max_deg`, and it lies at least
    `boundary` metres inside the grid.
    """
    rows, cols = grid.shape
    b = int(math.ceil(boundary / grid.cell))
    inside = np.zeros(grid.shape, bool)
    inside[b:rows - b, b:cols - b] = True
    mask = inside & grid.valid
    if grid.cls is not None:
        mask &= np.isin(grid.cls, classes)
    with np.errstate(invalid="ignore"):
        return mask & (svf > svf_min) & (grid.slope < np.radians(slope_max_deg))


@njit(cache=True)
def _feasible(cx, cy, genes, n, q, skip, dmin2):
    """True if candidate q is not in genes[:n] and at least d_min from all of them (gene `skip` excluded)."""
    for i in range(n):
        if i == skip:
            continue
        g = genes[i]
        if g == q:
            return False
        dx = cx[g] - cx[q]
        dy = cy[g] - cy[q]
        if dx * dx + dy * dy < dmin2:
            return False
    return True


@njit(cache=True)
def _random_individual(cx, cy, genes, dmin2, tries):
    """Eq. 6: S random candidates, pairwise at least d_min apart."""
    s = genes.size
    for _ in range(tries):  # restarts
        n = 0
        while n < s:
            placed = False
            for _ in range(tries):
                q = np.random.randint(cx.size)
                if _feasible(cx, cy, genes, n, q, -1, dmin2):
                    genes[n] = q
                    n += 1
                    placed = True
                    break
            if not placed:
                break
        if n == s:
            return True
    return False


@njit(cache=True)
def _fitness(genes, cx, cy, svf, slope, dref, w_dist, w_svf, w_slope):
    """Weighted sum of D_avg, the mean of `svf` and 1 - the mean of `slope` (both already
    normalised by optimise), as Eq. 13 of the paper with normalised terms."""
    s = genes.size
    d_sum = 0.0
    svf_sum = 0.0
    slope_sum = 0.0
    for i in range(s):
        gi = genes[i]
        nearest2 = np.inf
        for j in range(s):
            if i != j:
                dx = cx[gi] - cx[genes[j]]
                dy = cy[gi] - cy[genes[j]]
                d2 = dx * dx + dy * dy
                if d2 < nearest2:
                    nearest2 = d2
        d_sum += min(1.0, math.sqrt(nearest2) / dref)
        svf_sum += svf[gi]
        slope_sum += slope[gi]
    return (w_dist * d_sum + w_svf * svf_sum + w_slope * (s - slope_sum)) / s


@njit(cache=True)
def _tournament(fit, size):
    """Eq. 7: the fittest of `size` randomly drawn individuals."""
    best = np.random.randint(fit.size)
    for _ in range(size - 1):
        i = np.random.randint(fit.size)
        if fit[i] > fit[best]:
            best = i
    return best


@njit(cache=True)
def _evolve(cx, cy, svf, slope, n_sensors, population, generations, dmin, dref,
            w_dist, w_svf, w_slope, seed, tries):
    np.random.seed(seed)
    dmin2 = dmin * dmin
    pop = np.empty((population, n_sensors), np.int64)
    fit = np.empty(population)
    for p in range(population):
        if not _random_individual(cx, cy, pop[p], dmin2, tries):
            return pop[0], -1.0, np.empty(0)
        fit[p] = _fitness(pop[p], cx, cy, svf, slope, dref, w_dist, w_svf, w_slope)

    history = np.empty(generations + 1)
    history[0] = fit.max()
    elite = population // 2
    tsize = max(1, population // 4)
    new_pop = np.empty_like(pop)
    new_fit = np.empty(population)
    for g in range(generations):
        order = np.argsort(-fit)
        for k in range(elite):  # the better half survives
            new_pop[k] = pop[order[k]]
            new_fit[k] = fit[order[k]]
        for k in range(elite, population):  # the other half are offspring
            child = new_pop[k]
            child[:] = pop[_tournament(fit, tsize)]
            other = pop[_tournament(fit, tsize)]
            # Crossover (Eq. 8): take genes of the second parent where the spacing allows.
            for i in range(n_sensors):
                if np.random.random() < 1.0 / 3.0:
                    if _feasible(cx, cy, child, n_sensors, other[i], i, dmin2):
                        child[i] = other[i]
            # Mutation (Eq. 9): move one sensor to a random candidate that keeps the spacing.
            i = np.random.randint(n_sensors)
            for _ in range(tries):
                q = np.random.randint(cx.size)
                if _feasible(cx, cy, child, n_sensors, q, i, dmin2):
                    child[i] = q
                    break
            new_fit[k] = _fitness(child, cx, cy, svf, slope, dref, w_dist, w_svf, w_slope)
        pop, new_pop = new_pop, pop
        fit, new_fit = new_fit, fit
        history[g + 1] = fit.max()

    best = np.argmax(fit)  # Eq. 14
    return pop[best].copy(), fit[best], history


@dataclass
class Result:
    index: np.ndarray    # indices of the chosen candidates
    fitness: float
    d_avg: float         # Eq. 10
    svf_avg: float       # Eq. 11
    slope_avg: float     # Eq. 12, radians
    nearest: np.ndarray  # distance from each sensor to its nearest neighbour [m]
    history: np.ndarray  # best fitness after each generation (entry 0: initial population)
    dist_ref: float      # distance that normalised the spacing term [m]


def hexagonal_spacing(area, n_sensors):
    """Spacing of n_sensors on a hexagonal lattice covering `area` [m2]."""
    return math.sqrt(2.0 * area / (math.sqrt(3.0) * n_sensors))


def optimise(cx, cy, svf, slope, n_sensors=30, population=100, generations=1000,
             min_dist=50.0, dist_ref=None, weights=(0.4, 0.3, 0.3), seed=1, tries=100,
             svf_min=0.85, slope_max=math.radians(5.0), area=None):
    """Place `n_sensors` on the candidates (coordinates cx, cy in metres) with the GA.

    `min_dist` is the minimum spacing D_min, a hard constraint. All three fitness terms
    are normalised to span 0 to 1:
    - D_avg: nearest-neighbour distances divided by D_ref and capped at 1, where D_ref is
      the spacing of the sensors on a hexagonal lattice over `area` (the bounding box of
      the candidates if not given); `dist_ref` overrides it.
    - SVF: (SVF - svf_min) / (1 - svf_min).
    - Slope: slope / slope_max (radians).
    """
    if n_sensors < 2:
        raise ValueError("place at least two sensors")
    if population < 2:
        raise ValueError("the population needs at least two individuals")
    cx, cy, svf, slope = (np.ascontiguousarray(a, np.float64) for a in (cx, cy, svf, slope))
    if dist_ref:
        dref = float(dist_ref)
    else:
        if area is None:
            area = (cx.max() - cx.min()) * (cy.max() - cy.min())
        dref = hexagonal_spacing(area, n_sensors)
    svf_term = (svf - svf_min) / (1.0 - svf_min)
    slope_term = slope / slope_max
    genes, fit, history = _evolve(cx, cy, svf_term, slope_term, int(n_sensors), int(population),
                                  int(generations), float(min_dist), dref,
                                  *map(float, weights), int(seed), int(tries))
    if fit < 0:
        raise RuntimeError(
            f"could not place {n_sensors} sensors at least {min_dist} m apart on "
            f"{cx.size} candidate cells; lower --sensors or --min-dist")
    x, y = cx[genes], cy[genes]
    d = np.sqrt((x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2)
    np.fill_diagonal(d, np.inf)
    nearest = d.min(axis=1)
    return Result(genes, float(fit), float(np.minimum(1.0, nearest / dref).mean()),
                  float(svf[genes].mean()), float(slope[genes].mean()), nearest, history, dref)
