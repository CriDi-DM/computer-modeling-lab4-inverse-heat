"""Dimensionless heat equation, sensitivities, sensor design and bounded inversion."""
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import differential_evolution, least_squares

LOWER = np.array([.05, 0.])
UPPER = np.array([.25, .8])
WIDTH = UPPER - LOWER
TRUTH = np.array([.12, .35])
AMPLITUDE = .4
TIMES = np.array([.04, .07, .11, .16, .23, .31, .41, .53, .67, .83, 1., 1.2])
SIGMA = .01
PRIOR = np.array([(a, b) for a in [.07, .14, .22] for b in [.1, .4, .7]])


def validate(params, x, t):
    params = np.asarray(params, float)
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    if params.shape != (2,) or not np.isfinite(params).all() or params[0] <= 0 or params[1] < 0:
        raise ValueError('Require finite alpha > 0 and beta >= 0')
    if not np.isfinite(x).all() or not np.isfinite(t).all() or np.any((x < 0) | (x > 1)) or np.any(t < 0):
        raise ValueError('Require 0 <= x <= 1 and finite t >= 0')
    return params, x, t


def field(params, x, t):
    """Exact two-mode solution: u_t = alpha*u_xx - beta*u."""
    (alpha, beta), x, t = validate(params, x, t)
    return (np.sin(np.pi*x)*np.exp(-(alpha*np.pi**2+beta)*t)
            + AMPLITUDE*np.sin(2*np.pi*x)*np.exp(-(4*alpha*np.pi**2+beta)*t))


def sensitivity(params, x, t):
    (alpha, beta), x, t = validate(params, x, t)
    first = np.sin(np.pi*x)*np.exp(-(alpha*np.pi**2+beta)*t)
    second = AMPLITUDE*np.sin(2*np.pi*x)*np.exp(-(4*alpha*np.pi**2+beta)*t)
    return np.stack((-np.pi**2*t*(first+4*second), -t*(first+second)), axis=-1)


def observations(sensors, times=TIMES):
    sensors, times = np.asarray(sensors, float), np.asarray(times, float)
    if sensors.ndim != 1 or len(sensors) != 2 or times.ndim != 1 or len(times) < 2:
        raise ValueError('Require two sensors and at least two times')
    validate(TRUTH, sensors[:, None], times[None, :])
    return np.repeat(sensors, len(times)), np.tile(times, len(sensors))


def information(params, sensors):
    x, t = observations(sensors)
    j = sensitivity(params, x, t)*WIDTH / SIGMA
    return j.T @ j


def design_score(sensors):
    """Prior-average D-criterion, not a fit to the true or test parameters."""
    values = []
    for params in PRIOR:
        sign, logdet = np.linalg.slogdet(information(params, sensors))
        if sign <= 0:
            return -np.inf
        values.append(logdet)
    return float(np.mean(values))


def optimize_sensors(seed=2026):
    result = differential_evolution(lambda s: -design_score(s), [(.08, .48), (.52, .92)],
                                    seed=seed, popsize=12, maxiter=80, tol=1e-9, polish=True)
    if not result.success:
        raise RuntimeError('Sensor search did not converge: '+str(result.message))
    return result


def fit_parameters(y, sensors, predictor=field, start=(.15, .4)):
    x, t = observations(sensors)
    y = np.asarray(y, float)
    start = np.asarray(start, float)
    if y.shape != x.shape or not np.isfinite(y).all():
        raise ValueError('Measurements have wrong shape or nonfinite values')
    if start.shape != (2,) or not np.isfinite(start).all() or np.any((start < LOWER) | (start > UPPER)):
        raise ValueError('Initial parameters outside the prior box')
    jacobian = (lambda p: sensitivity(p, x, t) / SIGMA) if predictor is field else '3-point'
    result = least_squares(lambda p: (predictor(p, x, t)-y)/SIGMA, start,
                           jac=jacobian, bounds=(LOWER, UPPER), x_scale=WIDTH,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=300)
    if not result.success:
        raise RuntimeError('Inverse fit failed: '+result.message)
    return result


def global_fit(y, sensors, seed=2026):
    x, t = observations(sensors)
    result = differential_evolution(lambda p: float(np.sum(((field(p, x, t)-y)/SIGMA)**2)),
                                    list(zip(LOWER, UPPER)), seed=seed, popsize=12,
                                    maxiter=160, tol=1e-9, polish=True)
    if not result.success:
        raise RuntimeError('Global inverse search failed: '+str(result.message))
    return result


def crank_nicolson(params, nx=81, steps=800, end=1.2):
    """Independent numerical forward solver with homogeneous Dirichlet boundaries."""
    (alpha, beta), _, _ = validate(params, 0., 0.)
    if not isinstance(nx, int) or not isinstance(steps, int) or nx < 5 or steps < 1 or not np.isfinite(end) or end <= 0:
        raise ValueError('Invalid mesh or final time')
    x = np.linspace(0, 1, nx)
    dt, dx = end/steps, 1/(nx-1)
    r = alpha*dt/(2*dx**2)
    diagonal = 1+2*r+beta*dt/2
    ab = np.zeros((3, nx-2))
    ab[0, 1:], ab[1], ab[2, :-1] = -r, diagonal, -r
    u = field(params, x, 0.)
    u[[0, -1]] = 0.
    for _ in range(steps):
        rhs = (1-2*r-beta*dt/2)*u[1:-1] + r*(u[:-2]+u[2:])
        u[1:-1] = solve_banded((1, 1), ab, rhs)
    return x, u
