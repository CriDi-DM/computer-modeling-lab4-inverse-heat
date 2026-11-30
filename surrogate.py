"""Train a structured MLP; export only numeric arrays, not executable pickle files."""
import warnings
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from model import LOWER, WIDTH, AMPLITUDE, validate


class Surrogate:
    def __init__(self, weights, biases, x_mean, x_scale, y_mean, y_scale):
        self.weights, self.biases = weights, biases
        self.x_mean, self.x_scale = x_mean, x_scale
        self.y_mean, self.y_scale = y_mean, y_scale

    def coefficients(self, params, t):
        # Time zero is represented by the continuous limit of (exp(-r*t)-1)/t.
        params, _, t = validate(params, 0., t)
        if np.any(params < LOWER) or np.any(params > LOWER+WIDTH) or np.any(t > 1.2):
            raise ValueError('Surrogate is defined only in the training domain')
        inputs = np.column_stack((np.full(t.size, params[0]), np.full(t.size, params[1]), t.ravel()))
        h = (inputs-self.x_mean)/self.x_scale
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < len(self.weights)-1:
                h = np.tanh(h)
        correction = h*self.y_scale + self.y_mean
        return (1+t.ravel()[:, None]*correction).reshape((*t.shape, 2))

    def __call__(self, params, x, t):
        params, x, t = validate(params, x, t)
        a = self.coefficients(params, t)
        return np.sin(np.pi*x)*a[..., 0] + AMPLITUDE*np.sin(2*np.pi*x)*a[..., 1]

    def save(self, path):
        arrays = {'x_mean': self.x_mean, 'x_scale': self.x_scale,
                  'y_mean': self.y_mean, 'y_scale': self.y_scale}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays['w'+str(i)], arrays['b'+str(i)] = w, b
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as z:
            layers = len([k for k in z.files if k.startswith('w')])
            return cls([z['w'+str(i)] for i in range(layers)],
                       [z['b'+str(i)] for i in range(layers)],
                       z['x_mean'], z['x_scale'], z['y_mean'], z['y_scale'])


def dataset():
    """600 distinct materials, 16 times each. Split by materials, never by rows."""
    materials = qmc.scale(qmc.LatinHypercube(2, seed=101).random(600), LOWER, LOWER+WIDTH)
    order = np.random.default_rng(102).permutation(600)
    times = np.random.default_rng(103).uniform(0, 1.2, (600, 16))
    times[:, 0] = 0.
    parameters = np.repeat(materials, 16, axis=0)
    t = times.ravel()
    rates = parameters[:, :1]*np.array([np.pi**2, 4*np.pi**2]) + parameters[:, 1:2]
    target = -rates.copy()
    positive = t > 0
    target[positive] = np.expm1(-rates[positive]*t[positive, None])/t[positive, None]
    inputs = np.column_stack((parameters, t))
    group = np.repeat(np.arange(600), 16)
    split = np.empty(600, dtype=np.int8)
    split[order[:400]], split[order[400:500]], split[order[500:]] = 0, 1, 2
    return inputs, target, group, split[group], materials


def train(inputs, target, split, seed):
    train_mask = split == 0
    xs = StandardScaler().fit(inputs[train_mask])
    ys = StandardScaler().fit(target[train_mask])
    mlp = MLPRegressor(hidden_layer_sizes=(32, 32), activation='tanh', solver='adam',
                       alpha=1e-5, batch_size=256, learning_rate_init=.002,
                       max_iter=1000, tol=1e-8, n_iter_no_change=100,
                       random_state=seed, early_stopping=False)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always', ConvergenceWarning)
        mlp.fit(xs.transform(inputs[train_mask]), ys.transform(target[train_mask]))
    model = Surrogate(mlp.coefs_, mlp.intercepts_, xs.mean_, xs.scale_, ys.mean_, ys.scale_)
    predictions = mlp.predict(xs.transform(inputs))*ys.scale_+ys.mean_
    errors = (predictions-target)*inputs[:, 2:3]
    # Analytic spatial L2 norm: sin(pi*x) and sin(2*pi*x) are orthogonal.
    spatial_mse = .5*(errors[:, 0]**2+AMPLITUDE**2*errors[:, 1]**2)
    scores = {name: float(np.sqrt(spatial_mse[split == i].mean()))
              for i, name in enumerate(['train_rmse', 'validation_rmse', 'test_rmse'])}
    scores.update(seed=seed, epochs=mlp.n_iter_,
                  convergence_warning=any(issubclass(w.category, ConvergenceWarning) for w in captured))
    return model, scores, np.array(mlp.loss_curve_), predictions
