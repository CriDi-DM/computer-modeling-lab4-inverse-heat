"""Independently validate the published dataset, weights and all 720 inverse fits."""
import csv
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image
from model import (field, sensitivity, information, observations, design_score,
                   LOWER, UPPER, WIDTH, TRUTH, SIGMA, AMPLITUDE, crank_nicolson)
from surrogate import Surrogate, dataset

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'


def read_csv(name):
    with (OUT/name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def main():
    meta = json.loads((OUT/'metadata.json').read_text(encoding='utf-8'))
    design = json.loads((OUT/'design.json').read_text(encoding='utf-8'))
    summary = json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    network = Surrogate.load(OUT/'network.npz')
    inputs, target, group, split, materials = dataset()
    with np.load(OUT/'dataset.npz', allow_pickle=False) as z:
        for name, values in [('inputs', inputs), ('target', target), ('group', group), ('split', split), ('materials', materials)]:
            if values.dtype.kind == 'f':
                # Platform exp/expm1 implementations can differ in the last bits.
                np.testing.assert_allclose(z[name], values, rtol=1e-13, atol=1e-14)
            else:
                np.testing.assert_array_equal(z[name], values)
    for a in range(3):
        for b in range(a):
            assert not set(group[split == a]) & set(group[split == b])
    np.testing.assert_allclose(network.x_mean, inputs[split == 0].mean(axis=0))
    np.testing.assert_allclose(network.x_scale, inputs[split == 0].std(axis=0))
    np.testing.assert_allclose(network.y_mean, target[split == 0].mean(axis=0))
    np.testing.assert_allclose(network.y_scale, target[split == 0].std(axis=0))
    h = (inputs-network.x_mean)/network.x_scale
    for i, (w, b) in enumerate(zip(network.weights, network.biases)):
        h = h @ w + b
        if i < len(network.weights)-1:
            h = np.tanh(h)
    prediction = h*network.y_scale+network.y_mean
    with np.load(OUT/'surrogate_predictions.npz', allow_pickle=False) as z:
        np.testing.assert_allclose(z['corrections'], prediction, rtol=1e-12, atol=1e-12)
    training = read_csv('training.csv')
    chosen = min(training, key=lambda r: float(r['validation_rmse']))
    assert int(chosen['seed']) == meta['selected_seed']
    error = (prediction-target)*inputs[:, 2:3]
    squared_spatial_error = .5*(error[:, 0]**2+AMPLITUDE**2*error[:, 1]**2)
    for i, name in enumerate(['train_rmse', 'validation_rmse', 'test_rmse']):
        np.testing.assert_allclose(float(chosen[name]), np.sqrt(squared_spatial_error[split == i].mean()))
    with np.load(OUT/'learning.npz', allow_pickle=False) as z:
        for r in training:
            curve = z['seed_'+r['seed']]
            assert len(curve) == int(r['epochs']) and np.isfinite(curve).all()

    layouts = design['sensors']
    np.testing.assert_allclose(design['objective'], design_score(layouts['optimal']))
    assert layouts['optimal'][0] < .48 and layouts['optimal'][1] > .52
    for row in design['information_at_truth']:
        matrix = information(TRUTH, layouts[row['layout']])
        assert np.linalg.matrix_rank(matrix) == row['rank']
        eig = np.linalg.eigvalsh(matrix)
        np.testing.assert_allclose([row['eigen_min'], row['eigen_max']], eig, atol=1e-10)
    assert np.linalg.matrix_rank(information(TRUTH, layouts['center'])) == 1
    assert np.linalg.matrix_rank(information(TRUTH, layouts['optimal'])) == 2

    rows = read_csv('inversions.csv')
    expected = {(noise, layout, repeat, method) for noise in meta['noise_levels']
                for layout in layouts for repeat in range(meta['repeats']) for method in ['exact', 'mlp']}
    actual = {(float(r['noise']), r['layout'], int(r['repeat']), r['method']) for r in rows}
    assert len(rows) == len(expected) == len(actual) == meta['inverse_fits'] == 720
    with np.load(OUT/'measurements.npz', allow_pickle=False) as z:
        noise = np.random.default_rng(meta['noise_seed']).normal(size=z['standard_noise'].shape)
        np.testing.assert_allclose(z['standard_noise'], noise, rtol=1e-14, atol=1e-14)
        for i, sigma in enumerate(meta['noise_levels']):
            for key, sensors in layouts.items():
                x, t = observations(sensors)
                np.testing.assert_allclose(z[f'{key}_{i}'], field(TRUTH, x, t)[None, :]+sigma*noise[i])
        for row in rows:
            p = np.array([float(row['alpha']), float(row['beta'])])
            assert np.all((p >= LOWER) & (p <= UPPER)) and row['success'] == 'True'
            assert (np.min(np.minimum(p-LOWER, UPPER-p)) < 1e-5) == (row['at_bound'] == 'True')
            i = meta['noise_levels'].index(float(row['noise']))
            measured = z[f'{row["layout"]}_{i}'][int(row['repeat'])]
            x, t = observations(layouts[row['layout']])
            predicted = (field if row['method'] == 'exact' else network)(p, x, t)
            np.testing.assert_allclose(np.sum(((predicted-measured)/SIGMA)**2), float(row['cost']), rtol=1e-8, atol=1e-9)
            np.testing.assert_allclose(np.pi**2*p[0]+p[1], float(row['rate1']))
    rng = np.random.default_rng(meta['bootstrap_seed'])
    for s in summary:
        selected = [r for r in rows if float(r['noise']) == s['noise'] and r['layout'] == s['layout'] and r['method'] == s['method']]
        errors = np.array([[float(r['alpha']), float(r['beta'])] for r in selected])-TRUTH
        for i, name in enumerate(['alpha', 'beta']):
            np.testing.assert_allclose(s[name+'_rmse'], np.sqrt(np.mean(errors[:, i]**2)))
            np.testing.assert_allclose(s[name+'_bias'], errors[:, i].mean())
            draws = rng.integers(0, len(errors), (1000, len(errors)))
            interval = np.quantile(np.sqrt(np.mean(errors[draws, i]**2, axis=1)), [.025, .975])
            np.testing.assert_allclose(s[name+'_rmse_ci95'], interval)
        np.testing.assert_allclose(s['rate1_rmse'], np.sqrt(np.mean((np.pi**2*errors[:, 0]+errors[:, 1])**2)))
        np.testing.assert_allclose(s['boundary_fraction'], np.mean([r['at_bound'] == 'True' for r in selected]))
    search = json.loads((OUT/'search.json').read_text(encoding='utf-8'))
    np.testing.assert_allclose(search['local']['cost'], search['global']['cost'], rtol=1e-8)
    params = np.array([r['parameters'] for r in search['center_noiseless_multistart']])
    assert np.ptp(params[:, 0]) > .04
    np.testing.assert_allclose(np.pi**2*params[:, 0]+params[:, 1], np.pi**2*TRUTH[0]+TRUTH[1], atol=1e-10)
    for r in read_csv('mesh.csv'):
        x, u = crank_nicolson(TRUTH, nx=int(r['nx']), steps=int(r['steps']))
        np.testing.assert_allclose(float(r['max_error']), np.max(np.abs(u-field(TRUTH, x, 1.2))))
    with np.load(OUT/'field.npz', allow_pickle=False) as z:
        x, t = np.meshgrid(z['x'], z['t'])
        np.testing.assert_allclose(z['exact'], field(TRUTH, x, t))
        np.testing.assert_allclose(z['mlp'], network(TRUTH, x, t))
    for name in ['forward', 'identifiability', 'design', 'inverse', 'surrogate']:
        with Image.open(OUT/(name+'.png')) as image:
            assert min(image.size) > 500
            image.verify()
    with Image.open(OUT/'cooling.gif') as gif:
        assert gif.n_frames == 76
        for i in range(gif.n_frames):
            gif.seek(i)
            gif.load()
    for name in ['docs/report.pdf', 'docs/title.pdf']:
        assert (ROOT/name).read_bytes().startswith(b'%PDF-')
    readme = (ROOT/'README.md').read_text(encoding='utf-8')
    for link in re.findall(r'\]\(([^)]+)\)', readme):
        if not link.startswith(('http://', 'https://', '#')):
            assert (ROOT/link).is_file(), link
    print('OK: disjoint material splits, numeric MLP, selected test RMSE, 720 fits, bootstrap intervals, identifiability, mesh, 5 PNG, 76 GIF frames, PDF and links.')


if __name__ == '__main__':
    main()
