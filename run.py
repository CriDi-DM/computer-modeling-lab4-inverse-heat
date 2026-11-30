"""Reproduce the complete study on CPU: python run.py. Published outputs are included."""
# Single-thread BLAS makes small MLP training faster and timing less variable.
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import csv
import importlib.metadata
import json
import platform
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LogNorm
from threadpoolctl import threadpool_limits
from model import (field, observations, information, optimize_sensors, design_score,
                   fit_parameters, global_fit, crank_nicolson, sensitivity,
                   LOWER, UPPER, WIDTH, TRUTH, TIMES, SIGMA, PRIOR, AMPLITUDE)
from surrogate import dataset, train

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
REPEATS = 40
NOISE_LEVELS = [.002, .01, .03]
TRAIN_SEEDS = [2026, 2027, 2028]
BLUE, RED, GOLD = '#2358a5', '#d74343', '#d18b00'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'})


def csv_write(name, rows):
    with (OUT/name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=180, bbox_inches='tight')
    plt.close(fig)


def rms_ci(errors, rng):
    errors = np.asarray(errors)
    draws = rng.integers(0, len(errors), (1000, len(errors)))
    return [float(v) for v in np.quantile(np.sqrt(np.mean(errors[draws]**2, axis=1)), [.025, .975])]


def main():
    OUT.mkdir(exist_ok=True)
    started = time.perf_counter()
    inputs, target, group, split, materials = dataset()
    np.savez_compressed(OUT/'dataset.npz', inputs=inputs, target=target, group=group,
                        split=split, materials=materials)
    scores, models, predictions, losses = [], [], [], {}
    for seed in TRAIN_SEEDS:
        clock = time.perf_counter()
        with threadpool_limits(limits=1):
            network, score, curve, prediction = train(inputs, target, split, seed)
        score['seconds'] = time.perf_counter()-clock
        scores.append(score)
        models.append(network)
        predictions.append(prediction)
        losses['seed_'+str(seed)] = curve
        print('MLP', score, flush=True)
    best = int(np.argmin([s['validation_rmse'] for s in scores]))
    network = models[best]
    network.save(OUT/'network.npz')
    np.savez_compressed(OUT/'learning.npz', **losses)
    np.savez_compressed(OUT/'surrogate_predictions.npz', corrections=predictions[best])
    csv_write('training.csv', scores)

    design = optimize_sensors()
    layouts = {'center': np.array([.5, .5]), 'quarter': np.array([.25, .75]), 'optimal': design.x}
    info_rows = []
    for key, sensors in layouts.items():
        matrix = information(TRUTH, sensors)
        eig = np.linalg.eigvalsh(matrix)
        full_rank = np.linalg.matrix_rank(matrix) == 2
        covariance = np.linalg.inv(matrix) if full_rank else np.full((2, 2), np.nan)
        info_rows.append({'layout': key, 'x1': float(sensors[0]), 'x2': float(sensors[1]),
            'rank': int(np.linalg.matrix_rank(matrix)), 'eigen_min': float(eig[0]),
            'eigen_max': float(eig[1]), 'condition': float(eig[1]/eig[0]) if full_rank else None,
            'alpha_local_sd': float(np.sqrt(covariance[0, 0])*WIDTH[0]) if full_rank else None,
            'beta_local_sd': float(np.sqrt(covariance[1, 1])*WIDTH[1]) if full_rank else None})
    design_data = {'sensors': {k: v.tolist() for k, v in layouts.items()},
        'prior': PRIOR.tolist(), 'objective': float(-design.fun), 'nfev': int(design.nfev),
        'success': bool(design.success), 'information_at_truth': info_rows}
    (OUT/'design.json').write_text(json.dumps(design_data, indent=2, allow_nan=False), encoding='utf-8')
    print('Sensor design', layouts, flush=True)

    rng = np.random.default_rng(404)
    standard_noise = rng.normal(size=(len(NOISE_LEVELS), REPEATS, 2*len(TIMES)))
    records, measurement_arrays = [], {}
    for noise_i, noise in enumerate(NOISE_LEVELS):
        for layout, sensors in layouts.items():
            x, t = observations(sensors)
            y = field(TRUTH, x, t)[None, :] + noise*standard_noise[noise_i]
            measurement_arrays[f'{layout}_{noise_i}'] = y
            for repeat in range(REPEATS):
                for name, predictor in [('exact', field), ('mlp', network)]:
                    result = fit_parameters(y[repeat], sensors, predictor)
                    records.append({'noise': noise, 'layout': layout, 'repeat': repeat, 'method': name,
                        'alpha': float(result.x[0]), 'beta': float(result.x[1]),
                        'rate1': float(np.pi**2*result.x[0]+result.x[1]),
                        'cost': float(2*result.cost), 'nfev': int(result.nfev),
                        'at_bound': bool(np.any(np.minimum(result.x-LOWER, UPPER-result.x) < 1e-5)),
                        'success': bool(result.success)})
            print(f'Inverse {layout:8s} sigma={noise}: {REPEATS} paired trials', flush=True)
    np.savez_compressed(OUT/'measurements.npz', standard_noise=standard_noise, **measurement_arrays)
    csv_write('inversions.csv', records)
    ci_rng = np.random.default_rng(405)
    summary = []
    for noise in NOISE_LEVELS:
        for layout in layouts:
            for method in ['exact', 'mlp']:
                rows = [r for r in records if r['noise'] == noise and r['layout'] == layout and r['method'] == method]
                estimates = np.array([[r['alpha'], r['beta']] for r in rows])
                errors = estimates-TRUTH
                summary.append({'noise': noise, 'layout': layout, 'method': method,
                    'alpha_rmse': float(np.sqrt(np.mean(errors[:, 0]**2))),
                    'beta_rmse': float(np.sqrt(np.mean(errors[:, 1]**2))),
                    'alpha_rmse_ci95': rms_ci(errors[:, 0], ci_rng),
                    'beta_rmse_ci95': rms_ci(errors[:, 1], ci_rng),
                    'alpha_bias': float(errors[:, 0].mean()), 'beta_bias': float(errors[:, 1].mean()),
                    'rate1_rmse': float(np.sqrt(np.mean((np.pi**2*errors[:, 0]+errors[:, 1])**2))),
                    'boundary_fraction': float(np.mean([r['at_bound'] for r in rows]))})
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')

    x, t = observations(layouts['optimal'])
    y = measurement_arrays['optimal_1'][0]
    clock = time.perf_counter()
    global_result = global_fit(y, layouts['optimal'])
    global_seconds = time.perf_counter()-clock
    clock = time.perf_counter()
    local_result = fit_parameters(y, layouts['optimal'])
    local_seconds = time.perf_counter()-clock
    search = {'global': {'parameters': global_result.x.tolist(), 'cost': float(global_result.fun),
                         'nfev': int(global_result.nfev), 'seconds': global_seconds},
              'local': {'parameters': local_result.x.tolist(), 'cost': float(2*local_result.cost),
                        'nfev': int(local_result.nfev), 'seconds': local_seconds},
              'center_noiseless_multistart': []}
    xc, tc = observations(layouts['center'])
    for start in [[.06, .1], [.24, .7], [.1, .7], [.2, .1]]:
        r = fit_parameters(field(TRUTH, xc, tc), layouts['center'], start=start)
        search['center_noiseless_multistart'].append({'start': start, 'parameters': r.x.tolist(), 'cost': float(2*r.cost)})
    (OUT/'search.json').write_text(json.dumps(search, indent=2), encoding='utf-8')

    mesh = []
    for nx in [21, 41, 81, 161]:
        xx, numerical = crank_nicolson(TRUTH, nx=nx, steps=1600)
        mesh.append({'nx': nx, 'dx': 1/(nx-1), 'steps': 1600,
                     'max_error': float(np.max(np.abs(numerical-field(TRUTH, xx, 1.2))))})
    csv_write('mesh.csv', mesh)

    # Figures use a white print background, matching the original laboratory report.
    xx, tt = np.linspace(0, 1, 161), np.linspace(0, 1.2, 151)
    X, T = np.meshgrid(xx, tt)
    U, Un = field(TRUTH, X, T), network(TRUTH, X, T)
    np.savez_compressed(OUT/'field.npz', x=xx, t=tt, exact=U, mlp=Un)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    im = axes[0].imshow(U, origin='lower', aspect='auto', extent=[0, 1, 0, 1.2], cmap='inferno')
    for sensor in layouts['optimal']: axes[0].axvline(sensor, color='cyan', ls='--', lw=1)
    axes[0].set(xlabel='Координата x', ylabel='Время t', title='Остывание и выбранные датчики')
    fig.colorbar(im, ax=axes[0], label='u(x,t)')
    for j, sensor in enumerate(layouts['optimal']):
        axes[1].plot(TIMES, field(TRUTH, sensor, TIMES), color=[BLUE, RED][j], label=f'x = {sensor:.3f}')
        axes[1].scatter(TIMES, y.reshape(2, -1)[j], color=[BLUE, RED][j], s=18)
    axes[1].set(xlabel='Время t', ylabel='Температура', title='Измерения с шумом σ = 0,01')
    axes[1].legend()
    axes[2].loglog([m['dx'] for m in mesh], [m['max_error'] for m in mesh], 'o-', color=BLUE)
    axes[2].set(xlabel='Шаг Δx', ylabel='Максимальная ошибка', title='Независимая схема Кранка–Николсон')
    axes[2].grid(alpha=.3)
    save(fig, 'forward.png')

    alpha, beta = np.linspace(LOWER[0], UPPER[0], 101), np.linspace(LOWER[1], UPPER[1], 101)
    A, B = np.meshgrid(alpha, beta)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, key, title in zip(axes, ['center', 'optimal'], ['Центральные измерения: долина решений', 'Оптимальные датчики: выделенный минимум']):
        x, t = observations(layouts[key])
        observed = measurement_arrays[f'{key}_1'][0]
        objective = np.array([np.sum(((field([a, b], x, t)-observed)/SIGMA)**2) for a, b in zip(A.ravel(), B.ravel())]).reshape(A.shape)
        im = ax.pcolormesh(A, B, objective+1, shading='auto', norm=LogNorm(), cmap='viridis')
        ax.plot(*TRUTH, 'rx', ms=9, mew=2, label='Истинные параметры')
        ax.set(xlabel='Температуропроводность α', ylabel='Теплопотери β', title=title)
        ax.legend(fontsize=8)
        fig.colorbar(im, ax=ax, label='χ² + 1, логарифмическая шкала')
    save(fig, 'identifiability.png')

    grid1, grid2 = np.linspace(.08, .48, 61), np.linspace(.52, .92, 61)
    D = np.array([[design_score([a, b]) for a in grid1] for b in grid2])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    im = axes[0].imshow(D, origin='lower', aspect='auto', extent=[.08, .48, .52, .92], cmap='viridis')
    axes[0].plot(*design.x, 'r*', ms=14)
    axes[0].set(xlabel='Первый датчик x₁', ylabel='Второй датчик x₂', title='Средний log det F по 9 априорным точкам')
    fig.colorbar(im, ax=axes[0])
    for key, color in [('center', '#777777'), ('quarter', BLUE), ('optimal', RED)]:
        x, t = observations(layouts[key])
        j = sensitivity(TRUTH, x, t)*WIDTH/SIGMA
        axes[1].scatter(j[:, 0], j[:, 1], s=18, alpha=.7, label=key, color=color)
    axes[1].set(xlabel='Чувствительность по α (масштабированная)', ylabel='Чувствительность по β', title='Различимость направлений чувствительности')
    axes[1].legend()
    axes[1].grid(alpha=.2)
    save(fig, 'design.png')

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key in zip(axes, layouts):
        for method, color, marker in [('exact', BLUE, 'o'), ('mlp', RED, '^')]:
            rows = [r for r in records if r['noise'] == .01 and r['layout'] == key and r['method'] == method]
            ax.scatter([r['alpha'] for r in rows], [r['beta'] for r in rows], s=19, alpha=.6, color=color, marker=marker, label=method)
        ax.plot(*TRUTH, 'k*', ms=12, label='Истина')
        ax.set(xlabel='α', ylabel='β', title=key, xlim=(.045, .255), ylim=(-.03, .83))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('40 реализаций шума σ = 0,01; одинаковые измерения для двух моделей')
    save(fig, 'inverse.png')

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for score in scores:
        axes[0].semilogy(losses['seed_'+str(score['seed'])], label=str(score['seed']))
    axes[0].set(xlabel='Эпоха', ylabel='Функция потерь sklearn', title='Обучение: только обучающая выборка')
    axes[0].legend()
    im = axes[1].imshow(Un-U, origin='lower', aspect='auto', extent=[0, 1, 0, 1.2], cmap='coolwarm')
    axes[1].set(xlabel='x', ylabel='t', title='Ошибка выбранного суррогата на исследуемом материале')
    fig.colorbar(im, ax=axes[1], label='u_MLP − u_exact')
    for method, color in [('exact', BLUE), ('mlp', RED)]:
        rows = [s for s in summary if s['layout'] == 'optimal' and s['method'] == method]
        axes[2].loglog(NOISE_LEVELS, [s['beta_rmse'] for s in rows], 'o-', color=color, label=method)
        intervals = np.array([s['beta_rmse_ci95'] for s in rows])
        axes[2].fill_between(NOISE_LEVELS, intervals[:, 0], intervals[:, 1], color=color, alpha=.12)
    axes[2].set(xlabel='Стандартное отклонение шума σ', ylabel='RMSE β', title='Ошибка обратной задачи и 95% bootstrap-интервалы')
    axes[2].legend()
    axes[2].grid(alpha=.2)
    save(fig, 'surrogate.png')

    fig, ax = plt.subplots(figsize=(8, 4))
    exact_line, = ax.plot(xx, U[0], color=BLUE, lw=2, label='Точная модель')
    mlp_line, = ax.plot(xx, Un[0], '--', color=RED, label='Нейросетевой суррогат')
    for j, sensor in enumerate(design.x):
        ax.axvline(sensor, color=GOLD, ls=':', label='Датчики' if j == 0 else None)
    ax.set(xlim=(0, 1), ylim=(-.03, 1.3), xlabel='Координата x', ylabel='Температура u')
    ax.legend(loc='upper right')
    title = ax.set_title('')
    def update(i):
        k = i*2
        exact_line.set_ydata(U[k])
        mlp_line.set_ydata(Un[k])
        title.set_text(f'Остывание стержня  /  t = {tt[k]:.3f}  /  α = 0,12; β = 0,35')
        return exact_line, mlp_line, title
    animation = FuncAnimation(fig, update, frames=76, interval=65)
    animation.save(OUT/'cooling.gif', writer=PillowWriter(fps=15))
    plt.close(fig)

    # Numeric tables are generated from the same records used by the figures.
    names = {'center': 'Центр', 'quarter': 'Четверти', 'optimal': 'Оптимум'}
    table = ['| Датчики | Модель | RMSE α | RMSE β | RMSE λ₁ | Доля на границе |', '|---|---|---:|---:|---:|---:|']
    tex = [r'\begin{tabular}{llrrrr}', r'\toprule',
           r'Датчики & Модель & RMSE $\alpha$ & RMSE $\beta$ & RMSE $\lambda_1$ & Граница, \%\\', r'\midrule']
    for s in summary:
        if s['noise'] != .01:
            continue
        values = [s[k] for k in ['alpha_rmse', 'beta_rmse', 'rate1_rmse']]
        table.append('| '+names[s['layout']]+' | '+s['method']+' | '+' | '.join(f'{v:.5f}' for v in values)+f' | {100*s["boundary_fraction"]:.1f}% |')
        tex.append(names[s['layout']]+' & '+s['method']+' & '+' & '.join(f'{v:.5f}' for v in values)+f' & {100*s["boundary_fraction"]:.1f}'+r'\\')
    tex.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT/'tables.md').write_text('\n'.join(table)+'\n', encoding='utf-8')
    (OUT/'inverse-table.tex').write_text('\n'.join(tex)+'\n', encoding='utf-8')
    macros = {'SensorOne': design.x[0], 'SensorTwo': design.x[1],
              'TestRMSE': scores[best]['test_rmse'], 'ValidationRMSE': scores[best]['validation_rmse'],
              'ChosenSeed': scores[best]['seed'], 'DesignCalls': design.nfev,
              'GlobalCalls': global_result.nfev, 'LocalCalls': local_result.nfev,
              'GlobalCost': global_result.fun, 'LocalCost': 2*local_result.cost,
              'GridError': mesh[-1]['max_error']}
    lines = ['\\newcommand{\\'+k+'}{'+(str(int(v)) if k.endswith('Calls') or k == 'ChosenSeed' else f'{v:.6f}')+'}' for k, v in macros.items()]
    (OUT/'numbers.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    meta = {'truth': TRUTH.tolist(), 'bounds': [LOWER.tolist(), UPPER.tolist()], 'amplitude': AMPLITUDE,
        'times': TIMES.tolist(), 'noise_levels': NOISE_LEVELS, 'noise_seed': 404, 'bootstrap_seed': 405,
        'repeats': REPEATS, 'inverse_fits': len(records), 'train_seeds': TRAIN_SEEDS,
        'selected_seed': scores[best]['seed'], 'selection_rule': 'minimum validation spatial field RMSE',
        'materials': {'train': 400, 'validation': 100, 'test': 100}, 'times_per_material': 16,
        'hidden_layers': [32, 32], 'optimizer': 'Adam', 'max_epochs': 1000,
        'python': platform.python_version(), 'versions': {p: importlib.metadata.version(p) for p in
            ['numpy', 'scipy', 'scikit-learn', 'matplotlib', 'Pillow', 'threadpoolctl']},
        'elapsed_seconds': time.perf_counter()-started}
    (OUT/'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('Selected model', scores[best], flush=True)
    print('DONE', len(records), 'inverse fits;', round(meta['elapsed_seconds'], 2), 'seconds', flush=True)


if __name__ == '__main__':
    main()
