"""Independent standard/chaotic DBO searches for four batteries and three seeds."""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import search_batch as batch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

engine = batch.engine
experiment = engine.experiment
DATASETS = ('CS2_35', 'CS2_36', 'CS2_37', 'CS2_38')
SEEDS = (2004, 2026, 2027)
METHODS = {
    'standard': {'arm': 'S', 'name': 'Standard-DBO-ResidualMLP',
                 'label': 'Standard DBO', 'color': '#2878b5', 'initialization': 'uniform'},
    'chaotic': {'arm': 'C', 'name': 'Chaotic-DBO-ResidualMLP',
                'label': 'Chaotic DBO', 'color': '#248e75', 'initialization': 'logistic'},
}
METRICS = ('RMSE', 'MAE', 'MAPE', 'R2')
OUTPUT_ROOT = ROOT / 'results/CS2_standard_chaotic_three_seeds_CPU_8x12'
LOG = logging.getLogger('cs2_three_seeds')


def set_seed(seed):
    # Both the backbone and the older residual helper have module-level seeds.
    # Updating only the DBO seed would leave MLP initialization/shuffling at2004.
    experiment.SEED = int(seed)
    experiment.residual.SEED = int(seed)
    experiment.residual.MEMORY = 8
    experiment.seed_all(int(seed))
    assert experiment.SEED == experiment.residual.SEED == seed


def register_methods():
    engine.METHODS = {key: value.copy() for key, value in METHODS.items()}
    for method, config in METHODS.items():
        experiment.ARMS[config['arm']] = {
            **config, 'optimizer': method, 'residual_module': True,
        }


def load_completed(path, prepared, space, training, cli):
    """Reuse completed experiments only after checking their original evidence."""
    if path is None:
        return {}
    path = path.resolve()
    payload = experiment.read_json(path)
    if payload.get('schema_version') != 1:
        raise ValueError('Unsupported completed-result manifest')
    completed = {}
    expected = {
        'features': experiment.FEATURES, 'history': 64, 'horizon': 8,
        'residual_count': 8, 'split': [.5, .1, .1, .1, .2],
        'population': cli.population, 'iterations': cli.iterations,
        'search_space': space, 'search_epochs': cli.search_epochs,
        'search_patience': cli.search_patience, 'final_epochs': cli.final_epochs,
        'final_patience': cli.final_patience, 'training_args': training,
    }
    for entry in payload['entries']:
        directory = path.parent / entry['evidence_dir']
        for relative, digest in entry['sha256'].items():
            if experiment.hash_file(directory / relative) != digest:
                raise ValueError(f'Changed reuse evidence: {directory / relative}')
        settings = experiment.read_json(directory / 'experiment_settings.json')
        for name, value in expected.items():
            if settings.get(name) != value:
                raise ValueError(f'Reused experiment has different {name}: {directory}')
        records = pd.read_csv(directory / 'metrics.csv').to_dict('records')
        if len(records) != 1:
            raise ValueError(f'Expected one completed metric row: {directory}')
        row = records[0]
        dataset, seed, method = row['dataset'], int(row['seed']), row['algorithm']
        if method not in METHODS or row['model'] != METHODS[method]['name']:
            raise ValueError(f'Unexpected reused model: {directory}')
        if seed != settings['seed'] or seed != 2004:
            raise ValueError('This manifest must contain the completed seed2004 experiments')
        config = experiment.read_json(directory / 'run_config.json')
        best = experiment.read_json(directory / 'best_parameters.json')
        if (best['objective_calls'] != cli.population * cli.iterations
                or best.get('stealing_guidance_count', 0) != 0
                or best.get('perturbation_triggers', 0) != 0):
            raise ValueError(f'Incompatible completed optimizer: {directory}')
        if len(pd.read_csv(directory / 'search_history.csv')) != best['objective_calls']:
            raise ValueError(f'Incomplete completed search: {directory}')
        predictions = pd.read_csv(directory / 'test_predictions.csv')
        if dataset not in prepared or seed not in cli.seeds:
            continue
        item = prepared[dataset]
        if (config['data']['sha256'] != item.data['sha256']
                or config['data']['accepted_rows'] != item.data['accepted_rows']
                or config['bounds'] != list(item.bounds)
                or config['input_columns'] != [*experiment.FEATURES, 'SOH']
                or config['seed'] != seed):
            raise ValueError(f'Completed experiment uses different data: {directory}')
        actual = item.module.metrics(predictions.SOH_true, predictions.SOH_pred)
        np.testing.assert_allclose([row[key] for key in METRICS],
                                   [actual[key] for key in METRICS], rtol=1e-9, atol=1e-12)
        if row['test_points'] != len(predictions):
            raise ValueError(f'Incomplete test predictions: {directory}')
        key = (seed, dataset)
        rows = completed.setdefault(key, [])
        if any(previous['algorithm'] == method for previous in rows):
            raise ValueError(f'Duplicate completed experiment: {key}/{method}')
        rows.append({**row, 'result_origin': 'reused_completed',
                     'source_run': entry['source_run']})
    for key, rows in completed.items():
        if {row['algorithm'] for row in rows} != set(METHODS):
            raise ValueError(f'Both completed algorithms are required for {key}')
    return completed


def summarize(rows, output, expected_seeds, datasets):
    frame = pd.DataFrame(rows).sort_values(['dataset', 'algorithm', 'seed'])
    assert not frame[['dataset', 'algorithm', 'seed']].duplicated().any()
    assert np.isfinite(frame[list(METRICS)].to_numpy()).all()
    frame.to_csv(output / 'all_seed_metrics.csv', index=False, encoding='utf-8-sig')
    stats = []
    for (dataset, algorithm), group in frame.groupby(['dataset', 'algorithm'], sort=True):
        record = {'dataset': dataset, 'algorithm': algorithm,
                  'completed_seeds': len(group), 'expected_seeds': len(expected_seeds),
                  'complete': set(group.seed) == set(expected_seeds)}
        for metric in METRICS:
            record[f'{metric}_mean'] = float(group[metric].mean())
            record[f'{metric}_std'] = float(group[metric].std(ddof=1)) if len(group) >= 2 else None
        stats.append(record)
    summary = pd.DataFrame(stats)
    summary.to_csv(output / 'three_seed_mean_std.csv', index=False, encoding='utf-8-sig')
    overall = []
    for algorithm in METHODS:
        part = frame.loc[frame.algorithm.eq(algorithm)]
        seed_means = part.groupby('seed').filter(lambda x: set(x.dataset) == set(datasets))
        for seed, group in seed_means.groupby('seed'):
            overall.append({'algorithm': algorithm, 'seed': int(seed), 'datasets': len(group),
                            **{metric: float(group[metric].mean()) for metric in METRICS}})
    if overall:
        pd.DataFrame(overall).to_csv(output / 'per_seed_four_battery_means.csv',
                                    index=False, encoding='utf-8-sig')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    present = [d for d in datasets if d in set(frame.dataset)]
    x = np.arange(len(present))
    for ax, metric in zip(axes.flat, METRICS):
        for index, (method, config) in enumerate(METHODS.items()):
            part = summary.loc[summary.algorithm.eq(method)].set_index('dataset').reindex(present)
            values = part[f'{metric}_mean'].to_numpy(float)
            errors = pd.to_numeric(part[f'{metric}_std'], errors='raise').fillna(0).to_numpy(float)
            ax.bar(x + (index - .5) * .34, values, width=.32, yerr=errors,
                   capsize=4, label=config['label'], color=config['color'], zorder=3)
        ax.set(title=metric, xticks=x, xticklabels=present)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.18)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='outside upper center',
               ncol=2, frameon=False)
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'three_seed_performance.{extension}', dpi=300)
    plt.close(fig)


def check_models(prepared, space, training, cli):
    device = torch.device('cpu')
    fingerprints = {}
    for seed in cli.seeds:
        set_seed(seed)
        for method in METHODS:
            positions = engine.initial_population(method, cli.population, len(space))
            expected = (np.random.default_rng(seed).random((cli.population, 13)) if method == 'standard'
                        else engine.chaotic_population(seed, cli.population, 13))
            np.testing.assert_array_equal(positions, expected)
            fingerprints[seed, method] = positions.tobytes()
        for item in prepared.values():
            params = engine.decode_parameters(engine.initial_population('chaotic', cli.population, 13)[0], space)
            args = SimpleNamespace(**{**training, **params, 'seed': seed})
            config = item.adapter.config_for(args, 8, 'TimeBridge-Original')
            config.attn_dropout = args.attn_dropout
            experiment.seed_all(seed)
            base = item.module.build_plain_timebridge(config).to(device).eval()
            model = experiment.residual.make_model(8, args, True, device).eval()
            digest = experiment.digest(model)
            again = experiment.residual.make_model(8, args, True, device).eval()
            assert experiment.digest(again) == digest
            origin = item.bounds[1]
            window = item.values[origin - 64:origin][None]
            context = experiment.residual.ObservedResidualContext(
                np.zeros((len(item.values)-origin-7, 8), np.float32), origin)
            with torch.inference_mode():
                baseline = base(torch.from_numpy(window), None, None, None)[..., -1]
                corrected = baseline + model(torch.from_numpy(context(window, [origin])), baseline)
            assert corrected.shape == (1, 8) and torch.isfinite(corrected).all()
            assert model.net[0].in_features == 97
            print(f'{item.dataset} seed={seed}: data, initialization, MLP seed and H8 forward OK', flush=True)
            del base, model, again
    if len(cli.seeds) > 1:
        for method in METHODS:
            assert len({fingerprints[seed, method] for seed in cli.seeds}) == len(cli.seeds)
    # Check actual search routing/caches for every seed, using a cheap objective.
    from tempfile import TemporaryDirectory
    from unittest import mock
    original_fit = experiment.fit_pipeline
    original_dataset = engine.DATASET
    small = SimpleNamespace(**{**vars(cli), 'iterations': 3, 'population': 4})
    small.perturb_patience = 3
    try:
        with TemporaryDirectory(prefix='cs2_three_seed_check_') as temporary:
            for seed in cli.seeds:
                set_seed(seed)
                output = Path(temporary) / f'seed_{seed}'
                (output / 'CHECK').mkdir(parents=True)
                engine.DATASET = 'CHECK'
                cache = {}

                def toy_fit(item, params, arguments, options, device):
                    assert experiment.SEED == experiment.residual.SEED == seed
                    return {'fitness': .01 + params['mlp_dropout'] ** 2,
                            'base_epoch': 1, 'mlp_epoch': 1}

                with mock.patch.object(experiment, 'fit_pipeline', side_effect=toy_fit), \
                     mock.patch.object(engine, 'dung_beetle_optimize', wraps=engine.dung_beetle_optimize) as optimizer:
                    for method, config in METHODS.items():
                        engine.search(None, space, training, small, torch.device('cpu'), output, method, cache)
                        assert optimizer.call_args.kwargs['seed'] == seed
                        folder = output / 'CHECK' / config['name']
                        initial = experiment.read_json(folder / 'initial_population.json')
                        assert initial['seed'] == seed and not initial['injected_candidate']
                        history = pd.read_csv(folder / 'search_history.csv')
                        assert len(history) == 12
                        best = experiment.read_json(folder / 'best_parameters.json')
                        assert best['stealing_guidance_count'] == best['perturbation_triggers'] == 0
                print(f'Seed{seed}: standard/chaotic routing, evaluation budget and isolated cache OK', flush=True)
    finally:
        experiment.fit_pipeline = original_fit
        engine.DATASET = original_dataset
    # Small real fit verifies the seed reaches both training stages and records.
    if cli.check_training:
        first = next(iter(prepared.values()))
        for seed in cli.seeds:
            set_seed(seed)
            params = engine.decode_parameters(engine.initial_population('standard', cli.population, 13)[0], space)
            probe = SimpleNamespace(search_epochs=1, search_patience=1, final_epochs=1, final_patience=1)
            fitted = experiment.fit_pipeline(first, params, training, probe, torch.device('cpu'))
            assert fitted['base_epoch'] == fitted['mlp_epoch'] == 1
            assert np.isfinite(fitted['fitness'])
            del fitted
            gc.collect()
            print(f'Seed{seed}: real one-epoch TimeBridge and residual-MLP training OK', flush=True)
    print('Checks passed; full searches were not started.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--population', type=int, default=8)
    parser.add_argument('--iterations', type=int, default=12)
    parser.add_argument('--search-epochs', type=int, default=30)
    parser.add_argument('--search-patience', type=int, default=6)
    parser.add_argument('--final-epochs', type=int, default=100)
    parser.add_argument('--final-patience', type=int, default=15)
    parser.add_argument('--threads', type=int, default=56)
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--reuse-completed', type=Path,
                        help='Manifest of completed seed2004 results to verify and reuse')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--check-training', action='store_true', help='With --check-only, fit one epoch per stage/seed')
    cli = parser.parse_args()
    cli.device, cli.perturb_patience = 'cpu', 3
    if len(set(cli.datasets)) != len(cli.datasets) or len(set(cli.seeds)) != len(cli.seeds):
        parser.error('Duplicate datasets or seeds')
    if any(seed < 0 or seed >= 2**32 for seed in cli.seeds) or cli.population < 4:
        parser.error('Require32-bit nonnegative seeds and population>=4')
    if min(cli.iterations, cli.threads, cli.search_epochs, cli.search_patience,
           cli.final_epochs, cli.final_patience) < 1:
        parser.error('All budgets/threads must be positive')
    if cli.check_training and not cli.check_only:
        parser.error('--check-training requires --check-only')
    torch.set_num_threads(cli.threads)
    register_methods()
    set_seed(cli.seeds[0])
    experiment.residual.check_synthetic_context()
    experiment.residual.LOG.setLevel(logging.WARNING)
    prepared = {name: experiment.prepare(name) for name in cli.datasets}
    space = engine.make_space(next(iter(prepared.values())).module)
    space['d_model'], space['d_ff'] = [32, 64, 128], [64, 128, 256, 512]
    assert len(space) == 13 and space['mlp_dropout'] == {'min': 0., 'max': .4}
    training = experiment.read_json(experiment.REFERENCE / 'run_config.json')['arguments']
    completed = load_completed(cli.reuse_completed, prepared, space, training, cli)
    if cli.check_only:
        print(f'Verified {sum(map(len, completed.values()))} completed results for reuse', flush=True)
        check_models(prepared, space, training, cli)
        return
    paths = sorted(set(engine.source_paths(next(iter(prepared.values()))))
                   | {Path(__file__).resolve(), Path(batch.__file__).resolve()}
                   | {Path(item.module.__file__).resolve() for item in prepared.values()})
    settings = {
        'datasets': cli.datasets, 'seeds': cli.seeds, 'methods': METHODS,
        'experiment_type': 'Independent search and final refit for every battery/method/seed',
        'features': experiment.FEATURES, 'history': 64, 'horizon': 8,
        'residual_count': 8, 'MLP_input_features': 97, 'split': [.5,.1,.1,.1,.2],
        'search_dimensions': 13, 'search_space': space,
        'population': cli.population, 'iterations': cli.iterations,
        'objective_calls_per_method_dataset_seed': cli.population * cli.iterations,
        'total_objective_calls': len(cli.datasets)*len(cli.seeds)*2*cli.population*cli.iterations,
        'reused_completed_model_runs': sum(map(len, completed.values())),
        'new_objective_calls': (len(cli.datasets)*len(cli.seeds)*2
                                - sum(map(len, completed.values()))) * cli.population * cli.iterations,
        'completed_result_manifest_sha256': (experiment.hash_file(cli.reuse_completed)
                                            if cli.reuse_completed else None),
        'reuse_policy': 'Reuse verified complete experiment results; do not inject their parameters into new searches',
        'search_epochs': cli.search_epochs, 'search_patience': cli.search_patience,
        'final_epochs': cli.final_epochs, 'final_patience': cli.final_patience,
        'candidate_cache_scope': 'Within battery and seed only; exact same decoded parameters',
        'reuse_previous_scores_or_parameters_in_new_search': False,
        'initial_candidate_injected': False, 'multi_elite_guidance': False,
        'stagnation_perturbation': False, 'explicit_population_elite_replacement': False,
        'optimizer_early_stop': False, 'model_training_early_stop': True,
        'seed_controls': ['DBO updates', 'initial population', 'TimeBridge initialization',
                          'TimeBridge shuffled batches', 'MLP initialization', 'MLP shuffled batches', 'Dropout'],
        'MLP_definition': 'One correction module including eight observed historical residual inputs',
        'fitness': 'Combined model validation RMSE on70-80%; test excluded from selection',
        'std_definition': 'Sample standard deviation across seed results, ddof=1',
        'device': 'cpu', 'torch_threads': torch.get_num_threads(),
        'logical_cpus': os.cpu_count(), 'torch_version': str(torch.__version__),
        'training_args': training, 'data': {name:item.data for name,item in prepared.items()},
        'source_sha256': {str(path.relative_to(ROOT)):experiment.hash_file(path) for path in paths},
    }
    output = (cli.run_dir or cli.output_root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    output.mkdir(parents=True, exist_ok=cli.run_dir is not None)
    settings_path = output / 'experiment_settings.json'
    if settings_path.exists():
        if experiment.read_json(settings_path) != settings:
            raise ValueError('Saved settings/data/source differ; choose a new run directory')
    else:
        experiment.save_json(settings_path, settings)
        for path in paths:
            target = output / 'source_code' / f'{experiment.hash_file(path)[:10]}_{path.name}'
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(path, target)

    class SeedFilter(logging.Filter):
        def filter(self, record):
            record.experiment_seed = experiment.SEED
            return True

    handlers = [logging.StreamHandler(), logging.FileHandler(output / 'run.log', encoding='utf-8')]
    for handler in handlers:
        handler.addFilter(SeedFilter())
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | seed=%(experiment_seed)s | %(message)s',
                        handlers=handlers, force=True)
    state = {'seed': cli.seeds[0], 'seed_folder': None, 'completed_pairs': 0}
    original_atomic = experiment.atomic_json

    def progress_writer(path, value):
        path = Path(path)
        if path.name == 'progress.json':
            value = {**value, 'seed': state['seed']}
        original_atomic(path, value)
        if path.name == 'progress.json' and path.parent == state['seed_folder']:
            original_atomic(output / 'progress.json', {
                **value, 'completed_dataset_seed_pairs': state['completed_pairs'],
                'total_dataset_seed_pairs': len(cli.datasets)*len(cli.seeds)})

    experiment.atomic_json = progress_writer
    LOG.info('Output:%s | seeds=%s | datasets=%s | %dx%d/method | CPU threads=%d',
             output, cli.seeds, cli.datasets, cli.population, cli.iterations, torch.get_num_threads())
    all_rows = []
    for seed in cli.seeds:
        set_seed(seed)
        seed_folder = output / f'seed_{seed}'
        seed_folder.mkdir(exist_ok=True)
        state.update(seed=seed, seed_folder=seed_folder)
        seed_rows = []
        for item in prepared.values():
            rows = completed.get((seed, item.dataset))
            if rows is not None:
                destination = seed_folder / item.dataset
                destination.mkdir(exist_ok=True)
                pd.DataFrame(rows).to_csv(destination / 'metrics.csv', index=False, encoding='utf-8-sig')
                experiment.save_json(destination / 'reused_reference.json', {
                    'manifest': str(cli.reuse_completed), 'rows': rows,
                    'note': 'Completed search and training reused; no new training for this seed/battery'})
                LOG.info('REUSE completed seed=%d %s; both searches and refits skipped', seed, item.dataset)
            else:
                rows = batch.run_dataset(item, space, training, cli, torch.device('cpu'), seed_folder)
                rows = [{**row, 'result_origin': 'new_independent_search', 'source_run': ''} for row in rows]
            assert all(row['seed'] == seed for row in rows)
            seed_rows.extend(rows)
            all_rows.extend(rows)
            pd.DataFrame(seed_rows).to_csv(seed_folder / 'all_dataset_metrics.csv',
                                          index=False, encoding='utf-8-sig')
            state['completed_pairs'] += 1
            summarize(all_rows, output, cli.seeds, cli.datasets)
            LOG.info('Finished battery/seed pairs:%d/%d',state['completed_pairs'],len(cli.datasets)*len(cli.seeds))
        experiment.save_json(seed_folder / 'completion.json', {
            'complete': True, 'seed': seed, 'datasets': cli.datasets, 'methods': list(METHODS)})
    experiment.atomic_json(output / 'progress.json', {'stage': 'complete', 'seeds': cli.seeds,
        'datasets': cli.datasets, 'completed_model_runs': len(all_rows)})
    experiment.save_json(output / 'completion.json', {'complete': True, 'seeds': cli.seeds,
        'datasets': cli.datasets, 'methods': list(METHODS), 'model_runs': len(all_rows),
        'total_objective_calls': settings['total_objective_calls'],
        'new_objective_calls': settings['new_objective_calls'],
        'reused_completed_model_runs': settings['reused_completed_model_runs']})
    LOG.info('COMPLETED:%s',output)


if __name__ == '__main__':
    main()


CONFIG = ROOT / "config/fixed_ab_128_256.json"


def ablation_main():
    parser = argparse.ArgumentParser(description="Fixed 128/256 A/B ablation")
    parser.add_argument("--datasets", nargs="+", choices=experiment.DATASETS,
                        default=list(experiment.DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[2004, 2026, 2027])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "outputs/fixed_ab_128_256")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if (len(set(args.datasets)) != len(args.datasets)
            or len(set(args.seeds)) != len(args.seeds)
            or any(seed < 0 or seed >= 2**32 for seed in args.seeds)
            or args.threads < 1):
        parser.error("Datasets and seeds must be distinct; seeds must be uint32; threads > 0")

    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    parameters = settings["parameters"]
    assert parameters["d_model"] == 128 and parameters["d_ff"] == 256
    assert settings["history"] == 64 and settings["horizon"] == 8
    assert settings["epochs"] == 100 and settings["patience"] == 15
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    experiment.residual.MEMORY = 8
    experiment.residual.check_synthetic_context()
    prepared = {dataset: experiment.prepare(dataset) for dataset in args.datasets}
    for dataset, item in prepared.items():
        assert item.bounds == settings["bounds"][dataset]
        assert item.data["sha256"] == settings["data_sha256"][dataset]
        candidate = SimpleNamespace(**{**settings["training_args"], **parameters,
                                       "seed": args.seeds[0]})
        config = item.adapter.config_for(candidate, 8, "TimeBridge-Original")
        config.attn_dropout = candidate.attn_dropout
        backbone = item.module.build_plain_timebridge(config).to(device).eval()
        with torch.inference_mode():
            forecast = backbone(torch.from_numpy(item.values[:64][None]),
                                None, None, None)
        assert forecast.shape == (1, 8, 8) and torch.isfinite(forecast).all()
        del backbone
        print(f"{dataset}: data hash, split, dimensions and forward pass OK", flush=True)
    if args.check_only:
        print("Checks passed; no training started.", flush=True)
        return

    output = args.run_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    options = SimpleNamespace(final_epochs=settings["epochs"],
                              final_patience=settings["patience"])
    rows = []
    for seed in args.seeds:
        experiment.SEED = experiment.residual.SEED = int(seed)
        experiment.seed_all(seed)
        for dataset, item in prepared.items():
            folder = output / f"seed_{seed}" / dataset
            saved = [folder / experiment.ARMS[arm]["name"] / "fit_complete.json"
                     for arm in ("A", "B")]
            if not all(path.exists() for path in saved):
                print(f"Training seed={seed} {dataset}", flush=True)
                fitted = experiment.fit_pipeline(item, parameters,
                                                 settings["training_args"],
                                                 options, device, final=True)
                for arm in ("A", "B"):
                    experiment.save_final(folder / experiment.ARMS[arm]["name"],
                                          fitted, item, arm)
                del fitted
                gc.collect()
            pair = []
            for arm in ("A", "B"):
                row, table = experiment.evaluate_arm(
                    item, folder / experiment.ARMS[arm]["name"], arm, device)
                pair.append(table)
                rows.append(row)
                pd.DataFrame(rows).to_csv(output / "all_seed_metrics.csv",
                                          index=False, encoding="utf-8-sig")
                print(f"seed={seed} {dataset} arm={arm} RMSE={row['RMSE']:.8f}",
                      flush=True)
            np.testing.assert_array_equal(pair[0]["SOH_true"], pair[1]["SOH_true"])
    frame = pd.DataFrame(rows)
    means = frame.groupby(["dataset", "arm"])[["RMSE", "MAE", "MAPE", "R2"]].mean()
    means.to_csv(output / "three_seed_means.csv", encoding="utf-8-sig")
    print(f"Completed: {output}", flush=True)

