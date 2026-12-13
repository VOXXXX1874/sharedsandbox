"""Coarse static workload summaries for admission; not measured resource profiles."""

import ast
from collections import defaultdict
from functools import lru_cache
from statistics import median


FRAMEWORKS = frozenset({"torch", "tensorflow", "keras", "sklearn", "xgboost", "lightgbm", "catboost",
                        "transformers", "timm", "pandas", "numpy", "scipy", "PIL", "cv2"})
PARAMETERS = frozenset({"batch_size", "n_estimators", "max_depth", "num_workers", "epochs", "n_jobs",
                       "max_length", "image_size", "num_train_epochs", "per_device_train_batch_size"})
PHASE_CALLS = {
    "load": {"read_csv", "read_parquet", "DataLoader", "ImageFolder"},
    "transform": {"fit_transform", "map", "tokenize"},
    "train": {"fit", "train", "backward"},
    "predict": {"predict", "predict_proba", "generate"},
    "write": {"to_csv"},
}


def historical_peaks(windows):
    groups = defaultdict(list)
    for window in windows:
        if not window['name'].startswith('multi-mixed-'):
            continue
        for row in window['records']:
            item, observed = row['input'], row['observed']
            if item['purpose'] != 'candidate' or observed['state'] != 'succeeded':
                continue
            code = summarize(item['code'])
            family = tuple(code.get('frameworks', ()))
            gpu = observed['sampled_gpu_peak_mib']
            rss = observed['sampled_rss_peak_kib']
            sample = (gpu, rss, observed.get('sampled_resource_curve'))
            groups[(item['task'], family)].append(sample)
            groups[(item['task'], None)].append(sample)
    return dict(groups)


def with_historical_peaks(summary, task, groups):
    samples = groups.get((task, tuple(summary.get('frameworks', ()))), ())
    group = 'task_and_frameworks'
    if len(samples) < 5:
        samples = groups.get((task, None), ())
        group = 'task'
    if not samples:
        return summary
    gpu = [sample[0] for sample in samples if sample[0] is not None]
    rss = [sample[1] for sample in samples if sample[1] is not None]
    curves = [sample[2] for sample in samples if sample[2] is not None]
    trajectory = 'unknown'
    if curves:
        bins = []
        for index in range(4):
            matching = [curve['bins'][index] for curve in curves
                        if len(curve['bins']) == 4 and curve['bins'][index]['start_fraction'] == index / 4
                        and curve['bins'][index]['end_fraction'] == (index + 1) / 4]
            values = {resource: [sample[resource] for sample in matching if sample[resource] is not None]
                      for resource in ('gpu_mib', 'host_mib')}
            bins.append({'start_fraction': index / 4, 'end_fraction': (index + 1) / 4,
                         **{resource: round(median(readings)) if readings else None
                            for resource, readings in values.items()},
                         **{resource + '_histories': len(readings) for resource, readings in values.items()}})
        trajectory = {'lease_seconds_p50': round(median(curve['lease_seconds'] for curve in curves), 1),
                      'histories': len(curves), 'bins': bins,
                      'source': 'historical_colocated_4090_successes', 'group': group,
                      'uncertainty': 'Group prior, not a candidate measurement or a guaranteed phase schedule.'}
    return {**summary, 'peak_gpu_mib': round(median(gpu)) if gpu else None,
            'peak_host_mib': round(median(rss) / 1024) if rss else None,
            'peak_source': 'historical_colocated_4090_successes', 'peak_group': group,
            'gpu_peak_samples': len(gpu), 'host_peak_samples': len(rss), 'resource_curve': trajectory}


@lru_cache(maxsize=256)
def summarize(code):
    try:
        if len(code) > 200_000:
            return {"status": "too_large"}
        tree = ast.parse(code)
    except (SyntaxError, RecursionError, ValueError):
        return {"status": "unparsed"}
    frameworks, models, gpu_signals, parameters, phases = set(), set(), set(), {}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            frameworks.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            frameworks.add(node.module.split('.')[0])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.lower() in {"cuda", "gpu", "cuda:0", "cuda:1", "float16", "bfloat16"}:
                gpu_signals.add(node.value.lower())
        elif isinstance(node, ast.Call):
            function = node.func
            name = function.id if isinstance(function, ast.Name) else getattr(function, "attr", "")
            phases.update(phase for phase, calls in PHASE_CALLS.items() if name in calls)
            if name and name.isascii() and len(name) <= 40 and name.lower().startswith((
                    "resnet", "efficientnet", "mobilenet", "vit_", "convnext", "catboost", "xgb", "lgbm",
                    "automodel", "randomforest", "logisticregression", "tfidfvectorizer")):
                models.add(name)
            for keyword in node.keywords:
                if (keyword.arg in PARAMETERS and isinstance(keyword.value, ast.Constant)
                        and type(keyword.value.value) is int and abs(keyword.value.value) <= 10**9):
                    parameters[keyword.arg] = keyword.value.value
    return {"frameworks": sorted(frameworks & FRAMEWORKS), "model_symbols": sorted(models)[:6],
            "gpu_signals": sorted(gpu_signals), "literal_parameters": parameters,
            "phase_hints": sorted(phases), "peak_gpu_mib": None, "peak_host_mib": None,
            "resource_curve": "unknown"}
