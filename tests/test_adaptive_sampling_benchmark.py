"""Smoke-check benchmark CSV semantics on a CUDA host."""
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    exe = Path(sys.argv[1]).resolve()
    metrics = {'gpu_step_wall', 'gpu_step_events', 'cpu_step_wall', 'sampling_events',
               'gather_embedding_events', 'training_fixed_probes_events',
               'residual_events', 'update_events'}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ('mse', 'cicfm'):
            path = Path(tmp) / (mode + '.csv')
            subprocess.run([str(exe), '17', '7', '2', '8', '2', str(path), mode], check=True)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            require(len(rows) == 16, 'expected eight metrics per strategy')
            for strategy in ('uniform', 'adaptive'):
                selected = [r for r in rows if r['sampling'] == strategy]
                require({r['metric'] for r in selected} == metrics, 'missing metric')
            for r in rows:
                require(None not in r and None not in r.values(), 'CSV alignment')
                require(r['B'] == '2' and r['N'] == '17' and r['K'] == '7', 'shape metadata')
                require(r['mode'] == mode and r['gpu'], 'mode/GPU metadata')
                for key in ('median_ms', 'p90_ms', 'setup_ms', 'context_device_bytes'):
                    require(math.isfinite(float(r[key])) and float(r[key]) >= 0, 'invalid ' + key)
                require(float(r['p90_ms']) >= float(r['median_ms']), 'invalid percentiles')
        for args in (['0'], ['2', '3'], ['17', '7', '0'], ['nan']):
            require(subprocess.run([str(exe), *args], capture_output=True).returncode != 0,
                    'invalid input accepted')
    print('test_adaptive_sampling_benchmark PASS')


if __name__ == '__main__':
    main()
