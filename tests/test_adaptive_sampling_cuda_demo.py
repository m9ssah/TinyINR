"""GPU demo regression: python3 tests/test_adaptive_sampling_cuda_demo.py BINARY."""
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def run(exe, root, name, mode, strategy, cadence=2, image=None):
    path = root / (name + '.csv')
    args = [str(exe), '--mode', mode, '--sampling', strategy, '--points', '17',
            '--samples', '7', '--steps', '3', '--hidden', '8', '--frequencies', '2',
            '--eval-probes', '2', '--eval-every', str(cadence), '--csv', str(path)]
    if image:
        args += ['--image', str(image)]
    subprocess.run(args, check=True, capture_output=True, text=True)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 4, 'row count')
    coverage = 0
    for i, row in enumerate(rows):
        require(None not in row and None not in row.values(), 'CSV alignment')
        require(int(row['step']) == i and row['all_finite'] == '1', 'step/finite')
        require(row['eval_metric'] == ('rgb_mse' if mode == 'mse' else 'velocity_mse'), 'metric')
        require(bool(row['eval_loss']) == (i == 0 or i == 3 or i % cadence == 0), 'cadence')
        require(bool(row['psnr']) == (mode == 'mse' and bool(row['eval_loss'])), 'PSNR semantics')
        for k, v in row.items():
            if v and k not in {'mode', 'sampling', 'build_type', 'eval_metric'}:
                require(math.isfinite(float(v)), 'finite ' + k)
                if k.endswith('_ms'):
                    require(float(v) >= 0, 'negative duration')
        n = int(row['points'])
        current = int(row['coverage_count'])
        require(coverage <= current <= min(n, i * 7), 'coverage')
        coverage = current
        unique = int(row['unique_points'])
        require((1 <= unique <= 7) if i else unique == 0, 'unique count')
        require(abs(float(row['duplicate_rate']) - (1 - unique / 7 if i else 0)) < 1e-12, 'duplicates')
        require(0 < float(row['probability_min']) <= float(row['probability_max']) <= 1, 'probabilities')
        if strategy == 'uniform':
            require(float(row['priority_min']) == float(row['priority_max']) == 1, 'uniform priorities')
    return rows


def main():
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for mode in ('mse', 'cicfm'):
            uniform = run(exe, root, mode+'uniform', mode, 'uniform')
            adaptive = run(exe, root, mode+'adaptive', mode, 'adaptive')
            require(math.isclose(float(uniform[0]['eval_loss']), float(adaptive[0]['eval_loss']), rel_tol=1e-5), 'matched initial evaluation')
            frequent = run(exe, root, mode+'frequent', mode, 'adaptive', 1)
            for a, b in zip(adaptive[1:], frequent[1:]):
                require(math.isclose(float(a['sampled_loss']), float(b['sampled_loss']), rel_tol=1e-5, abs_tol=1e-7), 'evaluation changed training')
                require(a['coverage_count'] == b['coverage_count'], 'evaluation changed coverage')
            require(math.isclose(float(adaptive[-1]['eval_loss']), float(frequent[-1]['eval_loss']), rel_tol=1e-5, abs_tol=1e-7), 'final evaluation')
        ppm = root / 'input.ppm'
        ppm.write_bytes(b'P6\n4 4\n255\n' + bytes([64, 128, 192]) * 16)
        require(run(exe, root, 'image', 'mse', 'adaptive', image=ppm)[0]['points'] == '16', 'image dimensions')
        for args in (['--steps', '0'], ['--eta', 'nan'], ['--samples', '999'],
                     ['--mode', 'invalid'], ['--frequencies', '128'], ['--steps'],
                     ['--steps', '2', '--steps', '3']):
            result = subprocess.run([str(exe), *args], capture_output=True)
            require(result.returncode != 0, 'invalid arguments accepted')
    print('test_adaptive_sampling_cuda_demo PASS')


if __name__ == '__main__':
    main()
