"""Restore authorized image resources using existing preprocessing and saved splits.

No training, model rewriting, or substitute dataset generation is performed.
"""
from pathlib import Path
import argparse, hashlib, json, shutil, sys

PROJECT = Path(__file__).resolve().parents[1] / 'code'
sys.path.insert(0, str(PROJECT))


def cache_status():
    return {name: (PROJECT / 'data' / name).is_file()
            for name in ['teacher_processed.npz', 'mnist_subset_processed.npz']}


def copy_caches(source):
    import numpy as np
    required = {'teacher_processed.npz': {'center', 'raw', 'deskew', 'y'},
                'mnist_subset_processed.npz': {'images', 'y', 'test', 'test_y'}}
    for name, keys in required.items():
        candidate = source / name
        if not candidate.is_file():
            raise ValueError(f'Required authorized cache is missing: {name}')
        with np.load(candidate, allow_pickle=False) as data:
            if not keys.issubset(data.files):
                raise ValueError(f'Unexpected cache schema: {name}')
            expected = {'teacher_processed.npz': [('center', (1260, 28, 28)), ('y', (1260,))],
                        'mnist_subset_processed.npz': [('images', (6000, 28, 28)),
                                                      ('test', (10000, 28, 28))]}
            for key, shape in expected[name]:
                if data[key].shape != shape:
                    raise ValueError(f'Unexpected {key} shape in {name}')
    (PROJECT / 'data').mkdir(exist_ok=True)
    for name in required:
        target = PROJECT / 'data' / name
        if target.exists():
            if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256((source / name).read_bytes()).digest():
                raise ValueError(f'Refusing to overwrite a different existing cache: {name}')
        else:
            shutil.copy2(source / name, target)


def prepare_course(source):
    from data import prepare
    manifest = json.loads((PROJECT / 'results/manifest.json').read_text(encoding='utf8'))
    expected_paths = {Path(row['path']).relative_to('data/teacher').as_posix() for row in manifest}
    actual_paths = {path.relative_to(source).as_posix() for path in source.rglob('*.bmp')}
    if actual_paths != expected_paths:
        raise ValueError('Course source must contain exactly the BMP paths recorded in the experiment manifest.')
    for row in manifest:
        relative = Path(row['path']).relative_to('data/teacher')
        candidate = source / relative
        if not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest() != row['file_sha256']:
            raise ValueError(f'Course source differs from the recorded experiment: {relative}')
    # Existing data.py provides the original copy, de-duplication and normalization.
    # It is called only when the processed cache is absent.
    if not (PROJECT / 'data/teacher_processed.npz').exists():
        destination = PROJECT / 'data/teacher'
        if destination.exists() and any(destination.rglob('*.bmp')):
            if {path.relative_to(destination).as_posix() for path in destination.rglob('*.bmp')} != expected_paths:
                raise ValueError('Existing course image directory differs from the recorded manifest.')
            for row in manifest:
                existing = PROJECT / row['path']
                if not existing.exists() or hashlib.sha256(existing.read_bytes()).hexdigest() != row['file_sha256']:
                    raise ValueError('Existing course images are incomplete or differ; restore them explicitly before preparing.')
        prepare(source)


def prepare_mnist():
    import numpy as np
    from PIL import Image
    from features import normalize
    from mnist_extension import download
    target = PROJECT / 'data/mnist_subset_processed.npz'
    if target.exists():
        print('MNIST processed cache already exists; left unchanged.')
        return
    raw, labels, test, test_y = download()
    with np.load(PROJECT / 'results/mnist_indices.npz', allow_pickle=False) as split:
        indices = np.r_[split['train'], split['validation']]
    if len(indices) != 6000 or len(set(indices.tolist())) != 6000:
        raise ValueError('Saved MNIST sample indices are not the expected 6000 distinct images.')
    images = np.array([normalize(Image.fromarray(a)) for a in raw[indices]])
    test_images = np.array([normalize(Image.fromarray(a)) for a in test])
    np.savez_compressed(target, images=images, y=labels[indices], test=test_images, test_y=test_y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, help='Authorized directory containing both recorded processed NPZs')
    parser.add_argument('--course-source', type=Path, help='Authorized course image root containing 0..9 and 数字')
    parser.add_argument('--mnist', action='store_true', help='Download and normalize standard MNIST without training')
    parser.add_argument('--check', action='store_true', help='Check whether both caches required by the full demo exist')
    args = parser.parse_args()
    if args.cache_dir:
        copy_caches(args.cache_dir.resolve())
    if args.course_source:
        prepare_course(args.course_source.resolve())
    if args.mnist:
        prepare_mnist()
    status = cache_status()
    for name, present in status.items():
        print(f'{name}: {"present" if present else "missing"}')
    if all(status.values()):
        print('Full demo image caches are present. No models were trained or changed.')
        return 0
    print('Full demo is not ready: restore authorized course data and standard MNIST resources as described in README.')
    return 2 if args.check or not (args.cache_dir or args.course_source or args.mnist) else 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
