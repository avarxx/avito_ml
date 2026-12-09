"""Build explicit source and submission ZIPs; never include datasets or caches."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = {'src', 'configs', 'tests', 'docs', 'notebooks', 'reports', 'presentation', 'scripts'}
FILES = {'README.md', 'requirements.txt', 'pyproject.toml', 'run.py', '.gitignore', '.dockerignore', 'Dockerfile', 'outputs/test_predictions.csv'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = []
    for p in ROOT.rglob('*'):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in {'__pycache__', '.DS_Store', '.ipynb_checkpoints'} or part.startswith('.chart-data-') for part in rel.parts):
            continue
        if p.suffix in {'.pyc', '.parquet', '.npy', '.pt'}:
            continue
        if rel.parts[0] in DIRECTORIES or str(rel) in FILES:
            source.append(p)
    private = source + [ROOT/'models/history_s42.pt', ROOT/'outputs/test_predictions.json', ROOT/'outputs/val_predictions.csv']
    manifest = {}
    for name, files in [('avito_ctr_source.zip', source), ('avito_ctr_submission.zip', private)]:
        output = args.output_dir / name
        with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in sorted(files):
                z.write(p, Path('avito_ctr') / p.relative_to(ROOT))
        with zipfile.ZipFile(output) as z:
            if z.testzip() is not None:
                raise RuntimeError('Corrupt archive')
            names = z.namelist()
            assert all('/data/' not in n and '/cache/' not in n and '.parquet' not in n for n in names)
            if name.endswith('source.zip'):
                assert not any('/models/' in n or ('/outputs/' in n and n != 'avito_ctr/outputs/test_predictions.csv') for n in names)
            assert names.count('avito_ctr/outputs/test_predictions.csv') == 1
        manifest[name] = dict(bytes=output.stat().st_size, sha256=digest(output), files=len(files), raw_dataset_included=False)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
