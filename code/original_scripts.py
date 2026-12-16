"""Access the original experiment scripts stored in archive/original_experiment_scripts.zip.

Files are looked up by the readable names in the archive's INDEX.csv, and every file
read or extracted is checked against its recorded SHA-256 hash.
"""
from pathlib import Path
import csv
import hashlib
import io
import zipfile

ARCHIVE = Path(__file__).resolve().parents[1] / 'archive' / 'original_experiment_scripts.zip'


def _index(archive=ARCHIVE):
    with zipfile.ZipFile(archive) as bundle:
        rows = list(csv.DictReader(io.StringIO(bundle.read('INDEX.csv').decode('utf-8'))))
    return rows


def entries(role=None):
    """Index rows, optionally filtered by role ('workflow', 'referenced' or 'archived')."""
    return [row for row in _index() if role is None or row['role'] == role]


def path_for(name):
    """Original relative path for a readable name from INDEX.csv."""
    for row in _index():
        if row['name'] == name:
            return row['original_path']
    raise KeyError(f'No archived script named {name!r}')


def _checked_bytes(bundle, row):
    data = bundle.read(row['original_path'])
    if hashlib.sha256(data).hexdigest() != row['sha256']:
        raise RuntimeError(f"Hash mismatch for {row['original_path']}")
    return data


def read_source(name):
    """Source text of one archived script, looked up by readable name."""
    rows = {row['name']: row for row in _index() if row['name']}
    with zipfile.ZipFile(ARCHIVE) as bundle:
        return _checked_bytes(bundle, rows[name]).decode('utf-8')


def extract(destination):
    """Extract every archived file into destination after checking its hash."""
    destination = Path(destination)
    with zipfile.ZipFile(ARCHIVE) as bundle:
        for row in _index():
            target = destination / row['original_path']
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_checked_bytes(bundle, row))
    return destination


if __name__ == '__main__':
    rows = _index()
    print(f'{len(rows)} archived files; all hashes checked by extract().')
    for row in rows:
        if row['role'] == 'workflow':
            print(row['name'])
