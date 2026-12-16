"""List or run the original experiment scripts by readable name.

The scripts are stored in archive/original_experiment_scripts.zip. Running one needs the
original project folder (with its trajectory arrays and models), passed with --root.
Without --execute the command is printed but not run.
"""
import argparse
import subprocess
import sys
from pathlib import Path
import original_scripts


def main():
    workflows = {row['name']: row['original_path'] for row in original_scripts.entries('workflow')}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('experiment', choices=['list', *workflows])
    parser.add_argument('--root', type=Path, help='Original project folder that contains the scripts and data.')
    parser.add_argument('--execute', action='store_true', help='Run the script instead of only printing the command.')
    args = parser.parse_args()
    if args.experiment == 'list':
        print('\n'.join(workflows))
        return
    if args.root is None:
        parser.error('--root is required to locate the original project folder')
    root = args.root.expanduser().resolve()
    script = root / workflows[args.experiment]
    if not script.is_file():
        raise FileNotFoundError(script)
    print(f'{sys.executable} {script}', flush=True)
    if args.execute:
        subprocess.run([sys.executable, str(script)], cwd=root, check=True)


if __name__ == '__main__':
    main()
