"""Regenerate the path-atlas example trajectories from their recorded seeds.

The regenerated geometry is compared with the recorded audit values. With
--original-root, the original arrays are read instead of regenerated.
"""
from pathlib import Path
import argparse, sys, hashlib, importlib, tempfile
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import original_scripts
RUNTIME = Path(tempfile.mkdtemp(prefix='original_scripts_'))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original-root', type=Path)
    args = parser.parse_args()
    original_scripts.extract(RUNTIME)
    sys.path.insert(0, str(RUNTIME))
    placement_module = importlib.import_module(Path(original_scripts.path_for('trajectory_placement')).stem)
    generator_modules = placement_module.modules(RUNTIME)
    geometry_audit = pd.read_csv(ROOT / 'data/geometry_audit/VALIDATION_GEOMETRY_AND_SCORES.csv')
    categories = sorted(geometry_audit.category.unique())
    records = []
    saved = {}
    colors = ['#315a87', '#c56b2c', '#48764b']
    target = ROOT / 'data/representative_replays'
    target.mkdir(exist_ok=True)
    for category_name in categories:
        rows = geometry_audit[geometry_audit.category == category_name].copy()
        rows['rank'] = rows.seed.map(lambda s: hashlib.sha256(f'publication-atlas-v1|{s}'.encode()).hexdigest())
        rows = rows.sort_values('rank').head(3)
        saved[category_name] = []
        for catalog_row in rows.itertuples():
            attempt = None
            if args.original_root:
                trajectory_file = args.original_root / 'data/trajectory_bounded_15min_frozen/validation/groups' / str(catalog_row.group_id) / f'{catalog_row.seed}.npz'
                if not trajectory_file.is_file():
                    matches = list((args.original_root / 'data/trajectory_bounded_15min_frozen/validation/groups').rglob(f'{catalog_row.seed}.npz'))
                    assert len(matches) == 1
                    trajectory_file = matches[0]
                with np.load(trajectory_file, allow_pickle=False) as a:
                    trajectory_xyz_m = a['xyz']
            else:
                a, ok, _ = placement_module.intrinsic(category_name, catalog_row.subtype, int(catalog_row.seed), RUNTIME, generator_modules)
                assert ok
                for attempt in range(16):
                    trajectory_xyz_m, _ = placement_module.propose(a, int(catalog_row.seed), 1000, 25000, attempt)
                    slant_ranges_m = np.linalg.norm(trajectory_xyz_m, axis=1)
                    if abs(slant_ranges_m.min() - catalog_row.range_min_m) < 1e-05 and abs(slant_ranges_m.max() - catalog_row.range_max_m) < 1e-05:
                        break
                else:
                    raise RuntimeError(f'No placement reproduces frozen geometry for {catalog_row.seed}')
            xyz_digest = placement_module.xyz_digest(trajectory_xyz_m)
            speed = np.linalg.norm(np.diff(trajectory_xyz_m, axis=0), axis=1) / 0.1
            horizontal_speed_m_s = np.linalg.norm(np.diff(trajectory_xyz_m[:, :2], axis=0), axis=1) / 0.1
            slant_ranges_m = np.linalg.norm(trajectory_xyz_m, axis=1)
            checks = [abs(slant_ranges_m.min() - catalog_row.range_min_m), abs(slant_ranges_m.max() - catalog_row.range_max_m), abs(horizontal_speed_m_s.mean() - catalog_row.horizontal_speed_mean_m_s), abs(trajectory_xyz_m[-1, 2] - trajectory_xyz_m[0, 2] - catalog_row.delta_z_m)]
            assert max(checks) < 1e-05, (category_name, catalog_row.seed, checks)
            if args.original_root:
                assert xyz_digest == catalog_row.xyz_sha256
            np.savez_compressed(target / f'{catalog_row.seed}.npz', xyz=trajectory_xyz_m)
            records.append(dict(category=category_name, subtype=catalog_row.subtype, seed=catalog_row.seed, expected_xyz_sha256=catalog_row.xyz_sha256, replay_xyz_sha256=xyz_digest, exact_hash=xyz_digest == catalog_row.xyz_sha256, max_geometry_delta=max(checks), placement_attempt=attempt, source='frozen_original' if args.original_root else 'cross_platform_replay'))
            saved[category_name].append((trajectory_xyz_m, speed, catalog_row.subtype))
    pd.DataFrame(records).to_csv(target / 'replay_manifest.csv', index=False)
    plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'grid.alpha': 0.2, 'axes.grid': True, 'pdf.fonttype': 42})
    for page in range(2):
        fig, axes = plt.subplots(7, 4, figsize=(10, 11.4), layout='constrained')
        for category_index, category_name in enumerate(categories[7 * page:7 * (page + 1)]):
            for path_index, (trajectory_xyz_m, speed_m_s, subtype) in enumerate(saved[category_name]):
                time_minutes = np.arange(len(trajectory_xyz_m)) * 0.1 / 60
                relative_xyz_m = trajectory_xyz_m - trajectory_xyz_m[0]
                line_color = colors[path_index]
                axes[category_index, 0].plot(relative_xyz_m[:, 0] / 1000, relative_xyz_m[:, 1] / 1000, color=line_color, lw=0.9)
                axes[category_index, 0].scatter(relative_xyz_m[-1, 0] / 1000, relative_xyz_m[-1, 1] / 1000, color=line_color, s=8)
                axes[category_index, 1].plot(time_minutes, relative_xyz_m[:, 2], color=line_color, lw=0.8)
                axes[category_index, 2].plot(time_minutes[1:], speed_m_s, color=line_color, lw=0.65)
                axes[category_index, 3].plot(trajectory_xyz_m[:, 0] / 1000, trajectory_xyz_m[:, 1] / 1000, color=line_color, lw=0.85)
                axes[category_index, 3].scatter(trajectory_xyz_m[-1, 0] / 1000, trajectory_xyz_m[-1, 1] / 1000, color=line_color, s=8)
            axes[category_index, 0].scatter(0, 0, marker='x', color='black', s=12)
            axes[category_index, 3].scatter(0, 0, marker='+', color='black', s=22)
            axes[category_index, 0].set_ylabel(category_name + '\nNorth (km)', fontweight='bold')
            axes[category_index, 3].set_xlim(-25, 25)
            axes[category_index, 3].set_ylim(-25, 25)
            axes[category_index, 3].set_aspect('equal', adjustable='box')
            axes[category_index, 1].set_ylabel('Height change (m)')
            axes[category_index, 2].set_ylabel('Speed (m/s)')
            axes[category_index, 3].set_ylabel('North (km)')
            for panel_index in (1, 2):
                axes[category_index, panel_index].set_xlim(0, 15)
        for ax, title in zip(axes[0], ['Relative horizontal path', 'Vertical change', '3D speed', 'Antenna-relative path']):
            ax.set_title(title, fontweight='bold')
        for ax, lab in zip(axes[-1], ['East (km)', 'Time (min)', 'Time (min)', 'East (km)']):
            ax.set_xlabel(lab)
        fig.savefig(ROOT / 'figures' / f'motion_atlas_{page + 1}.pdf', bbox_inches='tight')
        plt.close(fig)
    print('42 motion replays; exact SHA matches:', sum((catalog_row['exact_hash'] for catalog_row in records)))
if __name__ == '__main__':
    main()
