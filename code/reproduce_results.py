"""Rebuild the report tables, confidence intervals and figures from data/.

Uses the per-episode result files only; no training or model inference.
"""
from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
TABLE = ROOT / 'documentation' / 'tables'
FAMILIES = ['Probe25_recovery', 'OriginalUniversal_recovery', 'OriginalSpecialist_recovery', 'RevisedUniversal_recovery', 'RevisedSpecialist_recovery']
LABELS = ['Classical', 'Original universal', 'Original specialist', 'Revised universal', 'Revised specialist']
COLORS = ['#777777', '#a1b8d0', '#c8b19a', '#315a87', '#af642c']
METRICS = ['within_3deg_pct', 'mean_error_deg', 'p90_error_deg', 'mean_measured_rssi_dbm', 'motor_travel_deg', 'recovery_search_pct', 'recovery_activations']

def read(folder, name):
    return pd.read_csv(DATA / folder / name)

def verify():
    # A few files were renamed after their receipts were written; FILE_RENAMES.csv maps them.
    renamed = {row.recorded_name: row.current_name for row in pd.read_csv(DATA / 'FILE_RENAMES.csv').itertuples()}
    verified_count = 0
    for receipt in DATA.glob('*/*RECEIPT.json'):
        receipt_data = json.loads(receipt.read_text())
        for filename, expected_hash in receipt_data.get('output_sha256', {}).items():
            recorded = f'{receipt.parent.name}/{filename}'
            evidence_path = DATA / renamed.get(recorded, recorded)
            if not evidence_path.is_file() or hashlib.sha256(evidence_path.read_bytes()).hexdigest() != expected_hash:
                raise RuntimeError(f'Invalid evidence: {evidence_path}')
            verified_count += 1
    return verified_count

def save(fig, name):
    fig.savefig(FIG / (name + '.pdf'), bbox_inches='tight', pad_inches=0.04)
    fig.savefig(FIG / (name + '.png'), dpi=260, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)

def bootstrap(paired_paths, comparison_pairs, stratum_columns, seed=902026, replicate_count=10000):
    random_generator = np.random.default_rng(seed)
    mean_differences = np.zeros(len(comparison_pairs))
    bootstrap_means = np.zeros((replicate_count, len(comparison_pairs)))
    win_fractions = np.zeros(len(comparison_pairs))
    for _, stratum in paired_paths.groupby(stratum_columns, sort=True):
        paired_differences = np.column_stack([stratum[first_column] - stratum[second_column] for first_column, second_column in comparison_pairs])
        stratum_weight = len(stratum) / len(paired_paths)
        mean_differences += stratum_weight * paired_differences.mean(0)
        win_fractions += stratum_weight * (paired_differences > 0).mean(0)
        for start in range(0, replicate_count, 250):
            end = min(start + 250, replicate_count)
            sample_indices = random_generator.integers(0, len(stratum), (end - start, len(stratum)))
            bootstrap_means[start:end] += stratum_weight * paired_differences[sample_indices].mean(1)
    return (mean_differences, np.percentile(bootstrap_means, [2.5, 97.5], axis=0), win_fractions * 100)

def main():
    FIG.mkdir(exist_ok=True)
    TABLE.mkdir(exist_ok=True)
    count = verify()
    print('Verified evidence hashes:', count)
    episodes = read('independent_confirmation', 'FRESH_CONFIRMATION_EPISODES.csv')
    paired_paths = read('independent_confirmation', 'PAIRED_CONFIRMATION_PATHS.csv')
    contrast_receipt = read('independent_confirmation', 'CONFIRMATION_CONTRASTS.csv')
    assert len(episodes) == 147000 and len(paired_paths) == 7000 and (paired_paths.seed.nunique() == 7000) and (paired_paths.xyz_sha256.nunique() == 7000)
    assert episodes.groupby('seed').size().eq(21).all() and paired_paths.groupby('category').size().eq(500).all()
    assert not episodes.duplicated(['seed', 'family', 'model_seed']).any()
    recomputed_metrics = episodes.groupby(['seed', 'family'])[METRICS].mean().unstack('family')
    recomputed_metrics.columns = [family + '__' + metric for metric, family in recomputed_metrics.columns]
    recomputed_metrics = recomputed_metrics.sort_index()
    paired_paths = paired_paths.set_index('seed').sort_index()
    assert np.allclose(recomputed_metrics.values, paired_paths[recomputed_metrics.columns].values, rtol=0, atol=1e-09)
    paired_paths = paired_paths.reset_index()
    availability_suffix = '__within_3deg_pct'
    availability_columns = [family + availability_suffix for family in FAMILIES]
    category_means = paired_paths.groupby('category')[availability_columns].mean()
    category_means.columns = LABELS
    category_means['Universal - classical'] = category_means[LABELS[3]] - category_means[LABELS[0]]
    category_means['Specialist - classical'] = category_means[LABELS[4]] - category_means[LABELS[0]]
    category_means['Specialist - universal'] = category_means[LABELS[4]] - category_means[LABELS[3]]
    category_means.to_csv(TABLE / 'category_performance.csv')
    overall = pd.DataFrame({family_label: {metric: paired_paths[family + '__' + metric].mean() for metric in METRICS} for family_label, family in zip(LABELS, FAMILIES)}).T
    overall.to_csv(TABLE / 'overall_performance.csv')
    pairs = [tuple(values.split(' minus ')) for values in contrast_receipt.query('scope=="overall"').contrast]
    points, confidence_intervals, wins = bootstrap(paired_paths, [(first + availability_suffix, second + availability_suffix) for first, second in pairs], ['category', 'subtype'])
    ci_table = pd.DataFrame({'contrast': [' minus '.join(values) for values in pairs], 'mean_pp': points, 'low_pp': confidence_intervals[0], 'high_pp': confidence_intervals[1], 'win_pct': wins})
    ci_table.to_csv(TABLE / 'paired_confidence_intervals.csv', index=False)
    assert np.allclose(points, contrast_receipt.query('scope=="overall"').mean_difference_pp, atol=1e-08) and np.allclose(confidence_intervals.T, contrast_receipt.query('scope=="overall"')[['ci95_low_pp', 'ci95_high_pp']], atol=1e-08)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.18, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'figure.facecolor': 'white', 'axes.facecolor': 'white'})
    fig, ax = plt.subplots(figsize=(6.3, 2.8), layout='constrained')
    values = overall.within_3deg_pct
    ax.barh(np.arange(5), values, color=COLORS)
    ax.set_yticks(np.arange(5), LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('Tracking availability (%)')
    for index, availability_pct in enumerate(values):
        ax.text(availability_pct + 1, index, f'{availability_pct:.1f}%', va='center', fontsize=9)
    save(fig, 'overall_availability')
    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout='constrained')
    row_positions = np.arange(len(category_means))
    ax.scatter(category_means[LABELS[0]], row_positions, marker='s', c=COLORS[0], label='Classical', s=23)
    ax.scatter(category_means[LABELS[3]], row_positions, c=COLORS[3], label='Universal', s=27)
    ax.scatter(category_means[LABELS[4]], row_positions, c=COLORS[4], marker='^', label='Specialist', s=29)
    ax.set_yticks(row_positions, category_means.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('Tracking availability (%)')
    ax.legend(loc='lower left', frameon=False, ncol=3)
    save(fig, 'category_availability')
    for name, left_family, right_family in [('universal_vs_classical', FAMILIES[3], FAMILIES[0]), ('specialist_vs_classical', FAMILIES[4], FAMILIES[0]), ('specialist_vs_universal', FAMILIES[4], FAMILIES[3])]:
        fig, ax = plt.subplots(figsize=(6.55, 4.6), layout='constrained')
        random_generator = np.random.default_rng(105)
        categories = sorted(paired_paths.category.unique())
        for index, category_name in enumerate(categories):
            values = (paired_paths.loc[paired_paths.category == category_name, left_family + availability_suffix] - paired_paths.loc[paired_paths.category == category_name, right_family + availability_suffix]).to_numpy()
            ax.scatter(values, index + random_generator.uniform(-0.29, 0.29, len(values)), s=4, alpha=0.2, c='#315a87', edgecolors='none', rasterized=True)
            ax.scatter(values.mean(), index, marker='D', s=32, c='#af642c', edgecolor='white', linewidth=0.4, zorder=4)
        ax.axvline(0, c='black', lw=0.9)
        ax.set_yticks(range(14), categories)
        ax.invert_yaxis()
        ax.set_xlim(-103, 103)
        ax.set_xlabel('Paired availability difference (percentage points)')
        save(fig, name)
    glider_episodes = read('glider_operating_envelope', 'GLIDER_ENVELOPE_EPISODES.csv')
    assert len(glider_episodes) == 13200 and (not glider_episodes.duplicated(['seed', 'variant', 'family', 'model_seed']).any())
    glider_paired = glider_episodes.groupby(['variant', 'subtype', 'seed', 'family']).within_3deg_pct.mean().unstack('family').reset_index()
    names = ['nominal', 'slow85', 'standoff5', 'slow85_standoff5', 'standoff10', 'slow85_standoff10']
    condition_labels = ['Nominal', '85% speed', '5 km', '5 km + slow', '10 km', '10 km + slow']
    glider_families = [FAMILIES[index] for index in (0, 3, 4)]
    condition_means = glider_paired.groupby('variant')[glider_families].mean().loc[names]
    condition_means.columns = ['Classical', 'Universal', 'Specialist']
    condition_means.to_csv(TABLE / 'glider_conditions.csv')
    standoff_paths = glider_paired[glider_paired.variant == 'standoff10']
    glider_points, glider_intervals, glider_wins = bootstrap(standoff_paths, [(glider_families[1], glider_families[0]), (glider_families[2], glider_families[0])], ['subtype'], seed=9102026)
    pd.DataFrame({'contrast': ['Universal - classical', 'Specialist - classical'], 'mean_pp': glider_points, 'low_pp': glider_intervals[0], 'high_pp': glider_intervals[1], 'win_pct': glider_wins}).to_csv(TABLE / 'glider_bootstrap.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.55, 3), layout='constrained')
    first = np.arange(6)
    bar_width = 0.25
    for index, family_label in enumerate(condition_means.columns):
        ax.bar(first + (index - 1) * bar_width, condition_means[family_label], width=bar_width, label=family_label, color=COLORS[[0, 3, 4][index]])
    ax.set_xticks(first, condition_labels, rotation=20, ha='right')
    ax.set_ylim(0, 65)
    ax.set_ylabel('Tracking availability (%)')
    ax.legend(frameon=False, ncol=3)
    save(fig, 'glider_envelope')
    geometry_audit = read('geometry_audit', 'VALIDATION_GEOMETRY_AND_SCORES.csv')
    validation_paths = read('full_validation', 'PAIRED_VALIDATION_PATHS.csv')
    joined_glider = geometry_audit.merge(validation_paths[['seed', *availability_columns]], on='seed', validate='one_to_one', suffixes=('_audit', ''))
    joined_glider = joined_glider[joined_glider.category == 'Glider'].copy()
    joined_glider['range_bin'] = pd.cut(joined_glider.range_min_m / 1000, [1, 5, 10, 15, 25], include_lowest=True)
    range_means = joined_glider.groupby('range_bin', observed=True)[[availability_columns[0], availability_columns[3], availability_columns[4]]].mean()
    range_means.columns = ['Classical', 'Universal', 'Specialist']
    range_means.to_csv(TABLE / 'glider_range_bins.csv')
    bin_counts = joined_glider.groupby('range_bin', observed=True).size()
    with plt.rc_context({'font.size': 7.5, 'legend.fontsize': 7}):
        fig, ax = plt.subplots(figsize=(3.35, 1.95), layout='constrained')
        for index, left_family in enumerate(range_means):
            ax.plot(range(4), range_means[left_family], marker='o', ms=3.5, label=left_family, c=COLORS[[0, 3, 4][index]])
        ax.set_xticks(range(4), [f'{label}\n({count} paths)' for label, count in zip(['1–5', '5–10', '10–15', '15–25'], bin_counts)])
        ax.set_xlabel('Minimum slant range (km)')
        ax.set_ylabel('Availability (%)')
        ax.set_ylim(0, 100)
        ax.legend(frameon=False, loc='upper left')
        save(fig, 'glider_range_dependence')
    seeds = read('independent_confirmation', 'SEED_SUMMARY.csv')
    seed_means = seeds.query('category=="ALL"').pivot(index='model_seed', columns='family', values='within_3deg_pct')
    seed_means.to_csv(TABLE / 'training_seed_results.csv')
    fig, ax = plt.subplots(figsize=(5.8, 2.9), layout='constrained')
    for index, family in enumerate(FAMILIES[1:]):
        ax.plot(range(5), seed_means[family], marker='o', label=LABELS[index + 1], c=COLORS[index + 1])
    ax.set_xticks(range(5), seed_means.index)
    ax.set_xlabel('Training seed')
    ax.set_ylabel('Availability (%)')
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, 'training_seed_variation')
    # Seed-level view of the five contrasts: each training seed counts as one replicate.
    classical_mean = paired_paths['Probe25_recovery' + availability_suffix].mean()
    seed_contrasts = {
        'S - U': seed_means[FAMILIES[4]] - seed_means[FAMILIES[3]],
        'U - C': seed_means[FAMILIES[3]] - classical_mean,
        'U - U0': seed_means[FAMILIES[3]] - seed_means[FAMILIES[1]],
        'S - S0': seed_means[FAMILIES[4]] - seed_means[FAMILIES[2]],
        'S - C': seed_means[FAMILIES[4]] - classical_mean,
    }
    seed_rows = []
    for name, values in seed_contrasts.items():
        values = values.to_numpy()
        half_width = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
        seed_rows.append({'contrast': name, 'mean_pp': values.mean(), 'min_pp': values.min(), 'max_pp': values.max(),
                          'seeds_positive': int((values > 0).sum()), 'seed_t_low_pp': values.mean() - half_width,
                          'seed_t_high_pp': values.mean() + half_width, 'sd_pp': values.std(ddof=1)})
    seed_table = pd.DataFrame(seed_rows)
    seed_table.to_csv(TABLE / 'seed_level_contrasts.csv', index=False)
    # Overall contrasts: mean with its path-level bootstrap interval (printed at right, since it is
    # narrower than the marker) and the same contrast for each training seed on its own.
    with plt.rc_context({'font.size': 7.5, 'legend.fontsize': 6.8}):
        fig, ax = plt.subplots(figsize=(3.35, 2.15))
        fig.subplots_adjust(left=0.14, right=0.69, top=0.83, bottom=0.2)
        for row, (name, values) in enumerate(seed_contrasts.items()):
            values = values.to_numpy()
            ax.hlines(row, values.min(), values.max(), color='#9a9a9a', lw=1.1, zorder=2)
            ax.scatter(values, np.full(len(values), row), s=16, facecolors='white', edgecolors=COLORS[3], linewidths=0.9, zorder=3)
            ax.scatter(points[row], row, marker='D', s=22, c=COLORS[4], edgecolors='white', linewidths=0.4, zorder=4)
            ax.text(1.04, row, f'{points[row]:+.2f} [{confidence_intervals[0][row]:.2f}, {confidence_intervals[1][row]:.2f}]',
                    transform=ax.get_yaxis_transform(), va='center', fontsize=7)
        ax.text(1.04, -0.75, 'Mean [95% path CI]', transform=ax.get_yaxis_transform(), va='center', fontsize=7, fontweight='bold')
        ax.set_yticks(range(5), ['S − U', 'U − C', 'U − U0', 'S − S0', 'S − C'])
        ax.set_ylim(4.5, -0.5)
        ax.axvline(0, c='black', lw=0.8)
        ax.set_xlim(-6, 32)
        ax.set_xlabel('Paired difference in availability (points)')
        handles = [plt.Line2D([], [], marker='D', ls='', color=COLORS[4], ms=4.5),
                   plt.Line2D([], [], marker='o', ls='', mfc='white', mec=COLORS[3], ms=4.5),
                   plt.Line2D([], [], color='#9a9a9a', lw=1.1)]
        fig.legend(handles, ['Mean', 'Each training seed', 'Seed range'], loc='upper center', ncols=3, frameon=False,
                   bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.0)
        save(fig, 'confirmation_intervals')
    # Balloon failures by range (development paths, revised models) and the fresh-path tail.
    joined = geometry_audit[['seed', 'category', 'range_min_m']].merge(validation_paths[['seed', *availability_columns]], on='seed', validate='one_to_one')
    balloon = joined[joined.category == 'Hot Air Balloon'].copy()
    balloon['universal_minus_classical'] = balloon[availability_columns[3]] - balloon[availability_columns[0]]
    balloon['range_bin_km'] = pd.cut(balloon.range_min_m / 1000, [0, 5, 10, 25])
    balloon_range = balloon.groupby('range_bin_km', observed=True).agg(
        paths=('universal_minus_classical', 'size'),
        universal_pct=(availability_columns[3], 'mean'), classical_pct=(availability_columns[0], 'mean'),
        lose_over_40pp_pct=('universal_minus_classical', lambda x: 100 * (x < -40).mean()))
    balloon_range.to_csv(TABLE / 'balloon_range_bins.csv')
    # Geometry of each category and the universal policy's advantage near and far (development paths).
    geometry = geometry_audit[['seed', 'category', 'range_min_m', 'az_rate_abs_max_deg_s', 'el_span_deg', 'horizontal_speed_mean_m_s']].merge(
        validation_paths[['seed', *availability_columns]], on='seed', validate='one_to_one')
    geometry['advantage'] = geometry[availability_columns[3]] - geometry[availability_columns[0]]
    geometry['near'] = geometry.range_min_m < 5000
    category_geometry = geometry.groupby('category').agg(
        median_min_range_km=('range_min_m', lambda x: x.median() / 1000),
        median_speed_m_s=('horizontal_speed_mean_m_s', 'median'),
        median_peak_az_rate_deg_s=('az_rate_abs_max_deg_s', 'median'),
        median_elevation_span_deg=('el_span_deg', 'median'),
        near_share_pct=('near', lambda x: 100 * x.mean()))
    category_geometry['advantage_near_pp'] = geometry[geometry.near].groupby('category').advantage.mean()
    category_geometry['advantage_far_pp'] = geometry[~geometry.near].groupby('category').advantage.mean()
    category_geometry['advantage_beyond_10km_pp'] = geometry[geometry.range_min_m >= 10000].groupby('category').advantage.mean()
    # Range-matched advantage: reweight each category to the pooled distribution of minimum range.
    geometry['range_bin'] = pd.cut(geometry.range_min_m / 1000, [0, 5, 10, 15, 25.1])
    pooled_weights = geometry.range_bin.value_counts(normalize=True).sort_index()
    bin_means = geometry.groupby(['category', 'range_bin'], observed=False).advantage.mean().unstack('range_bin')
    category_geometry['advantage_range_matched_pp'] = (bin_means * pooled_weights).sum(axis=1)
    category_geometry.to_csv(TABLE / 'category_geometry.csv')
    fresh_balloon = paired_paths[paired_paths.category == 'Hot Air Balloon']
    fresh_tail = 100 * ((fresh_balloon[availability_columns[4]] - fresh_balloon[availability_columns[0]]) < -40).mean()
    print(overall.to_string())
    print(ci_table.to_string(index=False))
    print('Glider', glider_points, glider_intervals)
    print(seed_table.round(2).to_string(index=False))
    print(balloon_range.round(1).to_string())
    print(category_geometry.round(2).to_string())
    print(f'Fresh balloon paths where the specialist loses more than 40 points to classical: {fresh_tail:.1f}%')
    print('RESULT REPRODUCTION PASS')
if __name__ == '__main__':
    main()
