"""Make the development figures (learning curves, seed variation, geometry, RF response) from data/."""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PACKAGE_ROOT / 'data'
FIGURE_ROOT = PACKAGE_ROOT / 'figures'
TABLE_ROOT = PACKAGE_ROOT / 'documentation/tables'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.18, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
colors = ['#777777', '#315a87', '#af642c', '#48764b']

def save(fig, n):
    fig.savefig(FIGURE_ROOT / (n + '.pdf'), bbox_inches='tight', pad_inches=0.04)
    fig.savefig(FIGURE_ROOT / (n + '.png'), dpi=260, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
paired_paths = pd.read_csv(DATA_ROOT / 'independent_confirmation/PAIRED_CONFIRMATION_PATHS.csv')
availability_suffix = '__within_3deg_pct'
classical_column = 'Probe25_recovery' + availability_suffix
universal_column = 'RevisedUniversal_recovery' + availability_suffix
specialist_column = 'RevisedSpecialist_recovery' + availability_suffix
categories = sorted(paired_paths.category.unique())
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.8), sharey=True, layout='constrained')
random_generator = np.random.default_rng(105)
for ax, left_column, right_column, title in zip(axes, [specialist_column, specialist_column], [classical_column, universal_column], ['Specialist minus classical', 'Specialist minus universal']):
    for index, category_name in enumerate(categories):
        paired_differences = (paired_paths.loc[paired_paths.category == category_name, left_column] - paired_paths.loc[paired_paths.category == category_name, right_column]).to_numpy()
        ax.scatter(paired_differences, index + random_generator.uniform(-0.29, 0.29, len(paired_differences)), s=4, alpha=0.2, c='#315a87', edgecolors='none', rasterized=True)
        ax.scatter(paired_differences.mean(), index, marker='D', s=32, c='#af642c', edgecolor='white', linewidth=0.4, zorder=4)
    ax.axvline(0, c='black', lw=0.8)
    ax.set_xlim(-103, 103)
    ax.set_xticks([-100, -50, 0, 50, 100])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('Paired availability difference (pp)')
axes[0].set_yticks(range(14), categories)
axes[0].invert_yaxis()
save(fig, 'specialist_paired_clusters')
episode_data = pd.read_csv(DATA_ROOT / 'learning_curves/LEARNING_CURVE_EPISODES.csv')
episode_data = episode_data[episode_data.recovery == 1].copy()
episode_data['n'] = pd.to_numeric(episode_data.checkpoint, errors='coerce')
episode_data = episode_data[episode_data.n.notna()]
episode_data['family'] = np.where(episode_data.training_category == 'universal', 'Universal continuation', 'Specialist continuation')
learning_curve_means = episode_data.groupby(['family', 'n', 'category', 'model_seed']).within_3deg_pct.mean().groupby(['family', 'n', 'category']).mean().groupby(['family', 'n']).mean().unstack(0)
learning_curve_means.to_csv(TABLE_ROOT / 'learning_curves.csv')
fig, ax = plt.subplots(figsize=(5.6, 2.8), layout='constrained')
for index, series_name in enumerate(learning_curve_means):
    ax.plot(learning_curve_means.index / 1000, learning_curve_means[series_name], marker='o', label=series_name, color=colors[index + 1])
ax.set_xlabel('Additional training decisions (thousands)')
ax.set_ylabel('Availability (%)')
ax.legend(frameon=False)
save(fig, 'continuation_curves')
episode_data = pd.read_csv(DATA_ROOT / 'targeted_training/UNIVERSAL_PILOT_EPISODES.csv')
episode_data = episode_data[episode_data.recovery == 1].copy()
episode_data['n'] = pd.to_numeric(episode_data.checkpoint, errors='coerce')
episode_data = episode_data[episode_data.n.notna()]
learning_curve_means = episode_data.groupby(['variant', 'n', 'category', 'model_seed']).within_3deg_pct.mean().groupby(['variant', 'n', 'category']).mean().groupby(['variant', 'n']).mean().unstack(0)
learning_curve_means.to_csv(TABLE_ROOT / 'targeted_curves.csv')
fig, ax = plt.subplots(figsize=(5.6, 2.8), layout='constrained')
labs = {'balanced_lr3e5': 'Balanced, LR 3e-5', 'aerial50_lr3e5': 'Aerial focus, LR 3e-5', 'aerial50_lr1e5': 'Aerial focus, LR 1e-5'}
for index, series_name in enumerate(learning_curve_means):
    ax.plot(learning_curve_means.index / 1000, learning_curve_means[series_name], marker='o', label=labs.get(series_name, series_name), color=colors[index + 1])
ax.set_xlabel('Additional training decisions (thousands)')
ax.set_ylabel('Availability (%)')
ax.legend(frameon=False, fontsize=8)
save(fig, 'targeted_curves')
geometry_audit = pd.read_csv(DATA_ROOT / 'geometry_audit/VALIDATION_GEOMETRY_AND_SCORES.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharey=True, layout='constrained')
for ax, key, lab in zip(axes, ['range_min_m', 'az_rate_abs_max_deg_s'], ['Minimum slant range (km)', 'Peak azimuth rate (deg/s)']):
    vals = [geometry_audit.loc[geometry_audit.category == series_name, key] / (1000 if key == 'range_min_m' else 1) for series_name in categories]
    ax.boxplot(vals, vert=False, showfliers=False, patch_artist=True, boxprops={'facecolor': '#d0dfed', 'edgecolor': '#315a87'}, medianprops={'color': '#af642c'})
    ax.set_yticks(range(1, len(categories) + 1), categories)
    ax.set_xlabel(lab)
axes[0].invert_yaxis()
axes[1].axvline(2, color='black', ls='--', lw=0.8)
save(fig, 'geometry_distributions')
# Motion envelope of each category on the development paths: horizontal speed against altitude change.
groups = {'Ground and water': (['Bicycle', 'Boat', 'Car', 'Hiker', 'Motorcycle', 'Squad', 'Stationary', 'Train'], colors[1], 'o'),
          'Rotorcraft': (['Helicopter', 'Quadcopter'], colors[3], 's'),
          'Glider, balloon, skydiver': (['Glider', 'Hot Air Balloon', 'Skydiver'], colors[2], '^'),
          'Unknown': (['Unknown'], colors[0], 'D')}
label_offsets = {'Bicycle': (-5, -10), 'Boat': (5, 3), 'Car': (6, 3), 'Hiker': (-2, 6), 'Stationary': (3, 5), 'Train': (-8, 7),
                 'Helicopter': (5, 3), 'Quadcopter': (-4, 4), 'Glider': (-12, 7), 'Hot Air Balloon': (5, 2), 'Skydiver': (6, 2), 'Unknown': (6, 2)}
label_text = {'Hiker': 'Hiker, Squad', 'Car': 'Car, Motorcycle', 'Hot Air Balloon': 'Balloon'}
label_alignment = {'Bicycle': 'right', 'Quadcopter': 'right'}
with plt.rc_context({'font.size': 7.5, 'legend.fontsize': 6.5}):
    fig, ax = plt.subplots(figsize=(3.35, 2.5), layout='constrained')
    ax.scatter(geometry_audit.horizontal_speed_mean_m_s, geometry_audit.z_span_m, s=1.2, c='#c9c9c9', alpha=0.35, edgecolors='none', rasterized=True, zorder=1)
    for group_name, (members, color, marker) in groups.items():
        for number, category_name in enumerate(members):
            rows = geometry_audit[geometry_audit.category == category_name]
            speed, span = rows.horizontal_speed_mean_m_s, rows.z_span_m
            ax.errorbar(speed.median(), span.median(), xerr=[[speed.median() - speed.quantile(0.25)], [speed.quantile(0.75) - speed.median()]],
                        yerr=[[span.median() - span.quantile(0.25)], [span.quantile(0.75) - span.median()]], fmt=marker, ms=3.6, color=color,
                        elinewidth=0.7, capsize=0, zorder=3, label=group_name if number == 0 else None)
            if category_name in label_offsets:
                ax.annotate(label_text.get(category_name, category_name), (speed.median(), span.median()), xytext=label_offsets[category_name],
                            textcoords='offset points', fontsize=6.3, color='#333333', zorder=4, ha=label_alignment.get(category_name, 'left'))
    ax.set_yscale('symlog', linthresh=10)
    ax.set_yticks([0, 10, 100, 1000])
    ax.set_yticklabels(['0', '10', '100', '1000'])
    ax.set_ylim(-1, 6000)
    ax.set_xlim(-1, 35)
    ax.set_xlabel('Mean horizontal speed (m/s)')
    ax.set_ylabel('Altitude span over episode (m)')
    ax.legend(frameon=False, loc='lower right', handletextpad=0.3, borderaxespad=0.2)
    save(fig, 'motion_envelopes')
fig, ax = plt.subplots(figsize=(5.6, 2.8), layout='constrained')
error_deg = np.linspace(0, 20, 401)
for index, range_km in enumerate([1, 5, 20]):
    ax.plot(error_deg, -65 - 20 * np.log10(range_km) - np.minimum(35, 12 * (error_deg / 6) ** 2), label=f'{range_km} km', color=colors[index + 1])
ax.axhline(-110, color='black', ls='--', lw=0.8, label='Observation floor')
ax.axvline(3, color='#777777', ls=':', lw=0.8)
ax.set_xlabel('Spherical pointing error (deg)')
ax.set_ylabel('Noiseless RSSI (dBm)')
ax.legend(frameon=False, ncol=2, fontsize=8)
save(fig, 'rf_response')
# Three-panel figure used as Figure 1 of the report: fine-tuning stability,
# learning-rate comparison, and fresh-confirmation availability by training seed.
def checkpoint_curves(path, key):
    frame = pd.read_csv(path)
    frame = frame[frame.recovery == 1].copy()
    frame['n'] = pd.to_numeric(frame.checkpoint, errors='coerce')
    frame = frame[frame.n.notna()]
    return (frame.groupby([key, 'n', 'category', 'model_seed']).within_3deg_pct.mean()
            .groupby([key, 'n', 'category']).mean().groupby([key, 'n']).mean().unstack(0))

continuation = pd.read_csv(DATA_ROOT / 'learning_curves/LEARNING_CURVE_EPISODES.csv')
continuation['family'] = np.where(continuation.training_category == 'universal', 'Universal', 'Specialist')
fine_tune = (continuation[continuation.recovery == 1].assign(n=lambda f: pd.to_numeric(f.checkpoint, errors='coerce')).dropna(subset=['n'])
             .groupby(['family', 'n', 'category', 'model_seed']).within_3deg_pct.mean()
             .groupby(['family', 'n', 'category']).mean().groupby(['family', 'n']).mean().unstack(0))
targeted = checkpoint_curves(DATA_ROOT / 'targeted_training/UNIVERSAL_PILOT_EPISODES.csv', 'variant')
seed_summary = pd.read_csv(DATA_ROOT / 'independent_confirmation/SEED_SUMMARY.csv')
seed_summary = seed_summary[seed_summary.category == 'ALL'].pivot(index='model_seed', columns='family', values='within_3deg_pct')
classical_pct = paired_paths['Probe25_recovery__within_3deg_pct'].mean()
with plt.rc_context({'font.size': 7.5, 'axes.titlesize': 8, 'legend.fontsize': 6.8}):
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.85), layout='constrained')
    for name, color in [('Specialist', colors[2]), ('Universal', colors[1])]:
        axes[0].plot(fine_tune.index / 1000, fine_tune[name], marker='o', ms=3, color=color, label=f'{name} fine-tune')
    axes[0].set_title('(a) Fine-tuning at LR $10^{-4}$')
    variant_labels = {'aerial50_lr1e5': ('Aerial mix, LR $10^{-5}$', colors[1]),
                      'aerial50_lr3e5': ('Aerial mix, LR $3{\\times}10^{-5}$', colors[2]),
                      'balanced_lr3e5': ('Balanced, LR $3{\\times}10^{-5}$', colors[3])}
    for variant, (label, color) in variant_labels.items():
        axes[1].plot(targeted.index / 1000, targeted[variant], marker='o', ms=3, color=color, label=label)
    axes[1].axvline(100, ymin=0.6, color=colors[0], ls=':', lw=0.8)
    axes[1].set_title('(b) Targeted continuation')
    for ax in axes[:2]:
        ax.set_xlabel('Added training decisions (k)')
        ax.set_ylabel('Dev. availability (%)')
        ax.legend(frameon=False, loc='lower left' if ax is axes[1] else 'lower right', handlelength=1.4)
    axes[0].set_ylim(63.5, 76.5)
    axes[1].set_ylim(58, 78.5)
    positions = np.arange(len(seed_summary))
    axes[2].plot(positions, seed_summary['RevisedUniversal_recovery'], marker='o', ms=3.5, color=colors[1], label='Universal (U)')
    axes[2].plot(positions, seed_summary['RevisedSpecialist_recovery'], marker='s', ms=3.5, color=colors[2], label='Specialist (S)')
    axes[2].axhline(classical_pct, color=colors[0], ls='--', lw=0.9)
    axes[2].text(-0.1, classical_pct + 1.3, 'Classical', color=colors[0], fontsize=6.8)
    axes[2].set_xticks(positions, [str(seed) for seed in seed_summary.index])
    axes[2].set_xlabel('Training seed')
    axes[2].set_ylabel('Fresh availability (%)')
    axes[2].set_ylim(45, 86)
    axes[2].set_title('(c) Seed variation, fresh test')
    axes[2].legend(frameon=False, loc='lower right', bbox_to_anchor=(1.0, 0.22), handlelength=1.4)
    fig.savefig(FIGURE_ROOT / 'training_and_seeds.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(FIGURE_ROOT / 'training_and_seeds.png', dpi=260, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
# Paired per-path differences on the fresh paths, three comparisons side by side.
pairs = [('RevisedUniversal_recovery', 'Probe25_recovery', 'Universal minus classical'),
         ('RevisedSpecialist_recovery', 'Probe25_recovery', 'Specialist minus classical'),
         ('RevisedSpecialist_recovery', 'RevisedUniversal_recovery', 'Specialist minus universal')]
panel_limits = [(-90, 90, [-80, -40, 0, 40, 80]), (-90, 90, [-80, -40, 0, 40, 80]), (-50, 50, [-40, -20, 0, 20, 40])]
with plt.rc_context({'font.size': 7.5, 'axes.titlesize': 8.5}):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.55), sharey=True, layout='constrained', gridspec_kw={'wspace': 0.02})
    for ax, (left, right, title), (low, high, ticks) in zip(axes, pairs, panel_limits):
        random_generator = np.random.default_rng(105)
        for index, category_name in enumerate(categories):
            rows = paired_paths[paired_paths.category == category_name]
            differences = (rows[left + availability_suffix] - rows[right + availability_suffix]).to_numpy()
            ax.scatter(differences, index + random_generator.uniform(-0.32, 0.32, len(differences)), s=2.2, alpha=0.25, c='#315a87', edgecolors='none', rasterized=True)
            ax.scatter(differences.mean(), index, marker='D', s=20, c='#af642c', edgecolor='white', linewidth=0.4, zorder=4)
        ax.axvline(0, c='black', lw=0.7)
        ax.set_xlim(low, high)
        ax.set_xticks(ticks)
        ax.set_title(title)
        ax.set_xlabel('Paired difference (points)')
    axes[0].set_yticks(range(14), categories)
    axes[0].invert_yaxis()
    save(fig, 'paired_clusters_three')

# Availability against the peak azimuth rate each path demands (development paths, final models).
validation_paths = pd.read_csv(DATA_ROOT / 'full_validation/PAIRED_VALIDATION_PATHS.csv')
rate_frame = geometry_audit[['seed', 'category', 'range_min_m', 'az_rate_abs_max_deg_s']].merge(
    validation_paths[['seed', 'Probe25_recovery' + availability_suffix, 'RevisedUniversal_recovery' + availability_suffix,
                      'RevisedSpecialist_recovery' + availability_suffix]], on='seed', validate='one_to_one')
rate_bins = [0, 0.1, 0.3, 0.6, 2.01]
rate_labels = ['<0.1', '0.1-0.3', '0.3-0.6', '>0.6']
rate_frame['rate_bin'] = pd.cut(rate_frame.az_rate_abs_max_deg_s, rate_bins, labels=rate_labels)
rate_table = rate_frame.groupby(['category', 'rate_bin'], observed=True).agg(
    paths=('seed', 'size'), classical=('Probe25_recovery' + availability_suffix, 'mean'),
    universal=('RevisedUniversal_recovery' + availability_suffix, 'mean'),
    specialist=('RevisedSpecialist_recovery' + availability_suffix, 'mean'),
    median_min_range_km=('range_min_m', lambda x: x.median() / 1000))
rate_table.to_csv(TABLE_ROOT / 'availability_by_azimuth_rate.csv')
with plt.rc_context({'font.size': 7.5, 'axes.titlesize': 8, 'legend.fontsize': 6.8}):
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.75), sharey=True, layout='constrained')
    for ax, category_name in zip(axes, ['Glider', 'Train']):
        rows = rate_table.loc[category_name]
        for column, label, color, marker in [('classical', 'Classical', colors[0], 's'), ('universal', 'Universal', colors[1], 'o'), ('specialist', 'Specialist', colors[2], '^')]:
            ax.plot(range(len(rows)), rows[column], marker=marker, ms=3, color=color, label=label)
        ax.set_xticks(range(len(rows)), list(rows.index), fontsize=6.5)
        ax.set_title(category_name)
        ax.set_xlabel('Peak azimuth rate (deg/s)', fontsize=7)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel('Availability (%)')
    axes[0].legend(frameon=False, loc='upper right', handlelength=1.4)
    save(fig, 'rate_dependence')

# Two development episodes: recorded traces of the original universal policy (U0) and the classical
# controller, plus replays of the revised universal policy (U) made with trace_episode.py.
trace_paths = [('2176483661', 'Glider (straight glide)'), ('2182483678', 'Hot-air balloon (gradual ascent)')]
revised_replays = pd.read_csv(DATA_ROOT / 'controller_traces/REVISED_UNIVERSAL_REPLAYS.csv')
original_color, revised_color, classical_color = '#8a5fb0', colors[1], '#a3a3a3'
def median_run(runs):
    return runs[np.argsort([np.mean(error <= 3) for error, _ in runs])[len(runs) // 2]]
with plt.rc_context({'font.size': 7.5, 'axes.titlesize': 8, 'legend.fontsize': 7}):
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.4), sharex=True, layout='constrained', height_ratios=[1, 1, 1.1])
    for column, (seed, title) in enumerate(trace_paths):
        with np.load(DATA_ROOT / f'controller_traces/paths/{seed}.npz', allow_pickle=False) as payload:
            trace, fields, families = payload['trace'], list(payload['fields']), list(payload['families'])
        field = {name: index for index, name in enumerate(fields)}
        time_min = trace[0, :, field['t_s']] / 60
        classical_row = families.index('Probe25_recovery')
        classical = (trace[classical_row, :, field['error_after']], trace[classical_row, :, field['observed_rssi_after']])
        original = [(trace[index, :, field['error_after']], trace[index, :, field['observed_rssi_after']])
                    for index, family in enumerate(families) if family == 'Alignment25_recovery']
        revised = [(group.pointing_error_deg.to_numpy(), group.measured_rssi_dbm.to_numpy())
                   for _, group in revised_replays[revised_replays.path_seed == int(seed)].groupby('model_seed')]
        for row, runs, color, name in [(0, original, original_color, 'Original universal (U0), 5 seeds'), (1, revised, revised_color, 'Revised universal (U), 5 seeds')]:
            ax = axes[row, column]
            ax.plot(time_min, np.maximum(classical[0], 0.05), color=classical_color, lw=0.6, zorder=1)
            for error, _ in runs:
                ax.plot(time_min, np.maximum(error, 0.05), color=color, lw=0.6, alpha=0.85, zorder=3)
            ax.axhline(3, color='black', ls='--', lw=0.7, zorder=2)
            ax.set_yscale('log')
            ax.set_ylim(0.1, 300)
            ax.set_ylabel('Pointing error (deg)')
            ax.text(0.015, 0.96, name, transform=ax.transAxes, va='top', fontsize=7, color=color,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.2, 'alpha': 0.9}, zorder=5)
        # Availability on this path (seed means from the recorded validation run).
        path_row = validation_paths[validation_paths.seed == int(seed)].iloc[0]
        summary = (f"Availability: classical {path_row['Probe25_recovery' + availability_suffix]:.1f}%, "
                   f"U0 {path_row['OriginalUniversal_recovery' + availability_suffix]:.1f}%, "
                   f"U {path_row['RevisedUniversal_recovery' + availability_suffix]:.1f}%")
        axes[0, column].set_title(f'{title}\n{summary}', fontsize=7.5)
        power_ax = axes[2, column]
        power_ax.plot(time_min, classical[1], color=classical_color, lw=0.6, zorder=1)
        power_ax.plot(time_min, median_run(original)[1], color=original_color, lw=0.6, zorder=3)
        power_ax.plot(time_min, median_run(revised)[1], color=revised_color, lw=0.6, zorder=4)
        power_ax.axhline(-110, color='black', ls='--', lw=0.7)
        power_ax.set_ylabel('Measured RSSI (dBm)')
        power_ax.set_xlabel('Time (min)')
        power_ax.text(0.015, 0.96, 'Median seed of each policy', transform=power_ax.transAxes, va='top', fontsize=7,
                      bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.2, 'alpha': 0.9}, zorder=5)
        range_ax = power_ax.twinx()
        range_ax.plot(time_min, trace[0, :, field['range_m']] / 1000, color=colors[3], lw=0.9, ls=':')
        range_ax.set_ylabel('Range (km)', color=colors[3])
        range_ax.spines['right'].set_visible(True)
        range_ax.grid(False)
    handles = [plt.Line2D([], [], color=original_color, lw=1.2), plt.Line2D([], [], color=revised_color, lw=1.2),
               plt.Line2D([], [], color=classical_color, lw=1.2), plt.Line2D([], [], color='black', ls='--', lw=0.8),
               plt.Line2D([], [], color=colors[3], ls=':', lw=1.2)]
    fig.legend(handles, ['Original universal (U0)', 'Revised universal (U)', 'Classical',
                         '3 deg lock threshold / -110 dBm floor', 'Range (right axis)'],
               loc='outside lower center', ncols=5, frameon=False, handlelength=1.8, columnspacing=1.2)
    save(fig, 'failure_traces')
# Training curves from the logged re-run of every training stage (code/logged_training_rerun.py).
# Every re-run reproduced its evaluated network exactly, so these are the training histories of
# the reported models.
curves = pd.concat([pd.read_csv(path) for path in sorted((DATA_ROOT / 'training_curves').glob('*.csv'))])
stages = [('rss', 'U0, stage 1\n(smooth-RSSI reward)', False), ('alignment', 'U0, stage 2\n(alignment reward)', False),
          ('specialists', 'S0 (70 fine-tunes\nfrom U0, lr $10^{-4}$)', True), ('targeted', 'U (from U0,\nlr $10^{-5}$)', False),
          ('revised_specialists', 'S (70 fine-tunes\nfrom U)', True)]
metrics = [('episode_return', 'Training return\n(per episode)', 'linear'), ('td_loss', 'TD loss (Huber)', 'log'),
           ('mean_max_q', 'Mean max Q\n(probe states)', 'linear')]
with plt.rc_context({'font.size': 7, 'axes.titlesize': 7.2}):
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 5.3), layout='constrained', sharex='col')
    for column, (family, title, pooled) in enumerate(stages):
        stage = curves[curves.family == family]
        for row, (metric, label, scale) in enumerate(metrics):
            ax = axes[row, column]
            if pooled:
                summary = stage.groupby('decisions')[metric].quantile([0.25, 0.5, 0.75]).unstack()
                x = summary.index / 1000
                ax.fill_between(x, summary[0.25], summary[0.75], color=colors[2], alpha=0.25, lw=0)
                ax.plot(x, summary[0.5], color=colors[2], lw=1)
            else:
                for _, run in stage.groupby('seed'):
                    ax.plot(run.decisions / 1000, run[metric], color=colors[1], lw=0.7, alpha=0.8)
            ax.set_yscale(scale)
            if scale == 'log':
                ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 3.0)))
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f'{value:g}'))
                ax.yaxis.set_minor_formatter(ticker.NullFormatter())
            if family == 'targeted':
                ax.axvline(100, color='black', ls='--', lw=0.7)
                if row == 2:
                    ax.text(106, 0.97, 'evaluated\nmodel', transform=ax.get_xaxis_transform(), va='top', fontsize=6.3)
            if row == 0:
                ax.set_title(title)
            if column == 0:
                ax.set_ylabel(label)
            if row == 2:
                ax.set_xlabel('Decisions (thousands)')
    save(fig, 'training_curves')
print('Supplementary plots generated.')
