"""Write the LaTeX result tables for both reports from documentation/tables/."""
from pathlib import Path
import pandas as pd, json, shutil, numpy as np
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PACKAGE_ROOT / 'data'
TABLE_ROOT = PACKAGE_ROOT / 'documentation/tables'
FIGURE_ROOT = PACKAGE_ROOT / 'figures'
LATEX_ROOT = PACKAGE_ROOT / 'documentation/latex'
OFFICIAL_LATEX = LATEX_ROOT / 'official'
DETAILED_LATEX = LATEX_ROOT / 'detailed'

def esc(x):
    return str(x).replace('&', '\\&').replace('_', '\\_').replace('%', '\\%')

def tab(headers, rows, align=None):
    return '\\begin{tabular}{' + (align or 'l' + 'r' * (len(headers) - 1)) + '}\n\\toprule\n' + ' & '.join(headers) + ' \\\\' + '\n\\midrule\n' + '\n'.join((' & '.join((str(value) for value in row)) + ' \\\\' for row in rows)) + '\n\\bottomrule\n\\end{tabular}\n'
category_results = pd.read_csv(TABLE_ROOT / 'category_performance.csv')
overall = pd.read_csv(TABLE_ROOT / 'overall_performance.csv', index_col=0)
confidence_intervals = pd.read_csv(TABLE_ROOT / 'paired_confidence_intervals.csv')
glider_results = pd.read_csv(TABLE_ROOT / 'glider_conditions.csv', index_col=0)
glider_intervals = pd.read_csv(TABLE_ROOT / 'glider_bootstrap.csv')
controller_labels = ['Classical', 'Original universal', 'Original specialist', 'Revised universal', 'Revised specialist']
category = tab(['Category', 'C', 'U', 'S', '$S-U$'], [[esc(result_row['category']), *[f'{result_row[category_or_controller]:.1f}' for category_or_controller in ['Classical', 'Revised universal', 'Revised specialist']], f"{result_row['Specialist - universal']:+.1f}"] for _, result_row in category_results.iterrows()] + [['All', *[f"{overall.loc[category_or_controller, 'within_3deg_pct']:.1f}" for category_or_controller in ['Classical', 'Revised universal', 'Revised specialist']], f'{confidence_intervals.iloc[0].mean_pp:+.1f}']])
overall_labels = ['Classical (C)', 'Orig.\\ universal (U0)', 'Orig.\\ specialist (S0)', 'Universal (U)', 'Specialist (S)']
metrics = '\\setlength{\\tabcolsep}{3.6pt}\n' + tab(['Controller', 'Avail.', 'Error', 'P90', 'RSSI', 'Travel'], [[label, f"{overall.loc[name, 'within_3deg_pct']:.1f}", f"{overall.loc[name, 'mean_error_deg']:.2f}", f"{overall.loc[name, 'p90_error_deg']:.1f}", f"${overall.loc[name, 'mean_measured_rssi_dbm']:.1f}$", f"{overall.loc[name, 'motor_travel_deg']:.0f}"] for label, name in zip(overall_labels, controller_labels)])
seed_contrasts = pd.read_csv(TABLE_ROOT / 'seed_level_contrasts.csv')
contrast = tab(['Contrast', 'Mean', 'Path CI', 'Seed range', 'Seeds'], [[short_label, f'${ci_row.mean_pp:+.2f}$', f'[{ci_row.low_pp:.2f}, {ci_row.high_pp:.2f}]', f'${seed_row.min_pp:+.1f}$ to ${seed_row.max_pp:+.1f}$', f'{seed_row.seeds_positive}/5'] for short_label, (_, ci_row), (_, seed_row) in zip(['S--U', 'U--C', 'U--U0', 'S--S0', 'S--C'], confidence_intervals.iterrows(), seed_contrasts.iterrows())], 'lrcrc')
gl_table = tab(['Condition', 'C', 'U', 'S'], [[condition_label, *[f'{value:.1f}' for value in row]] for condition_label, row in zip(['Nominal', '85\\% speed', '5 km', '5 km + slow', '10 km', '10 km + slow'], glider_results.values)])
fullcat = tab(['Category', 'C', 'U0', 'S0', 'U', 'S', '$U-C$', '$S-C$', '$S-U$'], [[esc(result_row.category), *[f'{result_row[category_or_controller]:.1f}' for category_or_controller in controller_labels], *[f'{result_row[category_or_controller]:+.1f}' for category_or_controller in ['Universal - classical', 'Specialist - classical', 'Specialist - universal']]] for _, result_row in category_results.iterrows()])
geometry_audit = pd.read_csv(DATA_ROOT / 'geometry_audit/VALIDATION_GEOMETRY_AND_SCORES.csv')
taxonomy = json.loads((DATA_ROOT / 'study_design/STUDY_DESIGN.json').read_text())['categories']
category_maxima = geometry_audit.groupby('category')[['horizontal_speed_max_m_s', 'vertical_speed_abs_max_m_s', 'az_rate_abs_max_deg_s', 'el_rate_abs_max_deg_s']].max()
behavior = {'Bicycle': 'Commuting and curved paths', 'Boat': 'Water-surface travel and turns', 'Car': 'Route-following road travel', 'Glider': 'Sustained fixed-wing glide and climb', 'Helicopter': 'Hover, transit, orbit and maneuvers', 'Hiker': 'Slow pedestrian motion and pauses', 'Hot Air Balloon': 'Wind drift and vertical phases', 'Motorcycle': 'Road cruising and stop-and-go', 'Quadcopter': 'Waypoint motion, hover and agile turns', 'Skydiver': 'Freefall, canopy and landing', 'Squad': 'Group patrol, halts and maneuvering', 'Stationary': 'Fixed transmitter', 'Train': 'Rail-constrained travel', 'Unknown': 'Persistent, variable or abrupt goals'}
tax_table = '\\begin{tabular}{p{.95in}p{2.2in}p{1.75in}rr}\n\\toprule\nCategory & Subtypes & Physical interpretation & $v_h$ & $|v_z|$ \\\\\n\\midrule\n' + '\n'.join((esc(category_or_controller) + ' & ' + ', '.join((s.replace('_', ' ') for s in subtypes)) + ' & ' + behavior[category_or_controller] + f" & {category_maxima.loc[category_or_controller, 'horizontal_speed_max_m_s']:.1f} & {category_maxima.loc[category_or_controller, 'vertical_speed_abs_max_m_s']:.1f} " + '\\\\[3pt]' for category_or_controller, subtypes in taxonomy.items())) + '\n\\bottomrule\n\\end{tabular}'
specialist_selections = json.loads((DATA_ROOT / 'specialist_selection/SELECTED_SPECIALISTS.json').read_text())['categories']
configs = {'lr3e5_mix20': '$3\\times10^{-5}$, mixed', 'lr3e5': '$3\\times10^{-5}$, pure', 'lr1e5': '$10^{-5}$, pure'}
sel_table = tab(['Category', 'Configuration', 'Decisions'], [[esc(category_name), configs[value['variant']], f"{value['checkpoint'] // 1000}k"] for category_name, value in specialist_selections.items()], 'llr')
seed_results = pd.read_csv(TABLE_ROOT / 'training_seed_results.csv', index_col=0)
seed_columns = ['OriginalUniversal_recovery', 'OriginalSpecialist_recovery', 'RevisedUniversal_recovery', 'RevisedSpecialist_recovery']
seed_rows = [[str(seed), *[f'{seed_results.loc[seed, c]:.1f}' for c in seed_columns], f"{seed_results.loc[seed, seed_columns[3]] - seed_results.loc[seed, seed_columns[2]]:+.1f}"] for seed in seed_results.index]
seed_rows.append(['Mean', *[f'{seed_results[c].mean():.1f}' for c in seed_columns], f'{(seed_results[seed_columns[3]] - seed_results[seed_columns[2]]).mean():+.1f}'])
seed_rows.append(['s.d.', *[f'{seed_results[c].std(ddof=1):.1f}' for c in seed_columns], f'{(seed_results[seed_columns[3]] - seed_results[seed_columns[2]]).std(ddof=1):.1f}'])
seed_table = tab(['Seed', 'U0', 'S0', 'U', 'S', '$S-U$'], seed_rows)
geometry = pd.read_csv(TABLE_ROOT / 'category_geometry.csv', index_col=0)
geometry_table = tab(['Category', 'Min.\\ range (km)', 'Speed (m/s)', 'Az.\\ rate ($^\\circ$/s)', 'El.\\ span ($^\\circ$)', 'Near (\\%)', '$<5$ km', '$\\geq5$ km', '$\\geq10$ km', 'Matched'],
                     [[esc(name), f'{row.median_min_range_km:.1f}', f'{row.median_speed_m_s:.1f}', f'{row.median_peak_az_rate_deg_s:.2f}', f'{row.median_elevation_span_deg:.1f}', f'{row.near_share_pct:.0f}', f'{row.advantage_near_pp:+.1f}', f'{row.advantage_far_pp:+.1f}', f'{row.advantage_beyond_10km_pp:+.1f}', f'{row.advantage_range_matched_pp:+.1f}'] for name, row in geometry.iterrows()])
# Training-curve summary from the logged re-run (data/training_curves).
curves = pd.concat([pd.read_csv(path) for path in sorted((DATA_ROOT / 'training_curves').glob('*.csv'))])
runs = {}
for path in (DATA_ROOT / 'training_curves').glob('*.json'):
    record = json.loads(path.read_text())
    family = record['job']['family']
    runs.setdefault(family, []).append(bool(record['comparison_with_evaluated_model'].get('identical')))
curve_rows = []
for family, label, budget in [('rss', 'U0, stage 1 (smooth RSSI)', '600k'), ('alignment', 'U0, stage 2 (alignment)', '1.5M'),
                              ('specialists', 'S0 specialists', '300k'), ('targeted', 'U (evaluated at 100k)', '300k'),
                              ('revised_specialists', 'S specialists (evaluated at 10k--100k)', '100k')]:
    stage = curves[curves.family == family]
    tail = stage[stage.decisions > 0.9 * stage.decisions.max()].groupby('job')
    first_return = stage[stage.decisions == stage.decisions.min()].episode_return.median()
    curve_rows.append([label, str(len(runs[family])), budget,
                       f'{first_return:.0f} $\\to$ {tail.episode_return.mean().median():.0f}',
                       f'{stage.groupby("job").td_loss.max().median():.2f} $\\to$ {tail.td_loss.mean().median():.2f}',
                       f'{stage.groupby("job").mean_max_q.max().median():.0f} $\\to$ {tail.mean_max_q.mean().median():.0f}',
                       f'{sum(runs[family])}/{len(runs[family])}'])
training_curve_table = tab(['Stage', 'Runs', 'Decisions', 'Return', 'TD loss', 'Max Q', 'Identical'], curve_rows)
for folder in (OFFICIAL_LATEX, DETAILED_LATEX):
    for name, content in {'training_curve_table': training_curve_table, 'seed_table': seed_table, 'geometry_table': geometry_table, 'category_table': category, 'overall_table': metrics, 'contrast_table': contrast, 'glider_table': gl_table, 'full_category_table': fullcat, 'taxonomy_table': tax_table, 'selection_table': sel_table}.items():
        (folder / (name + '.tex')).write_text(content.rstrip('\n') + '\n')
for folder in (OFFICIAL_LATEX, DETAILED_LATEX):
    taxonomy_lines = (folder / 'taxonomy_table.tex').read_text().splitlines()
    table_header = taxonomy_lines[2]
    table_rows = '\n'.join(taxonomy_lines[4:-2])
    longtable = '\n'.join(['\\begin{longtable}{@{}p{.95in}p{2.2in}p{1.75in}rr@{}}', '\\caption{All 14 motion categories and 46 subtypes. $v_h$ and $|v_z|$ denote maximum observed horizontal and absolute vertical speed (m/s).}\\label{tab:taxonomy}\\\\', '\\toprule', table_header, '\\midrule', '\\endfirsthead', '\\toprule', table_header, '\\midrule', '\\endhead', '\\midrule', '\\multicolumn{5}{r}{Continued on next page}\\\\', '\\endfoot', '\\bottomrule', '\\endlastfoot', table_rows, '\\end{longtable}', ''])
    (folder / 'taxonomy_longtable.tex').write_text(longtable)
print('LaTeX result tables regenerated')
