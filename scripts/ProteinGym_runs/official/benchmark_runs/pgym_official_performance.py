"""
Evaluate PyPEF supervised (5-CV) ProteinGym results with the official ProteinGym
summary script (proteingym/performance_DMS_supervised_benchmarks.py) and rank them
against the published supervised baselines.

Steps:
  1. Per DMS and CV scheme, compute the Spearman correlation (and MSE) over all pooled
     out-of-fold predictions, as done in ProteinGym's merge_supervised.py.
  2. Add the published per-DMS baseline scores (benchmarks/DMS_supervised/substitutions/
     <metric>/DMS_substitutions_<metric>_DMS_level_<cv_scheme>.csv).
  3. Run the official summary script (aggregation over UniProt ID -> function category ->
     CV scheme) on this long-format table.
  4. Violin plot of the per-DMS Spearman distributions of all models per CV scheme
     (violin_Spearman.png in the output folder), models ordered by official rank.

The official script needs results for all three CV schemes per DMS, so only DMS with
results for all schemes are evaluated (all models, incl. baselines, on the same subset).
MSE: the baselines' targets are standardized per CV fold with the mean/std of the training
folds (e.g. Kermut's `standardize: true`), so PyPEF's raw DMS_score targets and predictions are
standardized the same way (training folds = all other folds of the DMS) before the pooled MSE.
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd


CV_SCHEMES = ["fold_random_5", "fold_modulo_5", "fold_contiguous_5"]
METRICS = ["Spearman", "MSE"]
FILE_PATH = os.path.dirname(os.path.abspath(__file__))


CV_LABELS = {"fold_random_5": "Random", "fold_modulo_5": "Modulo", "fold_contiguous_5": "Contiguous"}


def get_pypef_scores(llm, model_name, scores_dir):
    rows = []
    for cv_scheme in CV_SCHEMES:
        folder = os.path.join(scores_dir, cv_scheme, 'pypef_hybrid', llm)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if not f.endswith('.csv'):
                continue
            df = pd.read_csv(os.path.join(folder, f))
            rows.append({
                'DMS_id': f[:-len('.csv')],
                'model_name': model_name,
                'fold_variable_name': cv_scheme,
                # Pooled over all folds, like ProteinGym's merge_supervised.py
                'Spearman': df['y'].corr(df['y_pred'], method='spearman'),
                'MSE': fold_standardized_mse(df),
            })
    return pd.DataFrame(rows)


def fold_standardized_mse(df):
    """Pooled MSE after standardizing y and y_pred per test fold with the mean/std (ddof=1)
    of the training folds, as the ProteinGym baselines do with their targets."""
    sq_err = []
    for fold in df['fold'].unique():
        test = df['fold'] == fold
        std = df.loc[~test, 'y'].std()  # the training-fold mean cancels in y - y_pred
        sq_err.append(((df.loc[test, 'y'] - df.loc[test, 'y_pred']) / std) ** 2)
    return pd.concat(sq_err).mean()


def get_baseline_scores(proteingym_dir):
    per_metric = []
    for metric in METRICS:
        dfs = []
        for cv_scheme in CV_SCHEMES:
            path = os.path.join(
                proteingym_dir, 'benchmarks', 'DMS_supervised', 'substitutions', metric,
                f'DMS_substitutions_{metric}_DMS_level_{cv_scheme}.csv'
            )
            df = pd.read_csv(path).melt(id_vars='DMS_id', var_name='model_name', value_name=metric)
            df['fold_variable_name'] = cv_scheme
            dfs.append(df)
        per_metric.append(pd.concat(dfs))
    return per_metric[0].merge(per_metric[1], on=['DMS_id', 'model_name', 'fold_variable_name'])


def plot_violins(scores, summary, model_name, n_dms, out_path):
    """Per-DMS Spearman distributions per CV scheme (+ per-DMS mean over the schemes).
    Tick labels show the official (UniProt/function-aggregated) average, which is not
    the plain mean of the plotted points; the white dot is the median, the bar the IQR."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = [m for m in summary['Model_name'] if m in set(scores['model_name'])]
    official = summary.set_index('Model_name')
    per_dms = scores.pivot_table(index=['DMS_id', 'model_name'], columns='fold_variable_name',
                                 values='Spearman')
    panels = [(CV_LABELS[cv], per_dms[cv], f'Average_Spearman_{cv}') for cv in CV_SCHEMES]
    panels.append(('Average (per-DMS mean of the 3 schemes)',
                   per_dms[CV_SCHEMES].mean(axis=1), 'Average_Spearman'))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels) + 2.5, 0.42 * len(models) + 1.6),
                             sharey=True)
    y = np.arange(len(models))
    for ax, (title, values, official_col) in zip(axes, panels):
        data = [values.xs(m, level='model_name').dropna().values for m in models]
        parts = ax.violinplot(data, positions=y, widths=0.85, showextrema=False, orientation='horizontal')
        for m, body in zip(models, parts['bodies']):
            own = m == model_name
            body.set_facecolor('#d1495b' if own else '#8d99ae')
            body.set_edgecolor('#7a1f2b' if own else '#4a5568')
            body.set_alpha(0.85 if own else 0.6)
        q1, med, q3 = (np.array([np.percentile(d, p) for d in data]) for p in (25, 50, 75))
        ax.hlines(y, q1, q3, color='#222222', lw=3.5)
        ax.scatter(med, y, color='white', edgecolor='#222222', s=16, zorder=3)
        for yi, m in zip(y, models):
            ax.text(1.04, yi, f'{official.loc[m, official_col]:.3f}', va='center', ha='left', fontsize=8,
                    fontweight='bold' if m == model_name else 'normal', transform=ax.get_yaxis_transform())
        ax.axvline(0, color='#999999', lw=0.8, zorder=0)
        ax.grid(axis='x', alpha=0.3)
        ax.set_xlim(-0.65, 1.08)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Spearman per DMS')
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(models, fontsize=8)
    for lbl in axes[0].get_yticklabels():
        if lbl.get_text() == model_name:
            lbl.set_fontweight('bold')
    axes[0].invert_yaxis()  # rank 1 on top
    fig.suptitle(f'ProteinGym supervised substitutions, {n_dms} DMS: per-DMS Spearman (dot: median, bar: IQR); '
                 f'number right of each panel: official average (UniProt/function-aggregated)', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--proteingym_dir', default=os.path.expanduser('~/dev/ProteinGym'))
    parser.add_argument('--llm', default='prosst+esm+pmpnn')
    parser.add_argument('--scores_dir', default=os.path.join(FILE_PATH, 'model_scores', 'supervised_substitutions'),
                        help='Folder with <cv_scheme>/pypef_hybrid/<llm>/<DMS_id>.csv')
    parser.add_argument('--model_name', default=None, help='Default: "PyPEF hybrid (<llm>)"')
    parser.add_argument('--output_dir', default=None, help='Default: ./official_performance/<llm>')
    parser.add_argument('--number_assay_reshuffle', type=int, default=1000,
                        help='Bootstrap resamples for standard errors (official default: 10000, slow)')
    parser.add_argument('--baselines_only', action='store_true',
                        help='Sanity check: evaluate only the published baselines on all DMS '
                             '(should reproduce the published summary)')
    args = parser.parse_args()
    model_name = args.model_name or f'PyPEF hybrid ({args.llm})'
    output_dir = os.path.abspath(args.output_dir or os.path.join(
        FILE_PATH, 'official_performance', 'baselines_only' if args.baselines_only else args.llm))
    os.makedirs(output_dir, exist_ok=True)

    ref_df = pd.read_csv(os.path.join(args.proteingym_dir, 'reference_files', 'DMS_substitutions.csv'))
    baselines = get_baseline_scores(args.proteingym_dir)

    if args.baselines_only:
        scores = baselines
        dms_ids = list(ref_df['DMS_id'])
    else:
        pypef = get_pypef_scores(args.llm, model_name, args.scores_dir)
        unknown = set(pypef['DMS_id']) - set(ref_df['DMS_id'])
        if unknown:
            print(f'WARNING: {len(unknown)} DMS not in reference file, ignored: {sorted(unknown)}')
        n_schemes = pypef.groupby('DMS_id')['fold_variable_name'].nunique()
        dms_ids = [d for d in ref_df['DMS_id'] if n_schemes.get(d, 0) == len(CV_SCHEMES)]
        print(f'{model_name}: DMS per CV scheme: '
              f'{pypef.groupby("fold_variable_name")["DMS_id"].nunique().reindex(CV_SCHEMES).to_dict()}')
        print(f'Evaluating all models on {len(dms_ids)}/{len(ref_df)} DMS with results for all CV schemes.')
        scores = pd.concat([baselines, pypef])
    scores = scores[scores['DMS_id'].isin(dms_ids)]

    ref_path = os.path.join(output_dir, 'DMS_substitutions_subset.csv')
    scores_path = os.path.join(output_dir, 'merged_scores_substitutions_DMS.csv')
    ref_df[ref_df['DMS_id'].isin(dms_ids)].to_csv(ref_path, index=False)
    scores.to_csv(scores_path, index=False)

    subprocess.run([
        sys.executable,
        os.path.join(args.proteingym_dir, 'proteingym', 'performance_DMS_supervised_benchmarks.py'),
        '--input_scoring_file', scores_path,
        '--output_performance_file_folder', output_dir,
        '--DMS_reference_file_path', ref_path,
        '--top_model', 'ProteinNPT',
        '--number_assay_reshuffle', str(args.number_assay_reshuffle),
    ], check=True)

    summary = pd.read_csv(os.path.join(output_dir, 'Spearman', 'Summary_performance_DMS_substitutions_Spearman.csv'))
    cols = ['Model_rank', 'Model_name', 'Average_Spearman', 'Bootstrap_standard_error_Spearman',
            *[f'Average_Spearman_{cv}' for cv in CV_SCHEMES]]
    print(f'\nOfficial ProteinGym aggregation on {len(dms_ids)} DMS:')
    print(summary[cols].to_string(index=False))
    if not args.baselines_only:
        own = scores[scores['model_name'] == model_name]
        print(f'\nPlain means over these {len(dms_ids)} DMS for {model_name} (no UniProt/function aggregation):')
        print(own.groupby('fold_variable_name')['Spearman'].mean().reindex(CV_SCHEMES).round(3).to_string(),
              f'\n-> {own["Spearman"].mean():.3f}')
    plot_path = os.path.join(output_dir, 'violin_Spearman.png')
    plot_violins(scores, summary, model_name, len(dms_ids), plot_path)
    print(f'Violin plot: {plot_path}')
    print(f'\nOutputs written to {output_dir}')


if __name__ == '__main__':
    main()
