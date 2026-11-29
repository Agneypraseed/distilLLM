"""Draw the nested training-size comparison from its verified student and audit results."""

import argparse
from pathlib import Path

from results import SIZES, TEACHER, digest, read, tag, write
from figures import COLORS, figure_settings, plt, save_svg


def data(selection, native, audit):
    choice = read(selection)
    cohort = read(native)
    graded = read(audit)
    if (choice['native_results_sha256'] != digest(native) or choice['scaled_audit_sha256'] != digest(audit)
            or set(graded['arms']) != set(cohort['records'])):
        raise ValueError('The published selection must name these exact native and audit results')
    points = {}
    for key, model in cohort['records'].items():
        arm = graded['arms'][key]
        if arm['notes'] != 60 or arm['unresolved'] or cohort['test_notes'] != 100:
            raise ValueError('Missing grades or incompatible denominators')
        points[key] = {'native_mean': model['score'], 'native_notes': 100,
                       'strict_pass_cases': arm['source_grounded_passes'], 'audit_notes': arm['notes'],
                       'critical_error_or_unusable_cases': arm['critical_error_or_unusable_cases'],
                       'critical_error_cases_among_adjudicated': arm['critical_error_cases_among_adjudicated'],
                       'adjudicated_notes': arm['state_counts'].get('adjudicated', 0)}
    return {'finalists': cohort['finalists'], 'teacher': TEACHER, 'sizes': list(SIZES), 'points': points,
            'selection_sha256': digest(selection), 'native_sha256': digest(native), 'audit_sha256': digest(audit)}


def draw(evidence, path):
    measures = (('native_mean', 'Distil reference score', 100), ('strict_pass_cases', 'Source-grounded passes', 60),
                ('critical_error_or_unusable_cases', 'Critical error or unusable draft', 60))
    colors = (COLORS[0], COLORS[1])
    styles = ('o-', 's--')
    with plt.rc_context(figure_settings('nested-narrative-scale')):
        fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.4), layout='constrained')
        for ax, (metric, title, maximum) in zip(axes, measures, strict=True):
            factor = 100 if metric == 'native_mean' else 1
            for i, model in enumerate(evidence['finalists']):
                values = [evidence['points'][tag(model, size)][metric] * factor for size in evidence['sizes']]
                ax.plot(evidence['sizes'], values, styles[i], color=colors[i], linewidth=2.5, markersize=7,
                        label=model, zorder=3)
            teacher = evidence['points'][evidence['teacher']][metric] * factor
            ax.axhline(teacher, color='#68523d', linestyle=':', linewidth=2.3, label='GLM 5.3 High Thinking')
            ax.set(title=title, xlabel='Accepted training examples', ylim=(-0.035 * maximum, 1.055 * maximum),
                   xticks=evidence['sizes'], xticklabels=['3,000', '7,000', '10,000'])
            ax.set_ylabel('Mean score (%) on 100 notes' if metric == 'native_mean' else 'Cases out of 60 audited')
            ax.grid(axis='y', alpha=.2)
        axes[0].legend(loc='lower left', fontsize=8.5, framealpha=.95)
        save_svg(fig, path, Title='Nested clinical handover distillation study',
                 Description='Two matched Qwen architectures at three training sizes, compared with the GLM teacher.')
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='action', required=True)
    m = modes.add_parser('build')
    for arg in ('selection', 'native', 'audit', 'data', 'svg'):
        m.add_argument('--' + arg, type=Path, required=True)
    m = modes.add_parser('replay')
    for arg in ('data', 'svg'):
        m.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'build':
        write(args.data, data(args.selection, args.native, args.audit))
    draw(read(args.data), args.svg)
