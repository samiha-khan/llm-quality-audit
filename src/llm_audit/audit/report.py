"""Render an audit pipeline's summary dict as a human-readable Markdown
report — the artifact a quality lead would actually forward to
stakeholders after a run."""
from __future__ import annotations


def generate_report(rubric_name: str, run_output: dict) -> str:
    summary = run_output["summary"]
    lines = [
        f"# Audit Report — {rubric_name}",
        "",
        f"- Sample size: **{run_output['sample_size']}**",
        f"- Items scored: **{summary['n_scored']}**",
        f"- Mean weighted score: **{summary['mean_weighted_score']:.3f}**",
        f"- Pass rate (threshold {summary['pass_threshold']}): **{summary['pass_rate']:.1%}**",
        f"- Weakest criterion (root-cause signal): **{summary.get('weakest_criterion')}**",
        "",
        "## Criterion means",
        "",
        "| Criterion | Mean score |",
        "|---|---|",
    ]
    for name, mean in summary["criterion_means"].items():
        lines.append(f"| {name} | {mean} |")

    lines += ["", "## Lowest-scoring items (candidates for review)", ""]
    for item in summary["lowest_scoring_items"]:
        lines.append(
            f"- `{item['item_id']}` (category: {item['category']}, "
            f"score: {item['weighted_score']:.3f}) — {item['rationale']}"
        )

    if "meta_audit" in summary:
        lines += ["", "## Meta-audit: judge vs. gold label", ""]
        for criterion, result in summary["meta_audit"].items():
            lines += [
                f"### {criterion}",
                f"- Agreement: {result['percent_agreement']:.1%}",
                f"- Cohen's kappa: {result['cohens_kappa']} ({result['kappa_interpretation']})",
                f"- Disagreement rate: {result['disagreement_rate']:.1%}",
            ]
            if result["coaching_flags"]:
                lines.append("- Top disagreements flagged for review:")
                for flag in result["coaching_flags"]:
                    lines.append(
                        f"  - `{flag['item_id']}`: judge={flag['auditor_label']}, "
                        f"gold={flag['gold_label']}"
                    )
            lines.append("")

    return "\n".join(lines)
