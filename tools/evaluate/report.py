"""Local, machine-readable and review-friendly episode audit outputs."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from tools.evaluate.export import Artifact
from tools.evaluate.scoring import MATERIAL, QUEUES, Counts, Queue, ShotScore, ranked

SCHEMA = "facescope-shot-audit/1"


def write_manifest(out: Path, manifest: dict[str, object]) -> None:
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _decimal(value: Fraction | None) -> str:
    return "" if value is None else f"{float(value):.6f}"


def _percent(value: Fraction | None, suffix: str = "%") -> str:
    return "n/a" if value is None else f"{float(value):.2f}{suffix}"


def _cells(shot: ShotScore) -> dict[str, str | int]:
    c = shot.counts
    return {
        "shot": shot.number,
        "start_frame": shot.start,
        "end_frame_exclusive": shot.end,
        "start_pts_s": str(shot.start_pts),
        "last_included_pts_s": str(shot.last_pts),
        "next_frame_pts_s": "" if shot.next_pts is None else str(shot.next_pts),
        "strategy": shot.strategy,
        "reason": shot.reason,
        "evidence_frames": shot.evidence_frames,
        "evidence_frame_pct": _decimal(Fraction(100 * shot.evidence_frames, shot.end - shot.start)),
        "sampling": shot.sampling,
        "support": shot.support,
        "observations": c.observations,
        "center_clipped": c.center_clipped,
        "selected_clipped": c.selected_clipped,
        "center_clipped_pct": _decimal(c.percent(c.center_clipped)),
        "selected_clipped_pct": _decimal(c.percent(c.selected_clipped)),
        "selected_minus_center_pp": _decimal(c.percent(c.selected_clipped - c.center_clipped)),
        "center_mean_loss_pct": _decimal(c.percent(c.center_loss)),
        "selected_mean_loss_pct": _decimal(c.percent(c.selected_loss)),
        **{queue: c.queue_count(queue) for queue, _ in QUEUES},
    }


def write_reports(
    out: Path,
    scores: Sequence[ShotScore],
    *,
    source_name: str,
    artifacts: Sequence[Artifact],
    export_requested: bool,
    failure: str | None,
) -> None:
    media = {(a.shot, a.kind): a.path for a in artifacts}
    total = sum_counts(scores)
    queues: list[tuple[Queue, str, list[ShotScore]]] = [
        (queue, title, ranked(scores, queue)) for queue, title in QUEUES
    ]
    ranks = {
        queue: {shot.number: n for n, shot in enumerate(order, start=1)}
        for queue, _, order in queues
    }
    rows = [
        {
            **_cells(shot),
            **{f"rank_{q}": order.get(shot.number, "") for q, order in ranks.items()},
            "source_clip": media.get((shot.number, "source"), ""),
            "review_clip": media.get((shot.number, "review"), ""),
        }
        for shot in scores
    ]
    with (out / "shots.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# FaceScope shot audit",
        "",
        f"Source: {json.dumps(source_name, ensure_ascii=False)}",
        f"Detected shots: {len(scores)}; shots with no retained evidence: "
        f"{sum(not s.counts.observations for s in scores)}.",
        "",
        "Rates describe retained detected face-frames, not unique people or all true faces. "
        "Face boxes do not measure hair or headroom. Detector misses are not counted. "
        "Any positive box-area loss counts as clipping; no evidence is n/a, not zero clipping.",
        "",
        f"- Center clipped: {total.center_clipped}/{total.observations} "
        f"({_percent(total.percent(total.center_clipped))})",
        f"- FaceScope clipped: {total.selected_clipped}/{total.observations} "
        f"({_percent(total.percent(total.selected_clipped))})",
        "- FaceScope minus center: "
        f"{_percent(total.percent(total.selected_clipped - total.center_clipped), ' pp')}",
        f"- Material cutoff: {float(MATERIAL):.0%} box-area loss; a full rescue goes from "
        "material loss to containment, and worsening means at least as many percentage "
        "points of added loss as the cutoff.",
        "",
        "Queues rank by affected observation count, then affected share, then source order. "
        "The report shows the first 20 in each queue; see [shots.csv](shots.csv) for every shot "
        "and rank. Low support means fewer than three evidence frames. Inspect the footage "
        "before treating a ranked shot as a confirmed issue.",
    ]
    for queue, title, order in queues:
        lines.extend(["", f"## {title}", ""])
        if not order:
            lines.append("No matching observations.")
            continue
        lines.extend(
            [
                "| Shot | Frame range | Source start (s) | Affected | Share | Support | Sampling |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for shot in order[:20]:
            count = shot.counts.queue_count(queue)
            lines.append(
                f"| {shot.number} | [{shot.start}, {shot.end}) | {float(shot.start_pts):.3f} | "
                f"{count}/{shot.counts.observations} | {_percent(shot.counts.percent(count))} | "
                f"{shot.support} | {shot.sampling} |"
            )
    if export_requested:
        lines.extend(["", "## Media exports", ""])
        if failure is not None:
            lines.extend(
                [
                    "**Incomplete.** Only verified files are indexed below and in `shots.csv`.",
                    "See the `export_error` field in [manifest.json](manifest.json).",
                    "",
                ]
            )
        lines.append(
            "Video only. Comparison clips show center on the left and FaceScope on the right. "
            "Clip PTS start at zero; source bounds are in `shots.csv`."
        )
        lines.append(
            f"Verified source clips: {sum(a.kind == 'source' for a in artifacts)}. "
            f"Verified reviews: {sum(a.kind == 'review' for a in artifacts)}."
        )
        lines.extend(
            f"- Shot {a.shot}: [comparison]({a.path})" for a in artifacts if a.kind == "review"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def sum_counts(scores: Sequence[ShotScore]) -> Counts:
    return sum((shot.counts for shot in scores), Counts())
