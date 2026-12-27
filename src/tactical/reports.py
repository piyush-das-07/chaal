"""Print-ready, self-contained reports from cached positional evidence.

Images use the existing renderers; occupancy is summed per accepted observation,
and paths retain source gaps. No physical, possession or passing claims are made.
"""

import base64
import json
from html import escape

import cv2
import numpy as np

from src.tactical.render import pitch_image, video_overlay


def image_url(image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode report image")
    return "data:image/png;base64," + base64.b64encode(encoded).decode()


def heat_image(points, geometry):
    heat = np.zeros((28, 42), np.float32)
    for p in points:
        x = min(41, max(0, int((p["x"] / geometry["length"] + 0.5) * 42)))
        y = min(27, max(0, int((p["y"] / geometry["width"] + 0.5) * 28)))
        heat[y, x] += 1
    if heat.max():
        heat /= heat.max()
    coloured = cv2.applyColorMap(np.uint8(heat * 255), cv2.COLORMAP_MAGMA)
    return cv2.resize(coloured, (630, 420)), len(points)


def svg_positions(tracks, geometry):
    from xml.sax.saxutils import escape as xml_escape

    length, width = geometry["length"], geometry["width"]

    def xy(point):
        return (
            30 + (point[0] / length + 0.5) * 630,
            30 + (point[1] / width + 0.5) * 408,
        )

    svg = [
        '<svg viewBox="0 0 690 468" role="img" aria-label="Average positions and gap-aware paths">',
        '<rect width="690" height="468" fill="#10241d"/><g fill="none" stroke="#769085"><rect x="30" y="30" width="630" height="408"/><path d="M345 30V438"/><circle cx="345" cy="234" r="55"/></g>',
    ]
    for track in tracks:
        colour = "#c4b5fd" if track["team"] == "TEAM_1" else "#34d399"
        previous = None
        for p in track["points"]:
            a = xy([p["x"], p["y"]])
            if previous and p["frame"] == previous[0] + 1:
                svg.append(
                    f'<path d="M{previous[1][0]:.2f} {previous[1][1]:.2f}L{a[0]:.2f} {a[1]:.2f}" stroke="{colour}" opacity=".5"/>'
                )
            previous = p["frame"], a
        x, y = xy(track["average_position"])
        identity = xml_escape(str(track["track_id"]))
        svg.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{colour}"/><text x="{x + 9:.2f}" y="{y:.2f}" fill="white" font-size="13">{identity}</text>'
        )
    return "".join(svg) + "</svg>"


def build_report(repo, key, start, end, *, team="", players=(), direction=0):
    if team not in ("", "TEAM_1", "TEAM_2") or direction not in (-1, 0, 1):
        raise ValueError("Invalid report filters")
    directions = {"TEAM_1": direction, "TEAM_2": -direction}
    report = repo.interval(
        key, start, end, selected_team=team, selected_ids=players, directions=directions
    )
    match = repo.library.matches[key]
    details = repo.library.products.details(key)
    title = details.get("title", match.get("title", key))
    meta = match["summary"]["video_metadata"]
    middle = (start + end) // 2
    bundle = repo.analyze(key, middle, directions)
    accepted, observed, calibrated = 0, 0, 0
    class_rows = []
    for index in range(start, end + 1):
        frame = repo.frame(key, index)
        observed += len(frame["players"])
        calibrated += frame["calibration"]["projection_available"]
        class_rows.extend(frame["players"])
    accepted = sum(f["accepted_players"] for f in report["frames"])
    unknown = sum(p["team"] == "UNKNOWN" or p["role"] == "UNKNOWN" for p in class_rows)
    corrected = sum(bool(p.get("manual_correction")) for p in class_rows)
    html = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>CHAAL analysis report</title><style>body{font:15px/1.6 "Segoe UI",sans-serif;color:#17202b;background:#eef0f5;margin:0}main{max-width:1040px;margin:auto;padding:42px;background:white}h1{font-size:36px;line-height:1.2}h2{margin-top:32px;font-size:21px}header{border-bottom:3px solid #8b5cf6}small{color:#536074}table{border-collapse:collapse;width:100%;margin:12px 0}td,th{text-align:left;padding:9px;border-bottom:1px solid #d8dce5}img,svg{max-width:100%;height:auto}.pair{display:grid;grid-template-columns:1fr 1fr;gap:22px}figure{margin:0;break-inside:avoid}figcaption{font-size:13px;color:#536074}.notice{border-left:4px solid #8b5cf6;background:#f3efff;padding:14px}button{padding:12px;background:#6d3bce;color:white;border:0;cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px}@media print{body{background:white}main{padding:0}button{display:none}h2{break-after:avoid}table{font-size:12px}}@media(max-width:650px){main{padding:20px}.pair{grid-template-columns:1fr}}</style>',
        '<main><button onclick="window.print()">Print / Save as PDF</button><header><p>CHAAL · UNDERSTAND EVERY MOVE</p>',
        f"<h1>{escape(title)}</h1><p>{escape(report['geometry']['sport'].title())} · Frames {start}–{end} · {start / meta['fps']:.3f}–{end / meta['fps']:.3f} s · {meta['fps']:g} fps</p></header>",
        '<p class="notice">Experimental visible-player estimates. Track IDs identify shot-scoped tracklets. Coverage and geometric consistency do not establish independent accuracy or a complete team.</p>',
        f"<p>Filters: team {escape(team or 'both')}; tracks {escape(', '.join(map(str, players)) or 'all')}. Team comparison retains all accepted observations. Heatmaps and track summaries use the selected filters.</p>",
        "<h2>Data coverage and quality</h2><table><tr><th>Evidence</th><th>Observed value</th></tr>",
        f"<tr><td>Source frames</td><td>{report['frame_count']}</td></tr><tr><td>Accepted mapped / detected player observations</td><td>{accepted} / {observed}</td></tr>",
        f"<tr><td>Frames passing independent projection gate</td><td>{calibrated} / {report['frame_count']}</td></tr><tr><td>Unknown team or role observations</td><td>{unknown}</td></tr><tr><td>Human-corrected observations</td><td>{corrected}</td></tr></table>",
        "<h2>Team comparison · visible subsets</h2><table><tr><th>Team</th><th>Usable frames</th><th>Width (m)</th><th>Depth (m)</th><th>Hull (m²)</th><th>RMS radius (m)</th></tr>",
    ]
    for identity in ("TEAM_1", "TEAM_2"):
        s = report["teams"].get(identity)
        name = details.get("team_a" if identity == "TEAM_1" else "team_b", identity)
        values = [
            f"{s['means'][m]:.2f}" if s else "Unavailable"
            for m in (
                "width_metres",
                "depth_metres",
                "convex_hull_area_square_metres",
                "rms_radius_metres",
            )
        ]
        html.append(
            f"<tr><td>{escape(name)}</td><td>{s['available_frames'] if s else 0}</td>"
            + "".join(f"<td>{v}</td>" for v in values)
            + "</tr>"
        )
    html.extend(
        [
            "</table><h2>Average positions and observed movement</h2>",
            svg_positions(report["tracks"], report["geometry"]),
            "<p>Paths stop at missing source frames. Tracklets remain separate across cuts, team changes and shots; circles are mean accepted positions.</p>",
            '<h2>Team and individual occupancy</h2><div class="pair">',
        ]
    )
    for identity in ("TEAM_1", "TEAM_2"):
        points = [
            p for t in report["tracks"] if t["team"] == identity for p in t["points"]
        ]
        heat, count = heat_image(points, report["geometry"])
        html.append(
            f'<figure><img src="{image_url(heat)}" alt="{identity} normalized observation density"><figcaption>{identity}: {count / meta["fps"]:.2f} accepted player-seconds. Independently normalized; not possession.</figcaption></figure>'
        )
    html.append("</div>")
    # Bound printable detail to twelve tracklets; full numerical outputs remain in JSON.
    for track in report["tracks"][:12]:
        heat, count = heat_image(track["points"], report["geometry"])
        html.append(
            f'<details><summary>Track {track["track_id"]} · {escape(track["team"])} · shot {track["shot"]} / epoch {track["cut_epoch"]} · {count / meta["fps"]:.2f} s</summary><img src="{image_url(heat)}" alt="Individual observation density"></details>'
        )
    html.append(
        f'<h2>Observed shape · frame {middle}</h2><img src="{image_url(pitch_image(bundle))}" alt="Visible-player shape diagram">'
    )
    capture = cv2.VideoCapture(str(match["video"]))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, middle)
        ok, source = capture.read()
        if ok:
            # Markers retain native pixels. Geometry continues to use the shared gate.
            annotated = video_overlay(source, bundle)
            html.append(
                f'<h2>Source-linked annotated frame · {middle}</h2><img src="{image_url(annotated)}" alt="Source frame with conditional tactical overlays">'
            )
        else:
            html.append(
                "<p>Source-frame image unavailable; numerical evidence remains available.</p>"
            )
    finally:
        capture.release()
    history = repo.library.manual_review.history(key)
    report["quality"] = {
        "observed_players": observed,
        "accepted_players": accepted,
        "validated_projection_frames": calibrated,
        "unknown_classifications": unknown,
        "human_corrected_observations": corrected,
    }
    report["manual_review_history"] = history
    html.extend(
        [
            "<h2>Methodology and limitations</h2><p>Centroids are arithmetic means; width and depth are transverse and longitudinal ranges; convex hulls enclose accepted visible outfield contacts. RMS radius measures spread about the centroid. Occupancy sums accepted observation time in a 42 × 28 grid; each image uses its own maximum. Coordinates use configured sport dimensions and a centre-origin convention. Source foot contacts can be box proxies. Formations and tactical lines are experimental spatial candidates.</p>",
            "<p>Unvalidated calibration, missing players, team errors and fragmented identities limit interpretation. Futsal model outputs remain experimental pending indoor footage. Speed, distance, possession, passing and coaching conclusions are unavailable. Human corrections are attributed observations; they do not automatically validate calibration.</p>",
            "<h2>Provenance</h2><pre>"
            + escape(
                json.dumps(
                    {
                        "analysis_id": key,
                        "source_frames": [start, end],
                        "geometry": {
                            k: v for k, v in report["geometry"].items() if k != "layout"
                        },
                        "manual_review_events": len(history),
                        "identity": "original cached tracklets; no cross-shot merging",
                    },
                    indent=2,
                )
            )
            + "</pre></main></html>",
        ]
    )
    return "".join(html).replace(
        "</main></html>",
        '<script>addEventListener("beforeprint",()=>{document.querySelectorAll("details").forEach(d=>d.open=true)});</script></main></html>',
    ), report
