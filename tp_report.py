"""tp_report — directory-driven SW2 measurement + combined HTML report.

Walks a directory of captures, runs tp_measure on each (caching per-file
JSON sidecars), then renders a combined HTML report with tp_compare.

Usage:
    python tp_report.py /path/to/captures/ --output report.html

Per-capture JSON is written next to the source by default (or to
--outdir). The JSON name is `<capture_stem>_stage2.json`. Existing JSONs
are reused unless --force is set or they were written by an older
tp_measure. The sidecar PNGs the report embeds (sample overlay, fiducial
crops, frequency wedge, burst and radial-wedge crops) are written
alongside each JSON.
"""

from __future__ import annotations
import argparse
import glob
import json
import os
import sys
from typing import List


def _enumerate_captures(directory: str, patterns: List[str]) -> List[str]:
    found: List[str] = []
    for pat in patterns:
        found.extend(sorted(glob.glob(os.path.join(directory, pat))))
    seen = set()
    unique: List[str] = []
    for p in found:
        if p in seen or not os.path.isfile(p):
            continue
        seen.add(p)
        unique.append(p)
    return unique


def sidecar_suffixes() -> List[str]:
    """Filename suffixes (after the JSON stem) of the sidecar PNGs."""
    import tp_overview_crops
    crops = list(tp_overview_crops.output_suffixes().values())
    return (["_overlay.png", "_fiducials.png", "_wedge.png", "_wedge_diff.png"]
            + crops + [tp_overview_crops.difference_suffix(s) for s in crops])


def write_sidecars(capture_path: str, json_path: str,
                   frame_index: int) -> List[str]:
    """Write the per-capture sidecar PNGs the report embeds: the sample
    overlay, the fiducial crops, the frequency wedge and the burst and
    radial-wedge crops. Each is best-effort: a failure is logged and the
    rest are still written. Returns the paths written."""
    import cv2
    stem = os.path.splitext(json_path)[0]
    written: List[str] = []

    def save(suffix, image):
        cv2.imwrite(stem + suffix, image)
        written.append(stem + suffix)

    try:
        import tp_sample_overlay
        save("_overlay.png", tp_sample_overlay.annotate(capture_path, json_path, frame_index))
    except Exception as e:
        print(f"  WARNING: overlay PNG failed: {e}", file=sys.stderr)
    try:
        import tp_fiducial_crops
        save("_fiducials.png", tp_fiducial_crops.build(capture_path, json_path, frame_index))
    except Exception as e:
        print(f"  WARNING: fiducial-crops PNG failed: {e}", file=sys.stderr)
    try:
        import tp_wedge_crops
        wedge, diff = tp_wedge_crops.build_with_difference(capture_path, json_path, frame_index)
        save(tp_wedge_crops.WEDGE_SUFFIX, wedge)
        save(tp_wedge_crops.WEDGE_DIFFERENCE_SUFFIX, diff)
    except Exception as e:
        print(f"  WARNING: wedge-crops PNG failed: {e}", file=sys.stderr)
    try:
        import tp_overview_crops
        crops, diffs = tp_overview_crops.build_with_differences(
            capture_path, json_path, frame_index)
        for rid, suffix in tp_overview_crops.output_suffixes().items():
            save(suffix, crops[rid])
            save(tp_overview_crops.difference_suffix(suffix), diffs[rid])
    except Exception as e:
        print(f"  WARNING: overview-crops PNGs failed: {e}", file=sys.stderr)
    return written


def _ensure_json(capture_path: str, json_path: str, frame_index: int,
                 force: bool, with_overlays: bool) -> bool:
    """Run tp_measure if needed and write the sidecar PNGs. Returns True
    if a usable JSON exists at the end. An existing JSON is reused unless
    `force` is set or it was written by an older tp_measure; missing
    sidecars are written either way."""
    stem = os.path.splitext(json_path)[0]
    import tp_measure
    stale = False
    if os.path.exists(json_path) and not force:
        # A file written by an older tp_measure cannot be reported on.
        try:
            with open(json_path) as f:
                version = (json.load(f).get("_meta") or {}).get("schema_version")
        except (OSError, ValueError):
            version = None
        stale = version != tp_measure.SCHEMA_VERSION
        if stale:
            print(f"  {os.path.basename(json_path)} is from an older tp_measure: "
                  f"measuring again")
    if not os.path.exists(json_path) or force or stale:
        try:
            data = tp_measure.measure(capture_path, frame_index)
        except Exception as e:
            print(f"WARNING: tp_measure failed on {capture_path}: {e}",
                  file=sys.stderr)
            return False
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2, default=float)
        print(
            f"  wrote {json_path}: "
            f"registration={data['_meta']['registration']['quality_flag']}"
        )
    if with_overlays:
        # Sidecars are cheap: write any that are missing, and all of them
        # after a new measurement.
        missing = any(not os.path.exists(stem + suffix) for suffix in sidecar_suffixes())
        if force or stale or missing:
            write_sidecars(capture_path, json_path, frame_index)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("directory",
                   help="directory containing capture files")
    p.add_argument("--output", required=True,
                   help="combined HTML report path")
    p.add_argument("--pattern",
                   default="*.avi,*.mkv,*.mov,*.mp4",
                   help="comma-separated glob patterns (default: "
                        "*.avi,*.mkv,*.mov,*.mp4)")
    p.add_argument("--outdir", default=None,
                   help="where per-capture JSON sidecars are written "
                        "(default: same directory as the captures)")
    p.add_argument("--force", action="store_true",
                   help="re-run tp_measure even when a JSON already exists")
    p.add_argument("--frame-index", type=int, default=60,
                   help="frame index to sample (default 60)")
    p.add_argument("--no-overlays", action="store_true",
                   help="skip overlay/fiducial sidecar PNG generation")
    p.add_argument("--check-names", action="store_true",
                   help="list the capture file names that break the naming convention "
                        "or lack a composite or S-Video partner, here and in the report")
    args = p.parse_args()

    patterns = [s.strip() for s in args.pattern.split(",") if s.strip()]
    captures = _enumerate_captures(args.directory, patterns)
    if not captures:
        print(f"no captures found in {args.directory} (patterns: {patterns})",
              file=sys.stderr)
        sys.exit(2)

    outdir = args.outdir or args.directory
    os.makedirs(outdir, exist_ok=True)

    print(f"found {len(captures)} captures in {args.directory}")
    json_paths: List[str] = []
    for cap in captures:
        stem = os.path.splitext(os.path.basename(cap))[0]
        json_path = os.path.join(outdir, f"{stem}_stage2.json")
        print(f"processing {os.path.basename(cap)}")
        ok = _ensure_json(cap, json_path, args.frame_index,
                          args.force, not args.no_overlays)
        if ok:
            json_paths.append(json_path)

    if not json_paths:
        print("no usable JSONs produced; nothing to render", file=sys.stderr)
        sys.exit(3)

    import tp_compare
    captures_data = [tp_compare.load_capture(path) for path in json_paths]

    if args.check_names:
        for problem in tp_compare.check_capture_names(
                [os.path.splitext(os.path.basename(cap))[0] for cap in captures]):
            print(f"file name: {problem}")
    html = tp_compare.render_page(captures_data, check_names=args.check_names)
    with open(args.output, "w") as f:
        f.write(html)
    print(f"wrote {args.output} ({len(captures_data)} captures)")


if __name__ == "__main__":
    main()
