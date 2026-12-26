"""tp_report — directory-driven SW2 measurement + combined HTML report.

Walks a directory of captures, runs tp_measure on each (caching per-file
JSON sidecars), then renders a combined HTML report with tp_compare.

Usage:
    python tp_report.py /path/to/captures/ --output report.html

Per-capture JSON is written next to the source by default (or to
--outdir). The JSON name is `<key>_stage2.json`, where the key is the
recording for a file named by the naming standard (see capture_names) and
the file name without its extension otherwise. Existing JSONs are reused
unless --force is set or they were written by an older tp_measure. The
sidecar PNGs the report embeds (sample overlay, fiducial crops, frequency
wedge, burst and radial-wedge crops) are written alongside each JSON as
`<key>_<kind>.png`.

--spread measures some of the captures at more frames as well, in
OUTDIR/frames/, so that the report can say how far a figure moves within
one capture. --data writes the at-a-glance table and the comparisons as
glance.json and comparisons.json in OUTDIR.
"""

from __future__ import annotations
import argparse
import fnmatch
import glob
import json
import os
import subprocess
import sys
from typing import List

import capture_names

SPREAD_FRAMES = 6           # frames measured beside the report's own, for --spread


def _enumerate_captures(directory: str, patterns: List[str],
                        exclude: List[str] = ()) -> List[str]:
    found: List[str] = []
    for pat in patterns:
        found.extend(sorted(glob.glob(os.path.join(directory, pat))))
    seen = set()
    unique: List[str] = []
    for p in found:
        if p in seen or not os.path.isfile(p):
            continue
        if any(fnmatch.fnmatch(os.path.basename(p), pat) for pat in exclude):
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
    import tp_compare
    written: List[str] = []

    def save(suffix, image):
        path = tp_compare.sidecar_path(json_path, suffix)
        cv2.imwrite(path, image)
        written.append(path)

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
    import tp_compare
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
        missing = any(not tp_compare.find_sidecar(json_path, suffix)
                      for suffix in sidecar_suffixes())
        if force or stale or missing:
            write_sidecars(capture_path, json_path, frame_index)
    return True


def _frame_count(capture_path: str) -> int:
    return int(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=nb_frames", "-of", "csv=p=0", capture_path], text=True).strip().strip(","))


def measure_spread(captures: List[str], directory: str, frame_index: int) -> None:
    """Measure each capture at SPREAD_FRAMES frames spread evenly over its
    length, as directory/<recording>_f<frame>.json. A capture that has
    that many already, at whichever frames, is not measured again."""
    import tp_compare
    import tp_measure
    os.makedirs(directory, exist_ok=True)
    for cap in captures:
        key = capture_names.recording(os.path.splitext(os.path.basename(cap))[0])
        there = glob.glob(os.path.join(directory, f"{glob.escape(key)}_f[0-9]*.json"))
        if len(there) >= SPREAD_FRAMES:
            for path in there:
                tp_compare.load_capture(path)       # raises for an older layout
            continue
        first, last = 15, _frame_count(cap) - 10    # several frames are read from each
        for k in range(SPREAD_FRAMES):
            frame = round(first + k * (last - first) / (SPREAD_FRAMES - 1))
            path = os.path.join(directory, f"{key}_f{frame:03d}.json")
            if frame == frame_index or os.path.exists(path):
                continue
            print(f"  {key} at frame {frame}")
            with open(path, "w") as f:
                json.dump(tp_measure.measure(cap, frame), f, indent=2, default=float)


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
    p.add_argument("--exclude", default="",
                   help="comma-separated glob patterns of file names to leave out")
    p.add_argument("--spread", default="", metavar="PATTERNS",
                   help="comma-separated glob patterns of file names to measure at "
                        f"{SPREAD_FRAMES} more frames as well, for how far each figure "
                        "moves within one capture")
    p.add_argument("--data", action="store_true",
                   help="also write glance.json and comparisons.json in the outdir")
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

    listed = lambda text: [s.strip() for s in text.split(",") if s.strip()]
    patterns = listed(args.pattern)
    outdir = args.outdir or args.directory
    capture_names.check_output(p, outdir, "--outdir")
    capture_names.check_output(p, os.path.dirname(os.path.abspath(args.output)), "--output")
    captures = _enumerate_captures(args.directory, patterns, listed(args.exclude))
    if not captures:
        print(f"no captures found in {args.directory} (patterns: {patterns})",
              file=sys.stderr)
        sys.exit(2)

    os.makedirs(outdir, exist_ok=True)
    keys = [capture_names.recording(os.path.splitext(os.path.basename(cap))[0])
            for cap in captures]
    if len(set(keys)) < len(keys):
        print("two of the files are of one recording: "
              + ", ".join(sorted({k for k in keys if keys.count(k) > 1})), file=sys.stderr)
        sys.exit(2)

    print(f"found {len(captures)} captures in {args.directory}")
    json_paths: List[str] = []
    for cap, key in zip(captures, keys):
        json_path = os.path.join(outdir, f"{key}_stage2.json")
        print(f"processing {os.path.basename(cap)}")
        ok = _ensure_json(cap, json_path, args.frame_index,
                          args.force, not args.no_overlays)
        if ok:
            json_paths.append(json_path)

    if not json_paths:
        print("no usable JSONs produced; nothing to render", file=sys.stderr)
        sys.exit(3)

    import tp_compare
    import tp_pairs
    captures_data = [tp_compare.load_capture(path) for path in json_paths]
    frames_dir = os.path.join(outdir, "frames")
    if args.spread:
        measure_spread([cap for cap in captures
                        if any(fnmatch.fnmatch(os.path.basename(cap), pat)
                               for pat in listed(args.spread))], frames_dir, args.frame_index)
    frames = tp_pairs.load_frames(frames_dir, captures_data)

    if args.check_names:
        for problem in tp_compare.check_capture_names(
                [os.path.splitext(os.path.basename(cap))[0] for cap in captures]):
            print(f"file name: {problem}")
    if args.data:
        for path in tp_pairs.write_data(outdir, captures_data, frames):
            print(f"wrote {path}")
    html = tp_compare.render_page(captures_data, check_names=args.check_names, frames=frames)
    with open(args.output, "w") as f:
        f.write(html)
    print(f"wrote {args.output} ({len(captures_data)} captures)")


if __name__ == "__main__":
    main()
