"""Offline diagnostics only. Never export raw marker tracks into the application."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse(raw):
    lines = raw.decode("utf-8-sig").splitlines()
    rate, _, count, _, units, *_ = lines[2].split()
    if units != "mm" or float(rate) != 100:
        raise ValueError("Unexpected TRC scale or rate")
    header = lines[3].split("\t")
    columns = [header.index(side + joint) for side in "LR"
               for joint in ("SHO", "ELB", "WRA", "WRB", "ASI")]
    rows = []
    for line in lines[5:]:
        if not line.strip():
            continue
        values = line.split("\t")
        frame, seconds = int(values[0]), float(values[1])
        if not math.isfinite(seconds) or (rows and (seconds <= rows[-1][1] or frame <= rows[-1][0])):
            raise ValueError("Non-monotonic TRC")
        points = []
        for col in columns:
            xyz = [float(v or 'nan') for v in values[col:col+3]]
            points.append(xyz if len(xyz) == 3 and all(map(math.isfinite, xyz)) and any(xyz) else None)
        rows.append([frame, seconds, points])
    if len(rows) != int(count):
        raise ValueError("Frame count mismatch")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument('--review',type=Path,help='Local HTML containing derived traces')
    args = parser.parse_args()
    traces = []
    results = []
    with zipfile.ZipFile(args.archive) as source:
        for entry in sorted(source.namelist()):
            if not re.fullmatch(r"s03_aligned/\d+/mocap/curls(?:-\d+)?_markers.trc", entry):
                continue
            raw = source.read(entry)
            rows = parse(raw)
            run = subprocess.run(["node", "scripts/replay_curl_track.mjs"] + (["--review"] if args.review else []), cwd=ROOT,
                                 input=json.dumps(rows, allow_nan=False), text=True, encoding="utf8",
                                 stdout=subprocess.PIPE, check=True)
            stats = json.loads(run.stdout)
            if args.review:
                traces.append({side:stats["views"][side].pop("trace") for side in ("left","right")})
            results.append(dict(entry=entry, sha256=hashlib.sha256(raw).hexdigest(),
                                participant=entry.split('/')[1], samples=len(rows), **stats))
            print(entry, [(k, v["count"], v["passed"], v["untracked"]) for k, v in stats["views"].items()])
    if not results:
        raise ValueError("No curl trials found")
    report = dict(source="Kuopio Full-Body Dataset, aligned optical markers, asynchronous curls",
                  labels=None, participants=len({r["participant"] for r in results}),
                  code={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in [
                      "frontend/src/features/motion/action-analysis.mjs",
                      "frontend/src/features/motion/catalog.mjs",
                      "frontend/src/features/motion/bicep-curl.json",
                      "scripts/curl-diagnostics.mjs", "scripts/replay_curl_track.mjs", "scripts/replay_kuopio_curls.py"]},
                  trials=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.review:
        tpl = (ROOT / "scripts/curl-review.html").read_text(encoding="utf8")
        data = json.dumps([results,traces],separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
        args.review.parent.mkdir(parents=True,exist_ok=True)
        args.review.write_text(tpl.replace('/*DATA*/',data),encoding='utf8')
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
