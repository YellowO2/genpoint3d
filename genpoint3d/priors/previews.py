import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SHOWN = (0, 20, 40, 59)
THUMB, LABEL_H = 256, 22


def clip_folder(out, name):
    return out / name if (out / name).exists() else out / "rejected" / name


def frame_paths(folder):
    return sorted((folder / ("frames" if (folder / "film.done").exists() else "frames_clean")).glob("[0-9][0-9][0-9].png"))


def label(out, name):
    folder = clip_folder(out, name)
    stage = json.loads((folder / "manifest.json").read_text())["stage"]
    skipped = out / "skipped" / f"{name}.json"
    verdict = "REJECTED: " + "; ".join(json.loads(skipped.read_text())["reasons"]) if skipped.exists() else "passed"
    return f"{name}  {stage['room']}  sky {stage['sky']}  check {verdict}"


def sheet(out, names, path):
    rows = []
    for name in names:
        frames = frame_paths(clip_folder(out, name))
        row = Image.new("RGB", (THUMB * len(SHOWN), THUMB + LABEL_H), "white")
        for k, t in enumerate(SHOWN):
            if t < len(frames):
                row.paste(Image.open(frames[t]).convert("RGB").resize((THUMB, THUMB)), (k * THUMB, LABEL_H))
        ImageDraw.Draw(row).text((4, 4), label(out, name), fill="black")
        rows.append(row)
    whole = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
    for k, row in enumerate(rows):
        whole.paste(row, (0, k * row.height))
    whole.save(path, quality=90)


def video(out, name, path, fps):
    frames = [cv2.imread(str(p)) for p in frame_paths(clip_folder(out, name))]
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--videos", nargs="*", default=[])
    p.add_argument("--to", required=True)
    p.add_argument("--fps", type=float, default=7.5)
    args = p.parse_args()
    out, to = Path(args.out), Path(args.to)
    to.mkdir(parents=True, exist_ok=True)
    names = [n for n in args.clips if clip_folder(out, n).exists()]
    sheet(out, names, to / "sheet.jpg")
    for name in args.videos:
        video(out, name, to / f"{name}.mp4", args.fps)
    print(f"sheet of {len(names)} clips and {len(args.videos)} videos in {to}")


if __name__ == "__main__":
    main()
