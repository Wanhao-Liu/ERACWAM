#!/usr/bin/env python3
"""Build episode_metadata.json from raw episode-level annotations.

Reads /data/raw/episode_level_annotations/ercp_ep{N:03d}.json (N=1..300)
and outputs /data/ercp_300ep_rpm_v1/meta/episode_metadata.json

Key mapping: episode_index (0-based) = raw_episode_id - 1
"""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS_DIR = REPO_ROOT / "data" / "raw" / "episode_level_annotations"
OUTPUT_PATH = REPO_ROOT / "data" / "ercp_300ep_rpm_v1" / "meta" / "episode_metadata.json"


def main():
    metadata = {}
    annotation_files = sorted(ANNOTATIONS_DIR.glob("ercp_ep*.json"))
    if not annotation_files:
        raise FileNotFoundError(f"No annotation files found in {ANNOTATIONS_DIR}")

    for ann_path in annotation_files:
        with open(ann_path) as f:
            ann = json.load(f)

        raw_id = ann["raw_episode_id"]
        episode_index = raw_id - 1  # 0-based

        manual = ann["manual_annotation"]
        metadata[str(episode_index)] = {
            "outcome": manual["outcome"],
            "stability": manual["S_stability"],
            "efficiency": manual["E_efficiency"],
        }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Written {len(metadata)} entries to {OUTPUT_PATH}")

    # Stats
    outcomes = [m["outcome"] for m in metadata.values()]
    print(f"  success: {outcomes.count('success')}, partial: {outcomes.count('partial_success')}, failure: {outcomes.count('failure')}")


if __name__ == "__main__":
    main()
