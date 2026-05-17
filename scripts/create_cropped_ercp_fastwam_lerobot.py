from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import av
from PIL import Image


SOURCE_ROOT = Path("/mnt/afs/250010147/wanhao/FastWAM/data/ercp_300ep_fastwam_lerobot")
OUTPUT_ROOT = Path("/mnt/afs/250010147/wanhao/FastWAM/data/ercp_300ep_fastwam_lerobot_cropped")
CROP_CONFIG_PATH = Path(
    "/mnt/afs/250010147/wanhao/ERCP_StarVLA_Baseline/starVLA/examples/ERCP/dataset_tools/ercp_crop_config.json"
)

VIEW_TO_VIDEO_KEY = {
    "mother": "observation.images.mother",
    "child": "observation.images.child",
}


def load_crop_config(crop_config_path: Path) -> dict:
    with crop_config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("schema_version") != "ercp_crop_v1":
        raise ValueError(f"Unsupported crop config schema: {config.get('schema_version')!r}")
    return config


def scale_crop_box(view_cfg: dict, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
    orig_w, orig_h = view_cfg["original_size"]
    x1, y1, x2, y2 = view_cfg["crop_xyxy"]
    sx = frame_width / orig_w
    sy = frame_height / orig_h
    box = (round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy))
    bx1, by1, bx2, by2 = box
    if not (0 <= bx1 < bx2 <= frame_width and 0 <= by1 < by2 <= frame_height):
        raise ValueError(f"Invalid scaled crop box {box} for frame {(frame_width, frame_height)}")
    return box


def crop_resize_video(source_path: Path, output_path: Path, view_cfg: dict) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(source_path)) as source:
        input_stream = source.streams.video[0]
        width = input_stream.width
        height = input_stream.height
        rate = input_stream.average_rate or 30
        crop_box = scale_crop_box(view_cfg, frame_width=width, frame_height=height)

        with av.open(str(output_path), "w") as output:
            output_stream = output.add_stream("mpeg4", rate=rate)
            output_stream.width = width
            output_stream.height = height
            output_stream.pix_fmt = "yuv420p"

            frame_count = 0
            for frame in source.decode(video=0):
                image = frame.to_image().convert("RGB")
                cropped = image.crop(crop_box).resize((width, height), Image.Resampling.BILINEAR)
                output_frame = av.VideoFrame.from_image(cropped)
                for packet in output_stream.encode(output_frame):
                    output.mux(packet)
                frame_count += 1

            for packet in output_stream.encode():
                output.mux(packet)

    if frame_count == 0:
        raise RuntimeError(f"No frames decoded from {source_path}")
    return frame_count


def _copy_static_dataset_files(source_root: Path, output_root: Path) -> None:
    for directory_name in ("meta", "data"):
        source_dir = source_root / directory_name
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Missing source directory: {source_dir}")
        shutil.copytree(source_dir, output_root / directory_name)


def _iter_view_videos(source_root: Path, view: str) -> list[Path]:
    video_key = VIEW_TO_VIDEO_KEY[view]
    videos_root = source_root / "videos"
    paths = sorted(videos_root.glob(f"chunk-*/{video_key}/episode_*.mp4"))
    if not paths:
        raise FileNotFoundError(f"No videos found for {view} under {videos_root}")
    return paths


def create_cropped_dataset(
    source_root: Path = SOURCE_ROOT,
    output_root: Path = OUTPUT_ROOT,
    crop_config_path: Path = CROP_CONFIG_PATH,
) -> dict[str, int]:
    if output_root.exists():
        raise FileExistsError(f"Output directory already exists: {output_root}")

    temp_root = output_root.with_name(f"{output_root.name}.tmp")
    if temp_root.exists():
        raise FileExistsError(f"Temporary output directory already exists: {temp_root}")

    crop_config = load_crop_config(crop_config_path)
    _copy_static_dataset_files(source_root, temp_root)

    summary: dict[str, int] = {}
    for view, video_key in VIEW_TO_VIDEO_KEY.items():
        view_cfg = crop_config["views"][view]
        source_videos = _iter_view_videos(source_root, view)
        summary[view] = len(source_videos)
        for video_index, source_path in enumerate(source_videos, start=1):
            relative_path = source_path.relative_to(source_root)
            output_path = temp_root / relative_path
            frame_count = crop_resize_video(source_path, output_path, view_cfg)
            print(
                f"{view} {video_index}/{len(source_videos)}: {video_key}/{source_path.name} "
                f"frames={frame_count}",
                flush=True,
            )

    temp_root.rename(output_root)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a cropped copy of the ERCP FastWAM LeRobot dataset."
    )
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--crop-config", type=Path, default=CROP_CONFIG_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = create_cropped_dataset(
        source_root=args.source_root,
        output_root=args.output_root,
        crop_config_path=args.crop_config,
    )
    print(f"Created cropped dataset at {args.output_root}")
    print(f"Video counts: {summary}")


if __name__ == "__main__":
    main()
