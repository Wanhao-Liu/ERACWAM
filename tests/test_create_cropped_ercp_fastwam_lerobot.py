import json
import pathlib
import sys

import av
from PIL import Image


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from scripts.create_cropped_ercp_fastwam_lerobot import (  # noqa: E402
    create_cropped_dataset,
    scale_crop_box,
)


def _write_video(path: pathlib.Path, size: tuple[int, int], num_frames: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"

        for frame_idx in range(num_frames):
            image = Image.new("RGB", size, (frame_idx * 30, 40, 80))
            frame = av.VideoFrame.from_image(image)
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)


def _video_info(path: pathlib.Path) -> tuple[int, int, int]:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frame_count = sum(1 for _ in container.decode(video=0))
        return stream.width, stream.height, frame_count


def test_scale_crop_box_scales_original_config_to_stored_video_size():
    view_cfg = {
        "original_size": [1920, 1080],
        "crop_xyxy": [667, 113, 1834, 958],
    }

    assert scale_crop_box(view_cfg, frame_width=480, frame_height=270) == (167, 28, 458, 240)


def test_create_cropped_dataset_copies_metadata_and_writes_resized_videos(tmp_path):
    source_root = tmp_path / "source"
    output_root = tmp_path / "output"
    crop_config = tmp_path / "crop.json"

    (source_root / "meta").mkdir(parents=True)
    (source_root / "data/chunk-000").mkdir(parents=True)
    (source_root / "meta/info.json").write_text('{"fps": 30}\n')
    (source_root / "data/chunk-000/episode_000000.parquet").write_text("placeholder\n")
    crop_config.write_text(
        json.dumps(
            {
                "schema_version": "ercp_crop_v1",
                "views": {
                    "mother": {
                        "original_size": [8, 4],
                        "crop_xyxy": [2, 1, 7, 4],
                    },
                    "child": {
                        "original_size": [8, 4],
                        "crop_xyxy": [1, 0, 6, 3],
                    },
                },
            }
        )
        + "\n"
    )

    _write_video(
        source_root / "videos/chunk-000/observation.images.mother/episode_000000.mp4",
        size=(8, 4),
        num_frames=3,
    )
    _write_video(
        source_root / "videos/chunk-000/observation.images.child/episode_000000.mp4",
        size=(8, 4),
        num_frames=3,
    )

    summary = create_cropped_dataset(
        source_root=source_root,
        output_root=output_root,
        crop_config_path=crop_config,
    )

    assert summary == {"mother": 1, "child": 1}
    assert (output_root / "meta/info.json").read_text() == '{"fps": 30}\n'
    assert (output_root / "data/chunk-000/episode_000000.parquet").read_text() == "placeholder\n"
    assert _video_info(
        output_root / "videos/chunk-000/observation.images.mother/episode_000000.mp4"
    ) == (8, 4, 3)
    assert _video_info(
        output_root / "videos/chunk-000/observation.images.child/episode_000000.mp4"
    ) == (8, 4, 3)
