"""Optional traffic-video example: extract frames from your own recording."""
import argparse
from pathlib import Path

from convert_video_images import PROJECT, extract_frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to a traffic video.")
    parser.add_argument("--output", type=Path, default=PROJECT / "video_frames_cars")
    parser.add_argument("--fps", type=float, default=2)
    args = parser.parse_args()
    extract_frames(args.source, args.output, args.fps)
