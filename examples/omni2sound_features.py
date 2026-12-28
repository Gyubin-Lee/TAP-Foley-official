"""Save the CLIP and Synchformer features of a video with Omni2Sound's own online extractors."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Path to an .mp4 file")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    import numpy as np
    from stable_audio_tools.models.conditioners import PostProcessConditioner

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, dim, method in (("clip", 1024, "_process_mp4_paths"),
                              ("sync", 768, "_process_mp4_paths_sync")):
        extractor = PostProcessConditioner(dim, dim, online_extract_type=f"mm_{name}")
        features = getattr(extractor, method)([str(args.video)], args.device)[0]
        path = args.output_dir / f"{args.video.stem}.{name}.npy"
        np.save(path, features.float().cpu().numpy())
        print(path, tuple(features.shape))


if __name__ == "__main__":
    main()
