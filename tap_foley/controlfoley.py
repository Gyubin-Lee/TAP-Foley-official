"""ControlFoley adapter; text-only fields use the learned empty video, audio and timbre inputs."""
import math
import torch
from .projection import project


def load_cav_mae_checkpoint(cav_mae, path):
    """Load the CAV-MAE weights; the checkpoint keys carry a "module." prefix that the model keys lack."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    missing = cav_mae.load_state_dict(state, strict=False).missing_keys
    if missing:
        raise RuntimeError(f"{len(missing)} CAV-MAE weights are missing from {path}: {missing[:5]}")


def _check_solver(fm):
    if fm.inference_mode != "euler" or fm.min_sigma != 0:
        raise ValueError("TAP-Foley requires deterministic Euler with min_sigma=0")
    if not isinstance(fm.num_steps, int) or fm.num_steps <= 0:
        raise ValueError("fm.num_steps must be a positive integer")


def build_branches(net, clip, visual, sync, source, target):
    """Condition the four fields on encoded video features and source/target text features."""
    bs = len(target)
    return {
        "empty": net.get_empty_conditions(bs),
        "video_target": net.preprocess_conditions(
            clip, visual, sync, target,
            net.get_empty_audio_sequence(bs), net.get_empty_timbre_sequence(bs)),
        "source": net.get_empty_conditions(bs, negative_text_features=source),
        "target": net.get_empty_conditions(bs, negative_text_features=target),
    }


def forward(net, latent, time, branches, *, cfg=4.5, delta=0.3):
    """Four backbone forwards at the same latent/time, then TAP projection."""
    if not math.isfinite(cfg) or cfg < 1:
        raise ValueError("cfg must be finite and >= 1")
    time = torch.as_tensor(time, device=latent.device, dtype=latent.dtype).expand(len(latent))
    raw = {key: net.predict_flow(latent, time, branches[key])[0]
           for key in ("empty", "video_target", "source", "target")}
    # Same operation order as the upstream ode_wrapper; this affects final-bit rounding.
    guided = [(cfg * raw[key]) + (1 - cfg) * raw["empty"]
              for key in ("video_target", "source", "target")]
    return project(*guided, delta=delta, correction_roundtrip=True)


@torch.inference_mode()
def sample(net, noise, branches, *, fm, cfg=4.5, delta=0.3):
    """Integrate the TAP field with the upstream Euler solver, t=0 -> 1 in fm.num_steps steps."""
    _check_solver(fm)
    return fm.to_data(lambda time, latent: forward(net, latent, time, branches, cfg=cfg, delta=delta),
                      noise)


@torch.inference_mode()
def generate(clip_video, visual_video, sync_video, text, *, source_text, feature_utils, net, fm,
             rng, cfg_strength=4.5, delta=0.3, negative_text=None,
             clip_batch_size_multiplier=40, sync_batch_size_multiplier=40,
             image_input=False):
    if not text or source_text is None or len(source_text) != len(text):
        raise ValueError("source_text and target text must have equal nonzero batch lengths")
    if any(not isinstance(s, str) or not s.strip() for s in [*text, *source_text]):
        raise ValueError("Source and target prompts must be nonempty strings")
    if negative_text is not None and any(negative_text):
        raise ValueError("TAP-Foley uses source_text; negative_text must be empty")
    videos = (clip_video, visual_video, sync_video)
    if image_input or any(video is None for video in videos):
        raise ValueError("TAP-Foley requires all three video streams (not image-only input)")
    bs = len(text)
    if any(len(video) != bs for video in videos):
        raise ValueError("Each video stream must have one row per target prompt")
    _check_solver(fm)
    device, dtype = feature_utils.device, feature_utils.dtype
    clip = feature_utils.encode_video_with_clip(
        clip_video.to(device, dtype), batch_size=bs * clip_batch_size_multiplier)
    # CAV-MAE encodes one video at a time: [1, frames, patches, channels], averaged over patches.
    visual = torch.cat([feature_utils.encode_video_with_cav_mae(video)
                        for video in visual_video.to(device, dtype)]).mean(dim=2).to(device, dtype)
    sync = feature_utils.encode_video_with_sync(
        sync_video.to(device, dtype), batch_size=bs * sync_batch_size_multiplier)
    target = feature_utils.encode_text(text).to(device, dtype)
    source = feature_utils.encode_text(source_text).to(device, dtype)
    branches = build_branches(net, clip, visual, sync, source, target)
    noise = torch.randn(bs, net.latent_seq_len, net.latent_dim,
                        generator=rng, device=device, dtype=dtype)
    latent = sample(net, noise, branches, fm=fm, cfg=cfg_strength, delta=delta)
    return feature_utils.vocode(feature_utils.decode(net.unnormalize(latent)))
