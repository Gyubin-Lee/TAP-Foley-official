# TAP-Foley

Target-Anchored Projection for counterfactual video Foley generation.
Given a silent video, a source sound caption and a conflicting target caption,
TAP-Foley corrects the guided video–target field at every sampling step.

[Demo](https://gyubin-lee.github.io/demo/tap-foley/) ·
[Benchmark](data/README.md) ·
[Curation prompts](data/curation_prompts/README.md)

## Method

At every sampling step, TAP-Foley calls the frozen backbone `f` four times at the
same latent and time. `V`, `S` and `T` are the video, the source prompt and the
target prompt. `∅` is the null condition, and `w` is the guidance (CFG) scale.

```text
V_c    = f_∅∅ + w * (f_c - f_∅∅)      for c in {VT, ∅S, ∅T}
d_ST   = V_∅S - V_∅T
λ̃_ST   = <V_VT - V_∅T, d_ST> / ||d_ST||²
γ_ST   = max(λ̃_ST + δ, 0)
V_TAP  = V_VT - γ_ST * d_ST
```

`λ̃_ST` is the signed coordinate of `V_VT` along the source–target axis `d_ST`,
measured from the target-only anchor `V_∅T`. The update is the Euclidean
projection of `V_VT` onto the half-space

```text
H_T^δ = {u : <u - V_∅T, d_ST> <= -δ * ||d_ST||²}
```

The corrected coordinate is `min(λ̃_ST, -δ)`. If `V_VT` already lies in this
half-space, the update leaves it unchanged.

The margin is **δ = 0.3 for every backbone and every sampling step**. The code
calls it `delta`. With `delta=0`, the update is the exact projection onto the
half-space through the anchor. A larger δ replaces the source sound more strongly
at a cost in temporal alignment.

Dot products cover all non-batch dimensions independently for each sample.
A zero source–target direction leaves the field unchanged.

| Backend | Sampling | Steps | CFG scale `w` | Precision |
|---|---|---:|---:|---|
| MMAudio large 44k v2 | Deterministic Euler, 0 → 1 | 25 | 4.5 | BF16; FP32 projection |
| Omni2Sound | Deterministic v-ODE rotation, 1 → 0 | 100 | 2.5 | FP32 |
| ControlFoley large 44k | Deterministic Euler, 0 → 1 | 25 | 4.5 | FP32 |

The paper evaluates TAP-Foley on these three backbones. ControlFoley is a VT2A model
designed for conflicts between video and text. TAP-Foley applies the same rule to it
without change.

MMAudio uses learned null video embeddings for text-only branches. Omni2Sound
omits CLIP tokens in text-only branches, zeroes Synchformer features, and retains
duration conditioning. Its unconditional branch matches joint CFG dropout.
ControlFoley uses its learned empty video inputs for text-only branches, and its
learned empty reference-audio and timbre inputs for all four branches.

## Install and patch

Use each backbone's own environment, dependencies and pretrained weights:
[MMAudio](https://github.com/hkchengrex/MMAudio),
[Omni2Sound](https://github.com/omni2sound/Omni2Sound) and
[ControlFoley](https://github.com/xiaomi-research/controlfoley).
Install this adapter into **each** environment, without replacing its PyTorch:

```bash
git clone https://github.com/Gyubin-Lee/TAP-Foley-official.git
cd TAP-Foley-official
pip install -e . --no-deps
```

### Notes on the upstream environments

The upstream installation commands need these changes at the pinned commits. Create a
separate Python 3.10 environment for each backbone.

**MMAudio.** `pip install -e .` can upgrade PyTorch and leave an incompatible torchaudio.
Pin the three packages in the same command:

```bash
pip install -e . torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --extra-index-url https://download.pytorch.org/whl/cu118
```

**Omni2Sound.** `av==11.0.0` has no Python 3.10 wheel on PyPI, and
`descript-audiotools==0.7.4` is available only from its GitHub tag. Install `av` with
conda before any pip package:

```bash
conda create -n omni2sound -c conda-forge python=3.10 av=11.0.0 ffmpeg
conda activate omni2sound
pip install torch==2.1.0 torchaudio==2.1.0 torchvision==0.16.0 \
  --index-url https://download.pytorch.org/whl/cu121
sed 's#^descript-audiotools==0.7.4#descript-audiotools @ git+https://github.com/descriptinc/audiotools@0.7.4#' \
  requirements.txt > requirements-fixed.txt
pip install -r requirements-fixed.txt
```

The [Omni2Sound weights](https://huggingface.co/Dalision/Omni2Sound) are gated
(license: CC BY-NC 4.0). Before you download them, log in to Hugging Face, accept the
conditions on the model page, and run `huggingface-cli login`.

**ControlFoley.** The CUDA builds of PyTorch are not on PyPI, and `requirements.txt` omits
`num2words`:

```bash
pip install -r requirements.txt num2words \
  --extra-index-url https://download.pytorch.org/whl/cu121
```

The first run also downloads `facebook/musicgen-style` and other encoders from Hugging Face.

### Patches

The patches target these exact upstream revisions:

| Backend | Commit |
|---|---|
| MMAudio | `974010a026c731054592d8f777218bd9d85a6c24` |
| Omni2Sound | `0222190690731627f5e98f6e47c43b3535879fcc` |
| ControlFoley | `a096b25b5b0625c0de1a04274f3392cb058df92c` |

For fresh backbone checkouts:

```bash
git clone https://github.com/hkchengrex/MMAudio.git ../MMAudio
git -C ../MMAudio checkout 974010a026c731054592d8f777218bd9d85a6c24
python -m tap_foley.apply_patch mmaudio ../MMAudio --check
python -m tap_foley.apply_patch mmaudio ../MMAudio

git clone https://github.com/omni2sound/Omni2Sound.git ../Omni2Sound
git -C ../Omni2Sound checkout 0222190690731627f5e98f6e47c43b3535879fcc
python -m tap_foley.apply_patch omni2sound ../Omni2Sound --check
python -m tap_foley.apply_patch omni2sound ../Omni2Sound

git clone https://github.com/xiaomi-research/controlfoley.git ../controlfoley
git -C ../controlfoley checkout a096b25b5b0625c0de1a04274f3392cb058df92c
python -m tap_foley.apply_patch controlfoley ../controlfoley --check
python -m tap_foley.apply_patch controlfoley ../controlfoley
```

The installer detects an already-applied patch. To remove a patch, reverse it from
the TAP-Foley checkout:

```bash
git -C ../MMAudio apply --reverse "$PWD/patches/mmaudio.patch"
git -C ../Omni2Sound apply --reverse "$PWD/patches/omni2sound.patch"
git -C ../controlfoley apply --reverse "$PWD/patches/controlfoley.patch"
```

Existing upstream inference stays the default; select `sampling_method="tap-foley"`
to enable TAP. Patches do not change weights, architecture, state-dict keys or
training behavior.

## MMAudio

After completing MMAudio's upstream setup, run from its checkout:

```bash
python demo.py --video /path/to/video.mp4 \
  --prompt 'dog barking' --source_prompt 'hammering nails' \
  --sampling_method tap-foley --tap_delta 0.3 \
  --num_steps 25 --cfg_strength 4.5 --duration 8 --seed 42
```

The patched `mmaudio.eval_utils.generate` also accepts
`sampling_method="tap-foley", source_text=[source_caption], tap_delta=0.3`;
its existing `text` argument contains the target caption. Supply one source per
target in a batch. Leave `negative_text` empty and use both video streams.

## Omni2Sound

The patched `pyscripts.generate_v2a_cond.generate_diffusion_cond` accepts:

```python
audio = generate_diffusion_cond(
    model,
    sampling_method="tap-foley",
    source_prompt="hammering nails",
    conditioning=[{
        "task": "VTA",
        "clip_feature": "/path/to/video.clip.npy",
        "sync_feature": "/path/to/video.sync.npy",
        "text_prompt": "dog barking",
        "seconds_start": 0.0,
        "seconds_total": 10.0,
    }],
    steps=100, cfg_scale=2.5, tap_delta=0.3,
    sample_size=model_config["sample_size"], seed=42, device="cuda",
)
```

Set steps and CFG explicitly: the upstream function retains its original native
sampling defaults. Omit native SDE sampler kwargs and negative conditioning.
`return_latents=True` skips decoding. Precomputed conditioner outputs are accepted
through `conditioning_tensors` and `source_text_condition`.

A complete single-example runner is provided. Run both commands from the Omni2Sound
checkout. The first command saves the CLIP and Synchformer features of an `.mp4` file with
Omni2Sound's own online extractors, as `video.clip.npy` and `video.sync.npy`:

```bash
PYTHONPATH="$PWD" python ../TAP-Foley-official/examples/omni2sound_features.py \
  --video /path/to/video.mp4 --output-dir /path/to

PYTHONPATH="$PWD" python ../TAP-Foley-official/examples/omni2sound.py \
  --model-config weights/omni2sound/vt2a-24-v55vt35-oa15-mq-td15/model_config.json \
  --checkpoint weights/omni2sound/vt2a-24-v55vt35-oa15-mq-td15/checkpoints/model.ckpt \
  --clip-feature /path/to/video.clip.npy --sync-feature /path/to/video.sync.npy \
  --source 'hammering nails' --target 'dog barking' --output output/tap.wav
```

This runner uses a single device. Loading the 18 GiB checkpoint needs about 24 GiB of
host RAM. For an existing sharded deployment, `tap_foley.omni2sound.sample` accepts a model
callable and four precomputed branch dictionaries. Device placement remains the
caller's responsibility. No checkpoint download is bundled.

## ControlFoley

After completing ControlFoley's upstream setup, run from its checkout:

```bash
python demo.py --video /path/to/video.mp4 \
  --prompt 'dog barking' --source_prompt 'hammering nails' \
  --sampling_method tap-foley --tap_delta 0.3 \
  --num_steps 25 --cfg_strength 4.5 --duration 8 --seed 42
```

`--video`, `--prompt` and `--source_prompt` are required. TAP-Foley does not accept
`--audio` (reference audio), `--negative_prompt` or `--mask_away_clip`. With
`--sampling_method tap-foley`, `demo.py` releases the reference-audio encoders (CLAP and
MusicGen), which TAP-Foley does not use. The default sampling method keeps them and runs
out of memory on a 24 GB GPU.

The patched `controlfoley.inference_utils.generate` accepts:

```python
audio = generate(
    clip_frames, visual_frames, sync_frames,
    None, None, 0.0,  # no reference audio, no timbre audio, timbre duration
    ["dog barking"],
    sampling_method="tap-foley", source_text=["hammering nails"], tap_delta=0.3,
    feature_utils=feature_utils, net=net, fm=fm, rng=rng, cfg_strength=4.5,
)
```

Supply one source and one row of each video stream per target in a batch. Leave
`negative_text` empty. The number of steps comes from `fm`, which must use Euler
mode with `min_sigma=0`.

The keys in the CAV-MAE checkpoint `cav_mae_st.pth` carry a `module.` prefix; with
`--sampling_method tap-foley`, `demo.py` removes this prefix and loads the weights.
If you call `generate` from your own script, load them first:

```python
from tap_foley.controlfoley import load_cav_mae_checkpoint

load_cav_mae_checkpoint(feature_utils.cav_mae, "model_weights/ext_weights/cav_mae_st.pth")
```

## Forward and sampler integration

`tap_foley.mmaudio.forward(net, latent, time, branches)`,
`tap_foley.omni2sound.forward(model_fn, latent, time, branches)` and
`tap_foley.controlfoley.forward(net, latent, time, branches)` return the TAP field
at one latent/time. `branches` contains `empty`, `video_target`, `source`, and
`target`; build these with the backend's conditioning contract above.
The corresponding `sample` functions integrate this field over the whole trajectory.
Each `forward`, `sample` and `generate` function accepts `delta` (default 0.3), which
must be finite and nonnegative.
Calling ordinary backbone `forward` directly remains unchanged.

## Benchmark and curation prompts

[`data/`](data/README.md) contains the VGGSound-Counterfactual benchmark:

- [`vggsound-counterfactual.csv`](data/vggsound-counterfactual.csv) and
  [`vggsound-counterfactual.jsonl`](data/vggsound-counterfactual.jsonl): 1,189 video
  identifiers with one source caption and ten target captions each (11,890 triplets).
  Both files hold the same triplets.
- [`curation_prompts/`](data/curation_prompts/README.md): the MLLM prompts, the response
  schemas, the worked examples and the caption vocabulary.

```python
import csv

with open("data/vggsound-counterfactual.csv", newline="") as file:
    for row in csv.DictReader(file):
        targets = [row[f"target_caption_{i:02d}"] for i in range(1, 11)]
        print(row["Video ID"], row["category"], targets)
```

The original videos are not included. Obtain them separately, as described in
[`data/README.md`](data/README.md).

## Validation

```bash
python -m unittest discover -s tests -v
# Optional: verify patch applicability and dispatch on your upstream checkouts.
TAP_MMAUDIO_ROOT=/path/to/MMAudio TAP_OMNI2SOUND_ROOT=/path/to/Omni2Sound \
  TAP_CONTROLFOLEY_ROOT=/path/to/controlfoley \
  python -m unittest discover -s tests -v
```

Tests cover projection geometry, the margin, degenerate cases, per-example
independence, conditioning, deterministic integrators, input validation, CAV-MAE
checkpoint loading, and patched API dispatch. They use small deterministic test
fields and do not load pretrained models. In separate FP32 checks on CPU, the
projection, the complete 25/100/25-step trajectories on deterministic test fields, and a
two-step ControlFoley trajectory with pretrained weights match the research samplers
bit for bit.

The TAP-Foley commands above were also run with the pretrained weights and all sampling
steps on one NVIDIA GeForce RTX 4090 (24 GB), with one prompt per run:

| Backend | Precision | Peak GPU memory allocated by PyTorch |
|---|---|---:|
| MMAudio | BF16 | 5.9 GiB |
| Omni2Sound | FP32 | 5.6 GiB (feature extraction: 8.6 GiB) |
| ControlFoley | FP32 | 21.0 GiB (23.0 GiB reserved) |

## License

The code in this repository is released under the [MIT License](LICENSE). The
upstream code lines contained in `patches/` and the patched upstream code keep their
original licenses:

| Backend | Code | Pretrained weights |
|---|---|---|
| MMAudio | MIT | CC BY-NC 4.0 |
| Omni2Sound | CC BY-NC 4.0 (non-commercial) | CC BY-NC 4.0 (non-commercial) |
| ControlFoley | Apache-2.0 | CC BY-NC 4.0 |

The video identifiers and source labels of the benchmark come from VGGSound and
VGGSounder and keep their original terms. The original videos are not included.
