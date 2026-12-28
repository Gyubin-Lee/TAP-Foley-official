import contextlib
import io
import json
import os
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from tap_foley import controlfoley, project
from test_patches import ROOT, load_function

BRANCHES = ('empty', 'video_target', 'source', 'target')


class Euler:
    """Upstream FlowMatching.to_data in Euler mode."""
    inference_mode, min_sigma = 'euler', 0

    def __init__(self, num_steps=25):
        self.num_steps = num_steps

    def to_data(self, fn, x):
        times = torch.linspace(0, 1, self.num_steps + 1)
        for index, t in enumerate(times[:-1]):
            x = x + (times[index + 1] - t) * fn(t, x)
        return x


class ConstantNet:
    def predict_flow(self, x, t, condition):
        return torch.zeros_like(x) + condition, None, None


class FakeNet:
    """Upstream condition and flow interface with a small deterministic flow."""
    latent_seq_len, latent_dim, clip_seq_len = 2, 3, 2

    def __init__(self):
        self.calls = []

    def get_empty_string_sequence(self, bs): return torch.full((bs, 2, 3), -1.)
    def get_empty_clip_sequence(self, bs): return torch.full((bs, 2, 3), -2.)
    def get_empty_visual_sequence(self, bs): return torch.full((bs, 2, 3), -3.)
    def get_empty_sync_sequence(self, bs): return torch.full((bs, 2, 3), -4.)
    def get_empty_audio_sequence(self, bs): return torch.full((bs, 1, 3), -5.)
    def get_empty_timbre_sequence(self, bs): return torch.full((bs, 1, 3), -6.)

    def preprocess_conditions(self, clip, visual, sync, text, audio, timbre):
        return SimpleNamespace(clip=clip, visual=visual, sync=sync, text=text, audio=audio, timbre=timbre)

    def get_empty_conditions(self, bs, *, negative_text_features=None):
        text = self.get_empty_string_sequence(bs) if negative_text_features is None else negative_text_features
        return self.preprocess_conditions(
            self.get_empty_clip_sequence(bs), self.get_empty_visual_sequence(bs),
            self.get_empty_sync_sequence(bs), text,
            self.get_empty_audio_sequence(bs), self.get_empty_timbre_sequence(bs))

    def predict_flow(self, x, t, condition):
        self.calls.append((x, t, condition))
        scale = torch.tensor([.7, -.4, 1.1])
        flow = .1 * x * (1 + t[:, None, None]) + torch.sin(scale * condition.text)
        for weight, name in zip((.2, .3, .5, .7, .9), ('clip', 'visual', 'sync', 'audio', 'timbre')):
            flow = flow + weight * torch.cos(getattr(condition, name).mean((1, 2), keepdim=True) + scale)
        return flow, None, None

    def ode_wrapper(self, t, x, conditions, empty_conditions, cfg_strength):
        t = t * torch.ones(len(x), dtype=x.dtype)
        flow = self.predict_flow(x, t, conditions)[0]
        return (cfg_strength * flow) + (1 - cfg_strength) * self.predict_flow(x, t, empty_conditions)[0]

    def unnormalize(self, x): return x * 2


class Features:
    device, dtype = 'cpu', torch.float32

    def encode_video_with_clip(self, x, **kwargs): return x
    def encode_video_with_sync(self, x, **kwargs): return x

    def encode_video_with_cav_mae(self, x):
        return torch.stack((x - 1, x, x + 4), dim=1)[None]  # [1, frames, patches, channels]

    def encode_text(self, texts):
        return torch.stack([torch.full((2, 3), float(sum(map(ord, text)) % 17)) for text in texts])

    def decode(self, x): return x
    def vocode(self, x): return x + 1


def videos(bs):
    rows = torch.arange(bs * 6.).reshape(bs, 2, 3)
    return rows + .1, rows * 10, rows - .3


def generate(net=None, *, bs=2, seed=42, steps=3, **changes):
    clip, visual, sync = videos(bs)
    kwargs = dict(clip_video=clip, visual_video=visual, sync_video=sync,
                  text=['target', 'other target', 'third'][:bs],
                  source_text=['source', 'other source', 'fourth'][:bs],
                  feature_utils=Features(), net=net or FakeNet(), fm=Euler(steps),
                  rng=torch.Generator().manual_seed(seed))
    return controlfoley.generate(**{**kwargs, **changes})


def equal(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class ControlFoleyTests(unittest.TestCase):
    def test_constant_field_closed_form(self):
        noise = torch.tensor([[[.2, -.3]]])
        # d = 4.5, so the corrected coordinate is min(lambda~, -delta) in units of 4.5.
        for video_target, delta, expected in ((2., .3, -1.35), (-.1, .3, -1.35), (-1., .3, -4.5),
                                              (2., 0, 0.), (2., .5, -2.25)):
            branches = dict(empty=0., video_target=video_target, source=1., target=0.)
            result = controlfoley.sample(ConstantNet(), noise, branches, fm=Euler(), delta=delta)
            torch.testing.assert_close(result, noise + expected)

    def test_guided_arithmetic(self):
        torch.manual_seed(3)
        raw = {key: torch.randn(4, 5, 6) for key in BRANCHES}
        guided = [(4.5 * raw[key]) + (1 - 4.5) * raw['empty'] for key in BRANCHES[1:]]
        for delta in (0, .3):
            result = controlfoley.forward(ConstantNet(), torch.zeros(4, 5, 6), 0., raw, delta=delta)
            equal(result, project(*guided, delta=delta, correction_roundtrip=True))

    def test_four_calls_share_latent_and_time(self):
        net = FakeNet()
        generate(net, steps=25)
        self.assertEqual(len(net.calls), 100)
        times = torch.linspace(0, 1, 26)
        for step in range(25):
            calls = net.calls[4 * step:4 * step + 4]
            self.assertEqual(len({id(condition) for _, _, condition in calls}), 4)
            for latent, t, _ in calls:
                self.assertIs(latent, calls[0][0])
                equal(t, times[step].expand(2))

    def test_branch_conditions(self):
        net, features = FakeNet(), Features()
        clip, visual, sync = videos(2)
        target = features.encode_text(['target', 'other target'])
        source = features.encode_text(['source', 'other source'])
        with patch.object(torch.Tensor, 'cuda', side_effect=AssertionError('hard-coded device')):
            generate(net, steps=1)
        empty, video_target, text_source, text_target = [condition for _, _, condition in net.calls]
        for condition, text in ((empty, net.get_empty_string_sequence(2)),
                                (text_source, source), (text_target, target)):
            equal(condition.text, text)
            equal(condition.clip, net.get_empty_clip_sequence(2))
            equal(condition.visual, net.get_empty_visual_sequence(2))
            equal(condition.sync, net.get_empty_sync_sequence(2))
        equal(video_target.text, target)
        equal(video_target.clip, clip)
        equal(video_target.sync, sync)
        # Every row keeps its own CAV-MAE features, averaged over the patch axis.
        torch.testing.assert_close(video_target.visual, visual + 1)
        for condition in (empty, video_target, text_source, text_target):
            equal(condition.audio, net.get_empty_audio_sequence(2))
            equal(condition.timbre, net.get_empty_timbre_sequence(2))

    def test_seed_and_batch(self):
        batch = generate()
        self.assertEqual(batch.shape, (2, 2, 3))
        equal(generate(), batch)
        self.assertFalse(torch.equal(generate(seed=43), batch))
        equal(generate(negative_text=['', '']), batch)
        # The first latent is standard noise from the caller's generator.
        net = FakeNet()
        generate(net, steps=1)
        noise = torch.randn(2, 2, 3, generator=torch.Generator().manual_seed(42))
        equal(net.calls[0][0], noise)
        # Rows are independent, and decoding follows unnormalize.
        branches = {key: condition for key, (_, _, condition) in zip(BRANCHES, net.calls)}
        for row in range(2):
            single = {key: SimpleNamespace(**{name: value[row:row + 1] for name, value in vars(c).items()})
                      for key, c in branches.items()}
            latent = controlfoley.sample(FakeNet(), noise[row:row + 1], single, fm=Euler(3))
            torch.testing.assert_close(latent * 2 + 1, batch[row:row + 1])

    def test_validation(self):
        fm = lambda **changes: SimpleNamespace(**{
            **dict(inference_mode='euler', min_sigma=0, num_steps=25), **changes})
        for changes in (dict(text=[]), dict(source_text=None), dict(source_text=['source']),
                        dict(source_text=['source', ' ']), dict(text=['target', '']),
                        dict(negative_text=['', 'noise']), dict(image_input=True),
                        dict(clip_video=None), dict(visual_video=None), dict(sync_video=None),
                        dict(clip_video=torch.ones(1, 2, 3)), dict(visual_video=torch.ones(1, 2, 3)),
                        dict(fm=fm(inference_mode='adaptive')), dict(fm=fm(min_sigma=.1)),
                        dict(fm=fm(num_steps=0)), dict(fm=fm(num_steps=2.5)),
                        dict(cfg_strength=.5), dict(cfg_strength=float('nan')),
                        dict(delta=-.1), dict(delta=float('inf'))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                generate(**changes)
        with self.assertRaises(ValueError):
            controlfoley.sample(ConstantNet(), torch.ones(1, 2, 3), {}, fm=fm(num_steps=0))

    def test_cav_mae_checkpoint(self):
        reference, model = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
        state = {f'module.{key}': value for key, value in reference.state_dict().items()}
        with tempfile.TemporaryDirectory(prefix='tap-cav-mae-') as temporary:
            path = Path(temporary) / 'cav_mae_st.pth'
            torch.save(state, path)
            unloaded = model.load_state_dict(torch.load(path, weights_only=True), strict=False)
            self.assertEqual(len(unloaded.missing_keys), 2)
            controlfoley.load_cav_mae_checkpoint(model, path)
            equal(model.weight, reference.weight)
            equal(model.bias, reference.bias)
            state.pop('module.bias')
            torch.save(state, path)
            with self.assertRaisesRegex(RuntimeError, 'bias'):
                controlfoley.load_cav_mae_checkpoint(model, path)


class PatchTests(unittest.TestCase):
    def test_controlfoley_patch(self):
        checkout = os.environ.get('TAP_CONTROLFOLEY_ROOT')
        if not checkout:
            self.skipTest('Set TAP_CONTROLFOLEY_ROOT to test the upstream patch')
        spec = json.loads((ROOT / 'patches/upstream.json').read_text())['controlfoley']
        files = ['controlfoley/inference_utils.py', 'demo.py', 'lib/flow_matching.py']
        with tempfile.TemporaryDirectory(prefix='tap-patch-test-') as temporary:
            pristine, patched = Path(temporary) / 'pristine', Path(temporary) / 'patched'
            for relative in files:
                content = subprocess.check_output(['git', '-C', checkout, 'show',
                    f"{spec['commit']}:{relative}"])
                for root in (pristine, patched):
                    (root / relative).parent.mkdir(parents=True, exist_ok=True)
                    (root / relative).write_bytes(content)
            subprocess.run(['git', '-C', str(patched), 'init', '-q'], check=True)
            command = ['git', '-C', str(patched), 'apply']
            patch_file = str(ROOT / 'patches' / spec['patch'])
            subprocess.run(command + ['--check', patch_file], check=True)
            subprocess.run(command + [patch_file], check=True)
            subprocess.run(command + ['--reverse', '--check', patch_file], check=True)
            flow_matching = {}
            with patch.dict(sys.modules, {'torchdiffeq': SimpleNamespace(odeint=None)}):
                exec((pristine / files[2]).read_text(), flow_matching)
            self.check_generate(pristine / files[0], patched / files[0], flow_matching['FlowMatching'])
            self.check_demo(pristine / files[1], patched / files[1], Path(temporary) / 'output')
            subprocess.run(command + ['--reverse', patch_file], check=True)
            for relative in files:
                self.assertEqual((patched / relative).read_bytes(), (pristine / relative).read_bytes())

    def check_generate(self, pristine, patched, flow_matching):
        original = load_function(pristine, 'generate', {'torch': torch})
        modified = load_function(patched, 'generate', {'torch': torch})
        def run(fn, streams, **changes):
            kwargs = dict(feature_utils=Features(), net=FakeNet(), fm=flow_matching(num_steps=5),
                          rng=torch.Generator().manual_seed(42), cfg_strength=4.5)
            return fn(*streams, None, None, 0., ['target'], **{**kwargs, **changes})
        # The upstream default path moves the visual features with Tensor.cuda().
        with patch.object(torch.Tensor, 'cuda', lambda value, **kwargs: value):
            for streams in (videos(1), (None, None, None)):
                for negative_text in (None, [''], ['noise']):
                    equal(run(modified, streams, negative_text=negative_text),
                          run(original, streams, negative_text=negative_text))
        tap = dict(sampling_method='tap-foley', source_text=['source'])
        for delta in (.3, .5):
            changes = {} if delta == .3 else {'tap_delta': delta}
            equal(run(modified, videos(1), negative_text=[''], **tap, **changes),
                  generate(bs=1, fm=flow_matching(num_steps=5), delta=delta))
        for error in (dict(tap, source_text=None), dict(tap, negative_text=['noise']),
                      dict(sampling_method='unknown')):
            with self.assertRaises(ValueError):
                run(modified, videos(1), **error)
        for audio, timbre in ((torch.ones(1), None), (None, torch.ones(1))):
            with self.assertRaisesRegex(ValueError, 'reference audio'):
                modified(*videos(1), audio, timbre, 3., ['target'], feature_utils=Features(),
                         net=FakeNet(), fm=flow_matching(), rng=None, cfg_strength=4.5, **tap)

    def check_demo(self, pristine, patched, output):
        def run(path, *arguments):
            """Run demo.main with stub models; return them and the CAV-MAE loader mock."""
            stubs = MagicMock()
            stubs.generate.return_value = torch.zeros(1, 1, 8)
            stubs.load_video.return_value = SimpleNamespace(
                total_duration=8., clip_embeddings=torch.ones(2, 3),
                visual_features=torch.ones(2, 3), sync_embeddings=torch.ones(2, 3))
            names = ('setup_eval_logging', 'log', 'create_audio_generation_model', 'FeaturesUtils',
                     'FlowMatching', 'generate', 'load_video', 'make_video', 'torchaudio')
            main = load_function(path, 'main', dict(
                {name: getattr(stubs, name) for name in names}, torch=torch, time=time, Path=Path,
                ArgumentParser=ArgumentParser, all_model_cfg={'large_44k': MagicMock(mode='44k')}))
            with patch.object(sys, 'argv', ['demo.py', '--output', str(output), *arguments]), \
                    patch.object(torch, 'load'), \
                    patch.object(torch.cuda, 'is_available', return_value=False), \
                    patch.object(controlfoley, 'load_cav_mae_checkpoint') as loader, \
                    contextlib.redirect_stdout(io.StringIO()):
                main()
            return stubs, loader

        default = ('--video', 'video.mp4', '--prompt', 'target')
        (before, _), (after, loader) = run(pristine, *default), run(patched, *default)
        loader.assert_not_called()
        self.assertEqual(before.FeaturesUtils.mock_calls, after.FeaturesUtils.mock_calls)
        (old_args, old), (new_args, new) = before.generate.call_args, after.generate.call_args
        added = {key: new[key] for key in new.keys() - old.keys()}
        self.assertEqual(added, dict(sampling_method='default', source_text=None, tap_delta=.3))
        self.assertLessEqual(old.keys(), new.keys())
        self.assertEqual([old[key] for key in ('negative_text', 'cfg_strength')], [[''], 4.5])
        self.assertEqual([new[key] for key in ('negative_text', 'cfg_strength')], [[''], 4.5])
        for value, expected in zip(new_args[:3], old_args[:3]):
            equal(value, expected)
        self.assertEqual(new_args[3:], old_args[3:])

        tap = (*default, '--sampling_method', 'tap-foley', '--source_prompt', 'source')
        stubs, loader = run(patched, *tap, '--tap_delta', '.5')
        loader.assert_called_once_with(stubs.FeaturesUtils.return_value.cav_mae,
                                       stubs.FeaturesUtils.call_args.kwargs['cav_mae_ckpt'])
        kwargs = stubs.generate.call_args.kwargs
        self.assertEqual((kwargs['sampling_method'], kwargs['source_text'], kwargs['tap_delta']),
                         ('tap-foley', ['source'], .5))
        for arguments, message in ((tap[2:], '--video'), (tap[:-2], '--source_prompt'),
                                   ((*tap, '--prompt', ''), '--prompt'),
                                   ((*tap, '--audio', 'audio.wav'), '--audio'),
                                   ((*tap, '--negative_prompt', 'noise'), '--negative_prompt'),
                                   ((*tap, '--mask_away_clip'), '--mask_away_clip')):
            errors = io.StringIO()
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(errors), \
                    self.assertRaises(SystemExit):
                run(patched, *arguments)
            self.assertIn(message, errors.getvalue())


if __name__ == '__main__':
    unittest.main()
