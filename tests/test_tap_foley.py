import math
import unittest
from types import SimpleNamespace

import torch
from tap_foley import project
from tap_foley import mmaudio, omni2sound


def coordinate(field, source, target):
    """Signed coordinate of field along d = source - target, measured from target."""
    direction = source - target
    return ((field - target) * direction).flatten(1).sum(1) / direction.square().flatten(1).sum(1)


def fields_at(coordinates, seed=7):
    """Random (base, source, target) with prescribed signed coordinates of base."""
    generator = torch.Generator().manual_seed(seed)
    base, source, target = (torch.randn(len(coordinates), 7, 9, generator=generator)
                            for _ in range(3))
    shift = torch.tensor(coordinates) - coordinate(base, source, target)
    return base + shift[:, None, None] * (source - target), source, target


class ProjectionTests(unittest.TestCase):
    def test_active_margin_inactive_degenerate_and_batch_independence(self):
        # lambda~ = 2, 1/2 (d=[2,0], anchor [1,1]), -0.1, -1, and a zero direction.
        base = torch.tensor([[[2., 3.]], [[2., 5.]], [[-.1, 4.]], [[-1., 4.]], [[8., 9.]]])
        source = torch.tensor([[[1., 0.]], [[3., 1.]], [[1., 0.]], [[1., 0.]], [[0., 0.]]])
        target = torch.tensor([[[0., 0.]], [[1., 1.]], [[0., 0.]], [[0., 0.]], [[0., 0.]]])
        # gamma = 2.3, 0.8, 0.2, 0, 0.
        expected = torch.tensor([[[-.3, 3.]], [[.4, 5.]], [[-.3, 4.]], [[-1., 4.]], [[8., 9.]]])
        for roundtrip in (False, True):
            result = project(base, source, target, correction_roundtrip=roundtrip)
            torch.testing.assert_close(result, expected)
            torch.testing.assert_close(result[3:], base[3:], rtol=0, atol=0)
            for index in range(len(base)):
                torch.testing.assert_close(result[index:index+1], project(
                    base[index:index+1], source[index:index+1], target[index:index+1],
                    correction_roundtrip=roundtrip))

    def test_corrected_coordinate_and_orthogonal_residual(self):
        coordinates = [1.5, .4, 0., -.1, -.29, -.31, -.9]
        base, source, target = fields_at(coordinates)
        direction = source - target
        for delta in (0., .3, .7):
            for roundtrip in (False, True):
                out = project(base, source, target, delta=delta, correction_roundtrip=roundtrip)
                torch.testing.assert_close(
                    coordinate(out, source, target),
                    torch.tensor(coordinates).clamp_max(-delta), rtol=0, atol=2e-6)
                correction = base - out
                perpendicular = correction - ((correction * direction).flatten(1).sum(1)
                    / direction.square().flatten(1).sum(1))[:, None, None] * direction
                self.assertLess(perpendicular.abs().max().item(), 2e-6)
                # A field that already satisfies the margin is returned bit for bit.
                satisfied = torch.tensor(coordinates) < -delta - 1e-3
                self.assertTrue(satisfied.any())
                self.assertTrue(torch.equal(out[satisfied], base[satisfied]))

    def test_zero_delta_is_exact_projection_and_idempotent(self):
        coordinates = [1.5, .4, -.1, -.9]
        base, source, target = fields_at(coordinates)
        gamma = torch.tensor(coordinates).clamp_min(0)[:, None, None]
        for roundtrip in (False, True):
            nearest = project(base, source, target, delta=0, correction_roundtrip=roundtrip)
            torch.testing.assert_close(nearest, base - gamma * (source - target), rtol=0, atol=2e-6)
            for delta in (0, .3):
                once = project(base, source, target, delta=delta, correction_roundtrip=roundtrip)
                torch.testing.assert_close(
                    project(once, source, target, delta=delta, correction_roundtrip=roundtrip),
                    once, rtol=0, atol=2e-6)

    def test_operation_orders_agree_within_rounding(self):
        base, source, target = fields_at([1.5, .4, 0., -.1, -.31, -.9], seed=11)
        torch.testing.assert_close(
            project(base, source, target, correction_roundtrip=True),
            project(base, source, target), rtol=0, atol=2e-6)

    def test_dtype_and_validation(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.ones(2, 3, 4, dtype=dtype)
            for roundtrip in (False, True):
                same = project(x, x, x, correction_roundtrip=roundtrip)
                self.assertEqual(same.dtype, dtype)
                self.assertTrue(torch.equal(same, x))
                # d = 1 and lambda~ = 1, so the result is -delta in the input dtype.
                moved = project(x, x, x * 0, correction_roundtrip=roundtrip)
                self.assertEqual(moved.dtype, dtype)
                torch.testing.assert_close(moved, torch.full_like(x, -.3))
        for delta in (-.1, float('nan'), float('inf'), float('-inf')):
            with self.assertRaises(ValueError):
                project(x, x, x, delta=delta)
        with self.assertRaises(ValueError):
            project(x * float('nan'), x, x)
        with self.assertRaises(ValueError):
            project(x, x[:1], x)


class FakeMMAudio:
    def predict_flow(self, x, t, condition):
        return torch.zeros_like(x) + condition


class SamplerTests(unittest.TestCase):
    def test_mmaudio_euler_constant_field(self):
        noise = torch.tensor([[[.2, -.3]]])
        # d = 4.5: V_TAP = 9 - 2.3*4.5, 9 - 2*4.5, and an unchanged V_VT = -4.5.
        for video_target, delta, field in ((2., .3, -1.35), (2., 0., 0.), (-1., .3, -4.5)):
            branches = dict(empty=0., video_target=video_target, source=1., target=0.)
            result = mmaudio.sample(FakeMMAudio(), noise, branches, steps=25, cfg=4.5, delta=delta)
            torch.testing.assert_close(result, noise + field, rtol=2e-6, atol=2e-6)
        branches['video_target'] = 2.
        torch.testing.assert_close(mmaudio.sample(FakeMMAudio(), noise, branches), noise - 1.35)

    def test_omni_rotation_and_cfg_bypass(self):
        calls = []
        def model(x, t, value, **kwargs):
            calls.append((t.clone(), kwargs))
            return torch.zeros_like(x) + value
        branches = {k: {'value': v} for k, v in
                    dict(empty=0., video_target=2., source=1., target=0.).items()}
        noise = torch.tensor([[[.2, -.3]]])
        result = omni2sound.sample(model, noise, branches, steps=100, cfg=2.5)
        # Constant projected v = 5 - 2.3*2.5 = -0.75; closed form of x <- cos(h)x - sin(h)v.
        c, s = math.cos(math.pi/200), math.sin(math.pi/200)
        expected = c**100 * noise + .75 * s * (1-c**100)/(1-c)
        torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)
        self.assertEqual(len(calls), 400)
        self.assertTrue(all(kwargs['cfg_scale'] == 1 and kwargs['scale_phi'] == 0
                            for _, kwargs in calls))
        for index in range(0, len(calls), 4):
            self.assertTrue(all(torch.equal(calls[index][0], calls[j][0])
                                for j in range(index, index + 4)))
        # delta=0 gives v = 5 - 2*2.5 = 0, so only the rotation of the noise remains.
        torch.testing.assert_close(omni2sound.sample(model, noise, branches, delta=0),
                                   c**100 * noise, rtol=2e-5, atol=2e-5)

    def test_invalid_steps(self):
        for steps in (0, -1, 2.5):
            with self.assertRaises(ValueError):
                mmaudio.sample(None, torch.ones(1, 2, 3), {}, steps=steps)
            with self.assertRaises(ValueError):
                omni2sound.sample(None, torch.ones(1, 2, 3), {}, steps=steps)

    def test_omni_conditioning_contract(self):
        class Model:
            def __init__(self):
                self.calls = []
            def get_conditioning_inputs(self, values):
                self.calls.append(values)
                return {'cross_attn_cond': torch.ones(1, 4, 2),
                        'additional_cond': values['sync_feature'][0],
                        'global_cond': values['seconds_total'][0]}
        model = Model()
        pair = lambda value: [torch.full((1, 2, 3), value), torch.ones(1, 2, dtype=torch.bool)]
        source = {k: pair(i+1.) for i, k in enumerate(
            ['clip_feature', 'sync_feature', 'text_prompt', 'seconds_start', 'seconds_total'])}
        target = pair(10.)
        branches = omni2sound.build_branches(model, source, target)
        self.assertTrue((branches['empty']['cross_attn_cond'] == 0).all())
        self.assertTrue((branches['empty']['additional_cond'] == 0).all())
        torch.testing.assert_close(branches['empty']['global_cond'], source['seconds_total'][0])
        for values in model.calls[1:3]:
            self.assertNotIn('clip_feature', values)
            self.assertTrue((values['sync_feature'][0] == 0).all())
            self.assertTrue(values['sync_feature'][1].all())
        self.assertIs(model.calls[3]['clip_feature'], source['clip_feature'])
        self.assertIs(model.calls[3]['text_prompt'], target)
        self.assertTrue((source['sync_feature'][0] != 0).all())

    def test_mmaudio_generation_uses_learned_nulls(self):
        class Net(FakeMMAudio):
            latent_seq_len, latent_dim = 2, 3
            def __init__(self): self.conditions = []
            def get_empty_clip_sequence(self, bs): return torch.full((bs, 2, 3), -7.)
            def get_empty_sync_sequence(self, bs): return torch.full((bs, 2, 3), -8.)
            def get_empty_conditions(self, bs): return 0.
            def preprocess_conditions(self, clip, sync, text):
                self.conditions.append((clip, sync, text))
                return float(text[0, 0, 0])
            def unnormalize(self, x): return x
        class Features:
            device, dtype = 'cpu', torch.float32
            def encode_video_with_clip(self, x, **kwargs): return x
            def encode_video_with_sync(self, x, **kwargs): return x
            def encode_text(self, texts): return torch.full((len(texts), 2, 3), 1. if texts[0]=='source' else 2.)
            def decode(self, x): return x
            def vocode(self, x): return x
        net, features = Net(), Features()
        def generate(**kwargs):
            return mmaudio.generate(torch.ones(1, 2, 3), torch.ones(1, 2, 3), ['target'],
                source_text=['source'], feature_utils=features, net=net,
                fm=SimpleNamespace(inference_mode='euler', min_sigma=0, num_steps=25),
                rng=torch.Generator().manual_seed(42), **kwargs)
        result = generate()
        self.assertEqual(result.shape, (1, 2, 3))
        for clip, sync, _ in net.conditions[1:]:
            self.assertTrue((clip == -7).all())
            self.assertTrue((sync == -8).all())
        # V_VT = V_0T = 9 and d = -4.5, so lambda~ = 0 and gamma = delta.
        noise = torch.randn(1, 2, 3, generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(result, noise + 10.35)
        torch.testing.assert_close(generate(delta=0), noise + 9)

    def test_omni_generation_seed_batch_and_decode(self):
        class Diffusion(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.))
            def forward(self, x, t, cross_attn_cond, **kwargs):
                return x * .05 + cross_attn_cond.mean(dim=(1, 2))[:, None, None]
        class Decoder(torch.nn.Module):
            downsampling_ratio = 2
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.))
            def decode(self, x):
                return x.repeat_interleave(2, dim=-1)
        model = SimpleNamespace(model=Diffusion(), pretransform=Decoder(),
            diffusion_objective='v', io_channels=2,
            get_conditioning_inputs=lambda values: {
                'cross_attn_cond': values['text_prompt'][0],
                'additional_cond': values['sync_feature'][0],
                'global_cond': values['seconds_total'][0]})
        pair = lambda value: [torch.full((2, 2, 3), value), torch.ones(2, 2, dtype=torch.bool)]
        conditions = {key: pair(i+1.) for i, key in enumerate(
            ['clip_feature', 'sync_feature', 'text_prompt', 'seconds_start', 'seconds_total'])}
        kwargs = dict(conditioning_tensors=conditions, source_text_condition=pair(-1.),
                      sample_size=16, seed=42, device='cpu', steps=3)
        latent = omni2sound.generate(model, **kwargs, return_latents=True)
        audio = omni2sound.generate(model, **kwargs)
        self.assertEqual(latent.shape, (2, 2, 8))
        self.assertEqual(audio.shape, (2, 2, 16))
        torch.testing.assert_close(audio, latent.repeat_interleave(2, dim=-1), rtol=0, atol=0)
        self.assertFalse(torch.equal(latent, omni2sound.generate(
            model, **kwargs, return_latents=True, delta=0)))
        with self.assertRaises(ValueError):
            omni2sound.generate(model, **{**kwargs, 'sample_size': 15})


if __name__ == '__main__':
    unittest.main()
