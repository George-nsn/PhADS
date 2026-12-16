#!/usr/bin/env python3

import io
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import torch

PIPELINE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PIPELINE_DIR / "scripts"
TESTS_DIR = PIPELINE_DIR / "tests"
for directory in (SCRIPTS_DIR, TESTS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import check_env as ce
import translate_to_embedding as tte
import verify_embeddings as ve


class CheckEnvDecodeTests(unittest.TestCase):
    def test_decode_process_output_handles_utf16le_utf8_and_nuls(self):
        text = "hmmscan 中文 E_ACCESSDENIED"
        self.assertEqual(ce.decode_process_output(text.encode("utf-16-le")), text)
        self.assertEqual(ce.decode_process_output(text.encode("utf-8")), text)
        self.assertEqual(ce.decode_process_output("中文".encode("utf-16-le")), "中文")
        self.assertEqual(ce.decode_process_output(b"\xff\xfe" + "中文".encode("utf-16-le")), "中文")
        self.assertEqual(ce.decode_process_output(b"ok\x00bad\xff"), "okbad")

    def test_decode_process_output_falls_back_to_gbk_cp936(self):
        for text in ("错误: 进程失败", "wsl: 无法访问文件", "中文错误"):
            with self.subTest(text=text):
                self.assertEqual(ce.decode_process_output(text.encode("gbk")), text)
                self.assertEqual(ce.decode_process_output(text.encode("cp936")), text)
        self.assertEqual(
            ce.decode_process_output(b"\xb4\xed\xce\xf3: \xbd\xf8\xb3\xcc\xca\xa7\xb0\xdc"),
            "错误: 进程失败",
        )

    def test_safe_print_handles_gbk_console_without_unicode_encode_error(self):
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="gbk", errors="strict")
        with redirect_stdout(stream):
            ce.safe_print("ROCKET \U0001F680 中文")
        stream.flush()
        output = raw.getvalue().decode("gbk")
        self.assertIn("中文", output)


class _AddLayer:
    def __init__(self, delta):
        self.delta = delta
        self.calls = []

    def __call__(self, hidden_states, **kwargs):
        self.calls.append(kwargs)
        return hidden_states + self.delta


class _FakeEmbeddings:
    def __init__(self, base):
        self.base = base

    def __call__(self, input_ids=None, attention_mask=None, position_ids=None):
        return self.base.clone()


class _FakeEsmModel:
    def __init__(self, base, mask_mode):
        self.embeddings = _FakeEmbeddings(base)
        self.layers = [_AddLayer(1.0), _AddLayer(2.0), _AddLayer(4.0)]
        self.encoder = types.SimpleNamespace(layer=self.layers)
        self.position_embedding_type = "absolute"
        if mask_mode in {"create", "raises_type_error"}:
            if mask_mode == "create":
                self._create_attention_masks = lambda **kwargs: ("ext", None)
            else:
                def _bad_create(**kwargs):
                    raise TypeError("signature changed")
                self._create_attention_masks = _bad_create
        if mask_mode in {"extended", "raises_type_error"}:
            self.get_extended_attention_mask = lambda attention_mask, shape: "ext"


class _HiddenStatesOnlyModel:
    def __init__(self):
        self.calls = 0
        self.hidden_states = [torch.tensor(0.0), torch.tensor(1.0), torch.tensor(2.0), torch.tensor(3.0)]
        self.last_hidden_state = torch.tensor(3.0)

    def __call__(self, **encoded):
        self.calls += 1
        return types.SimpleNamespace(hidden_states=self.hidden_states, last_hidden_state=self.last_hidden_state)


class _FakeBatchTokenizer:
    def __call__(self, texts, **kwargs):
        batch = len(texts)
        return {
            "input_ids": torch.zeros((batch, 8), dtype=torch.long),
            "attention_mask": torch.ones((batch, 8), dtype=torch.long),
        }


class EsmEarlyStopCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.saved = (
            tte._GLOBAL_MODEL,
            tte._GLOBAL_TOKENIZER,
            tte._GLOBAL_DEVICE,
            tte._GLOBAL_MODEL_KIND,
            tte._GLOBAL_ESM_LAYER,
            tte._GLOBAL_ESM_EARLY_STOP,
        )

    def tearDown(self):
        (
            tte._GLOBAL_MODEL,
            tte._GLOBAL_TOKENIZER,
            tte._GLOBAL_DEVICE,
            tte._GLOBAL_MODEL_KIND,
            tte._GLOBAL_ESM_LAYER,
            tte._GLOBAL_ESM_EARLY_STOP,
        ) = self.saved

    def _encoded(self):
        return {
            "input_ids": torch.tensor([[0, 5, 6, 2]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
        }

    def test_create_attention_masks_path(self):
        base = torch.zeros((1, 4, 8))
        tte._GLOBAL_MODEL = _FakeEsmModel(base, "create")
        tte._GLOBAL_ESM_LAYER = 2
        out = tte.esm_forward_to_target_layer(self._encoded())
        self.assertTrue(torch.equal(out, base + 3.0))

    def test_get_extended_attention_mask_fallback(self):
        base = torch.zeros((1, 4, 8))
        model = _FakeEsmModel(base, "extended")
        tte._GLOBAL_MODEL = model
        tte._GLOBAL_ESM_LAYER = 3
        out = tte.esm_forward_to_target_layer(self._encoded())
        self.assertTrue(torch.equal(out, base + 7.0))
        self.assertEqual(model.layers[0].calls[0]["attention_mask"], "ext")

    def test_type_error_mask_builder_falls_back_to_extended_mask(self):
        base = torch.zeros((1, 4, 8))
        model = _FakeEsmModel(base, "raises_type_error")
        tte._GLOBAL_MODEL = model
        tte._GLOBAL_ESM_LAYER = 1
        out = tte.esm_forward_to_target_layer(self._encoded())
        self.assertTrue(torch.equal(out, base + 1.0))
        self.assertEqual(model.layers[0].calls[0]["attention_mask"], "ext")

    def test_missing_mask_builders_run_layers_without_mask(self):
        base = torch.zeros((1, 4, 8))
        model = _FakeEsmModel(base, "none")
        tte._GLOBAL_MODEL = model
        tte._GLOBAL_ESM_LAYER = 2
        out = tte.esm_forward_to_target_layer(self._encoded())
        self.assertTrue(torch.equal(out, base + 3.0))
        self.assertIsNone(model.layers[0].calls[0]["attention_mask"])

    def test_missing_embeddings_or_encoder_falls_back_to_hidden_states(self):
        model = _HiddenStatesOnlyModel()
        tte._GLOBAL_MODEL = model
        tte._GLOBAL_ESM_LAYER = 2
        out = tte.esm_forward_to_target_layer(self._encoded())
        self.assertEqual(model.calls, 1)
        self.assertTrue(torch.equal(out, torch.tensor(2.0)))

    def test_embed_batch_core_respects_esm_early_stop(self):
        base = torch.zeros((2, 8, 8))
        model = _FakeEsmModel(base, "create")
        tte._GLOBAL_MODEL = model
        tte._GLOBAL_TOKENIZER = _FakeBatchTokenizer()
        tte._GLOBAL_DEVICE = torch.device("cpu")
        tte._GLOBAL_MODEL_KIND = "esm2"
        tte._GLOBAL_ESM_LAYER = 2
        tte._GLOBAL_ESM_EARLY_STOP = True

        results = tte.embed_batch_core(["ACDEFG", "ACDE"])

        self.assertEqual(len(results), 2)
        self.assertEqual(tuple(results[0][0].shape), (6, 8))
        self.assertEqual(tuple(results[1][0].shape), (4, 8))
        self.assertTrue(torch.equal(results[0][0], torch.full((6, 8), 3.0)))
        self.assertEqual(len(model.layers[0].calls), 1)
        self.assertEqual(len(model.layers[1].calls), 1)
        self.assertEqual(len(model.layers[2].calls), 0)


class VerifyEmbeddingsDeviceTests(unittest.TestCase):
    def test_resolve_device_auto_and_cuda_guard(self):
        with mock.patch.object(ve.torch.cuda, "is_available", return_value=True):
            self.assertEqual(ve.resolve_device("auto"), "cuda")
        with mock.patch.object(ve.torch.cuda, "is_available", return_value=False):
            self.assertEqual(ve.resolve_device("auto"), "cpu")
            with self.assertRaises(RuntimeError):
                ve.resolve_device("cuda:0")
        self.assertEqual(ve.resolve_device("cpu"), "cpu")


if __name__ == "__main__":
    unittest.main()
