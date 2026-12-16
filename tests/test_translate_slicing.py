#!/usr/bin/env python3

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import translate_to_embedding as tte


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_CODES = {aa: index + 1 for index, aa in enumerate(AA_ORDER)}
AA_CODES["X"] = 21
PREFIX_ID = 998
EOS_ID = 999


def make_sequence(length):
    sequence = "".join(AA_ORDER[index % len(AA_ORDER)] for index in range(length))
    return sequence, [AA_CODES[aa] for aa in sequence]


class FakeEncoding:
    def __init__(self, input_ids, attention_mask):
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def to(self, _device):
        return self

    def get(self, key, default=None):
        return getattr(self, key, default)


class FakeProtT5Tokenizer:
    def __init__(self, mask_delta=0, left_pad=False):
        self.mask_delta = mask_delta
        self.left_pad = left_pad
        self.last_texts = None

    def __call__(self, texts, return_tensors="pt", padding=False):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        self.last_texts = items
        rows = []
        for text in items:
            if not text.startswith("<AA2fold> "):
                raise AssertionError(f"Unexpected ProtT5 prefix: {text!r}")
            residues = text[len("<AA2fold> "):].split(" ") if len(text) > len("<AA2fold> ") else []
            ids = [PREFIX_ID] + [AA_CODES[aa] for aa in residues] + [EOS_ID]
            mask = [1] * len(ids)
            if self.mask_delta != 0:
                mask[-1] = 1 + self.mask_delta
            rows.append((ids, mask))
        max_length = max(len(ids) for ids, _ in rows)
        input_rows = []
        mask_rows = []
        for ids, mask in rows:
            pad = max_length - len(ids)
            if self.left_pad:
                input_rows.append([0] * pad + ids)
                mask_rows.append([0] * pad + mask)
            else:
                input_rows.append(ids + [0] * pad)
                mask_rows.append(mask + [0] * pad)
        return FakeEncoding(
            torch.tensor(input_rows, dtype=torch.long),
            torch.tensor(mask_rows, dtype=torch.long),
        )


class FakeOnnxSession:
    def get_inputs(self):
        return [types.SimpleNamespace(name="input_ids"), types.SimpleNamespace(name="attention_mask")]

    def run(self, _outputs, inputs):
        ids = np.asarray(inputs["input_ids"], dtype=np.float32)
        output = np.zeros((ids.shape[0], ids.shape[1], 1024), dtype=np.float32)
        output[:, :, 0] = ids
        output[:, :, 1] = np.asarray(inputs["attention_mask"], dtype=np.float32)
        return [output]


class FakeTorchProtT5Model:
    def __call__(self, input_ids, attention_mask):
        batch, length = input_ids.shape
        hidden = torch.zeros((batch, length, 1024), dtype=torch.float32)
        hidden[:, :, 0] = input_ids.float()
        hidden[:, :, 1] = attention_mask.float()
        return types.SimpleNamespace(last_hidden_state=hidden)


class RecordingCNN:
    def __init__(self):
        self.call_shapes = []

    def __call__(self, tensor):
        self.call_shapes.append(tuple(tensor.shape))
        logits = torch.zeros((tensor.shape[0], tensor.shape[1], 20), dtype=tensor.dtype)
        logits[:, :, 0] = 1.0
        return logits


class TranslateSlicingTests(unittest.TestCase):
    def setUp(self):
        self.saved = (
            tte._GLOBAL_MODEL,
            tte._GLOBAL_TOKENIZER,
            tte._GLOBAL_PREDICTOR,
            tte._GLOBAL_DEVICE,
            tte._GLOBAL_MODEL_KIND,
            tte._GLOBAL_ONNX_SESSION,
        )
        tte._GLOBAL_DEVICE = torch.device("cpu")

    def tearDown(self):
        (
            tte._GLOBAL_MODEL,
            tte._GLOBAL_TOKENIZER,
            tte._GLOBAL_PREDICTOR,
            tte._GLOBAL_DEVICE,
            tte._GLOBAL_MODEL_KIND,
            tte._GLOBAL_ONNX_SESSION,
        ) = self.saved

    def configure_onnx(self, tokenizer=None):
        tte._GLOBAL_MODEL_KIND = "prostt5_onnx"
        tte._GLOBAL_MODEL = None
        tte._GLOBAL_PREDICTOR = None
        tte._GLOBAL_TOKENIZER = tokenizer or FakeProtT5Tokenizer()
        tte._GLOBAL_ONNX_SESSION = FakeOnnxSession()
        tte._GLOBAL_DEVICE = torch.device("cpu")

    def test_empty_sequences_raise(self):
        self.configure_onnx()
        for value in ("", "   ", None):
            with self.assertRaises(ValueError):
                tte.embed_core(value)
        with self.assertRaises(ValueError):
            tte.embed_batch_core(["AC", ""])
        with self.assertRaises(ValueError):
            tte.embed_with_window("")

    def test_single_and_batch_exact_slices_for_required_lengths(self):
        self.configure_onnx()
        lengths = [1, 1024, 1025, 1984, 1985]
        sequences = []
        expected_codes = []
        for length in lengths:
            sequence, codes = make_sequence(length)
            sequences.append(sequence)
            expected_codes.append(codes)
            embedding, _confidence = tte.embed_core(sequence)
            self.assertEqual(tuple(embedding.shape), (length, 1024))
            self.assertTrue(torch.equal(embedding[:, 0], torch.tensor(codes, dtype=torch.float32)))
            single_batch = tte.embed_batch_core([sequence])[0][0]
            self.assertEqual(tuple(single_batch.shape), (length, 1024))

        batched = tte.embed_batch_core(sequences)
        self.assertEqual(len(batched), len(sequences))
        for embedding, length, codes in zip((item[0] for item in batched), lengths, expected_codes):
            self.assertEqual(tuple(embedding.shape), (length, 1024))
            self.assertTrue(torch.equal(embedding[:, 0], torch.tensor(codes, dtype=torch.float32)))

    def test_nonstandard_characters_are_replaced_with_x(self):
        tokenizer = FakeProtT5Tokenizer()
        self.configure_onnx(tokenizer)
        embedding, _confidence = tte.embed_core("acdUZ*")
        self.assertEqual(tuple(embedding.shape), (6, 1024))
        expected = torch.tensor([AA_CODES[aa] for aa in "ACDXXX"], dtype=torch.float32)
        self.assertTrue(torch.equal(embedding[:, 0], expected))
        self.assertEqual(tokenizer.last_texts, ["<AA2fold> A C D X X X"])

    def test_attention_mask_must_have_l_plus_two_valid_right_padded_tokens(self):
        self.configure_onnx(FakeProtT5Tokenizer(mask_delta=-1))
        with self.assertRaises(ValueError):
            tte.embed_core("ACDE")
        self.configure_onnx(FakeProtT5Tokenizer(left_pad=True))
        with self.assertRaises(ValueError):
            tte.embed_batch_core(["AC", "ACDE"])

    def test_window_contract_and_overlap(self):
        self.configure_onnx()
        cases = {
            1: [1],
            1024: [1024],
            1025: [1024, 65],
            1984: [1024, 1024],
            1985: [1024, 1024, 65],
        }
        for length, expected_calls in cases.items():
            sequence, codes = make_sequence(length)
            with mock.patch.object(tte, "embed_core", wraps=tte.embed_core) as mocked:
                embedding, _confidence, reported_length = tte.embed_with_window(sequence)
            self.assertEqual(reported_length, length)
            self.assertEqual(tuple(embedding.shape), (length, 1024))
            self.assertTrue(torch.equal(embedding[:, 0], torch.tensor(codes, dtype=torch.float32)))
            self.assertEqual([len(call.args[0]) for call in mocked.call_args_list], expected_calls)

    def test_pytorch_cnn_receives_eos_stripped_tensors_and_batch_calls_embed_core(self):
        tokenizer = FakeProtT5Tokenizer()
        predictor = RecordingCNN()
        tte._GLOBAL_MODEL_KIND = "prostt5"
        tte._GLOBAL_MODEL = FakeTorchProtT5Model()
        tte._GLOBAL_TOKENIZER = tokenizer
        tte._GLOBAL_PREDICTOR = predictor
        tte._GLOBAL_ONNX_SESSION = None
        tte._GLOBAL_DEVICE = torch.device("cpu")

        sequence, codes = make_sequence(6)
        embedding, confidence = tte.embed_core(sequence)
        self.assertEqual(tuple(embedding.shape), (6, 1024))
        self.assertTrue(torch.equal(embedding[:, 0], torch.tensor(codes, dtype=torch.float32)))
        self.assertTrue(np.isfinite(confidence))
        self.assertEqual(predictor.call_shapes, [(1, 6, 1024)])

        predictor.call_shapes.clear()
        batched = tte.embed_batch_core(["ACDE", "AC"])
        self.assertEqual([tuple(item[0].shape) for item in batched], [(4, 1024), (2, 1024)])
        self.assertEqual(predictor.call_shapes, [(1, 4, 1024), (1, 2, 1024)])


if __name__ == "__main__":
    unittest.main()
