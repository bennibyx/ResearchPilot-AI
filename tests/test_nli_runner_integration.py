import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from researchpilot.evaluation.nli.benchmark import (
    NLIBenchmarkDataset,
)
from researchpilot.evaluation.nli.runner import run_evaluation


DATASET_PATH = Path("data/evaluation/nli/researchpilot_nli_v1.json")


class FakeOutput:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeCrossEncoder:
    def __init__(self, model_name, device):
        self.model_name = model_name
        self.device = device
        self.model = SimpleNamespace(
            config=SimpleNamespace(
                id2label={
                    0: "contradiction",
                    1: "entailment",
                    2: "neutral",
                },
                _commit_hash="test-revision",
            )
        )

    def predict(self, pairs, **kwargs):
        raise AssertionError("Test must replace predict with controlled output.")


class FakeCrossEncoderFactory:
    def __init__(self, predictions):
        self.predictions = predictions
        self.instance = None

    def __call__(self, model_name, device):
        self.instance = FakeCrossEncoder(model_name, device)
        self.instance.predict = lambda pairs, **kwargs: FakeOutput(
            self.predictions
        )
        return self.instance


def install_fake_cross_encoder(monkeypatch, factory):
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=factory),
    )


def make_correct_logits(dataset):
    label_to_index = {
        "contradiction": 0,
        "entailment": 1,
        "neutral": 2,
    }

    rows = []
    for example in dataset.examples:
        row = [-2.0, -2.0, -2.0]
        row[label_to_index[example.expected_label]] = 5.0
        rows.append(row)

    return rows


def test_run_evaluation_writes_valid_report(tmp_path, monkeypatch):
    dataset = NLIBenchmarkDataset.model_validate_json(
        DATASET_PATH.read_text(encoding="utf-8")
    )
    factory = FakeCrossEncoderFactory(make_correct_logits(dataset))
    install_fake_cross_encoder(monkeypatch, factory)
    monkeypatch.setattr(
        "researchpilot.evaluation.nli.runner.resolve_device",
        lambda: "cpu",
    )

    output_path = tmp_path / "reports" / "pilot.json"

    result = run_evaluation(
        dataset_path=DATASET_PATH,
        output_path=output_path,
        model_name="fake-nli-model",
        batch_size=2,
    )

    assert result == output_path
    assert output_path.is_file()
    assert factory.instance.model_name == "fake-nli-model"
    assert factory.instance.device == "cpu"

    report = json.loads(output_path.read_text(encoding="utf-8"))

    assert report["dataset_id"] == dataset.dataset_id
    assert report["dataset_version"] == dataset.version
    assert report["model_name"] == "fake-nli-model"
    assert report["model_revision"] == "test-revision"
    assert report["device"] == "cpu"
    assert report["batch_size"] == 2
    assert report["score_type"] == "raw_logits"
    assert report["probabilities_calibrated"] is False
    assert len(report["predictions"]) == len(dataset.examples)
    assert report["metrics"]["accuracy"] == 1.0
    assert report["metrics"]["total_examples"] == len(dataset.examples)


def test_run_evaluation_rejects_existing_report(tmp_path, monkeypatch):
    output_path = tmp_path / "existing.json"
    original_content = '{"keep": true}\n'
    output_path.write_text(original_content, encoding="utf-8")

    def unexpected_model_load(*args, **kwargs):
        raise AssertionError("Model must not load when report already exists.")

    install_fake_cross_encoder(monkeypatch, unexpected_model_load)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_evaluation(DATASET_PATH, output_path)

    assert output_path.read_text(encoding="utf-8") == original_content


def test_run_evaluation_rejects_invalid_batch_before_model_load(
    tmp_path,
    monkeypatch,
):
    def unexpected_model_load(*args, **kwargs):
        raise AssertionError("Model must not load for invalid batch size.")

    install_fake_cross_encoder(monkeypatch, unexpected_model_load)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        run_evaluation(
            DATASET_PATH,
            tmp_path / "report.json",
            batch_size=0,
        )


def test_run_evaluation_rejects_invalid_model_label_mapping(
    tmp_path,
    monkeypatch,
):
    class InvalidMappingModel(FakeCrossEncoder):
        def __init__(self, model_name, device):
            super().__init__(model_name, device)
            self.model.config.id2label = {
                0: "LABEL_0",
                1: "LABEL_1",
                2: "LABEL_2",
            }

    def factory(model_name, device):
        return InvalidMappingModel(model_name, device)

    install_fake_cross_encoder(monkeypatch, factory)
    monkeypatch.setattr(
        "researchpilot.evaluation.nli.runner.resolve_device",
        lambda: "cpu",
    )

    with pytest.raises(ValueError, match="Unexpected model labels"):
        run_evaluation(
            DATASET_PATH,
            tmp_path / "report.json",
        )

    assert not (tmp_path / "report.json").exists()
