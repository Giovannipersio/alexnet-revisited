"""Check the training pieces and the phase 2 summary on tiny CPU problems."""

import functools
import itertools
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from config import OptimizerConfig, OverfitTrainConfig, TrainingConfig, load_config
from overfit import label_entropy, summarize
from records import write_csv, write_json
from train import (
    REPO_ROOT,
    MetricRow,
    build_optimizer,
    build_scheduler,
    center_input,
    check_same_config,
    evaluate,
    run_steps,
    validate,
)


def _tiny_model() -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(3, 4, 3), nn.Flatten(), nn.Linear(4, 2))


def _optimizer_config(*, decay_biases: bool) -> OptimizerConfig:
    return OptimizerConfig(
        lr=0.01, momentum=0.9, weight_decay=5e-4, decay_biases=decay_biases
    )


def _ids(params: list[torch.Tensor]) -> set[int]:
    return {id(param) for param in params}


def test_build_optimizer_decays_only_weights() -> None:
    model = _tiny_model()
    weights, biases = build_optimizer(
        model, _optimizer_config(decay_biases=False)
    ).param_groups
    assert _ids(weights["params"]) == _ids([model[0].weight, model[2].weight])
    assert _ids(biases["params"]) == _ids([model[0].bias, model[2].bias])
    assert weights["weight_decay"] == pytest.approx(5e-4)
    assert biases["weight_decay"] == 0.0
    for group in (weights, biases):
        assert group["lr"] == pytest.approx(0.01)
        assert group["momentum"] == pytest.approx(0.9)


def test_build_optimizer_can_decay_biases() -> None:
    _, biases = build_optimizer(
        _tiny_model(), _optimizer_config(decay_biases=True)
    ).param_groups
    assert biases["weight_decay"] == pytest.approx(5e-4)


def test_center_input_crops_the_center_and_subtracts_the_mean() -> None:
    images = torch.zeros(1, 3, 256, 256, dtype=torch.uint8)
    images[..., 16:240, 16:240] = 200
    mean = torch.tensor([100.0, 50.0, 0.0], dtype=torch.float64)
    inputs = center_input(images, mean)
    assert inputs.shape == (1, 3, 224, 224)
    assert inputs.dtype == torch.float32
    expected = torch.tensor([100.0, 150.0, 200.0]).view(1, 3, 1, 1).expand_as(inputs)
    torch.testing.assert_close(inputs, expected)


def test_evaluate_uses_eval_mode_and_exact_counts() -> None:
    # Dropout is the identity in eval mode, so the inputs act as logits.
    logits = torch.tensor([[2.0, 0.0], [0.0, 1.0], [3.0, 0.0]])
    labels = torch.tensor([0, 1, 1])
    loss, top1 = evaluate(nn.Dropout(p=0.5), logits, labels)
    assert loss == pytest.approx(F.cross_entropy(logits, labels).item())
    assert top1 == pytest.approx(2 / 3)


def test_run_steps_yields_every_eval_and_lowers_the_loss() -> None:
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    inputs, labels = torch.randn(8, 4), torch.arange(8) % 3
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    rows = list(
        run_steps(
            model,
            optimizer,
            itertools.repeat((inputs, labels), 20),
            eval_every=5,
            evaluate_fn=functools.partial(evaluate, model, inputs, labels),
        )
    )
    assert [row.step for row in rows] == [5, 10, 15, 20]
    assert rows[-1].eval_loss < rows[0].eval_loss
    assert all(row.lr == pytest.approx(0.5) for row in rows)
    seconds = [row.train_seconds for row in rows]
    assert seconds == sorted(seconds)


def test_write_csv_replaces_the_file(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    path.write_text("old\n", encoding="utf-8")
    rows = [
        MetricRow(0, 0.01, math.nan, 6.9, 0.0, 0.0),
        MetricRow(25, 0.01, 4.0, 3.5, 0.25, 1.5),
    ]
    write_csv(path, rows)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "step,lr,train_loss,eval_loss,eval_top1,train_seconds",
        "0,0.01,nan,6.9,0.0,0.0",
        "25,0.01,4.0,3.5,0.25,1.5",
    ]
    assert list(tmp_path.iterdir()) == [path]


def test_write_json_stores_paths_in_posix_form(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    write_json(path, {"root": Path("D:/imagenet-1k") / "data"})
    assert '"root": "D:/imagenet-1k/data"' in path.read_text(encoding="utf-8")
    assert list(tmp_path.iterdir()) == [path]


def test_label_entropy_of_two_balanced_classes_is_ln2() -> None:
    assert label_entropy(torch.tensor([0, 0, 5, 5])) == pytest.approx(math.log(2))


def test_summarize_reports_the_criterion_and_speed_after_warm_up() -> None:
    rows = [
        MetricRow(0, 0.01, math.nan, 6.9, 0.0, 0.0),
        MetricRow(25, 0.01, 1.0, 0.5, 0.9, 5.0),
        MetricRow(50, 0.01, 0.1, 0.005, 1.0, 7.0),
        MetricRow(75, 0.01, 0.1, 0.02, 1.0, 9.0),
    ]
    config = OverfitTrainConfig(
        steps=75, eval_every=25, target_loss=0.01, target_top1=1.0
    )
    summary = summarize(rows, config, batch_size=128)
    assert summary["first_step_meeting_criterion"] == 50
    assert summary["criterion_met_at_end"] is False
    # Steps 26 to 75 took 4 s; the first 25 are warm-up.
    assert summary["step_ms"] == pytest.approx(80.0)
    assert summary["images_per_second"] == pytest.approx(1600.0)


def test_build_scheduler_reduces_the_lr_at_most_three_times() -> None:
    config = load_config(REPO_ROOT / "configs" / "subset100.yaml", TrainingConfig)
    optimizer = torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=config.optimizer.lr)
    scheduler = build_scheduler(optimizer, config.schedule)
    lrs = [config.optimizer.lr]
    for _ in range(200):
        scheduler.step(0.5)  # the error never improves
        lrs.append(optimizer.param_groups[0]["lr"])
    reductions = sum(after < before for before, after in itertools.pairwise(lrs))
    assert reductions == 3
    assert lrs[-1] == pytest.approx(1e-5)


def test_validate_counts_top1_and_top5_hits() -> None:
    # Flattening (N, 3, 1, 2) inputs turns the six pixel values into logits.
    logits = torch.tensor(
        [[5.0, 4, 3, 2, 1, 0], [5.0, 4, 3, 2, 1, 0], [5.0, 4, 3, 2, 1, 0]]
    )
    labels = torch.tensor([0, 4, 5])
    pixels = logits.to(torch.uint8).view(3, 3, 1, 2)
    batches = [
        (pixels[:2], torch.zeros(2, 3), labels[:2]),
        (pixels[2:], torch.zeros(1, 3), labels[2:]),
    ]
    scores = validate(nn.Flatten(), batches, torch.zeros(3), torch.device("cpu"))
    assert scores.count == 3
    assert scores.top1_error == pytest.approx(2 / 3)
    assert scores.top5_error == pytest.approx(1 / 3)
    assert scores.loss == pytest.approx(F.cross_entropy(logits, labels).item())


def test_check_same_config_names_the_changed_keys() -> None:
    check_same_config({"seed": 0, "epochs": 10}, {"seed": 0, "epochs": 10})
    with pytest.raises(ValueError, match="epochs"):
        check_same_config({"seed": 0, "epochs": 10}, {"seed": 0, "epochs": 20})
