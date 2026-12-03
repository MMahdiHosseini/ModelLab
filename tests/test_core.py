import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

from core import dataset, demo, registry, tracking
from core.autolog import export_torchscript, fit
from core.inference import ModelRunner, encode_text, to_probs
from core.metrics import compute_report, predictions_to_arrays


def _meta(name, backend, **kw):
    base = dict(id=registry.new_model_id(name), name=name, task="image-classification", backend=backend, weights_file="weights.pt",
                class_names=["a", "b", "c"], input_size=[8, 8], channels=1, mean=[0.0], std=[1.0], output_type="logits")
    base.update(kw)
    return registry.ModelMeta(**base)


def test_to_probs_variants():
    assert np.allclose(to_probs([[2.0, 1.0]]).sum(1), 1)
    assert to_probs([[0.2, 0.8]]).tolist() == [[0.2, 0.8]]                  # auto -> probabilities
    assert to_probs([0.0, 3.0]).shape == (2, 2)                             # single sigmoid output
    assert np.allclose(to_probs([[0.5]], "logits")[0], [0.3775, 0.6225], atol=1e-3)


def test_encode_text_pads_and_unknown():
    ids = encode_text("Hello unknown WORLD", {"hello": 5, "world": 6}, 5, True, 0, 1)
    assert ids.tolist() == [5, 1, 6, 0, 0]


def test_metrics_report_and_edge_cases():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    p = rng.random((200, 3)); p[np.arange(200), y] += 0.8; p /= p.sum(1, keepdims=True)
    rep = compute_report(y, p, ["a", "b", "c"])
    assert rep["confusion"].sum() == 200 and rep["summary"]["accuracy"] > 0.8
    assert {"micro", "macro", "a"} <= set(rep["roc"]) and {"micro", "macro", "b"} <= set(rep["pr"])
    # a class that never appears must not crash
    rep2 = compute_report(np.zeros(5, int), np.tile([0.7, 0.2, 0.1], (5, 1)), ["a", "b", "c"])
    assert rep2["summary"]["accuracy"] == 1.0
    with pytest.raises(ValueError):
        compute_report(y, p, ["a", "b"])


def test_predictions_file_parsing():
    df = pd.DataFrame({"label": ["x", "y", "x"], "prob_x": [0.9, 0.2, 0.6], "prob_y": [0.1, 0.8, 0.4]})
    y, p, names = predictions_to_arrays(df, "label")
    assert names == ["x", "y"] and y.tolist() == [0, 1, 0] and p.shape == (3, 2)


def test_tracking_run_roundtrip_and_grouping():
    with tracking.Run("unit", {"lr": 0.1}, total_epochs=3, tensorboard=True) as run:
        for e in range(1, 4):
            run.log_epoch(e, train_loss=1 / e, val_loss=1.2 / e, val_acc=0.5 + 0.1 * e, bad=float("nan"))
    df = tracking.load_metrics(run.id)
    assert len(df) == 3 and pd.isna(df["bad"]).all()
    assert tracking.get_run(run.id)["status"] == "finished"
    assert tracking.best_epoch(df)["epoch"] == 3
    g = tracking.group_metrics(list(df.columns))
    assert g["loss"] == {"train": "train_loss", "val": "val_loss"} and g["acc"] == {"val": "val_acc"}
    assert tracking.split_metric("acc/train") == ("acc", "train")
    tracking.delete_run(run.id)
    assert tracking.get_run(run.id) is None


def test_failed_run_status():
    with pytest.raises(RuntimeError):
        with tracking.Run("boom", tensorboard=False) as run:
            raise RuntimeError("x")
    assert tracking.get_run(run.id)["status"] == "failed"


@pytest.mark.parametrize("backend", ["torchscript", "onnx", "pytorch"])
def test_runner_all_backends(tmp_path, backend):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Flatten(), nn.Linear(64, 3)).eval()
    ex = torch.rand(1, 1, 8, 8)
    kw = {}
    if backend == "torchscript":
        export_torchscript(net, ex, tmp_path / "w.pt")
    elif backend == "onnx":
        pytest.importorskip("onnx")
        torch.onnx.export(net, ex, str(tmp_path / "w.pt"), input_names=["x"], output_names=["y"], dynamo=False)
    else:
        torch.save(net.state_dict(), tmp_path / "w.pt")
        (tmp_path / "model_def.py").write_text("import torch.nn as nn\ndef build_model():\n    return nn.Sequential(nn.Flatten(), nn.Linear(64, 3))\n")
        kw["model_def"] = tmp_path / "model_def.py"
    meta = registry.register_model(_meta(f"t-{backend}", backend), tmp_path / "w.pt", **kw)
    r = ModelRunner(meta)
    img = Image.fromarray((np.random.rand(20, 20) * 255).astype("uint8"))
    probs = r.predict_image(img)
    assert probs.shape == (3,) and abs(probs.sum() - 1) < 1e-5
    with torch.no_grad():  # same result as running the torch model directly
        expect = torch.softmax(net(torch.from_numpy(r.preprocess_image(img))), 1)[0].numpy()
    assert np.allclose(probs, expect, atol=1e-4)
    assert r.predict_many([img] * 5).shape == (5, 3) and r.benchmark(n=3, warmup=1) > 0
    registry.delete_model(meta.id)


def test_custom_preprocess_hook_and_text_model(tmp_path):
    vocab = {"<pad>": 0, "<unk>": 1, "good": 2, "bad": 3}
    net = demo.BagOfEmbeddings(len(vocab), 4, 2).eval()
    export_torchscript(net, torch.ones(1, 6, dtype=torch.long), tmp_path / "w.pt")
    meta = _meta("txt", "torchscript", task="text-classification", class_names=["neg", "pos"], max_len=6)
    registry.register_model(meta, tmp_path / "w.pt", vocab=json.dumps(vocab).encode())
    r = ModelRunner(meta)
    assert r.predict_text("good good bad").shape == (2,) and r.token_stats("good zzz") == (1, 2)


def test_registry_eval_roundtrip():
    meta = registry.register_model(_meta("ev", "torchscript"), b"x")
    registry.save_eval(meta.id, np.array([0, 1]), np.array([[.9, .1, 0], [.2, .7, .1]]), {"accuracy": 1.0})
    y, p = registry.load_eval(meta.id)
    assert y.tolist() == [0, 1] and registry.get_model(meta.id).eval_summary["accuracy"] == 1.0
    registry.delete_model(meta.id)
    assert registry.get_model(meta.id) is None


def test_zip_and_csv_readers():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for cls in ("a", "b"):
            for i in range(2):
                b = io.BytesIO(); Image.new("RGB", (4, 4)).save(b, "PNG"); z.writestr(f"data/{cls}/{i}.png", b.getvalue())
        z.writestr("data/zzz/0.png", b.getvalue())          # unknown folder is ignored
        z.writestr("__MACOSX/a/._0.png", b"junk")
    imgs, y, info = dataset.read_image_zip(io.BytesIO(buf.getvalue()), ["a", "b"])
    assert len(imgs) == 4 and y.tolist() == [0, 0, 1, 1] and "zzz" in info["unknown_folders"]
    with pytest.raises(ValueError):
        dataset.read_image_zip(io.BytesIO(buf.getvalue()), ["x", "y"])
    texts, y2, _ = dataset.read_text_csv(pd.DataFrame({"t": ["a", "b"], "l": ["Neg", "pos"]}), "t", "l", ["neg", "pos"])
    assert y2.tolist() == [0, 1]
    with pytest.raises(ValueError):
        dataset.read_text_csv(pd.DataFrame({"t": ["a"], "l": ["???"]}), "t", "l", ["neg", "pos"])


def test_fit_logs_every_epoch_and_registers():
    torch.manual_seed(0)
    (x, y), (xv, yv), _ = demo.digits_split()
    from torch.utils.data import DataLoader, TensorDataset
    tr = DataLoader(TensorDataset(torch.from_numpy(x[:300]), torch.from_numpy(y[:300])), batch_size=64, shuffle=True)
    va = DataLoader(TensorDataset(torch.from_numpy(xv[:100]), torch.from_numpy(yv[:100])), batch_size=64)
    net = nn.Sequential(nn.Flatten(), nn.Linear(64, 10))
    res = fit(net, tr, va, epochs=3, optimizer=torch.optim.Adam(net.parameters(), 1e-2), run_name="unit-fit",
              class_names=[str(i) for i in range(10)], verbose=False,
              register={"name": "unit-fit", "task": "image-classification", "input_size": [8, 8], "channels": 1, "mean": [0.0], "std": [1.0]})
    assert len(res.history) == 3 and {"train_loss", "val_loss", "val_acc", "val_f1", "lr"} <= set(res.history.columns)
    meta = registry.get_model(res.model_id)
    assert meta.run_id == res.run_id and meta.eval_summary["n"] == 100 and meta.latency_ms
    assert ModelRunner(meta).predict_image(Image.new("L", (8, 8))).shape == (10,)
