"""Code snippets shown in the 'Copy code to use it' dialog and the docs page."""
from __future__ import annotations

from core.registry import ModelMeta


def usage_code(m: ModelMeta) -> str:
    names = ", ".join(repr(c) for c in m.class_names[:12]) + (", ..." if m.num_classes > 12 else "")
    out_conv = "probs = torch.softmax(logits, dim=1)[0]" if m.output_type in ("logits", "auto") else "probs = logits[0]"
    if m.task == "image-classification":
        h, w = m.input_size
        pre = f'''from PIL import Image

CLASSES = [{names}]
MEAN, STD = {m.mean}, {m.std}

def preprocess(path):
    img = Image.open(path).convert({'"L"' if m.channels == 1 else '"RGB"'}).resize(({w}, {h}))
    x = np.asarray(img, dtype=np.float32){" / 255.0" if m.scale_255 else ""}
    x = x.reshape({h}, {w}, {m.channels})
    x = (x - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return x.transpose(2, 0, 1)[None]          # (1, {m.channels}, {h}, {w})
'''
        call = 'x = preprocess("image.png")'
    else:
        pre = f'''import re, json

CLASSES = [{names}]
VOCAB = json.load(open("vocab.json"))            # token -> id
MAX_LEN, PAD, UNK = {m.max_len}, {m.pad_id}, {m.unk_id}

def preprocess(text):
    toks = re.findall(r"\\w+", text{".lower()" if m.lowercase else ""})
    ids = [VOCAB.get(t, UNK) for t in toks][:MAX_LEN]
    ids += [PAD] * (MAX_LEN - len(ids))
    return np.array([ids], dtype=np.int64)       # (1, {m.max_len})
'''
        call = 'x = preprocess("this product is great")'
    if m.backend == "torchscript":
        load = 'model = torch.jit.load("weights.pt", map_location="cpu").eval()'
        run = f"with torch.inference_mode():\n    logits = model(torch.from_numpy(x))\n{out_conv}"
        imports = "import numpy as np\nimport torch"
    elif m.backend == "onnx":
        load = 'sess = ort.InferenceSession("weights.onnx")\nname = sess.get_inputs()[0].name'
        run = "logits = torch.from_numpy(sess.run(None, {name: x})[0])\n" + out_conv
        imports = "import numpy as np\nimport torch\nimport onnxruntime as ort"
    else:
        load = 'from model_def import build_model\nmodel = build_model()\nmodel.load_state_dict(torch.load("weights.pt", map_location="cpu", weights_only=True))\nmodel.eval()'
        run = f"with torch.inference_mode():\n    logits = model(torch.from_numpy(x))\n{out_conv}"
        imports = "import numpy as np\nimport torch"
    return f'''{imports}

{pre}
{load}

{call}
{run}
print(CLASSES[int(probs.argmax())], float(probs.max()))
'''


QUICKSTART_TRACKING = '''from core.tracking import Run

with Run("my-experiment", params={"lr": 1e-3, "batch_size": 64}) as run:
    for epoch in range(1, 21):
        # ... your training / validation code ...
        run.log_epoch(epoch, train_loss=train_loss, val_loss=val_loss,
                      train_acc=train_acc, val_acc=val_acc, val_f1=val_f1)
'''

QUICKSTART_AUTOLOG = '''from core.autolog import fit

result = fit(
    model, train_loader, val_loader,
    epochs=20,
    optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
    run_name="my-cnn",
    class_names=["cat", "dog"],
    register={"name": "my-cnn", "task": "image-classification",
              "input_size": [64, 64], "channels": 3,
              "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
)
print(result.run_id, result.model_id)
'''

EXPORT_TORCHSCRIPT = '''model.eval()
example = torch.randn(1, 3, 224, 224)           # an input with the same shape as at inference time
torch.jit.trace(model, example).save("weights.pt")

# or ONNX
torch.onnx.export(model, example, "weights.onnx", input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}})
'''
