import streamlit as st

from ui.components import page_header, section
from ui.snippets import EXPORT_TORCHSCRIPT, QUICKSTART_AUTOLOG, QUICKSTART_TRACKING

page_header("Documentation", "Everything you need to bring your own model.")

t1, t2, t3, t4 = st.tabs(["Upload a model", "Track training", "Evaluate", "Folder layout"])

with t1:
    section("Supported formats")
    st.markdown("""
- **TorchScript** (`.pt`) — `torch.jit.trace` / `torch.jit.script`. Works on its own, no source code needed.
- **ONNX** (`.onnx`) — run with onnxruntime.
- **state_dict + `model_def.py`** — `model_def.py` must define `build_model()`; the weights are loaded with `weights_only=True`.
  It may also define `preprocess_image(PIL.Image) -> ndarray (1,C,H,W)` or `preprocess_text(str) -> ndarray (1,L)` to replace the default pre-processing.
""")
    st.code(EXPORT_TORCHSCRIPT, language="python")
    section("Pre-processing")
    st.markdown("""
**Images:** convert to RGB/grayscale → resize to *H×W* → divide by 255 (optional) → `(x − mean) / std` → NCHW float32.
**Text:** lowercase → tokens = `\\w+` → ids from `vocab.json` (unknown → UNK) → truncate / pad to *max length* → int64 `(1, L)`.
**Output:** logits, probabilities, or a single sigmoid output (binary) — `auto` detects which.
""")
with t2:
    section("Automatic logging with PyTorch")
    st.code(QUICKSTART_AUTOLOG, language="python")
    st.markdown("`fit()` logs `train_loss, train_acc, val_loss, val_acc, val_f1, val_precision, val_recall, lr, epoch_time` every epoch, "
                "writes TensorBoard scalars + PR curves, exports the best checkpoint to TorchScript and evaluates it.")
    section("Manual logging")
    st.code(QUICKSTART_TRACKING, language="python")
    st.markdown("Metric names starting/ending with `train`, `val`, `test` (e.g. `val_loss`, `acc/train`) are grouped into one chart automatically.")
with t3:
    st.markdown("""
**Image models:** a `.zip` with one folder per class — the folder name must equal the class name.
**Text models:** a `.csv` with a text column and a label column (class name or index).
**Predictions file:** a `.csv` with a label column and `prob_<class>` columns, if you evaluated elsewhere.

You get accuracy, macro F1 / precision / recall, AUC, average precision, log-loss, the confusion matrix, one-vs-rest ROC and PR curves (per class, micro and macro).
""")
with t4:
    st.code("""data/
├── models/<id>/   meta.json  weights.pt  vocab.json  model_def.py  eval.npz
├── runs/<id>/     meta.json  metrics.jsonl
└── tensorboard/<run>/   events.out.tfevents.*
""", language="text")
    st.caption("Change the location with the MODELLAB_DATA_DIR environment variable.")
