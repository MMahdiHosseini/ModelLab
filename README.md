# ModelLab — پلتفرم آمادهٔ آپلود، تست و ارزیابی مدل (Streamlit)

یک پلتفرم کامل با تم **dark / modern** (مشکی + سبز + کمی سفید، الهام‌گرفته از تصویر مرجع) که در آن می‌توانید مدل آموزش‌دیدهٔ خودتان را **آپلود کنید، به آن ورودی بدهید و خروجی را ببینید، آموزش را ثبت و ارزیابی کنید و چند مدل را با هم مقایسه کنید.**

## امکانات

| صفحه | کارکرد |
|---|---|
| **Models** | آپلود مدل (TorchScript / ONNX / state_dict)، کارت‌های مدل، صفحهٔ جزئیات با KPI (Loss, Accuracy, Inference speed, Classes, Params)، بنچمارک سرعت، دانلود وزن‌ها، دیالوگ «Copy code to use it» |
| **Playground** | آپلود تصویر (چندتایی / دوربین) یا نوشتن متن، مشاهدهٔ مستقیم خروجی، اسلایدر Confidence، Top‑K، JSON خروجی، پیش‌بینی دسته‌ای از CSV |
| **Experiments** | ثبت Loss / Accuracy / F1 / Precision / Recall / LR در هر Epoch، نمودارهای آموزش، مقایسهٔ چند run، حالت **Live** (رفرش خودکار هنگام آموزش)، ایمپورت run از CSV |
| **Evaluation** | ارزیابی با دیتاست (zip تصویر یا CSV متن) یا فایل پیش‌بینی؛ **Confusion Matrix**، **ROC** و **PR** (per‑class / micro / macro)، گزارش per‑class، پرتکرارترین خطاها |
| **Compare** | مقایسهٔ چند مدل در **یک نمودار**: منحنی‌های آموزش، ROC، PR، نمودار میله‌ای/رادار متریک‌ها، جدول با بهترین مقدار هر ستون، Confusion Matrixهای کنار هم |
| **TensorBoard** | اجرای سرور TensorBoard از داخل برنامه + نمایش embed شده + نمایشگر داخلی Training Curves (بدون نیاز به سرور) |
| **Documentation** | راهنمای داخل برنامه |

**ثبت خودکار Epochها در PyTorch:** تابع `core.autolog.fit()` حلقهٔ آموزش را اجرا می‌کند و در هر epoch ‏`train/val loss, acc, F1, precision, recall, lr, epoch_time` را هم در Experiment Tracker و هم در TensorBoard می‌نویسد؛ بهترین checkpoint را به TorchScript خروجی می‌گیرد، در رجیستری ثبت و ارزیابی می‌کند.

**انیمیشن‌ها:** ورود مرحله‌ای صفحه‌ها، count‑up اعداد KPI (فقط CSS)، پر شدن progress bar، «رسم شدن» خطوط نمودار، افکت اسکن روی تصویر ورودی، میله‌های احتمال انیمیشنی، پالس لوگو و badge، سایه و حرکت هنگام hover، glow پس‌زمینه (با احترام به `prefers-reduced-motion`).

## ساختار فایل‌ها

```
modellab/
├── app.py                     # نقطهٔ ورود: تم، سایدبار، ناوبری
├── requirements.txt
├── .streamlit/config.toml     # تم Streamlit (dark + سبز)
├── assets/style.css           # CSS اختصاصی (رنگ‌ها، کارت‌ها، انیمیشن‌ها)
├── core/                      # منطق بدون وابستگی به UI
│   ├── config.py              # مسیرها و ثابت‌ها (MODELLAB_DATA_DIR ...)
│   ├── registry.py            # رجیستری فایلی مدل‌ها + ذخیرهٔ ارزیابی
│   ├── inference.py           # بارگذاری مدل (TorchScript/ONNX/state_dict) و پیش‌پردازش
│   ├── tracking.py            # Run.log_epoch → metrics.jsonl + TensorBoard
│   ├── autolog.py             # fit(): آموزش PyTorch با ثبت خودکار epoch
│   ├── metrics.py             # Confusion matrix / ROC / PR / F1 ...
│   ├── dataset.py             # خواندن zip تصویر و CSV متن
│   ├── tensorboard_utils.py   # start/stop TensorBoard + خواندن scalarها
│   └── demo.py                # دادهٔ دمو (آموزش ۴ مدل کوچک)
├── ui/                        # charts.py, components.py, panels.py, dialogs.py, state.py, snippets.py
├── views/                     # models.py, playground.py, experiments.py, evaluation.py, compare.py, tensorboard.py, docs.py
├── examples/train_example.py  # نمونهٔ آموزش با ثبت خودکار
├── tests/                     # pytest
└── data/                      # (خودکار) models/ runs/ tensorboard/
```

## نصب و اجرا

```bash
cd modellab
python -m venv .venv && source .venv/bin/activate      # ویندوز: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

مرورگر روی `http://localhost:8501` باز می‌شود. برای دیدن همه‌چیز بدون مدل شخصی: **Models ← Demo data ← Train demo models** (حدود ۲۰ ثانیه روی CPU).

> نسخهٔ تست‌شده: Python 3.13، Streamlit 1.67، PyTorch 2.15. حداقل Streamlit ‏1.50 (به `width="stretch"` نیاز است).
> فونت DM Sans از Google Fonts بارگذاری می‌شود؛ بدون اینترنت از فونت سیستم استفاده می‌شود.

## آپلود مدل خودتان

۱. مدل را خروجی بگیرید:

```python
model.eval()
example = torch.randn(1, 3, 224, 224)
torch.jit.trace(model, example).save("weights.pt")                     # TorchScript
torch.onnx.export(model, example, "weights.onnx", input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}})                 # یا ONNX
```

۲. **Models ← Upload model** را بزنید، وظیفه (تصویر/متن) و فرمت را انتخاب کنید، وزن‌ها، نام کلاس‌ها و تنظیمات پیش‌پردازش (اندازه، کانال، mean/std؛ برای متن: `vocab.json`، max_len) را وارد کنید. مدل با یک inference آزمایشی اعتبارسنجی و سرعتش اندازه‌گیری می‌شود.

- **state_dict**: فایل `model_def.py` با تابع `build_model()` هم لازم است. *این فایل روی همین ماشین اجرا می‌شود؛ فقط کد مورد اعتماد آپلود کنید.*
- در `model_def.py` می‌توانید `preprocess_image(PIL)->ndarray(1,C,H,W)` یا `preprocess_text(str)->ndarray(1,L)` تعریف کنید تا پیش‌پردازش پیش‌فرض را جایگزین کنید.
- خروجی مدل می‌تواند logits، احتمال یا یک خروجی sigmoid (دودویی) باشد (`auto` تشخیص می‌دهد).

## ثبت خودکار Epochها

```python
from core.autolog import fit

result = fit(model, train_loader, val_loader, epochs=20,
             optimizer=torch.optim.Adam(model.parameters(), 1e-3),
             run_name="my-cnn", class_names=["cat", "dog"],
             register={"name": "my-cnn", "task": "image-classification",
                       "input_size": [64, 64], "channels": 3,
                       "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]})
```

یا در حلقهٔ آموزش خودتان:

```python
from core.tracking import Run
with Run("my-experiment", params={"lr": 1e-3}) as run:
    for epoch in range(1, 21):
        ...
        run.log_epoch(epoch, train_loss=tl, val_loss=vl, val_acc=va, val_f1=f1)
```

نام‌هایی که با `train_`/`val_`/`test_` شروع یا به `_train`/`_val` ختم شوند خودکار در یک نمودار گروه می‌شوند. اجرای نمونه: `python examples/train_example.py` (در Experiments گزینهٔ **Live** را روشن کنید).

## ارزیابی

- **مدل تصویری:** یک `.zip` با یک پوشه برای هر کلاس (نام پوشه = نام کلاس): `cat/1.png, dog/7.jpg …` (فایل‌ها در حافظه خوانده می‌شوند، چیزی extract نمی‌شود).
- **مدل متنی:** `.csv` با ستون متن و ستون برچسب (نام کلاس یا اندیس).
- **فایل پیش‌بینی:** `.csv` با ستون برچسب و ستون‌های `prob_<class>`.
- فایل‌های نمونهٔ دمو را از دیالوگ **Demo data** دانلود کنید (`digits_eval.zip`, `sentiment_eval.csv`).

## تنظیمات (متغیر محیطی)

| متغیر | پیش‌فرض | توضیح |
|---|---|---|
| `MODELLAB_DATA_DIR` | `./data` | محل ذخیرهٔ مدل‌ها، runها و لاگ TensorBoard |
| `MODELLAB_TB_PORT` | `6006` | پورت TensorBoard |
| `MODELLAB_TB_URL` | `http://localhost:<port>` | آدرس عمومی TensorBoard (هنگام دیپلوی روی سرور/Docker) |

برای تغییر رنگ‌ها، متغیرهای `:root` در بالای `assets/style.css` و `PALETTE` در `ui/charts.py` را عوض کنید.

## تست

```bash
pip install pytest
python -m pytest tests -q      # ۱۳ تست: متریک‌ها، tracking، سه backend، dataset، fit()
```

## محدودیت‌ها و نکات

- نسخهٔ فعلی **طبقه‌بندی** (تصویر/متن) را پوشش می‌دهد؛ تشخیص اشیاء/سگمنتیشن نیاز به افزودن وظیفهٔ جدید در `core/inference.py` و `ui/panels.py` دارد.
- پلتفرم تک‌کاربره و فایل‌محور است (بدون دیتابیس/لاگین)؛ برای استفادهٔ چندکاربره پشت reverse proxy با احراز هویت قرار دهید.
- اگر آموزش را در پروسهٔ دیگری (مثلاً روی GPU سرور) انجام می‌دهید، فقط `MODELLAB_DATA_DIR` را روی همان پوشه تنظیم کنید؛ UI فقط فایل‌ها را می‌خواند.
