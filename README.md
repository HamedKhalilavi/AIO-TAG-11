# Fashion Vision AI — Intelligent Garment Condition Inspector

![Fashion Vision AI inspection demo](docs/images/inspection-demo.png)

**Category:** Deep Learning | Computer Vision | Image Classification

**iWISE AI Challenge 23.** The local judging demo predicts all four official conditions using a DeepFashion-trained CNN and an Inside Out check with Qwen3-VL. It also checks framing and explains when a reviewer should inspect the photo. The four-condition run classified 56 of 69 evaluation photos correctly, including 5 of 7 Inside Out photos. Start the Windows demo with `Start-Demo.cmd` from the extracted full archive. See the [judging and reproducibility guide](docs/judging.md) for the test design, results, and limits.

برای تحویل به تیم، `TAG-11-iWISE.zip` را همراه این مخزن در اختیار اعضا بگذارید. ZIP کامل وزن‌های Qwen و برنامهٔ اجرای محلی را دارد. اگر از مخزن Git اجرا می‌کنید، پوشهٔ `offline-runtime` را از ZIP کامل کنار `Start-Demo.cmd` بگذارید. [پاورپوینت](docs/Fashion-Vision-AI-iWISE.pptx) · [متن ارائه](docs/presentation-script.md) · [فرم سهم اعضای تیم](docs/submission-declaration.md)

Challenge Description

An online fashion store receives many clothing images every day. However, not every image is suitable for publication. A garment may be inside out, photographed from the back, or positioned in a way that makes it difficult to inspect.

The store needs an intelligent system that can identify how a garment is presented and flag unsuitable images for further review before publication.

Core Problem

Given an image of a garment, the model must classify its presentation condition into one of the following categories:

Properly Displayed: The garment is presented correctly and acceptably.
Inside Out: The inner side of the garment is visible.
Back Side: The garment is shown from its back side.
Poorly Positioned: The garment is positioned in an unsuitable, unclear, or disorganized manner.
The exact definition of each category must be established in the training data. In particular, the Back Side and Poorly Positioned categories should have clear, non-overlapping definitions.

Core Challenge

Participants must develop a deep learning-based computer vision model that recognizes garment presentation conditions from images. The model should learn the visual differences between the categories and generalize to previously unseen images.

Image diversity, annotation quality, variations across garment types, and suitable data augmentation strategies are important aspects of the challenge. Analyzing incorrect predictions can also help identify visually ambiguous cases and improve the model.

Hidden Test

Test images may vary in lighting, camera angle, background, garment type and size, and garment positioning.

The model must recognize garment conditions under these variations without requiring manual adjustments or image-specific rules.

Expected Output

For each image, the system should provide:

Predicted garment condition
Prediction confidence
Probability assigned to each category, when supported by the model
Final Goal

Build an intelligent computer vision system for automated clothing-image quality control that identifies unsuitable garment images and flags them for human review before publication.

---

## ساختار مهندسی پروژه (Project Architecture)

`main.py` آماده‌سازی داده، آموزش و ارزیابی CNN و آموزش مدل تشخیص کراپ را اجرا می‌کند. API و دستیار NEXORA از مسیر مشترک پیش‌بینی استفاده می‌کنند.

```text
TAG-11/
├── core/                         # هسته مرکزی و ماژول‌های کد پروژه
│   ├── __init__.py
│   ├── config.py                 # تنظیمات، مسیرها و هایپرپارامترها
│   ├── downloader.py             # لول ۱: دانلودر هوشمند و ادامه دانلود از Google Drive
│   ├── preprocess.py             # لول ۲: پاک‌سازی داده‌ها، تفکیک کلاس‌ها و تولید Splitها
│   ├── dataset.py                # پایپ‌لاین بارگذاری داده (PyTorch Dataset & DataLoader)
│   ├── model.py                  # معماری شبکه عصبی کانولوشنی (GarmentConditionCNN)
│   ├── crop.py                   # تشخیص کراپ با HOG و LinearSVC
│   ├── crop_data.py              # تطبیق عکس‌های DeepFashion با برچسب‌های نقاط لباس
│   ├── inference.py              # پیش‌بینی مشترک API و دستیار
│   ├── train.py                  # لول ۳: چرخه آموزش، محاسبه Loss و ذخیره بهترین Checkpoint
│   ├── evaluate.py               # لول ۴: ارزیابی مدل، ماتریس درهم‌ریختگی و خروجی گزارش‌ها
│   ├── legacy_tools.py           # ابزارهای تکمیلی و بازطراحی کدهای قبلی تیم (jj1, jj2)
│   ├── chatbot/                  # دستیار NEXORA و ابزارهای آن
│   └── utils.py                  # ابزارهای کمکی، ثبت لاگ، مصورسازی و تنظیم Seed
│
├── data/
│   ├── raw/                      # محل داده‌های دانلودشده
│   └── cleaned/real/             # تصاویر واقعی استانداردشده و CSVهای تفکیک‌شده
│       ├── images/
│       ├── dataset_manifest.csv
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── model/                        # پوشه ذخیره مدل نهایی و خروجی‌های ارزیابی
│   ├── garment_classifier_best.pth      # بهترین وزن‌های آموزش‌دیده مدل
│   ├── garment_classifier_latest.pth    # آخرین چک‌پوینت ثبت‌شده
│   ├── clothing_model.pkl              # وزن‌های مدل تشخیص کراپ
│   ├── crop_evaluation.json            # ارزیابی کراپ به تفکیک بنچمارک
│   ├── confusion_matrix.png             # تصویر نمودار ماتریس درهم‌ریختگی
│   ├── training_curves.png              # نمودار روند تغییرات Loss و Accuracy
│   ├── evaluation_metrics.json          # مقادیر عددی F1, Precision, Recall, Accuracy
│   ├── classification_report.txt        # گزارش جامع و تفکیکی عملکرد به ازای هر کلاس
│   └── predictions_summary.csv          # پیش‌بینی‌ها، ضریب اطمینان و احتمال هر کلاس
│
├── docs/images/                  # تصویر داشبورد برای README
├── logs/                         # لاگ‌های اجرای پایپ‌لاین
├── main.py                       # اسکریپت هماهنگ‌کننده اجرای کل مراحل (End-to-End Runner)
├── model.py                      # ورودی مستقل برای آموزش و اجرای مدل کراپ
├── api.py                        # API بارگذاری و پیش‌بینی عکس
├── chat.py                       # اجرای دستیار در ترمینال
├── requirements.txt              # وابستگی‌های پایتون برای پایپ‌لاین و ابزارهای دانلود
└── README.md                     # راهنمای جامع پروژه
```

---

## مراحل ۴ گانه پروژه (Pipeline Levels)

### لول ۱: دانلود و اعتبارسنجی دیتاست (Dataset Verification & Resume Downloader)
- **منبع داده:** پوشه Google Drive دیتاست DeepFashion به شناسه `0B7EVK8r0v71pQ2FuZ0k0QnhBQnc`.
- **مدیریت داده‌های موجود:** داده‌های دانلودشده از مسیر قبلی به `data/raw/` منتقل شده و با شناسه و حجم فایل‌ها چک می‌شوند.
- **قابلیت ادامه دانلود:** کد می‌تواند فایل‌های باقی‌مانده را با مکانیزم قطعه‌بندی (Chunked) و فایل‌های موقت `.part` و دور زدن صفحات هشدار آنتی‌ویروس گوگل درایو در صورت نیاز ادامه دهد.

### لول ۲: تمیز کردن، پیش‌پردازش و آماده‌سازی داده‌ها (Data Preprocessing & Splitting)
- از تصاویر واقعی In-shop برای سه کلاس استفاده می‌شود. عکس روبه‌روی کامل برچسب `properly_displayed`، عکس پشت کامل برچسب `back_side` و عکس دارای نقاط لباس خارج از کادر برچسب `poorly_positioned` می‌گیرد.
- برای کلاس `inside_out` یا اضافه‌کردن عکس‌های برچسب‌خورده به کلاس‌های موجود، یک CSV با ستون‌های `filepath,label` به `--real-manifest` بدهید. مسیرهای نسبی از پوشهٔ خود CSV خوانده می‌شوند. اگر چند عکس از یک لباس دارید، برایشان مقدار یکسانی در ستون اختیاری `group` ثبت کنید. اگر CSV ستون `source_type` دارد، فقط ردیف‌های `real_photo` استفاده می‌شوند.
- هر تصویر در ابعاد ۱۲۸×۱۲۸ برای ورودی مدل آماده می‌شود. عکس‌های یک لباس در یکی از سه بخش آموزش، اعتبارسنجی یا آزمون قرار می‌گیرند. سهم هر بخش حدود ۷۱٪، ۱۴٪ و ۱۴٪ است.

### لول ۳: آموزش مدل (Model Training)
- شبکهٔ `GarmentConditionCNN` چهار بلوک کانولوشنی با ۴۸، ۹۶، ۱۹۲ و ۳۲۰ کانال دارد. برچسب‌های قابل پیش‌بینی همراه با هر چک‌پوینت ذخیره می‌شوند.
- بهینه‌ساز AdamW با زمان‌بندی یادگیری Cosine Annealing و مکانیزم Early Stopping.
- ذخیره بهترین مدل بر اساس بیشترین دقت روی داده‌های اعتبارسنجی در مسیر `model/garment_classifier_best.pth`.

### لول ۴: ارزیابی مدل (Model Evaluation)
- بارگذاری وزن‌های مدل بهینه‌شده از پوشه `model/`.
- ارزیابی دقیق روی داده‌های تست (`test.csv`) و محاسبه:
  - دقت کلی (Overall Test Accuracy)
  - معیارهای Precision، Recall و F1-Score (به‌صورت Macro و Weighted)
  - گزارش ارزیابی متنی در `model/classification_report.txt`
  - رسم و ذخیره ماتریس درهم‌ریختگی در `model/confusion_matrix.png`
  - ذخیره پیش‌بینی هر تصویر به همراه ضریب اطمینان (Confidence) و بردار احتمالات در `model/predictions_summary.csv`.

---

## نحوه اجرا (How to Run)

از ریشهٔ پروژه، وابستگی‌ها را در یک محیط مجازی نصب کنید:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

مخزن شامل وزن‌های قابل استفاده و گزارش ارزیابی هر دو مدل در `model/` و فهرست و تقسیم‌بندی داده‌های واقعی در `data/cleaned/real/` است. پیش‌پردازش، عکس‌ها را از آرشیوهای DeepFashion در همان پوشه آماده می‌کند.

برای آماده‌سازی یک کلون تازه، فایل `img_iuv.zip` را در `data/raw/In-shop Clothes Retrieval Benchmark/Anno/densepose/` و `list_landmarks_inshop.txt` را در پوشهٔ `Anno/` همان بنچمارک قرار دهید. مسیر عکس‌ها در فایل‌های تقسیم داده نسبت به `data/cleaned/` است.

### اجرای تمام مراحل پروژه به صورت یکپارچه (End-to-End)
دستور زیر داده‌ها را بررسی می‌کند، CNN را روی عکس‌های واقعی آموزش و ارزیابی می‌کند و مدل کراپ را با بنچمارک‌های قابل استفاده آموزش می‌دهد.
```powershell
python main.py
```

### اجرای مرحله‌ای

```powershell
# فقط بررسی و اعتبارسنجی دیتاست
python main.py --stage download

# در صورت تمایل به دانلود ادامه‌ی فایل‌های دانلودی از گوگل درایو
python main.py --stage download --download-missing

# دانلود متادیتا و حاشیه‌نویسی‌ها
python main.py --stage download --download-missing --metadata-only

# فقط تمیز کردن و پیش‌پردازش داده‌ها
python main.py --stage preprocess

# اضافه‌کردن عکس‌های واقعی برچسب‌خورده و آموزش
python main.py --stage train --real-manifest "path/to/real_photos.csv"

# فقط آموزش مدل
python main.py --stage train --epochs 10 --batch-size 32

# فقط ارزیابی مدل آموزش‌دیده
python main.py --stage evaluate
```

### تشخیص ناقص بودن کادر لباس

مدل HOG/LinearSVC از برچسب نقاط لباس برای تشخیص `complete` یا `cropped` استفاده می‌کند. داده‌های Category and Attribute، Consumer-to-shop، Fashion Landmark و In-shop از عکس و فایل landmarks همان بنچمارک خوانده می‌شوند. Fashion Synthesis از فهرست تصاویر اصلی `subset_index.tar.gz` و برچسب‌های منطبق Category استفاده می‌کند. هر عکس مشترک فقط یک بار وارد آموزش می‌شود.

```powershell
python main.py --stage crop --action check --require-all-datasets
python main.py --stage crop
python model.py --action predict --image "path/to/photo.jpg"
```

بررسی سخت‌گیرانه فقط وقتی موفق می‌شود که هر پنج بنچمارک برای هر دو برچسب دادهٔ قابل استفاده داشته باشند. گزارش آموزش تعداد تصاویر آزمون و امتیاز هر بنچمارک استفاده‌شده را در `model/crop_evaluation.json` ثبت می‌کند.

### API پیش‌بینی

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
curl.exe -F "file=@path/to/photo.jpg" http://127.0.0.1:8000/predict
```

دموی مرورگر در [127.0.0.1:8000/demo/](http://127.0.0.1:8000/demo/) اجرا می‌شود. `GET /health` کلاس‌های فعال و کلاس‌های پوشش‌داده‌نشده را برمی‌گرداند. `POST /predict` عکس JPG، PNG یا WebP را می‌پذیرد و وضعیت لباس، اطمینان، احتمال کلاس‌ها و تصمیم بازبینی انسانی را برمی‌گرداند. وقتی وزن‌های مدل کراپ موجود باشند، پاسخ شامل `crop_status` هم هست. دموی محلی به کلید API نیاز ندارد.

## NEXORA Assistant (multilingual chatbot)

A terminal assistant for fashion, styling and general questions. It reads project results from `model/evaluation_metrics.json`. The default interface is in British English and `--lang fa` selects Persian.

```powershell
python chat.py --lang fa
python main.py --stage chat
```

- `/skin 3 warm` sets your profile for colour advice. The offline assistant recognises garment and colour keywords in English, Arabic and Persian and saves drawings under `outputs/chat_images/`.
- `/classify "path to photo.jpg"` displays the local prediction, confidence, class probabilities and crop status when the crop model is available.
- `/image "path to photo.jpg" What colours suit me?` attaches a photo for online chat. Set `ANTHROPIC_API_KEY` in the environment to enable online chat. Attached photos are sent to the Claude API.
- `/help` lists the commands. Use `/lang <code|name>` to switch languages and `/new` to start a new conversation.

Install `cairosvg` and Cairo for PNG drawings. The default output is SVG. For terminals that need Arabic or Persian text reshaping, install `arabic-reshaper` and `python-bidi` and pass `--rtl-fix`. Set `CHATBOT_MODEL` or `CHATBOT_MAX_TOKENS` to override the online defaults.
