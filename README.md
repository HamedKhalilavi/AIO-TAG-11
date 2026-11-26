# Fashion Vision AI — Intelligent Garment Condition Inspector

![Fashion Vision AI Dashboard](docs/images/dashboard.png)

**Category:** Deep Learning | Computer Vision | Image Classification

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

پروژه به صورت کاملاً ماژولار و استاندارد بازسازی شده است تا با اجرای فایل اصلی `main.py` تمامی مراحل ۴ گانه به‌صورت متوالی و خودکار اجرا شوند:

```text
TAG-11/
├── core/                         # هسته مرکزی و ماژول‌های کد پروژه
│   ├── __init__.py
│   ├── config.py                 # تنظیمات، مسیرها و هایپرپارامترها
│   ├── downloader.py             # لول ۱: دانلودر هوشمند و ادامه دانلود از Google Drive
│   ├── preprocess.py             # لول ۲: پاک‌سازی داده‌ها، تفکیک کلاس‌ها و تولید Splitها
│   ├── dataset.py                # پایپ‌لاین بارگذاری داده (PyTorch Dataset & DataLoader)
│   ├── model.py                  # معماری شبکه عصبی کانولوشنی (GarmentConditionCNN)
│   ├── train.py                  # لول ۳: چرخه آموزش، محاسبه Loss و ذخیره بهترین Checkpoint
│   ├── evaluate.py               # لول ۴: ارزیابی مدل، ماتریس درهم‌ریختگی و خروجی گزارش‌ها
│   ├── legacy_tools.py           # ابزارهای تکمیلی و بازطراحی کدهای قبلی تیم (jj1, jj2)
│   ├── chatbot/                  # دستیار NEXORA و ابزارهای آن
│   └── utils.py                  # ابزارهای کمکی، ثبت لاگ، مصورسازی و تنظیم Seed
│
├── data/
│   ├── raw/                      # محل داده‌های دانلودشده
│   └── cleaned/                  # داده‌های پیش‌پردازش‌شده، تصاویر استاندارد و CSVهای تفکیک‌شده
│       ├── images/               # تصاویر تفکیک‌شده به ۴ کلاس هدف
│       ├── dataset_manifest.csv
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── model/                        # پوشه ذخیره مدل نهایی و خروجی‌های ارزیابی
│   ├── garment_classifier_best.pth      # بهترین وزن‌های آموزش‌دیده مدل
│   ├── garment_classifier_latest.pth    # آخرین چک‌پوینت ثبت‌شده
│   ├── confusion_matrix.png             # تصویر نمودار ماتریس درهم‌ریختگی
│   ├── training_curves.png              # نمودار روند تغییرات Loss و Accuracy
│   ├── evaluation_metrics.json          # مقادیر عددی F1, Precision, Recall, Accuracy
│   ├── classification_report.txt        # گزارش جامع و تفکیکی عملکرد به ازای هر کلاس
│   └── predictions_summary.csv          # پیش‌بینی‌ها، ضریب اطمینان و احتمال هر کلاس
│
├── docs/images/                  # تصویر داشبورد برای README
├── experiments/keras/            # نوت‌بوک آزمایشی و CSV همان آزمایش
├── logs/                         # لاگ‌های اجرای پایپ‌لاین
├── main.py                       # اسکریپت هماهنگ‌کننده اجرای کل مراحل (End-to-End Runner)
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
- استخراج تصاویر باکیفیت و متعادل‌سازی ۴ کلاس چالش:
  1. `properly_displayed`: پوشاک نمایش‌داده‌شده از جلو و در زاویه صحیح
  2. `inside_out`: پوشاک پشت‌ورو شده (با آشکارسازی لایه‌ها، درزها و آستر داخلی)
  3. `back_side`: پوشاک نمایش‌داده‌شده از پشت
  4. `poorly_positioned`: پوشاک مچاله، بدزاویه، کراپ‌شده یا نامناسب
- نرمال‌سازی ابعاد (128x128)، اعتبارسنجی سلامت فایل‌ها با Pillow و حذف تصاویر ناقص.
- تفکیک طبقه‌ای (Stratified Split) داده‌ها به سه مجموعه:
  - **آموزش (Train):** ۷۰٪
  - **اعتبارسنجی (Validation):** ۱۵٪
  - **آزمون (Test):** ۱۵٪

### لول ۳: آموزش مدل (Model Training)
- شبکه عصبی اختصاصی کانولوشنی (`GarmentConditionCNN`) شامل ۴ بلوک Convolutional با Batch Normalization، فعال‌ساز ReLU، لایه‌های Pooling و لایه‌های Dropout برای جلوگیری از Overfitting.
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
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

وزن بهترین مدل، گزارش‌های ارزیابی و فایل‌های تقسیم داده در مخزن ثبت شده‌اند. داده‌های دانلودشده، تصاویر پیش‌پردازش‌شده، آخرین چک‌پوینت، لاگ‌ها و فایل‌های ZIP روی سیستم محلی نگهداری می‌شوند.

برای آماده‌سازی یک کلون تازه، فایل `img_iuv.zip` را در `data/raw/In-shop Clothes Retrieval Benchmark/Anno/densepose/` قرار دهید و مرحلهٔ پیش‌پردازش را پیش از آموزش یا ارزیابی اجرا کنید. مسیر عکس‌ها در CSVهای تقسیم داده و گزارش پیش‌بینی نسبت به `data/cleaned/` است.

### اجرای تمام مراحل پروژه به صورت یکپارچه (End-to-End)
تنها با اجرای دستور زیر در ترمینال، تمامی مراحل ۱ تا ۴ به صورت خودکار اجرا می‌شوند:
```powershell
python main.py
```

### اجرای مرحله‌ای (اختیاری)
می‌توانید هر مرحله را به صورت جداگانه نیز اجرا کنید:
```powershell
# فقط بررسی و اعتبارسنجی دیتاست
python main.py --stage download

# در صورت تمایل به دانلود ادامه‌ی فایل‌های دانلودی از گوگل درایو
python main.py --stage download --download-missing

# دانلود متادیتا و حاشیه‌نویسی‌ها
python main.py --stage download --download-missing --metadata-only

# فقط تمیز کردن و پیش‌پردازش داده‌ها
python main.py --stage preprocess

# فقط آموزش مدل
python main.py --stage train --epochs 10 --batch-size 32

# فقط ارزیابی مدل آموزش‌دیده
python main.py --stage evaluate
```

## آزمایش اولیهٔ Keras

نوت‌بوک برای مرور تحلیل اولیهٔ داده‌ها و نمونهٔ مدل Keras در پوشهٔ `experiments/keras/` نگهداری می‌شود. تحلیل CSV از ریشهٔ مخزن یا از پوشهٔ نوت‌بوک قابل اجراست. بخش Keras به TensorFlow و تصاویر اصلی با مسیرهای درج‌شده در CSV زیر `experiments/keras/images/` نیاز دارد. آموزش و ارزیابی فعلی از `main.py` اجرا می‌شوند. [نوت‌بوک آزمایشی](experiments/keras/garment-classification.ipynb)

---

## NEXORA Assistant (multilingual chatbot)

A terminal assistant for fashion, styling and general questions. It reads project results from `model/evaluation_metrics.json`. The default interface is in British English and `--lang fa` selects Persian.

```powershell
python chat.py --lang fa
python main.py --stage chat
```

- `/skin 3 warm` sets your profile for colour advice. The offline assistant recognises garment and colour keywords in English, Arabic and Persian and saves drawings under `outputs/chat_images/`.
- `/classify "path to photo.jpg"` runs the local PyTorch model and displays the predicted condition, confidence and class probabilities.
- `/image "path to photo.jpg" What colours suit me?` attaches a photo for online chat. Set `ANTHROPIC_API_KEY` in the environment to enable online chat. Attached photos are sent to the Claude API.
- `/help` lists the commands. Use `/lang <code|name>` to switch languages and `/new` to start a new conversation.

Install `cairosvg` and Cairo for PNG drawings. The default output is SVG. For terminals that need Arabic or Persian text reshaping, install `arabic-reshaper` and `python-bidi` and pass `--rtl-fix`. Set `CHATBOT_MODEL` or `CHATBOT_MAX_TOKENS` to override the online defaults.
