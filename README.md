# OurShinyProject
# Steel Alloy Performance Prediction & Optimization

پروژه‌ای در حوزه انفورماتیک مواد و یادگیری ماشین برای پاک‌سازی پایگاه داده فولاد، مهندسی شاخص مرکب عملکرد، پیش‌بینی رفتار مکانیکی با جنگل تصادفی (`Random Forest`) و پیشنهاد ترکیب‌های جدید برای فولادهای کوئنچ و تمپرشده (Q&T)[span_0](start_span)[span_0](end_span)[span_1](start_span)[span_1](end_span).

## Project Structure

```text
/OurShinyProject
├── README.md
├── requirements.txt
├── /data
│   ├── raw_data.csv
│   └── processed_data.csv
├── /src
│   └── main.py
├── /notebooks
│   └── analysis.ipynb
├── /models
├── /results
├── /figures
└── /presentation
    └── Project_Presentation.pptx
```[span_2](start_span)[span_2](end_span)[span_3](start_span)[span_3](end_span)

## Key Workflow

* **پاک‌سازی و غربالگری:** حذف ستون‌های خالی و تکراری، حذف ردیف‌های ناقص با `dropna`، حذف نمونه‌های نامعتبر فیزیکی (`Yield > Tensile`) و حذف ۳ فلز کم‌اثر (`Nb`, `Zr`, `V`) بر اساس میانگین قدرمطلق همبستگی پیرسون[span_4](start_span)[span_4](end_span)[span_5](start_span)[span_5](end_span).
* **مهندسی هدف ترکیبی:** نرمال‌سازی سه ویژگی مکانیکی (`Ductility (%)`, `Yield strength (MPa)`, `(Ultimate) Tensile strength (MPa)`) با `MinMaxScaler` و ساخت `Performance_Score` و `Performance_Score_Balanced`[span_6](start_span)[span_6](end_span)[span_7](start_span)[span_7](end_span).
* **مدل‌سازی بدون نشت داده:** تقسیم ۸۰/۲۰ لایه‌بندی‌شده بر اساس خوشه‌ها با `stratify` و ترکیب `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) با `RandomForestRegressor` در `Pipeline`[span_8](start_span)[span_8](end_span)[span_9](start_span)[span_9](end_span).
* **پیشنهاد آلیاژ Q&T:** استخراج شرایط عملیات حرارتی، مقایسه مدل‌های چندخروجی با `GroupKFold` و ذخیره ترکیبات پیشنهادی در `suggested_alloys.csv`[span_10](start_span)[span_10](end_span)[span_11](start_span)[span_11](end_span).

## Installation & Usage

1. نصب وابستگی‌ها:

```bash
pip install -r requirements.txt
