TEXT MODEL (model.pt) — what you need
--------------------------------------
The repo already includes paired news CSVs under TData/:
  TData/Fake.csv   TData/True.csv   (columns: title, text, subject, date)

Train from those files without making your own CSV (defaults match legacy Model.py: **title only**, no dedupe):

  python train_text_classifier.py --from_tdata --tdata_text title --max_len 30 --epochs 3 --batch 16 --lr 1e-5 --out model.pt

Then set **TEXT_MAX_LEN=30** in `.env` so inference matches training. If you instead train on `--tdata_text combined` and `--max_len 128`, set **TEXT_MAX_LEN=128**.

The previous “worse” retrain used **combined** title+body and **deduped** rows down to a small set — very different from the original **headline-only** `model.pt` from `Model.py`.

Full article (same max_len as app):

  python train_text_classifier.py --from_tdata --tdata_text combined --max_len 128 --epochs 3 --out model.pt

1) A CSV file with TWO columns (names can be anything; you pass them on the command line):
   - Text column: the news sentence or article snippet (UTF-8).
   - Label column: integer ONLY — 0 = fake, 1 = real (must match the Flask app).

2) How much data (rule of thumb):
   - Minimum to see improvement: a few thousand rows per class.
   - Better: 10k+ per class, mixed lengths (short tweets + longer paragraphs).
   - Include many "boring true" lines as label 1 (facts, weather, geography) if the model wrongly marks them fake.

3) Balance:
   - Try to keep counts of 0 and 1 within ~2x of each other.
   - If one class is rare, use train_text_classifier.py --weighted

4) Train (from project folder, venv active):
   python train_text_classifier.py --csv path\to\data.csv --text_col text --label_col label --epochs 4 --max_len 128 --weighted --out model.pt

5) Deploy:
   Copy the new model.pt next to App.py and restart Flask.
   Set TEXT_MAX_LEN in .env to the same value you used in --max_len.

IMAGE MODEL (xception.h5) — what you need
-----------------------------------------
- Folders of images: one folder per class (names must match ImageModel.py / training script).
- Hundreds of images per class is a practical minimum; more is better.
- Retrain with ImageModel.py (or your notebook), save xception.h5, replace the file in the project.

You do NOT need to upload your whole dataset to the AI chat. Keep it local. You may paste 5–10 example rows (no secrets) if you want help checking CSV format.
