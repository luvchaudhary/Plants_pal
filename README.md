# 🌿 Plant Recognition — Top‑1 with Specs

This Streamlit app runs your TFLite plant model and shows **only the top prediction** along with specifications (pollutants removed, benefits, care tips) mapped from your document.

## Run

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
# Install ONE runtime:
#   pip install tensorflow
#   # or install a platform-specific tflite-runtime wheel

streamlit run app.py
```

If the top label doesn't match an entry, add it into `PLANT_INFO` in `app.py` with the same fields used by others.
