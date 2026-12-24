# Debt collection complaint classifier (Streamlit)

Folder layout
```
app/
  app.py            Streamlit interface
  inference.py      model loading and prediction
  requirements.txt
  model/            created by notebook 07: head.pt, scaler.npz, meta.json
```

Run locally
```
cd app
pip install -r requirements.txt
streamlit run app.py
```
The first start downloads the MiniLM encoder (about 90 MB) from the Hugging Face hub.

Deploy on Streamlit Community Cloud
1. Push the repo to GitHub. Commit `app/` including `app/model/` (a few hundred KB). Do not commit `data/`.
2. On share.streamlit.io choose the repo and set the main file path to `app/app.py`.
3. Deploy. It installs `app/requirements.txt` automatically.
4. Streamlit: https://da8pvsgrgx5pdjbrufwxbf.streamlit.app/
