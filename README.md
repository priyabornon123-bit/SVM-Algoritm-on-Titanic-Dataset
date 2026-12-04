# Titanic SVM Predictor - Vercel Deployment

## Included Files (at root)
- `index.html` - Frontend form for the 7 passenger features (`Pclass`, `Sex`, `Age`, `Fare`, `SibSp`, `Parch`, `Embarked`)
- `api/predict.py` - Vercel Python serverless function (`handler`) that loads `titanic_svm_pipeline.pkl` and returns JSON
- `requirements.txt` - Runtime Python dependencies (`scikit-learn==1.6.1`, `pandas`, `numpy`)
- `vercel.json` - Vercel project configuration
- `export_model.py` - Helper script to export your fitted `Pipeline` (`ColumnTransformer` + `SVC`) from Colab

## Before Dropping onto Vercel
1. Run `export_model.py` in your Colab notebook to generate `titanic_svm_pipeline.pkl` (the `svm_pipelinewk (1).pkl` you uploaded only contained the unfitted `ColumnTransformer`, not the trained `SVC` classifier).
2. Download `titanic_svm_pipeline.pkl` and put it into this extracted root folder right alongside `index.html`, `requirements.txt`, `vercel.json`, and `api/`.
3. Select all files/folders **inside** the extracted folder (so `index.html` and `api/predict.py` are at the root, not inside a subfolder) and drop them onto Vercel Drop.
