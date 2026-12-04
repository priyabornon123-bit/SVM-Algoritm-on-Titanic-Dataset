# Run this at the end of your Colab notebook to export the complete fitted pipeline:
import pickle
from sklearn.pipeline import Pipeline

full_pipeline = Pipeline([
    ("preprocessor", model),
    ("classifier", svclassifier)
])

# Fit on training data (or full dataset)
full_pipeline.fit(x_train, y_train)

with open("titanic_svm_pipeline.pkl", "wb") as f:
    pickle.dump(full_pipeline, f)

print("Saved titanic_svm_pipeline.pkl successfully!")
