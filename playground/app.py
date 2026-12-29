import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, recall_score

st.title("ML Model Playground")

datasets = {"Iris": load_iris, "Wine": load_wine, "Breast Cancer": load_breast_cancer}
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "Random Forest": RandomForestClassifier(random_state=42),
}
about = {
    "Logistic Regression": "Calculates the probability of each class.",
    "KNN": "Looks at the 5 nearest data points and takes a majority vote.",
    "Random Forest": "Combines the predictions of many decision trees.",
}

data = datasets[st.selectbox("Dataset", list(datasets))]()
name = st.selectbox("Model", list(models))
test_size = st.slider("Test size", 0.1, 0.5, 0.2)
st.info(about[name])

X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=test_size,
    random_state=42, stratify=data.target
)

model = make_pipeline(StandardScaler(), models[name])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
cv_scores = cross_val_score(model, data.data, data.target, cv=5)

col1, col2 = st.columns(2)
col1.metric("Test accuracy", f"{model.score(X_test, y_test):.2%}")
col2.metric("5-fold CV accuracy", f"{cv_scores.mean():.2%}")

labels = list(data.target_names)

st.subheader("Confusion matrix")
st.caption("Rows are actual classes, columns are predicted classes.")
matrix = confusion_matrix(y_test, y_pred)
st.dataframe(pd.DataFrame(matrix, index=labels, columns=labels))

st.subheader("Recall for each class")
st.caption("Of all real items in a class, how many did the model find?")
recall = recall_score(y_test, y_pred, average=None)
st.dataframe(pd.DataFrame({"Recall": [f"{r:.2%}" for r in recall]}, index=labels))

with st.expander("Learn the terms"):
    st.markdown(
        "- **Test size:** share of data kept aside for testing\n"
        "- **Scaling:** brings all columns to a similar range\n"
        "- **Cross-validation:** trains and tests 5 times on different parts, then averages\n"
        "- **Overfitting:** good on training data, poor on new data"
    )
