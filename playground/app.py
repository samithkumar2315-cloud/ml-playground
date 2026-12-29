import streamlit as st
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

st.title("ML Model Playground")

datasets = {"Iris": load_iris, "Wine": load_wine, "Breast Cancer": load_breast_cancer}
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "Random Forest": RandomForestClassifier(random_state=42),
}

data = datasets[st.selectbox("Dataset", list(datasets))]()
name = st.selectbox("Model", list(models))
test_size = st.slider("Test size", 0.1, 0.5, 0.2)

X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=test_size,
    random_state=42, stratify=data.target
)

model = make_pipeline(StandardScaler(), models[name])
model.fit(X_train, y_train)
st.metric("Accuracy", f"{model.score(X_test, y_test):.2%}")