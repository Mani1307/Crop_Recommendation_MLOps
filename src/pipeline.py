
import os
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from prefect import task, flow
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


# Project paths
DATA_PATH = "data/set5_crop_recommendation.csv"
ARTIFACT_PATH = "artifacts"

os.makedirs(ARTIFACT_PATH, exist_ok=True)


# Task 1: Load Dataset
@task
def load_data():
    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded:", df.shape)

    return df


# Task 2: Preprocessing
@task
def preprocess_data(df):
    X = df.drop("crop", axis=1)
    y = df["crop"]

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    print("Preprocessing completed")

    return X_train, X_test, y_train, y_test, encoder, list(X.columns)


# Task 3: Model Training
@task
def train_model(X_train, y_train):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    print("Model training completed")

    return model


# Task 4: Model Evaluation and MLflow Tracking
@task
def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    print("Accuracy:", accuracy)
    print("Macro F1 Score:", macro_f1)

    mlflow.set_experiment("Crop_Recommendation_MLOps")

    with mlflow.start_run():
        mlflow.log_param("model_name", "RandomForest")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("test_size", 0.2)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("macro_f1_score", macro_f1)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="crop_model",
            serialization_format="pickle"
        )

        print("MLflow tracking completed")

    return accuracy, macro_f1


# Task 5: Save Model Artifacts
@task
def save_model(model, encoder, features):
    joblib.dump(
        model,
        os.path.join(ARTIFACT_PATH, "crop_model.pkl")
    )

    joblib.dump(
        encoder,
        os.path.join(ARTIFACT_PATH, "label_encoder.pkl")
    )

    joblib.dump(
        features,
        os.path.join(ARTIFACT_PATH, "features.pkl")
    )

    print("Model saved successfully")


# Main Prefect Flow
@flow(name="Crop Recommendation MLOps Pipeline")
def crop_recommendation_pipeline():
    df = load_data()

    X_train, X_test, y_train, y_test, encoder, features = preprocess_data(df)

    model = train_model(X_train, y_train)

    evaluate_model(model, X_test, y_test)

    save_model(model, encoder, features)


# Execute Pipeline
if __name__ == "__main__":
    crop_recommendation_pipeline()
