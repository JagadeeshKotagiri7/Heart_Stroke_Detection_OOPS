
import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

# ==========================================
# FLASK APPLICATION
# ==========================================

app = Flask(__name__)

# ==========================================
# DATASET PATH
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

dataset_path = os.path.join(
    BASE_DIR,
    "heart_disease (1).csv"
)

# ==========================================
# CLASS FOR LOGISTIC REGRESSION
# ==========================================

class Logistic_Regression:

    def __init__(self, path):

        self.path = path

        self.df = pd.read_csv(self.path)

        self.df = self.df.dropna(
            subset=["Heart_ stroke"]
        )

        # Gender encoding
        self.df["Gender"] = (
            self.df["Gender"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"male": 1, "female": 0})
        )

        # Education encoding
        self.df["education"] = (
            self.df["education"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "uneducated": 0,
                "primaryschool": 1,
                "graduate": 2,
                "postgraduate": 3
            })
        )

        # Previous stroke encoding
        self.df["prevalentStroke"] = (
            self.df["prevalentStroke"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"yes": 1, "no": 0})
        )

        # Target encoding
        self.df["Heart_ stroke"] = (
            self.df["Heart_ stroke"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"yes": 1, "no": 0})
        )

        self.features = [
            "Gender",
            "age",
            "education",
            "currentSmoker",
            "cigsPerDay",
            "BPMeds",
            "prevalentStroke",
            "prevalentHyp",
            "diabetes",
            "totChol",
            "sysBP",
            "diaBP",
            "BMI",
            "heartRate",
            "glucose"
        ]

        # Convert features into numeric values
        for col in self.features:
            self.df[col] = pd.to_numeric(
                self.df[col],
                errors="coerce"
            )

        # Remove rows with invalid target values
        self.df = self.df.dropna(
            subset=["Heart_ stroke"]
        )

        self.X = self.df[self.features]

        self.y = self.df["Heart_ stroke"].astype(int)

        # Split dataset
        self.X_train, self.X_test, self.y_train, self.y_test = (
            train_test_split(
                self.X,
                self.y,
                test_size=0.2,
                random_state=42,
                stratify=self.y
            )
        )

    # ======================================
    # TRAINING
    # ======================================

    def training(self):

        self.reg = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000))
        ])

        self.reg.fit(
            self.X_train,
            self.y_train
        )

        # Training performance
        train_prediction = self.reg.predict(
            self.X_train
        )

        print("\n========== TRAIN PERFORMANCE ==========")

        print(
            "Confusion Matrix:\n",
            confusion_matrix(
                self.y_train,
                train_prediction
            )
        )

        print(
            "Accuracy Score:",
            accuracy_score(
                self.y_train,
                train_prediction
            )
        )

        print(
            "Classification Report:\n",
            classification_report(
                self.y_train,
                train_prediction,
                zero_division=0
            )
        )

    # ======================================
    # TESTING
    # ======================================

    def testing(self):

        test_prediction = self.reg.predict(
            self.X_test
        )

        print("\n========== TEST PERFORMANCE ==========")

        print(
            "Confusion Matrix:\n",
            confusion_matrix(
                self.y_test,
                test_prediction
            )
        )

        self.accuracy = accuracy_score(
            self.y_test,
            test_prediction
        )

        print(
            "Accuracy Score:",
            self.accuracy
        )

        print(
            "Classification Report:\n",
            classification_report(
                self.y_test,
                test_prediction,
                zero_division=0
            )
        )

    # ======================================
    # PREDICTION
    # ======================================

    def prediction(self, data):

        input_data = pd.DataFrame(
            [data],
            columns=self.features
        )

        result = self.reg.predict(
            input_data
        )[0]

        probability = self.reg.predict_proba(
            input_data
        )[0]

        positive_index = list(
            self.reg.classes_
        ).index(1)

        confidence = round(
            probability[positive_index] * 100,
            2
        )

        if result == 1:
            message = "Positive - Heart Disease Detected"
        else:
            message = "Negative - No Heart Disease Detected"

        return message, confidence


# ==========================================
# CREATE AND TRAIN MODEL
# ==========================================

model = Logistic_Regression(dataset_path)

model.training()

model.testing()


# ==========================================
# FLASK HOME ROUTE
# ==========================================

@app.route("/", methods=["GET", "POST"])

def home():

    result = None
    confidence = None
    error = None

    if request.method == "POST":

        try:

            # Get frontend form values

            gender = request.form["Gender"]

            age = float(request.form["age"])

            education = request.form["education"]

            currentSmoker = int(
                request.form["currentSmoker"]
            )

            cigsPerDay = float(
                request.form["cigsPerDay"]
            )

            BPMeds = int(
                request.form["BPMeds"]
            )

            prevalentStroke = request.form[
                "prevalentStroke"
            ]

            prevalentHyp = int(
                request.form["prevalentHyp"]
            )

            diabetes = int(
                request.form["diabetes"]
            )

            totChol = float(
                request.form["totChol"]
            )

            sysBP = float(
                request.form["sysBP"]
            )

            diaBP = float(
                request.form["diaBP"]
            )

            BMI = float(
                request.form["BMI"]
            )

            heartRate = float(
                request.form["heartRate"]
            )

            glucose = float(
                request.form["glucose"]
            )

            # ==================================
            # ENCODING
            # ==================================

            gender = {
                "Male": 1,
                "Female": 0
            }[gender]

            education = {
                "uneducated": 0,
                "primaryschool": 1,
                "graduate": 2,
                "postgraduate": 3
            }[education]

            prevalentStroke = {
                "yes": 1,
                "no": 0
            }[prevalentStroke.lower()]

            # ==================================
            # INPUT DATA
            # ==================================

            input_data = [
                gender,
                age,
                education,
                currentSmoker,
                cigsPerDay,
                BPMeds,
                prevalentStroke,
                prevalentHyp,
                diabetes,
                totChol,
                sysBP,
                diaBP,
                BMI,
                heartRate,
                glucose
            ]

            # ==================================
            # PREDICTION
            # ==================================


            result, confidence = model.prediction(
                input_data
            )


        except (ValueError, KeyError, TypeError) as e:

            error = f"Invalid input: {str(e)}"

        except Exception as e:

            error = f"Prediction error: {str(e)}"



    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        error=error
    )


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True
    )
