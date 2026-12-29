'''
In this file Iam going to develop a KNN algorithm using Iris dataset with OOPS level code
'''
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import sklearn
import sys
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report , accuracy_score
from sklearn.model_selection import train_test_split
import pickle


class Logistic_Regression:
    def __init__(self,path):
        try:
            self.path = path
            self.df = pd.read_csv(self.path)
            self.df = self.df.dropna()
            self.df["Gender"] = self.df["Gender"].map({"Male":1 , "Female":0}).astype(int)
            self.df["education"] = self.df["education"].map({"uneducated":0,"primaryschool":1,"graduate":2,"postgraduate":3}).astype(int)
            self.df["prevalentStroke"] = self.df["prevalentStroke"].map({"yes": 1, "no": 0}).astype(int)
            self.df["Heart_ stroke"] = self.df["Heart_ stroke"].map({"yes":1,"No":0}).astype(int)
            print(self.df)
            self.X = self.df.iloc[ : , : -1]
            self.y = self.df.iloc[ : , -1]
            self.X_train , self.X_test , self.y_train , self.y_test = train_test_split(self.X,self.y,test_size=0.2,random_state=42)

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')

    def training(self):
        try:
            self.reg = LogisticRegression()
            self.reg.fit(self.X_train, self.y_train)

            #==============TRAIN PERFORMANCE===========

            sat_ans = self.reg.predict(self.X_train)
            print(f"Confusion Matrix (training): \n {confusion_matrix(self.y_train , sat_ans)}")
            print(f"Accuracy score (training): \n {accuracy_score(self.y_train , sat_ans)}")
            print(f"Classification Report (training): \n {classification_report(self.y_train , sat_ans)}")

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')

    def testing(self):
        try:

            # ============TEST PERFORMANCE============

            sun_ans = self.reg.predict(self.X_test)
            print(f"Confusion Matrix (testing) : \n {confusion_matrix(self.y_test, sun_ans)}")
            print(f"Accuracy score (testing) : \n {accuracy_score(self.y_test, sun_ans)}")
            print(f"Classification Report (testing): \n {classification_report(self.y_test, sun_ans)}")

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')

    def sample_data(self):
        try:
            Gender = 0
            age = 46
            education = 1
            currentSmoker = 0
            cigsPerDay = 0
            BPMeds = 0
            prevalentStroke = 0
            prevalentHyp = 0
            diabetes = 0
            totChol = 250
            sysBP = 121
            diaBP = 81
            BMI = 28.73
            heartRate = 95
            glucose = 76
            result = self.reg.predict([[Gender,age,education,currentSmoker,cigsPerDay,BPMeds,prevalentStroke,prevalentHyp,diabetes,totChol,sysBP,diaBP,BMI,heartRate,glucose]])[0]

            if result == 1:
                print(f"Prediction : Positive , Heart-Stroke Detected")
            else:
                print(f"Prediction : Negative , No Heart-Stroke Detected")

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')

    def save_model(self):
        try:
            with open ('Logistic Regression.pkl','wb') as f:
                pickle.dump(self.reg, f)

            #==============Loading===========

            with open ('Logistic Regression.pkl','rb') as t:
                model = pickle.load(t)

        except Exception as e:
            er_type,er_msg,er_lineno = sys.exc_info()
            print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')





if __name__ =='__main__':
    try:
        dataset_path = "C:\\Users\\HP\\OneDrive\\Desktop\\ML_project\\Logistic_Regression_classifier_OOPS\\heart_disease (1).csv"
        bunny = Logistic_Regression(dataset_path)
        bunny.training()
        bunny.testing()
        bunny.sample_data()
        bunny.save_model()
    except Exception as e:
        er_type, er_msg, er_lineno = sys.exc_info()
        print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')




