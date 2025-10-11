import pandas as pd
import numpy as np
import os
import pickle
import logging
from sklearn.ensemble import RandomForestClassifier
import yaml
import mlflow
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

## Create logs directory if it doesn't exist
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

## Configure logging
logger = logging.getLogger('model_building')
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

log_file = os.path.join(log_dir, 'model_building.log')
file_handler = logging.FileHandler(log_file)
file_handler.setLevel(logging.INFO)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

mlflow.set_tracking_uri("http://127.0.0.1:5000")

### Automatically log all the parameter
#mlflow.autolog()
mlflow.set_experiment("spam Detection")

def load_yaml(params_path:str)->dict:
    try:
        with open(params_path,"r") as file:
            params = yaml.safe_load(file)
        logging.info("Parmas file is loaded")
        return params
    except Exception as e:
        logger.info("Error faced while loading params file")
        raise e
    

def load_data(file_path:str)->pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        logger.info("Loaded the dataset")
        return df
    except Exception as e:
        logger.info("Error while loading the data")
        raise e
    

def train_model(x_train:np.ndarray, y_train:np.ndarray, params:dict)-> RandomForestClassifier:
    try:
        if x_train.shape[0] != y_train.shape[0]:
            raise ValueError("number of sample of x_train and y_train is not same")
        
        logger.info("Initializing the random forest classifier with params", params)


        clf = RandomForestClassifier(n_estimators=params["n_estimators"], random_state=params["n_estimators"])
        logger.info("MODEL Is Initialized")

        clf.fit(x_train, y_train)

        logger.info("Model training is completed")
        return clf
    except Exception as e:
        logger.info("Failed to complete model training")
        raise e
    

def save_model(model, file_path:str)-> None:
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, "wb") as file:
            pickle.dump(model, file)
        logger.info(f"Model is saved at {file_path}")

    except Exception as e:
        logger.info("Failed to save the model")
        raise e
    
def evaluate_model(clf, x_test:np.ndarray, y_test:np.ndarray)->dict:
    try:
        y_pred = clf.predict(x_test)
        y_pred_proba = clf.predict_proba(x_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)

        metrics_dict = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'auc': auc
        }
        return metrics_dict
        logger.info("Model evaluation metrics calculated")
    except Exception as e:
        logger.info("Model evaluation is completed")
        raise e
    

def main():
    try:
        params = load_yaml('params.yaml')['model_building']
        train_data = load_data("./data/modelling/train_tfidf.csv")
        test_data = load_data("./data/modelling/test_tfidf.csv")

        x_train = train_data.iloc[:,:-1].values
        y_train = train_data.iloc[:,-1].values

        x_test = test_data.iloc[:,:-1].values
        y_test = test_data.iloc[:,-1].values

        with mlflow.start_run():
            clf = train_model(x_train=x_train, y_train=y_train, params=params)

            # Log training metrics
            train_accuracy = clf.score(x_train, y_train)
            mlflow.log_metric("train_accuracy", train_accuracy)

            logger.info(f"Model training completed with train accuracy: {train_accuracy:.4f}")

            #### Evaluation 
            y_pred = clf.predict(x_test)
            accuracy = accuracy_score(y_test, y_pred)

            mlflow.log_metric('accuracy', accuracy)
           # mlflow.log_param('max_depth', max_depth)
            mlflow.log_param('n_estimators', params["n_estimators"])


            # Creating a confusion matrix plot
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(6,6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=['ham', 'spam'], 
                        yticklabels=['ham', 'spam'])
            plt.ylabel('Actual')
            plt.xlabel('Predicted')
            plt.title('Confusion Matrix')

            # save plot
            plt.savefig("Confusion-matrix.png")

            # log artifacts using mlflow
            mlflow.log_artifact("Confusion-matrix.png")
            mlflow.log_artifact(__file__)

            # tags
            mlflow.set_tags({"Author": 'dush', "Project": "Spam Classification"})

            # Log the model
            mlflow.sklearn.log_model(clf, "Random-Forest-Model")

        model_save_path = 'models/model.pkl'
        save_model(clf, model_save_path)
    except Exception as e:
        logger.info("Failed to completer model building process")
        raise e
    

if __name__ == "__main__":
    main()


