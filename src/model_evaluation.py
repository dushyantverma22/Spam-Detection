import pandas as pd
import numpy as np
import os
import pickle
import logging
import yaml
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

## Create logs directory if it doesn't exist
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

## Configure logging
logger = logging.getLogger('model_evaluation')
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

log_file = os.path.join(log_dir, 'model_evaluation.log')
file_handler = logging.FileHandler(log_file)
file_handler.setLevel(logging.INFO)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_yaml(params_path:str)->dict:
    try:
        with open(params_path,"r") as file:
            params = yaml.safe_load(file)
        logging.info("Parmas file is loaded")
        return params
    except Exception as e:
        logger.info("Error faced while loading params file")
        raise e
    
def load_model(model_path:str):
    try:
        with open(model_path, "rb") as file:
            model = pickle.load(file)
        logger.info("Model is loaded from the folder")
        return model
    except Exception as e:
        logger.info("Error while loading the model")
        raise e
    
def load_data(file_path:str)->pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        logger.info("Loaded the dataset")
        return df
    except Exception as e:
        logger.info("Error while loading the data")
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
    
def save_metics(file_path:str, metrics:dict )->None:
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, "w") as file:
            json.dump(metrics, file, indent=4)

        logger.info("Evaluation metrics are saved")
    except Exception as e:
        logger.info("failed to save the evaluation metrics")
        raise e
    
def main():
    try:
        params = load_yaml(params_path='params.yaml')
        clf = load_model('models/model.pkl')
        test_data = load_data('./data/modelling/test_tfidf.csv')

        X_test = test_data.iloc[:, :-1].values
        y_test = test_data.iloc[:, -1].values

        metrics = evaluate_model(clf, X_test, y_test)

        save_metics("reports/eval_met.json", metrics=metrics)
    except Exception as e:
        logger.info("Failed to complete model evaluation process")
        raise e
    

if __name__ == "__main__":
    main()
