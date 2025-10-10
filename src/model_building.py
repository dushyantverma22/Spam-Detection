import pandas as pd
import numpy as np
import os
import pickle
import logging
from sklearn.ensemble import RandomForestClassifier
import yaml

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
    

def main():
    try:
        params = load_yaml('params.yaml')['model_building']
        train_data = load_data("./data/modelling/train_tfidf.csv")

        x_train = train_data.iloc[:,:-1].values
        y_train = train_data.iloc[:,-1].values

        clf = train_model(x_train=x_train, y_train=y_train, params=params)

        model_save_path = 'models/model.pkl'
        save_model(clf, model_save_path)
    except Exception as e:
        logger.info("Failed to completer model building process")
        raise e
    

if __name__ == "__main__":
    main()


