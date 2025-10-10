import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
import logging
import yaml

## Create logs directory if it doesn't exist
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

## Configure logging
logger = logging.getLogger('feature_engg')
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

log_file = os.path.join(log_dir, 'feature_engg.log')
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
        df.fillna('', inplace=True)
        logger.info("Data loaded successfully")
        return df
    except Exception as e:
        logger.info("Error while loading the data file")
        raise

def apply_tfidf(train_data:pd.DataFrame, test_data:pd.DataFrame, max_features:int)->tuple:

    try:
        vct = TfidfVectorizer(max_features=max_features)

        x_train = train_data['text'].values
        y_train = train_data['target'].values
        x_test = test_data['text'].values
        y_test = test_data['target'].values

        x_train_bow = vct.fit_transform(x_train)
        x_test_bow = vct.transform(x_test)

        train_df = pd.DataFrame(x_train_bow.toarray())
        train_df['label'] = y_train

        test_df = pd.DataFrame(x_test_bow.toarray())
        test_df['label'] = y_test

        logger.info("tfidf applied and data transformed")
        return train_df, test_df
    except Exception as e:
        logger.info("Error during word transformation")
        raise e
    
def save_data(df:pd.DataFrame, file_path:str)->None:
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df.to_csv(file_path, index=False)
        logger.info("Data saved in ", file_path)
    except Exception as e:
        logger.info("Error while saving the data")
        raise e
    
def main():
    try:
        params = load_yaml('params.yaml')['feature_engg']
        max_features=params["max_features"]
        
        train_data = load_data('./data/processed/train_processed.csv')
        test_data = load_data('./data/processed/test_processed.csv')

        train_df, test_df = apply_tfidf(train_data, test_data, max_features=max_features)

        save_data(train_df, os.path.join("./data","modelling", "train_tfidf.csv"))
        save_data(test_df, os.path.join("./data","modelling", "test_tfidf.csv"))

        logger.info("Feature enginerring is done")
    except Exception as e:
        logger.info("failed to complete feature engineering task")
        raise e
    
if __name__=="__main__":
    main()

