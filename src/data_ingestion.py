import pandas as pd
import logging
import os
from sklearn.model_selection import train_test_split
import yaml

## Create logs directory if it doesn't exist
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

## Configure logging
logger = logging.getLogger('data_ingestion')
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

log_file = os.path.join(log_dir, 'data_ingestion.log')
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

def load_data(file_path: str) -> pd.DataFrame:
    """
    Load data from a CSV file.
    """
    try:
        logger.info(f"Loading data from {file_path}")
        data = pd.read_csv(file_path)
        logger.info(f"Data loaded successfully with shape {data.shape}")
        return data
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the data by handling missing values and encoding categorical variables.
    """
    try:
        logger.info("Starting data preprocessing")

        df.drop(columns = ['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], inplace = True)
        df.rename(columns = {'v1': 'target', 'v2': 'text'}, inplace = True)
        logger.info('Data preprocessing completed')
        return df
    except Exception as e:
        logger.error(f"Error in data preprocessing: {e}")
        raise

def save_data(train_data: pd.DataFrame,test_data: pd.DataFrame, data_path: str)-> None:
    """
    Save the processed data to CSV files.
    """
    try:
        raw_data_path = os.path.join(data_path, 'raw')
        os.makedirs(raw_data_path, exist_ok=True)
        train_file = os.path.join(raw_data_path, 'train.csv')
        test_file = os.path.join(raw_data_path, 'test.csv')

        train_data.to_csv(train_file, index=False)
        test_data.to_csv(test_file, index=False)

        logger.info(f"Processed data saved to {data_path}")
    except Exception as e:
        logger.error(f"Error saving data: {e}")
        raise

def main():
    try:
        params = load_yaml('params.yaml')['data_ingestion']

        raw_data_file = 'https://raw.githubusercontent.com/dushyantverma22/Spam-Detection/refs/heads/main/experiments/spam.csv'
        test_size = params['test_size']

        # Load data
        df = load_data(raw_data_file)

        # Preprocess data
        df = preprocess_data(df)

        # Split data into training and testing sets
        
        train_data, test_data = train_test_split(df, test_size=test_size, random_state=42)

        # Save processed data
        save_data(train_data, test_data, './data')
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        raise

if __name__ == "__main__":
    main()