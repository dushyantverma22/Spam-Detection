import pandas as pd
import os
import logging
import string
import yaml

# Importing NLTK for natural language processing
import nltk
from nltk.corpus import stopwords    # For stopwords

# Downloading NLTK data
nltk.download('stopwords')   # Downloading stopwords data
nltk.download('punkt')       # Downloading tokenizer data
nltk.download('punkt_tab')  # Downloading punkt tab data

from sklearn.preprocessing import LabelEncoder


## Create logs directory if it doesn't exist
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

## Configure logging
logger = logging.getLogger('data_preprocessing')
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

log_file = os.path.join(log_dir, 'data_preprocessing.log')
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

def preprocess_text(text: str) -> str:
    """
    Preprocess the input text by lowercasing, removing punctuation, tokenizing, and removing stopwords.
    """
    try:

        ps = nltk.PorterStemmer()
       
        # Lowercase transformation
        text = text.lower()
        
        # Tokenization
        text = nltk.word_tokenize(text)
        
        # Removing special characters
        y = [i for i in text if i.isalnum()]
        
        # Removing stopwords and punctuation
        y = [i for i in y if i not in stopwords.words('english') and i not in string.punctuation]
        
        # Stemming
        y = [ps.stem(i) for i in y]
        
        return " ".join(y)
    except Exception as e:
        logger.error(f"Error in text preprocessing: {e}")
        raise

def preprocess_df(df, target_col='target', text_col = "text") -> pd.DataFrame:
    """
    Preprocess the data by handling missing values and encoding categorical variables.
    """
    try:
        logger.info("Starting data preprocessing")
        # Encoding target variable
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col])
        logger.info(f"Taget column encoded. Classes: {le.classes_}")

        #remove Duplicate
        df = df.drop_duplicates(keep = 'first')
        logger.info(f"Duplicates removed. New shape: {df.shape}")

        df[text_col] = df[text_col].apply(preprocess_text)

        logger.info('Data preprocessing completed')
        return df
    except Exception as e:
        logger.error(f"Error in data preprocessing: {e}")
        raise

def main(text_col = 'text', target_col = 'target'):

    try:
        params = load_yaml('params.yaml')

        train_data_path = './data/raw/train.csv'
        test_data_path = './data/raw/test.csv'

        train_data = pd.read_csv(train_data_path)
        test_data = pd.read_csv(test_data_path)
        logger.info(f"Train data loaded with shape: {train_data.shape}")
        logger.info(f"Test data loaded with shape: {test_data.shape}")

        ## Transform the data
        train_pd = preprocess_df(train_data, target_col, text_col)
        test_pd = preprocess_df(test_data, target_col, text_col)
        logger.info("Data preprocessing completed for both train and test data")

        processed_data_path = './data/processed'
        os.makedirs(processed_data_path, exist_ok=True)
        train_pd.to_csv(os.path.join(processed_data_path, 'train_processed.csv'), index=False)
        test_pd.to_csv(os.path.join(processed_data_path, 'test_processed.csv'), index=False)
        logger.info(f"Processed data saved to {processed_data_path}")
    except Exception as e:
        logger.error(f"Error in main preprocessing function: {e}")
        raise



if __name__ == "__main__":
    main()
                       