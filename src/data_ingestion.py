import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
import yaml
import logging

# ---------------- LOGGING SETUP ---------------- #
logger = logging.getLogger('data_ingestion')
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

file_handler = logging.FileHandler('errors.log')
file_handler.setLevel(logging.ERROR)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


# ---------------- LOAD PARAMS ---------------- #
def load_params(params_path: str) -> float:
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)

        if not params or 'data_ingestion' not in params:
            raise ValueError("Invalid or empty params.yaml")

        test_size = params['data_ingestion']['test_size']
        logger.debug(f"Test size retrieved: {test_size}")
        return test_size

    except FileNotFoundError:
        logger.error('params.yaml file not found')
        raise

    except Exception as e:
        logger.error(f"Error loading params: {e}")
        raise


# ---------------- LOAD DATA ---------------- #
def load_data(data_url: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(data_url)
        logger.debug(f"Data loaded successfully. Shape: {df.shape}")
        return df

    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise


# ---------------- PREPROCESS ---------------- #
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    try:
        # Drop column safely
        if 'tweet_id' in df.columns:
            df = df.drop(columns=['tweet_id'])

        # Filter + copy (important to avoid warning)
        final_df = df.loc[df['sentiment'].isin(['happiness', 'sadness'])].copy()

        # Convert labels safely
        final_df['sentiment'] = final_df['sentiment'].map({
            'happiness': 1,
            'sadness': 0
        })

        logger.debug(f"Preprocessing done. Shape: {final_df.shape}")
        return final_df

    except KeyError as e:
        logger.error(f"Missing column: {e}")
        raise

    except Exception as e:
        logger.error(f"Error in preprocessing: {e}")
        raise


# ---------------- SAVE DATA ---------------- #
def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
    try:
        raw_path = os.path.join(data_path, 'raw')
        os.makedirs(raw_path, exist_ok=True)

        train_path = os.path.join(raw_path, "train.csv")
        test_path = os.path.join(raw_path, "test.csv")

        train_data.to_csv(train_path, index=False)
        test_data.to_csv(test_path, index=False)

        logger.debug(f"Train data saved at: {train_path}")
        logger.debug(f"Test data saved at: {test_path}")

    except Exception as e:
        logger.error(f"Error saving data: {e}")
        raise


# ---------------- MAIN ---------------- #
def main():
    try:
        logger.info("Data Ingestion Started")

        test_size = load_params('params.yaml')

        df = load_data(
            'https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv'
        )

        final_df = preprocess_data(df)

        train_data, test_data = train_test_split(
            final_df,
            test_size=test_size,
            random_state=42
        )

        save_data(train_data, test_data, 'data')

        logger.info("Data Ingestion Completed Successfully ✅")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        print(f"Error: {e}")
        print("Failed to complete the data ingestion process.")


if __name__ == '__main__':
    main()