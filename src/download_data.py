"""
download_data.py
-----------------
Downloads the UCI SMS Spam Collection Dataset from Kaggle
(https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
and saves it as data/spam.csv

SETUP (one-time):
1. Create a free Kaggle account: https://www.kaggle.com
2. Go to Account Settings -> API -> "Create New Token"
   This downloads a file called kaggle.json
3. Place kaggle.json at:
     Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json
     Mac/Linux: ~/.kaggle/kaggle.json
4. pip install kagglehub  (already in requirements.txt)

Then just run:  python src/download_data.py
"""

import os
import shutil
import kagglehub


def download_sms_spam_dataset(dest_path="data/spam.csv"):
    print("Downloading dataset from Kaggle (uciml/sms-spam-collection-dataset)...")
    path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
    print(f"Downloaded to cache: {path}")

    # The dataset ships as spam.csv inside the downloaded folder
    src_file = None
    for fname in os.listdir(path):
        if fname.lower().endswith(".csv"):
            src_file = os.path.join(path, fname)
            break

    if src_file is None:
        raise FileNotFoundError("Could not find a .csv file in the downloaded dataset folder.")

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    shutil.copy(src_file, dest_path)
    print(f"Saved dataset to: {dest_path}")


if __name__ == "__main__":
    download_sms_spam_dataset()
