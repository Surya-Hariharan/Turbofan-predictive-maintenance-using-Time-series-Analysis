import os
import subprocess
import zipfile


DATA_DIR = "data/raw"
DATASET = "behrad3d/nasa-cmaps"
ZIP_FILE = os.path.join(DATA_DIR, "nasa-cmaps.zip")


def download_dataset() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Downloading dataset from Kaggle...")
    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            DATASET,
            "-p",
            DATA_DIR,
        ],
        check=True,
    )
    print("Download complete")


def extract_dataset() -> None:
    print("Extracting dataset...")

    if not os.path.exists(ZIP_FILE):
        raise FileNotFoundError(
            f"Expected zip file not found: {ZIP_FILE}. Check Kaggle download output."
        )

    with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)

    print("Extraction complete")
    os.remove(ZIP_FILE)


if __name__ == "__main__":
    download_dataset()
    extract_dataset()
