import os
import subprocess
import zipfile


DATA_DIR = "data/raw"
DATASET = "behrad3d/nasa-cmaps"
ZIP_FILE = os.path.join(DATA_DIR, "nasa-cmaps.zip")
C_MAPS_DIR = os.path.join(DATA_DIR, "CMaps")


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

    normalize_layout()
    print("Extraction complete")
    os.remove(ZIP_FILE)


def normalize_layout() -> None:
    """Move FD text files from data/raw/CMaps into data/raw for consistent paths."""
    if not os.path.isdir(C_MAPS_DIR):
        return

    for file_name in os.listdir(C_MAPS_DIR):
        if not file_name.endswith(".txt"):
            continue

        src = os.path.join(C_MAPS_DIR, file_name)
        dst = os.path.join(DATA_DIR, file_name)
        if not os.path.exists(dst):
            os.replace(src, dst)

    print("Normalized dataset layout (copied text files to data/raw)")


if __name__ == "__main__":
    download_dataset()
    extract_dataset()
