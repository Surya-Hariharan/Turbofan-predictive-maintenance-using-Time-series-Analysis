import os


DATA_PATH = "data/raw"

REQUIRED_FILES = [
    "train_FD001.txt",
    "test_FD001.txt",
    "RUL_FD001.txt",
]


def verify() -> bool:
    print("Verifying dataset...\n")
    all_found = True

    for file_name in REQUIRED_FILES:
        path = os.path.join(DATA_PATH, file_name)

        if os.path.exists(path):
            print(f"FOUND: {file_name}")
        else:
            print(f"MISSING: {file_name}")
            all_found = False

    return all_found


if __name__ == "__main__":
    is_valid = verify()
    raise SystemExit(0 if is_valid else 1)
