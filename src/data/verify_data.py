import os


DATA_PATHS = [
    "data/raw",
    "data/raw/CMaps",
]

REQUIRED_FILES = [
    "train_FD001.txt",
    "test_FD001.txt",
    "RUL_FD001.txt",
]


def verify() -> bool:
    print("Verifying dataset...\n")
    all_found = True

    for file_name in REQUIRED_FILES:
        exists = any(
            os.path.exists(os.path.join(data_path, file_name)) for data_path in DATA_PATHS
        )

        if exists:
            print(f"FOUND: {file_name}")
        else:
            print(f"MISSING: {file_name}")
            all_found = False

    return all_found


if __name__ == "__main__":
    is_valid = verify()
    raise SystemExit(0 if is_valid else 1)
