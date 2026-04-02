from src.data.ingestion import load_cmapss


def main() -> None:
    df = load_cmapss("data/raw/train_FD001.txt")
    print(df.head())
    print("\nShape:", df.shape)


if __name__ == "__main__":
    main()
