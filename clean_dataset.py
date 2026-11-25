import re
import pandas as pd

INPUT_FILE = "reco_rubik_dataset.csv"
OUTPUT_FILE = "reco_rubik_dataset_cleaned.csv"


def clean_moves_notation(text: str) -> str:
    """Oczyszcza notację ułożenia:

    usuwa komentarze (np. // xxcross), znaki nowej linii, nawiasy oraz
    nadmiarowe spacje.
    """
    if pd.isna(text) or not isinstance(text, str):
        return ""

    # 1. Usuń komentarze jednolinijkowe w stylu '// komentarz' oraz '/* ... */'
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)

    # 2. Usuń nawiasy używane w rekonstrukcjach: (), [], {}
    text = re.sub(r"[\(\)\[\]\{\}]", "", text)

    # 3. Zamień znaki nowej linii na spacje
    text = text.replace("\n", " ").replace("\r", " ")

    # 4. Zamień wielokrotne spacje na pojedynczą i usuń spacje krawędziowe
    text = re.sub(r"\s+", " ", text).strip()

    return text


def count_moves(reconstruction_str: str) -> int:
    """Zlicza liczbę ruchów na podstawie czystego ciągu notacji WCA."""
    if not reconstruction_str:
        return 0
    tokens = reconstruction_str.split(" ")
    # Wyciągamy tylko poprawne tokeny ruchów WCA (np. R, U2, F', r, M, x, z')
    valid_moves = [t for t in tokens if re.match(r"^[RLUDFBrludfbMESxzy][2']?$", t)]
    return len(valid_moves)


def preprocess_dataset(input_csv: str, output_csv: str):
    print(f"[+] Wczytywanie danych z pliku: {input_csv}")
    try:
        df = pd.read_csv(input_csv)
    except FileNotFoundError:
        print(
            f"[-] Błąd: Nie znaleziono pliku '{input_csv}'. Upewnij się, że uruchomiłeś najpierw scraper."
        )
        return

    initial_count = len(df)
    print(f"[+] Liczba rekordów przed czyszczeniem: {initial_count}")

    # 1. Usuwanie rekordów z brakującym scramble'em lub rekonstrukcją
    df = df.dropna(subset=["scramble", "raw_reconstruction"]).copy()

    # 2. Tworzenie kolumny z czystą notacją (bez // komentarzy)
    df["clean_reconstruction"] = df["raw_reconstruction"].apply(clean_moves_notation)
    df["scramble"] = df["scramble"].apply(clean_moves_notation)

    # Odfiltrowanie ewentualnych pustych ciągów
    df = df[(df["scramble"].str.len() > 0) & (df["clean_reconstruction"].str.len() > 0)]

    # 3. Obliczanie dokładnej liczby ruchów
    df["move_count"] = df["clean_reconstruction"].apply(count_moves)

    # 4. Wyliczanie wskaźnika TPS (Turns Per Second)
    df["time_sec"] = pd.to_numeric(df["time_sec"], errors="coerce")
    df["move_count"] = pd.to_numeric(df["move_count"], errors="coerce")

    # Przeliczenie TPS dla wszystkich wierszy
    df["tps"] = (df["move_count"] / df["time_sec"]).round(2)

    # ... [dalsza część czyszczenia i zapis do csv] ...

    # Ustawienie formatowania floatów do 2 miejsc po przecinku
    pd.set_option("display.float_format", lambda x: "%.2f" % x)

    print("=== Podsumowanie statystyczne zbioru (pandas describe) ===")
    print(df[["time_sec", "move_count", "tps"]].describe())
    # Wyświetlenie wszystkich trzech kolumn
    print("=== Podsumowanie statystyczne zbioru (pandas describe) ===")
    print(df[["time_sec", "move_count", "tps"]].describe())

    # 5. Filtracja anomalii (Outliers)
    # CFOP rzadko wymaga mniej niż 20 ruchów lub więcej niż 120 ruchów
    df = df[(df["move_count"] >= 20) & (df["move_count"] <= 120)]

    final_count = len(df)
    removed_count = initial_count - final_count

    # 6. Zapis przetworzonej ramki danych
    df.to_csv(output_csv, index=False, encoding="utf-8")

    print(f"\n[+] Czyszczenie zakończone!")
    print(f"    - Zachowane rekordy: {final_count}")
    print(f"    - Usunięte niepoprawne rekordy: {removed_count}")
    print(f"[+] Oczyszczone dane zapisano w: '{output_csv}'\n")

    # Podsumowanie statystyczne w konsoli (przydatne do sprawozdania)
    print("=== Podsumowanie statystyczne zbioru ===")
    print(df[["time_sec", "move_count", "tps"]].describe())


if __name__ == "__main__":
    preprocess_dataset(INPUT_FILE, OUTPUT_FILE)
