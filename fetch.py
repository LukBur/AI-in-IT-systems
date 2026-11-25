import csv
import re
import time
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
BASE_URL = "https://reco.nz"


def parse_solve_page(session, url):
    """Pobiera wyłącznie scramble, czas oraz rekonstrukcję dla wskazanego adresu URL."""
    try:
        response = session.get(url, headers=HEADERS, timeout=10)
        if response.status_code != 200:
            return None

        soup = BeautifulSoup(response.text, "html.parser")

        # 1. Wyciąganie czasu z tabeli HTML (komórka pod TIME)
        time_sec = None
        table = soup.find("table")
        if table:
            for row in table.find_all("tr"):
                cols = [td.get_text(strip=True) for td in row.find_all(["td", "th"])]
                if cols and cols[0].upper() == "TIME" and len(cols) > 1:
                    try:
                        time_sec = float(cols[1])
                    except ValueError:
                        pass

        # 2. Wyciąganie scramble'a oraz linii rekonstrukcji z tekstu strony
        page_text = soup.get_text("\n")
        lines = [line.strip() for line in page_text.split("\n") if line.strip()]

        scramble = ""
        reco_lines = []
        scramble_found = False

        for line in lines:
            # Identyfikacja Scramble'a (ciąg notacji WCA o długości min. 15 znaków)
            if not scramble_found and re.match(r"^[RLUDFBrludfb1-2'\s]{15,}$", line):
                scramble = line
                scramble_found = True
                continue

            # Identyfikacja linii rekonstrukcji (linie zawierające komentarze //)
            if "//" in line:
                reco_lines.append(line)

        # 3. Walidacja – odrzucamy "niedopałki" bez scramble'a LUB rekonstrukcji
        if not scramble or not reco_lines:
            return None

        # 4. Formatowanie rekonstrukcji z nową linią na początku i na końcu
        raw_reconstruction = "\n" + "\n".join(reco_lines) + "\n"

        return {
            "scramble": scramble,
            "time_sec": time_sec,
            "raw_reconstruction": raw_reconstruction,
        }

    except Exception as e:
        print(f"[-] Błąd pobierania {url}: {e}")
        return None


def main():
    session = requests.Session()

    # Zakres ID ułożeń (np. od 14000 do 14241)
    # Zmień zakres według potrzeb
    start_id = 14134
    end_id = 13000

    urls = [f"{BASE_URL}/solve/{i}" for i in range(start_id, end_id - 1, -1)]

    print(
        f"=== Rozpoczynanie scrapingu {len(urls)} ułożeń (od ID {start_id} do {end_id}) ==="
    )

    dataset = []
    saved_count = 0

    for idx, url in enumerate(urls, 1):
        print(f"[{idx}/{len(urls)}] Pobieranie: {url} ...", end=" ")
        data = parse_solve_page(session, url)

        if data:
            dataset.append(data)
            saved_count += 1
            print(f"[OK] (Czas: {data['time_sec']}s)")
        else:
            print("[POMINIĘTO - brak danych]")

        time.sleep(0.5)  # Odstęp pół sekundy między zapytaniami

    # Zapis do CSV
    output_filename = "reco_rubik_dataset.csv"
    if dataset:
        fieldnames = ["scramble", "time_sec", "raw_reconstruction"]
        with open(output_filename, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(dataset)

        print(
            f"\n[+] Zakończono! Zapisano {saved_count} pełnych rekordów do pliku '{output_filename}'."
        )
    else:
        print("\n[-] Brak poprawnych rekordów do zapisania.")


if __name__ == "__main__":
    main()
