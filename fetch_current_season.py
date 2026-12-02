import os
import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data"
OUTPUT_DIR = "data/raw_2627"

os.makedirs(OUTPUT_DIR, exist_ok=True)

files_to_pull = {
    "epl_results_2627.csv": f"{BASE_URL}/ENG_1_premier-league/results_2627.csv",
    "epl_fixtures_2627.csv": f"{BASE_URL}/ENG_1_premier-league/fixtures_2627.csv",
    "laliga_results_2627.csv": f"{BASE_URL}/ESP_1_la-liga/results_2627.csv",
    "laliga_fixtures_2627.csv": f"{BASE_URL}/ESP_1_la-liga/fixtures_2627.csv",
}

for local_name, url in files_to_pull.items():
    df = pd.read_csv(url)
    save_path = os.path.join(OUTPUT_DIR, local_name)
    df.to_csv(save_path, index=False)
    print(f"Saved {local_name}: {len(df)} rows -> {save_path}")