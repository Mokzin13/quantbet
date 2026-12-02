from pathlib import Path
import pandas as pd

OLD_DATA_DIR = Path(r"C:\Machine Learning\Betting Data")
NEW_EPL_PATH = Path("data/raw_2627/epl_results_2627.csv")
NEW_LALIGA_PATH = Path("data/raw_2627/laliga_results_2627.csv")


def read_table(file_path: Path) -> pd.DataFrame:
    if file_path.suffix.lower() == ".csv":
        for enc in ("utf-8-sig", "latin1"):
            try:
                return pd.read_csv(file_path, encoding=enc, on_bad_lines="skip")
            except UnicodeDecodeError:
                continue
    elif file_path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    raise ValueError(f"Unsupported file type: {file_path.name}")


files = sorted(
    f for f in OLD_DATA_DIR.rglob("*")
    if f.is_file() and f.suffix.lower() in (".csv", ".xlsx", ".xls")
)

print(f"Found {len(files)} data files in '{OLD_DATA_DIR}':\n")

schema_groups = {}
old_teams = set()

for f in files:
    rel_path = f.relative_to(OLD_DATA_DIR)
    try:
        df = read_table(f)
        cols = tuple(df.columns)
        schema_groups.setdefault(cols, []).append(str(rel_path))
        print(f"  {rel_path} -> {len(df)} rows, {len(cols)} cols")

        for col in ("HomeTeam", "Home", "home", "home_team"):
            if col in df.columns:
                old_teams.update(df[col].dropna().astype(str).str.strip().unique())
                break
    except Exception as e:
        print(f"  {rel_path} -> ERROR: {e}")

print(f"\n=== Unique Column Schemas Found: {len(schema_groups)} ===")
for idx, (cols, file_list) in enumerate(schema_groups.items(), 1):
    print(f"\nSchema {idx} ({len(file_list)} files, e.g. {file_list[0]}):")
    print(list(cols))

new_epl = pd.read_csv(NEW_EPL_PATH)
new_laliga = pd.read_csv(NEW_LALIGA_PATH)
new_teams = set(new_epl["home"].dropna().unique()) | set(new_laliga["home"].dropna().unique())

print("\n=== 2026/27 Feed Columns ===")
print(list(new_epl.columns))

print("\n=== 2026/27 Teams Missing From Historical Data (Name Mismatches) ===")
print(sorted(new_teams - old_teams))