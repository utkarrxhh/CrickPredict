import certifi
import json
import shutil
import ssl
import urllib.request

from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
ZIP_PATH = RAW_DIR / "ipl_json.zip"
EXTRACT_DIR = RAW_DIR / "ipl_json"

DATA_URL = "https://cricsheet.org/downloads/ipl_json.zip"
EXPECTED_MATCHES = 1243


def download_archive():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not ZIP_PATH.exists():
        print("Downloading official IPL archive...")

        temporary_path = ZIP_PATH.with_suffix(".zip.part")

        request = urllib.request.Request(
            DATA_URL,
            headers={"User-Agent": "CrickPredict/1.0"}
        )

        ssl_context = ssl.create_default_context(
            cafile=certifi.where()
        )

        with urllib.request.urlopen(
            request, timeout=120, context=ssl_context
        ) as response:
            with temporary_path.open("wb") as output:
                shutil.copyfileobj(response, output)

        temporary_path.replace(ZIP_PATH)

    print("Archive available:", ZIP_PATH)
    print("Archive size:", round(ZIP_PATH.stat().st_size / 1024 / 1024, 2), "MB")


def validate_archive():
    print("\nChecking ZIP integrity...")

    with ZipFile(ZIP_PATH, "r") as archive:
        bad_member = archive.testzip()

        if bad_member:
            raise ValueError(f"Corrupt ZIP member: {bad_member}")

        json_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".json")
            and not name.endswith("/")
        ]

        if len(json_files) != EXPECTED_MATCHES:
            raise ValueError(
                f"Expected {EXPECTED_MATCHES} JSON files, "
                f"found {len(json_files)}. "
                "Check the current official archive count."
            )

        if len(set(json_files)) != len(json_files):
            raise ValueError("Duplicate JSON filenames detected.")

        print("ZIP integrity: PASSED")
        print("JSON files found:", len(json_files))

        total_innings = 0
        total_deliveries = 0
        all_teams = set()
        all_seasons = set()
        all_dates = []

        print("\nValidating individual match files...")

        for index, filename in enumerate(json_files, start=1):

            member_path = PurePosixPath(filename)

            if ".." in member_path.parts or member_path.is_absolute():
                raise ValueError(f"Unsafe archive path: {filename}")

            with archive.open(filename) as file:
                match = json.load(file)

            if not all(key in match for key in [
                "meta", "info", "innings"
            ]):
                raise ValueError(
                    f"Missing required top-level fields: {filename}"
                )

            info = match["info"]

            if not isinstance(info.get("teams"), list):
                raise ValueError(f"Invalid teams field: {filename}")

            if len(info["teams"]) != 2:
                raise ValueError(f"Unexpected team count: {filename}")

            if not isinstance(info.get("dates"), list):
                raise ValueError(f"Invalid dates field: {filename}")

            if not isinstance(match["innings"], list):
                raise ValueError(f"Invalid innings field: {filename}")

            all_teams.update(info["teams"])
            all_seasons.add(str(info.get("season", "unknown")))
            all_dates.extend(info["dates"])

            for inning in match["innings"]:

                if not isinstance(inning.get("overs"), list):
                    raise ValueError(f"Invalid overs data: {filename}")

                total_innings += 1

                for over in inning["overs"]:

                    if not isinstance(over.get("deliveries"), list):
                        raise ValueError(f"Invalid deliveries: {filename}")

                    for delivery in over["deliveries"]:

                        if not all(key in delivery for key in [
                            "batter", "bowler", "runs"
                        ]):
                            raise ValueError(
                                f"Invalid delivery record: {filename}"
                            )

                        if "total" not in delivery["runs"]:
                            raise ValueError(
                                f"Missing total runs: {filename}"
                            )

                        total_deliveries += 1

            if index % 250 == 0:
                print(f"Validated {index}/{len(json_files)} matches")

        if total_deliveries == 0:
            raise ValueError("No ball-by-ball deliveries found.")

        print("\nAll JSON files validated successfully.")

        return {
            "matches": len(json_files),
            "innings": total_innings,
            "deliveries": total_deliveries,
            "teams": sorted(all_teams),
            "seasons": sorted(all_seasons),
            "first_date": min(all_dates),
            "last_date": max(all_dates)
        }


def extract_archive():
    print("\nExtracting original IPL JSON files...")

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    with ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(EXTRACT_DIR)

    extracted_files = list(EXTRACT_DIR.rglob("*.json"))

    if len(extracted_files) != EXPECTED_MATCHES:
        raise ValueError("Extracted file count does not match archive.")

    print("Extraction: PASSED")
    print("Extracted JSON files:", len(extracted_files))


def save_manifest(summary):
    manifest = RAW_DIR / "CRICSHEET_SOURCE.txt"

    content = f"""
CRICPREDICT - CRICSHEET DATA SOURCE

Source: Cricsheet
Download URL: {DATA_URL}

Format: JSON
License: Open Data Commons Attribution License (ODC-By 1.0)

Validated at:
{datetime.now(timezone.utc).isoformat()}

Matches: {summary['matches']}
Innings: {summary['innings']}
Deliveries: {summary['deliveries']}

Date range: {summary['first_date']} to {summary['last_date']}

Teams:
{chr(10).join(summary['teams'])}

Seasons:
{', '.join(summary['seasons'])}

Original archive:
{ZIP_PATH.name}

Important:
Original source files are preserved.
Do not manually modify raw historical data.
"""

    manifest.write_text(content.strip() + "\n")

    print("Data source manifest saved.")


def update_progress():
    status_file = BASE_DIR / "PROJECT_STATUS.md"

    content = status_file.read_text()

    milestones = [
        "IPL historical data downloaded",
        "JSON data integrity tested"
    ]

    for milestone in milestones:
        content = content.replace(
            f"- [ ] {milestone}",
            f"- [x] {milestone}"
        )

    status_file.write_text(content)

    print("Progress tracker updated.")


def main():
    print("========== CRICKPREDICT DATA ACQUISITION ==========")

    download_archive()

    summary = validate_archive()

    extract_archive()

    save_manifest(summary)

    update_progress()

    print("\n========== DATA ACQUISITION SUCCESSFUL ==========")
    print("Matches:", summary["matches"])
    print("Innings:", summary["innings"])
    print("Deliveries:", summary["deliveries"])
    print("Teams:", len(summary["teams"]))
    print("Seasons:", len(summary["seasons"]))
    print("Date range:", summary["first_date"], "-", summary["last_date"])


if __name__ == "__main__":
    main()
