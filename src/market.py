"""Read public aggregates locally. Never run workbook macros."""

from pathlib import Path
import subprocess, re
import pandas as pd
import openpyxl, pypdf
from src.vehicle_summary import save


def market():
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    urls = {
        f"{i}.pdf": f"https://www.gisa.ca/Documents/View/{i}"
        for i in [2348, 6325, 6014]
    }
    urls["ibc.xlsm"] = "https://assets.ibc.ca/f/339220/x/719a45ef28/hcmu_e_2026.xlsm"
    for file, url in urls.items():
        if not (raw / file).exists():
            subprocess.run(["curl", "-fLsS", url, "-o", str(raw / file)], check=True)
    pages = pypdf.PdfReader(raw / "6325.pdf").pages
    rows = []
    for page in pages[28:31]:
        lines = [
            " ".join(s.split())
            for s in page.extract_text(extraction_mode="layout").splitlines()
            if s.strip()
        ]
        for i, s in enumerate(lines):
            if s.startswith("2021 "):
                cover = lines[i - 1].split(" / ")[0]
            if re.match(r"^202[1-5] ", s) and "$" not in cover:
                a = s.replace(",", "").split()
                rows.append(
                    [
                        cover.replace(" - All codes", ""),
                        int(a[0]),
                        *map(float, a[1:7]),
                        *map(float, a[-3:]),
                    ]
                )
    market = pd.DataFrame(
        rows,
        columns=[
            "Coverage",
            "Year",
            "Written vehicles",
            "Earned vehicles",
            "Written CAD",
            "Earned CAD",
            "Claims",
            "Loss + LAE",
            "Premium",
            "Loss cost",
            "Loss ratio %",
        ],
    )
    assert (
        market.query("Coverage=='Total' and Year==2025")["Loss cost"].item() == 1451.53
    )
    market.to_csv("artifacts/ontario.csv", index=False)
    w = openpyxl.load_workbook(raw / "ibc.xlsm", read_only=True, data_only=True)
    frame = pd.DataFrame(
        [r[::2] for r in w.worksheets[1].iter_rows(min_row=4, values_only=True)],
        columns=[
            "Collision",
            "Comprehensive",
            "DCPD",
            "Accident benefits",
            "Make",
            "Model",
            "Body",
            "Year",
            "Power",
            "Theft",
        ],
    )
    for c in frame.columns:
        if c not in ["Make", "Model", "Body", "Power"]:
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
    frame.dropna(subset=["Year", "Make"]).to_parquet(
        "data/vehicles.parquet", index=False
    )
    save(frame.dropna(subset=["Year", "Make"]))
    print(market.Coverage.unique(), frame.shape)


if __name__ == "__main__":
    market()
