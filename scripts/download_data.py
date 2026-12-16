"""Download the UCI dataset into data/raw (249 MB zip, CC BY 4.0)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from energy_forecasting.data import download_dataset

if __name__ == "__main__":
    print(download_dataset(Path(__file__).resolve().parents[1] / "data" / "raw"))
