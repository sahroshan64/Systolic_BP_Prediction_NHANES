import urllib.request
from pathlib import Path

FILES = ["DEMO_L", "BPXO_L", "BMX_L", "GHB_L", "TCHOL_L", "HDL_L",
         "SMQ_L", "ALQ_L", "PAQ_L", "SLQ_L", "DIQ_L", "BPQ_L"]
URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{}.xpt"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

OUT_DIR.mkdir(parents=True, exist_ok=True)
for name in FILES:
    target = OUT_DIR / f"{name}.xpt"
    if target.exists():
        print(f"skip  {target}")
        continue
    with urllib.request.urlopen(URL.format(name), timeout=120) as resp:
        xpt = resp.read()
    target.write_bytes(xpt)
    print(f"saved {target} ({len(xpt) / 1e6:.1f} MB)")
