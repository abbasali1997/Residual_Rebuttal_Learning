# In this script, we will go through the jsons of the papers without rebuttals.
# For each row we will search the web for the paper pdf and download it to the local storage for processing

import openreview_tool
import json
from tqdm import tqdm
import traceback
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

MAX_RETRIES = 3
RETRY_DELAY = 5
MAX_WORKERS = 10  # Tune based on system/network

parser = argparse.ArgumentParser()
parser.add_argument("--split", type=str, help="train or test", default="test")
args = parser.parse_args()

split = args.split.lower()

file_path = Path(f"../data/{split}/papers_without_rebuttals.json")

if file_path.exists():
    with file_path.open("r") as f:
        review_data = json.load(f)
else:
    raise FileNotFoundError(f"File not found: {file_path}")

download_path=Path(f"../data/papers_pdfs/{split}")

if not download_path.exists():
    download_path.mkdir()

# Connect to OpenReview
client = openreview.Client(
    baseurl='https://api.openreview.net',
    username='hys97waf@rhrk.uni-kl.de',
    password='Infotech123#'
)

lock = Lock()  # For thread-safe writes
errors = []

def download_paper(paper):
    try:
        forum_id = paper['paper_id']
        print('Downloading forum {}'.format(forum_id))
        for attempt in range(MAX_RETRIES):
            try:
                f = client.get_attachment(id=forum_id, field_name='pdf')
                with open(f'{download_path}/{forum_id}.pdf', 'wb') as op:
                    op.write(f)
                break
            except Exception as e:
                time.sleep(RETRY_DELAY)
        else:
            raise RuntimeError(f"Failed to fetch attachment for {forum_id} after {MAX_RETRIES} attempts")
        return

    except Exception as e:
        with lock:
            errors.append({
                "paper_id": paper.get("paper_id", "unknown"),
                "error": str(e),
                "traceback": traceback.format_exc()
            })
        return

# Run with multithreading
processed_data = []
with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = {executor.submit(download_paper, paper): paper for paper in review_data}
    for future in tqdm(as_completed(futures), total=len(review_data), desc=f"Downloading papers [{split} set]"):
        processed_data.append(future.result())

# Save errors
if errors:
    with open("data/processing_errors.json", "w") as f:
        json.dump(errors, f, indent=2)


download_paper(review_data[0])