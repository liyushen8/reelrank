"""Download a small complete TSV prefix or the CIFAR-10 test file. No logs are uploaded."""

import argparse
import gzip
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

CRITEO = "https://huggingface.co/datasets/criteo/criteo-attribution-dataset/resolve/904188a63cbad78bee43cd26ff5ee4ac77903986/criteo_attribution_dataset.tsv.gz"
CIFAR = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", action="store_true")
    args = parser.parse_args()
    if args.images:
        with urlopen(CIFAR, timeout=120) as src, open("images.parquet", "wb") as dst:
            shutil.copyfileobj(src, dst)
    else:
        request = Request(CRITEO, headers={"Range": "bytes=0-18000000"})
        with (
            urlopen(request, timeout=120) as src,
            gzip.GzipFile(fileobj=src) as stream,
            open("events.tmp", "wb") as dst,
        ):
            for _ in range(200001):
                line = stream.readline()
                if not line.endswith(b"\n"):
                    raise ValueError("Incomplete TSV")
                dst.write(line)
        Path("events.tmp").replace("events.tsv")
