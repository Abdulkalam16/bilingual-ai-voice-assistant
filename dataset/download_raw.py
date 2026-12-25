import subprocess
import tarfile
import os

url = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz"
os.makedirs("dataset/raw", exist_ok=True)
path = "dataset/raw/massive.tar.gz"

# 1. Fast download with progress bar using Windows built-in curl
print("Downloading with progress bar...")
subprocess.run(["curl.exe", "-C", "-", "-L", "--progress-bar", url, "-o", path], check=True)

# 2. Extract ONLY Tamil and English files (skips other 49 languages)
print("Extracting ta-IN and en-US only...")
with tarfile.open(path, "r:gz") as t:
    target_files = [m for m in t.getmembers() if m.name.endswith(("ta-IN.jsonl", "en-US.jsonl"))]
    t.extractall("dataset/raw", members=target_files)

print("Done! Extracted:", [m.name for m in target_files])