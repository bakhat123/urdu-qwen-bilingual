"""Push the scraped VOA Urdu JSONL (+ request log as collection evidence) to a PRIVATE HF dataset."""
import sys
from datasets import load_dataset
from huggingface_hub import HfApi

user = sys.argv[1]; repo = f"{user}/urdu-scraped-voa"
ds = load_dataset("json", data_files="data/scraped_voa_urdu.jsonl", split="train")
print(ds, f"{sum(len(t.encode()) for t in ds['text'])/1e6:.1f} MB")
ds.push_to_hub(repo, private=True)
HfApi().upload_file(path_or_fileobj="data/scraped_voa_urdu_log.tsv", path_in_repo="evidence/request_log.tsv",
                    repo_id=repo, repo_type="dataset")
# marker that tells the N1 notebook the upload is complete
import io
HfApi().upload_file(path_or_fileobj=io.BytesIO(b"done\n"), path_in_repo="COMPLETE", repo_id=repo, repo_type="dataset")
print("COMPLETE marker uploaded")
