"""Resume the fixed official model snapshot with parallel HTTP byte ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

from huggingface_hub import get_hf_file_metadata, hf_hub_url
import requests

REPO = "Qwen/Qwen3-4B"
REV = "1cfa9a7208912126459214e8b04321603b3df60c"
ROOT = Path(__file__).resolve().parents[4]
DEST = ROOT / "LLM/Models/Qwen3-4B/weights"
CHUNK = 16 * 1024 * 1024

def get_range(name, url, total, start, stop):
    folder = DEST / ".ranges" / name
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / str(start)
    if part.is_file() and part.stat().st_size == stop - start:
        return part
    work = part.with_suffix(".partial")
    expected = f"bytes {start}-{stop-1}/{total}"
    for attempt in range(5):
        try:
            with requests.get(
                url, headers={"Range": f"bytes={start}-{stop-1}"},
                timeout=(12, 35), stream=True,
            ) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"{name}: expected {expected}, response status {response.status_code}, "
                                     f"range {response.headers.get('Content-Range')}")
                with work.open("wb") as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            if work.stat().st_size != stop - start:
                raise ValueError(f"{name}: incomplete range {start}")
            work.replace(part)
            return part
        except (requests.RequestException, ValueError, OSError) as error:
            if attempt == 4:
                raise RuntimeError(f"{name}: could not download range {start}:{stop} ({type(error).__name__})") from None
            time.sleep(attempt + 1)

def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    index = json.loads((DEST / "model.safetensors.index.json").read_text(encoding="utf-8"))
    names = sorted(set(index["weight_map"].values()))
    expected_shards = {}
    jobs = []
    for name in names:
        url = hf_hub_url(REPO, name, revision=REV)
        metadata = get_hf_file_metadata(url, timeout=15)
        if metadata.commit_hash != REV or len(metadata.etag) != 64:
            raise ValueError(f"Model revision/hash information does not match for {name}")
        expected_shards[name] = (metadata.size, metadata.etag)
        dest = DEST / name
        if dest.is_file() and dest.stat().st_size == metadata.size and file_hash(dest) == metadata.etag:
            continue
        for start in range(0, metadata.size, CHUNK):
            mirror = f"https://modelscope.cn/models/{REPO}/resolve/master/{name}"
            jobs.append((name, mirror, metadata.size, start, min(start + CHUNK, metadata.size)))

    total = sum(job[4] - job[3] for job in jobs)
    complete = 0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=12) as executor:
        tasks = {executor.submit(get_range, *job): job for job in jobs}
        for index, future in enumerate(as_completed(tasks), 1):
            job = tasks[future]
            future.result()
            complete += job[4] - job[3]
            if index % 10 == 0 or index == len(jobs):
                elapsed = max(time.perf_counter() - started, 1e-6)
                print(f"Verified ranges: {complete/1e9:.2f}/{total/1e9:.2f} GB "
                      f"at {complete/1e6/elapsed:.1f} MB/s", flush=True)

    for name, (size, expected) in expected_shards.items():
        dest = DEST / name
        folder = DEST / ".ranges" / name
        if not (dest.is_file() and dest.stat().st_size == size and file_hash(dest) == expected):
            work = dest.with_suffix(".joining")
            digest = hashlib.sha256()
            with work.open("wb") as stream:
                for start in range(0, size, CHUNK):
                    with (folder / str(start)).open("rb") as part:
                        while block := part.read(1024 * 1024):
                            digest.update(block)
                            stream.write(block)
            if work.stat().st_size != size or digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
            work.replace(dest)
        print(f"Official SHA-256 confirmed for {name}", flush=True)
        if folder.is_dir():
            for start in range(0, size, CHUNK):
                (folder / str(start)).unlink(missing_ok=True)
            folder.rmdir()
    identity = {"repository": REPO, "revision": REV, "source": f"https://huggingface.co/{REPO}",
                "download_mirror": f"https://modelscope.cn/models/{REPO}",
                "shards_sha256": {name: values[1] for name, values in expected_shards.items()}}
    (DEST / "model_info.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    print(f"Model ready: {DEST}", flush=True)

if __name__ == "__main__":
    main()
