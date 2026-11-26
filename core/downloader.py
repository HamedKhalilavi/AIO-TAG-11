import argparse
import json
import time
import datetime
import requests
import bs4
from pathlib import Path
from urllib.parse import urljoin
from core.config import (
    RAW_DIR,
    DOWNLOAD_STATUS_FILE,
    GDRIVE_FOLDER_ID,
)
from core.utils import setup_logger

logger = setup_logger("Level1-Downloader")

# =========================================================================
# Full DeepFashion Google Drive Manifest
# =========================================================================
FILES_MANIFEST = [
    # 1. CATEGORY AND ATTRIBUTE PREDICTION BENCHMARK
    ("Category and Attribute Prediction Benchmark/README.txt", "0B7EVK8r0v71pdERsaTdrbS1VbzA", "0-HwZYmeXLGe5s7yQvfxm9nQ", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Eval/list_eval_partition.txt", "0B7EVK8r0v71pdS1FMlNreEwtc1E", "0-_AL8Vhcl1UUYuw7NbGnZtA", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_coarse/list_attr_cloth.txt", "0B7EVK8r0v71pYnBKQVBOaHR1WWs", "0-N8iNXTUvwLteEixb7emjwg", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_coarse/list_attr_img.txt", "0B7EVK8r0v71pWXE4QWotX2hxQ1U", "0-3w0aVsDrCfaDNG1eH6Pirw", "Annotations (888MB)"),
    ("Category and Attribute Prediction Benchmark/Anno_coarse/list_bbox.txt", "0B7EVK8r0v71pT0RDNENnV2NiWTQ", "0-7v9ZpbYNPacJX2SCtQ7RWQ", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_coarse/list_category_cloth.txt", "0B7EVK8r0v71pWnFiNlNGTVloLUk", "0-ClgptLwFKxgFU4HfAakqmw", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_coarse/list_category_img.txt", "0B7EVK8r0v71pTGNoWkhZeVpzbFk", "0-Dm6R_wuniTptUQSrWT7tSg", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_coarse/list_landmarks.txt", "0B7EVK8r0v71pbU5semhCZ1Jwdkk", "0-jim_RsrYas1nWpYlR1PUMA", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/list_attr_cloth.txt", "1MF6hspZFdAkatamxmUr4ZRcKyw0_SHBm", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/list_attr_img.txt", "1PsFjkTJ7OKNbgZQJHffFYqMyAwv4fBW9", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/list_category_cloth.txt", "1JYqeD2gUtWcYWU31QQ1fTCnDX7CN2KpA", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/test.txt", "17RrIH3bpUJliOnhCAJ54sHzD9u_hqRcq", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/test_attr.txt", "1d8oXTex6rYOE-_xwpkxTjIJ0KvyLLhB_", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/test_bbox.txt", "1CyKnxpw3fnXS2sDIP3LTbN6rAM2iwflU", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/test_cate.txt", "1hLEIwHgdTSqyiaFwD4RL6T1jufEKnmII", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/test_landmarks.txt", "1Aw-OfLcLoYPTaBSZNeJIhYAeNJiM0la2", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/train.txt", "1c5nxZUszGkdP3iHwqoa5Q7lshzwfDV1e", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/train_attr.txt", "12Ab6NbPSJWGgAy2PKrHWcf1QhRnch-fl", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/train_bbox.txt", "1LP5HEdb8i_eWWjyOXA0487iwWxWHpoRt", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/train_cate.txt", "1ybstm7IpFyxCKVxGmkq_kCab-CZD1TCK", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/train_landmarks.txt", "1SSvWfzGlTJns1FcevzLE0QmlDjYAuBJY", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/val.txt", "1fdK8-HDmba9kQD2m_o8CLViokvEwfKKp", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/val_attr.txt", "1NyiLhfsTI_NWCLFLE--kNT4C_QdO0ST6", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/val_bbox.txt", "1NU7h1X1PFBMgbtF4llrAyyRY8Jllxi_y", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/val_cate.txt", "1GryQ2Rv9KuTqaKK_zHcVicKXltrf7AH-", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Anno_fine/val_landmarks.txt", "15MRze0EediA4jyFXucTJX9Tpnqsq1ATd", "", "Metadata"),
    ("Category and Attribute Prediction Benchmark/Img/img.zip", "0B7EVK8r0v71pa2EyNEJ0dE9zbU0", "0-CPiKS-AiE8IDonk54WJ5_w", "Archive (~8.6GB)"),
    ("Category and Attribute Prediction Benchmark/Img/img_highres.zip", "1YqbWP1PvuhA1uD3MErjYiXPA1a8MJBP2", "", "Archive (~18GB)"),

    # 2. CONSUMER-TO-SHOP CLOTHES RETRIEVAL BENCHMARK
    ("Consumer-to-shop Clothes Retrieval Benchmark/README.txt", "0B7EVK8r0v71pdEFRZFRkZWZOMEE", "0-1XY9yAFPs9pkkXmLQfsB5Q", "Metadata"),
    ("Consumer-to-shop Clothes Retrieval Benchmark/Eval/list_eval_partition.txt", "0B7EVK8r0v71pZXpQWm5DazlfRjQ", "0-32x8jb4udrfUGJlRGvkz2w", "Metadata"),
    ("Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_attr_cloth.txt", "0B7EVK8r0v71pTWdwNTlLd2k4Y0U", "0-uxTt3T2EkoLGLphSjXvbtw", "Metadata"),
    ("Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_attr_items.txt", "0B7EVK8r0v71pVG13N0pONy1LOEU", "0-pf_U7nL0IpfU2-psa-yGlQ", "Metadata"),
    ("Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_attr_type.txt", "0B7EVK8r0v71pX0ZfVXRWbk1jTDA", "0-w318T_jyuYbNN0d8YmkBNA", "Metadata"),
    ("Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_bbox_consumer2shop.txt", "0B7EVK8r0v71pTWZDaVdhWmJUd2M", "0-XqQw0ucYrM4DEQRQ6uFYtg", "Metadata"),
    ("Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_item_consumer2shop.txt", "0B7EVK8r0v71pZVhoRnY4YzBkSmc", "0-1ODTKxm-YJ7tp-UePEWcoA", "Metadata"),
    ("Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_landmarks_consumer2shop.txt", "0B7EVK8r0v71pSkJvOEUtQk15ZjA", "0-_y5W5Qrd3uSos84VBQ66Tw", "Metadata"),
    ("Consumer-to-shop Clothes Retrieval Benchmark/Img/img.zip", "0B7EVK8r0v71paDZPZUJ4OXBjTGM", "0-_qjqaX-ack-_TKW-i8PAfw", "Archive (~12GB)"),
    ("Consumer-to-shop Clothes Retrieval Benchmark/Img/img_highres.zip", "1cVG_qW2VgN2aoWP5SK_nBo8FronJRsmn", "", "Archive (~23GB)"),

    # 3. FASHION LANDMARK DETECTION BENCHMARK
    ("Fashion Landmark Detection Benchmark/README.txt", "0B7EVK8r0v71pbXdBUWNwd1h2ck0", "0-1WJR8mO4xpf1Sw_6HqhU3g", "Metadata"),
    ("Fashion Landmark Detection Benchmark/Eval/list_eval_partition.txt", "0B7EVK8r0v71pakJzTEM0a2Q4Qm8", "0-dV_ZieVusp7hGTFgrS8j7Q", "Metadata"),
    ("Fashion Landmark Detection Benchmark/Anno/list_bbox.txt", "0B7EVK8r0v71pR3NhODVieU0tT1E", "0--3aiwknE1-yp_IL8FFduOQ", "Metadata"),
    ("Fashion Landmark Detection Benchmark/Anno/list_joints.txt", "1Yi6BIRhbScbIxWbQTyae8WIeV0eOjdeQ", "", "Metadata"),
    ("Fashion Landmark Detection Benchmark/Anno/list_landmarks.txt", "0B7EVK8r0v71pZ3pGVFZ0YjZVTjg", "0-0gehtXKdYFmnr_sbECyxFA", "Metadata"),
    ("Fashion Landmark Detection Benchmark/Img/img.zip", "0B7EVK8r0v71pSU9nOXVDMk9WbWM", "0-EzR6841I34TqhFbbsppLiQ", "Archive (~3.0GB)"),

    # 4. FASHION SYNTHESIS BENCHMARK
    ("Fashion Synthesis Benchmark/README.txt", "0B7EVK8r0v71pM2RtcTl2Ul9LRFE", "0-RO2R-sqOnuo78VyS6GRUgg", "Metadata"),
    ("Fashion Synthesis Benchmark/Anno/language_original.mat", "0B7EVK8r0v71pcXJ3QWxhY0hqM0E", "0-gjESQOsFhn6gcsf0v8HuJQ", "Metadata"),
    ("Fashion Synthesis Benchmark/Eval/ind.mat", "0B7EVK8r0v71pS0RTVElORWtYczA", "0-6vWdN8WUe4v_ah199UnxIw", "Metadata"),
    ("Fashion Synthesis Benchmark/Img/subset_index.tar.gz", "1kc1eYqAkSjnWSU1xHhqLHeUCxi5v57iL", "", "Archive (~500KB)"),
    ("Fashion Synthesis Benchmark/Img/G2.zip", "0B7EVK8r0v71pX1F4MXJYcUZqRFk", "0-05iiDWfk5O8fgc0JW6G5Sg", "Archive (~1.6GB)"),

    # 5. IN-SHOP CLOTHES RETRIEVAL BENCHMARK
    ("In-shop Clothes Retrieval Benchmark/README.txt", "0B7EVK8r0v71pSXp5b2R0UUg3U0E", "0-RQX3zA5Vv1R2ljA9A3u9vw", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Eval/list_eval_partition.txt", "0B7EVK8r0v71pYVBqLXpRVjhHeWM", "0-rxJ2QcImN-IRo_Bv9QSXmg", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/list_bbox_inshop.txt", "0B7EVK8r0v71pMGpUY0x2aEtvcFE", "0-CcmUc7XVVk0xxOkF2aY_KQ", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/list_description_inshop.json", "0B7EVK8r0v71pNF95aUhybzBkSVE", "0-vMF3mbN6-7-KRamL46GkCw", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/list_item_inshop.txt", "0B7EVK8r0v71pMjNfR2lZYk5PQVk", "0-MSgHwNZ7a21RVIPYJmKbwg", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/list_landmarks_inshop.txt", "0B7EVK8r0v71pU2hWMkVjXy0xTW8", "0-SIS1UfcfNZdtPWLYIc6vqA", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/attributes/list_attr_cloth.txt", "0B7EVK8r0v71pcGg5WHVDci1EakE", "0-1NZrpCoxtufWr2-vcNNNmQ", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/attributes/list_attr_items.txt", "0B7EVK8r0v71pQmdXaHB3NnVDeDA", "0-5resXApG3MI1v1-9pyY9zw", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/attributes/list_color_cloth.txt", "1JV60teUOUUNigtDJW-Xx67J8xVCgPr1v", "", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/segmentation/DeepFashion_segmentation_gallery.json", "1MhIexU_Tb7lgnNzj5IcaAOIh2RCgl4RJ", "", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/segmentation/DeepFashion_segmentation_query.json", "1lyBDqTseav3ukgZRWVufnTPU2vPTtw_h", "", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/segmentation/DeepFashion_segmentation_train.json", "1VoOiyqDkF3i7Z4AMDR6ciBlfY-MBi43E", "", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Anno/segmentation/readme.md", "19EUeP8Oa7lpRkD9CC5LARQ_93XopokaB", "", "Metadata"),
    ("In-shop Clothes Retrieval Benchmark/Img/img.zip", "0B7EVK8r0v71pS2YxRE1QTFZzekU", "0-2n-dbZygJiZdm0UbEaFRTA", "Archive (~7.7GB)"),
    ("In-shop Clothes Retrieval Benchmark/Img/img_highres.zip", "1bByKH1ciLXY70Bp8le_AVnjk-Hd4pe_i", "", "Archive (~16GB)"),
    ("In-shop Clothes Retrieval Benchmark/Anno/densepose/img_iuv.zip", "1xZC8bgtjWAs-CrQ17jtLxjdOhNJSCQ_u", "", "Archive (~4.0GB)"),
    ("In-shop Clothes Retrieval Benchmark/Anno/segmentation/img_highres_seg.zip", "1TN3FMFT7JA26G0_2syiSBq9ltv6Rb0ui", "", "Archive (~7.0GB)")
]

def load_status() -> dict:
    if DOWNLOAD_STATUS_FILE.exists():
        try:
            with open(DOWNLOAD_STATUS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"completed": [], "failed": [], "last_updated": ""}

def save_status(status: dict):
    status["last_updated"] = datetime.datetime.now().isoformat()
    with open(DOWNLOAD_STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)


def is_html_error(data):
    data = data[:5000].lower().lstrip()
    return (
        data.startswith(b"<!doctype html")
        or data.startswith(b"<html")
        or b"quota exceeded" in data
        or b"too many users have viewed or downloaded" in data
    )


def download_file_from_gdrive(fid: str, rk: str, target_path: Path, desc: str = "") -> int:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = Path(str(target_path) + ".part")

    downloaded = part_path.stat().st_size if part_path.exists() else 0

    if downloaded:
        with open(part_path, "rb") as f:
            if is_html_error(f.read(5000)):
                part_path.unlink()
                downloaded = 0

    url = f"https://drive.google.com/uc?id={fid}&export=download"
    if rk:
        url += f"&resourcekey={rk}"

    headers = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"}
    if downloaded:
        headers["Range"] = f"bytes={downloaded}-"

    session = requests.Session()
    response = None

    try:
        response = session.get(
            url, headers=headers, stream=True,
            timeout=(30, 120)
        )

        if "text/html" in response.headers.get("Content-Type", "").lower():
            body = response.text
            lower = body.lower()

            if "quota exceeded" in lower or "too many users have viewed or downloaded" in lower:
                raise RuntimeError("Google Drive quota exceeded")

            soup = bs4.BeautifulSoup(body, "html.parser")
            form = soup.find("form", id="download-form")

            if form:
                params = {
                    x.get("name"): x.get("value")
                    for x in form.find_all("input")
                    if x.get("name")
                }
                if rk:
                    params.setdefault("resourcekey", rk)

                action = urljoin(
                    response.url,
                    form.get("action") or response.url
                )
                method = form.get("method", "get").lower()
                response.close()

                if method == "post":
                    response = session.post(
                        action, data=params, headers=headers,
                        stream=True, timeout=(30, 120)
                    )
                else:
                    response = session.get(
                        action, params=params, headers=headers,
                        stream=True, timeout=(30, 120)
                    )
            else:
                link = soup.find("a", id="uc-download-link")
                if not link or not link.get("href"):
                    raise RuntimeError("Google Drive returned an HTML error page")

                download_url = urljoin(response.url, link["href"])
                if rk and "resourcekey=" not in download_url:
                    download_url += (
                        ("&" if "?" in download_url else "?")
                        + f"resourcekey={rk}"
                    )

                response.close()
                response = session.get(
                    download_url, headers=headers,
                    stream=True, timeout=(30, 120)
                )

        if response.status_code == 416 and downloaded:
            content_range = response.headers.get("Content-Range", "")
            if content_range.startswith("bytes */"):
                try:
                    total = int(content_range.split("/")[-1])
                    if total == downloaded:
                        part_path.replace(target_path)
                        return target_path.stat().st_size
                except ValueError:
                    pass

        if response.status_code not in (200, 206):
            raise RuntimeError(f"HTTP {response.status_code}")

        if "text/html" in response.headers.get("Content-Type", "").lower():
            raise RuntimeError("Google Drive returned HTML instead of a file")

        total_size = 0

        if response.status_code == 206:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith("bytes "):
                raise RuntimeError("Invalid resume response")

            span, total = content_range[6:].split("/", 1)
            start = int(span.split("-", 1)[0])

            if start != downloaded:
                raise RuntimeError("Resume position mismatch")

            if total.isdigit():
                total_size = int(total)

            mode = "ab"
        else:
            downloaded = 0
            mode = "wb"
            total_size = int(response.headers.get("Content-Length", 0))

        chunks = response.iter_content(chunk_size=1024 * 1024)
        first = next(chunks, b"")

        if not first or is_html_error(first):
            raise RuntimeError("Invalid download data")

        started = time.time()
        last_log = started
        current = downloaded

        with open(part_path, mode) as f:
            f.write(first)
            current += len(first)

            for chunk in chunks:
                if not chunk:
                    continue

                f.write(chunk)
                current += len(chunk)

                now = time.time()
                if now - last_log >= 15:
                    speed = (current - downloaded) / max(now - started, 1) / 1048576
                    percent = (
                        f"{current / total_size * 100:.1f}%"
                        if total_size else "Unknown"
                    )
                    logger.info(
                        f"Progress: {current / 1048576:.1f} MB "
                        f"({percent}) - {speed:.2f} MB/s"
                    )
                    last_log = now

        final_size = part_path.stat().st_size

        if total_size and final_size != total_size:
            raise RuntimeError(
                f"Incomplete download: {final_size}/{total_size} bytes"
            )

        if final_size == 0:
            raise RuntimeError("Downloaded file is empty")

        part_path.replace(target_path)
        return target_path.stat().st_size

    finally:
        if response is not None:
            response.close()
        session.close()


def scan_existing_datasets(metadata_only: bool = False) -> dict:
    status = load_status()
    existing = []
    missing = []
    total_bytes = 0
    manifest = [
        entry for entry in FILES_MANIFEST
        if not metadata_only or not entry[3].startswith("Archive")
    ]

    for rel_path, fid, rk, desc in manifest:
        target = RAW_DIR / rel_path
        size = target.stat().st_size if target.is_file() else 0
        sample = b""
        if size:
            with target.open("rb") as f:
                sample = f.read(5000)
        if sample and not is_html_error(sample):
            existing.append(rel_path)
            total_bytes += size

            if rel_path not in status["completed"]:
                status["completed"].append(rel_path)

            if rel_path in status["failed"]:
                status["failed"].remove(rel_path)
        else:
            missing.append((rel_path, fid, rk, desc))
            if rel_path in status["completed"]:
                status["completed"].remove(rel_path)

    save_status(status)

    return {
        "existing_count": len(existing),
        "missing_count": len(missing),
        "total_files": len(manifest),
        "total_size_gb": total_bytes / (1024 ** 3),
        "missing_files": missing
    }


def run_downloader(resume_missing: bool = False, max_retries: int = 3, *, metadata_only: bool = False) -> dict:
    logger.info("==================================================")
    logger.info("STAGE 1: Dataset Verification & Resume Downloader")
    logger.info("==================================================")
    logger.info(f"Target Raw Directory: {RAW_DIR}")
    logger.info(
        f"Google Drive Source: "
        f"https://drive.google.com/drive/folders/{GDRIVE_FOLDER_ID}"
    )

    info = scan_existing_datasets(metadata_only)

    logger.info(
        f"Existing files: {info['existing_count']} / "
        f"{info['total_files']} ({info['total_size_gb']:.2f} GB)"
    )
    logger.info(f"Missing files: {info['missing_count']}")

    if not resume_missing:
        logger.info("Pass --download-missing to download missing files.")
        return info

    if info["missing_count"] == 0:
        logger.info("All files are already downloaded.")
        return info

    status = load_status()
    max_retries = max(1, max_retries)

    for idx, (rel_path, fid, rk, desc) in enumerate(info["missing_files"], 1):
        target = RAW_DIR / rel_path
        logger.info(
            f"[{idx}/{info['missing_count']}] "
            f"Downloading {rel_path} ({desc})"
        )

        success = False
        network_failed = False

        for attempt in range(1, max_retries + 1):
            try:
                size = download_file_from_gdrive(fid, rk, target, desc)

                logger.info(f"Downloaded successfully: {size:,} bytes")

                if rel_path not in status["completed"]:
                    status["completed"].append(rel_path)

                if rel_path in status["failed"]:
                    status["failed"].remove(rel_path)

                save_status(status)
                success = True
                break

            except Exception as e:
                error = str(e)
                logger.warning(
                    f"Attempt {attempt}/{max_retries} failed: {error}"
                )

                if "quota exceeded" in error.lower():
                    logger.error("Google Drive quota exceeded. Stopping.")
                    return scan_existing_datasets(metadata_only)

                if isinstance(e, requests.exceptions.RequestException):
                    network_failed = True

                if attempt < max_retries:
                    time.sleep(min(3 * (2 ** (attempt - 1)), 30))

        if not success:
            if rel_path not in status["failed"]:
                status["failed"].append(rel_path)

            save_status(status)

            if network_failed:
                logger.error(
                    "Network unavailable. Stopping safely; "
                    "partial download is preserved."
                )
                break

    result = scan_existing_datasets(metadata_only)

    logger.info("==================================================")
    logger.info("DOWNLOAD SUMMARY")
    logger.info("==================================================")
    logger.info(
        f"Completed: {result['existing_count']}/{result['total_files']}"
    )
    logger.info(f"Missing: {result['missing_count']}")
    logger.info(f"Downloaded size: {result['total_size_gb']:.2f} GB")

    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepFashion Downloader & Resume Tool")
    parser.add_argument("--resume", action="store_true", help="Resume downloading missing files from Google Drive")
    parser.add_argument("--metadata-only", action="store_true", help="Skip image archives")
    args = parser.parse_args()
    run_downloader(resume_missing=args.resume, metadata_only=args.metadata_only)
