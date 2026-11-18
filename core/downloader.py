import os
import sys
import json
import time
import datetime
import requests
import bs4
from pathlib import Path
from core.config import (
    RAW_DIR,
    DOWNLOAD_STATUS_FILE,
    DOWNLOAD_LOG_FILE,
    GDRIVE_FOLDER_ID,
    GDRIVE_RESOURCEKEY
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

def download_file_from_gdrive(fid: str, rk: str, target_path: Path, desc: str = "") -> int:
    """Download single file from Google Drive with part resume and anti-virus form bypass."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = Path(str(target_path) + ".part")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    sess = requests.Session()
    url = f"https://drive.google.com/uc?id={fid}&export=download"
    if rk:
        url += f"&resourcekey={rk}"

    r = sess.get(url, stream=True, headers=headers, timeout=30)

    # Check for large file warning page
    content_type = r.headers.get("Content-Type", "")
    if "text/html" in content_type:
        text = r.text
        if "download-form" in text:
            soup = bs4.BeautifulSoup(text, "html.parser")
            form = soup.find("form", id="download-form")
            if form:
                action = form.get("action")
                params = {inp.get("name"): inp.get("value") for inp in form.find_all("input") if inp.get("name")}
                if rk and "resourcekey" not in params:
                    params["resourcekey"] = rk
                r = sess.get(action, params=params, stream=True, headers=headers, timeout=30)
        elif "uc-download-link" in text:
            m = bs4.BeautifulSoup(text, "html.parser").find("a", id="uc-download-link")
            if m and m.get("href"):
                link = "https://drive.google.com" + m.get("href")
                if rk and "resourcekey" not in link:
                    link += f"&resourcekey={rk}"
                r = sess.get(link, stream=True, headers=headers, timeout=30)

    if r.status_code != 200:
        raise Exception(f"HTTP Status {r.status_code}")

    total_size = int(r.headers.get("Content-Length", 0))
    downloaded = 0
    start_time = time.time()
    last_log_time = start_time

    with open(part_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_log_time > 15:
                    speed_mb = (downloaded / (now - start_time)) / (1024 * 1024)
                    pct = f"{downloaded / total_size * 100:.1f}%" if total_size > 0 else "unknown"
                    logger.info(f"    --> Progress: {downloaded / (1024*1024):.1f}MB ({pct}) @ {speed_mb:.2f} MB/s")
                    last_log_time = now

    if target_path.exists():
        target_path.unlink()
    part_path.rename(target_path)
    return target_path.stat().st_size

def scan_existing_datasets() -> dict:
    """Scans RAW_DIR and synchronizes status with files on disk."""
    status = load_status()
    existing = []
    missing = []
    total_bytes = 0

    for rel_path, fid, rk, desc in FILES_MANIFEST:
        target = RAW_DIR / rel_path
        if target.exists() and target.stat().st_size > 1000:
            existing.append(rel_path)
            total_bytes += target.stat().st_size
            if rel_path not in status["completed"]:
                status["completed"].append(rel_path)
        else:
            missing.append((rel_path, fid, rk, desc))

    save_status(status)
    return {
        "existing_count": len(existing),
        "missing_count": len(missing),
        "total_files": len(FILES_MANIFEST),
        "total_size_gb": total_bytes / (1024 ** 3),
        "missing_files": missing
    }

def run_downloader(resume_missing: bool = False, max_retries: int = 3) -> dict:
    """
    Level 1 entry point:
    Verifies raw data in `data/raw/` and resumes downloading if requested.
    """
    logger.info("==================================================")
    logger.info("STAGE 1: Dataset Verification & Resume Downloader")
    logger.info("==================================================")
    logger.info(f"Target Raw Directory: {RAW_DIR}")
    logger.info(f"Google Drive Source: https://drive.google.com/drive/folders/{GDRIVE_FOLDER_ID}")

    info = scan_existing_datasets()
    logger.info(f"Existing files verified: {info['existing_count']} / {info['total_files']} files ({info['total_size_gb']:.2f} GB)")

    if not resume_missing:
        if info["existing_count"] > 0:
            logger.info("Dataset files are already present on disk. Skipping download to save time and bandwidth.")
            logger.info("Pass --download-missing if you wish to download any remaining remote files.")
            return info

    if info["missing_count"] == 0:
        logger.info("All files from manifest are already fully downloaded!")
        return info

    logger.info(f"Resuming download for {info['missing_count']} missing files...")
    status = load_status()

    for idx, (rel_path, fid, rk, desc) in enumerate(info["missing_files"], 1):
        target = RAW_DIR / rel_path
        logger.info(f"[{idx}/{info['missing_count']}] Downloading {rel_path} ({desc})...")
        success = False

        for attempt in range(1, max_retries + 1):
            try:
                sz = download_file_from_gdrive(fid, rk, target, desc)
                if sz > 0:
                    success = True
                    logger.info(f" -> Successfully downloaded ({sz:,} bytes)")
                    if rel_path not in status["completed"]:
                        status["completed"].append(rel_path)
                    if rel_path in status["failed"]:
                        status["failed"].remove(rel_path)
                    save_status(status)
                    break
            except Exception as e:
                logger.warning(f" -> Attempt {attempt} failed for {rel_path}: {e}")
                time.sleep(3 * attempt)

        if not success:
            logger.error(f" -> Failed permanently after {max_retries} attempts: {rel_path}")
            if rel_path not in status["failed"]:
                status["failed"].append(rel_path)
            save_status(status)

    return scan_existing_datasets()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="DeepFashion Downloader & Resume Tool")
    parser.add_argument("--resume", action="store_true", help="Resume downloading missing files from Google Drive")
    args = parser.parse_args()
    run_downloader(resume_missing=args.resume)
