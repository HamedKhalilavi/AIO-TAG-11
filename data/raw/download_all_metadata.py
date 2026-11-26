import os
import time
import gdown

PROXY = None

# All 55 metadata / annotation files across all benchmarks
METADATA_FILES = [
    # Category and Attribute Prediction Benchmark
    ('Category and Attribute Prediction Benchmark/README.txt', '0B7EVK8r0v71pdERsaTdrbS1VbzA', '0-HwZYmeXLGe5s7yQvfxm9nQ'),
    ('Category and Attribute Prediction Benchmark/Eval/list_eval_partition.txt', '0B7EVK8r0v71pdS1FMlNreEwtc1E', '0-_AL8Vhcl1UUYuw7NbGnZtA'),
    ('Category and Attribute Prediction Benchmark/Anno_coarse/list_attr_cloth.txt', '0B7EVK8r0v71pYnBKQVBOaHR1WWs', '0-N8iNXTUvwLteEixb7emjwg'),
    ('Category and Attribute Prediction Benchmark/Anno_coarse/list_attr_img.txt', '0B7EVK8r0v71pWXE4QWotX2hxQ1U', '0-3w0aVsDrCfaDNG1eH6Pirw'),
    ('Category and Attribute Prediction Benchmark/Anno_coarse/list_bbox.txt', '0B7EVK8r0v71pT0RDNENnV2NiWTQ', '0-7v9ZpbYNPacJX2SCtQ7RWQ'),
    ('Category and Attribute Prediction Benchmark/Anno_coarse/list_category_cloth.txt', '0B7EVK8r0v71pWnFiNlNGTVloLUk', '0-ClgptLwFKxgFU4HfAakqmw'),
    ('Category and Attribute Prediction Benchmark/Anno_coarse/list_category_img.txt', '0B7EVK8r0v71pTGNoWkhZeVpzbFk', '0-Dm6R_wuniTptUQSrWT7tSg'),
    ('Category and Attribute Prediction Benchmark/Anno_coarse/list_landmarks.txt', '0B7EVK8r0v71pbU5semhCZ1Jwdkk', '0-jim_RsrYas1nWpYlR1PUMA'),
    ('Category and Attribute Prediction Benchmark/Anno_fine/list_attr_cloth.txt', '1MF6hspZFdAkatamxmUr4ZRcKyw0_SHBm', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/list_attr_img.txt', '1PsFjkTJ7OKNbgZQJHffFYqMyAwv4fBW9', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/list_category_cloth.txt', '1JYqeD2gUtWcYWU31QQ1fTCnDX7CN2KpA', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/test.txt', '17RrIH3bpUJliOnhCAJ54sHzD9u_hqRcq', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/test_attr.txt', '1d8oXTex6rYOE-_xwpkxTjIJ0KvyLLhB_', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/test_bbox.txt', '1CyKnxpw3fnXS2sDIP3LTbN6rAM2iwflU', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/test_cate.txt', '1hLEIwHgdTSqyiaFwD4RL6T1jufEKnmII', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/test_landmarks.txt', '1Aw-OfLcLoYPTaBSZNeJIhYAeNJiM0la2', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/train.txt', '1c5nxZUszGkdP3iHwqoa5Q7lshzwfDV1e', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/train_attr.txt', '12Ab6NbPSJWGgAy2PKrHWcf1QhRnch-fl', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/train_bbox.txt', '1LP5HEdb8i_eWWjyOXA0487iwWxWHpoRt', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/train_cate.txt', '1ybstm7IpFyxCKVxGmkq_kCab-CZD1TCK', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/train_landmarks.txt', '1SSvWfzGlTJns1FcevzLE0QmlDjYAuBJY', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/val.txt', '1fdK8-HDmba9kQD2m_o8CLViokvEwfKKp', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/val_attr.txt', '1NyiLhfsTI_NWCLFLE--kNT4C_QdO0ST6', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/val_bbox.txt', '1NU7h1X1PFBMgbtF4llrAyyRY8Jllxi_y', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/val_cate.txt', '1GryQ2Rv9KuTqaKK_zHcVicKXltrf7AH-', ''),
    ('Category and Attribute Prediction Benchmark/Anno_fine/val_landmarks.txt', '15MRze0EediA4jyFXucTJX9Tpnqsq1ATd', ''),

    # Consumer-to-shop Clothes Retrieval Benchmark
    ('Consumer-to-shop Clothes Retrieval Benchmark/README.txt', '0B7EVK8r0v71pdEFRZFRkZWZOMEE', '0-1XY9yAFPs9pkkXmLQfsB5Q'),
    ('Consumer-to-shop Clothes Retrieval Benchmark/Eval/list_eval_partition.txt', '0B7EVK8r0v71pZXpQWm5DazlfRjQ', '0-32x8jb4udrfUGJlRGvkz2w'),
    ('Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_attr_cloth.txt', '0B7EVK8r0v71pTWdwNTlLd2k4Y0U', '0-uxTt3T2EkoLGLphSjXvbtw'),
    ('Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_attr_items.txt', '0B7EVK8r0v71pVG13N0pONy1LOEU', '0-pf_U7nL0IpfU2-psa-yGlQ'),
    ('Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_attr_type.txt', '0B7EVK8r0v71pX0ZfVXRWbk1jTDA', '0-w318T_jyuYbNN0d8YmkBNA'),
    ('Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_bbox_consumer2shop.txt', '0B7EVK8r0v71pTWZDaVdhWmJUd2M', '0-XqQw0ucYrM4DEQRQ6uFYtg'),
    ('Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_item_consumer2shop.txt', '0B7EVK8r0v71pZVhoRnY4YzBkSmc', '0-1ODTKxm-YJ7tp-UePEWcoA'),
    ('Consumer-to-shop Clothes Retrieval Benchmark/Anno/list_landmarks_consumer2shop.txt', '0B7EVK8r0v71pSkJvOEUtQk15ZjA', '0-_y5W5Qrd3uSos84VBQ66Tw'),

    # Fashion Landmark Detection Benchmark
    ('Fashion Landmark Detection Benchmark/README.txt', '0B7EVK8r0v71pbXdBUWNwd1h2ck0', '0-1WJR8mO4xpf1Sw_6HqhU3g'),
    ('Fashion Landmark Detection Benchmark/Eval/list_eval_partition.txt', '0B7EVK8r0v71pakJzTEM0a2Q4Qm8', '0-dV_ZieVusp7hGTFgrS8j7Q'),
    ('Fashion Landmark Detection Benchmark/Anno/list_bbox.txt', '0B7EVK8r0v71pR3NhODVieU0tT1E', '0--3aiwknE1-yp_IL8FFduOQ'),
    ('Fashion Landmark Detection Benchmark/Anno/list_joints.txt', '1Yi6BIRhbScbIxWbQTyae8WIeV0eOjdeQ', ''),
    ('Fashion Landmark Detection Benchmark/Anno/list_landmarks.txt', '0B7EVK8r0v71pZ3pGVFZ0YjZVTjg', '0-0gehtXKdYFmnr_sbECyxFA'),

    # Fashion Synthesis Benchmark
    ('Fashion Synthesis Benchmark/README.txt', '0B7EVK8r0v71pM2RtcTl2Ul9LRFE', '0-RO2R-sqOnuo78VyS6GRUgg'),
    ('Fashion Synthesis Benchmark/Anno/language_original.mat', '0B7EVK8r0v71pcXJ3QWxhY0hqM0E', '0-gjESQOsFhn6gcsf0v8HuJQ'),
    ('Fashion Synthesis Benchmark/Eval/ind.mat', '0B7EVK8r0v71pS0RTVElORWtYczA', '0-6vWdN8WUe4v_ah199UnxIw'),

    # In-shop Clothes Retrieval Benchmark
    ('In-shop Clothes Retrieval Benchmark/README.txt', '0B7EVK8r0v71pSXp5b2R0UUg3U0E', '0-RQX3zA5Vv1R2ljA9A3u9vw'),
    ('In-shop Clothes Retrieval Benchmark/Eval/list_eval_partition.txt', '0B7EVK8r0v71pYVBqLXpRVjhHeWM', '0-rxJ2QcImN-IRo_Bv9QSXmg'),
    ('In-shop Clothes Retrieval Benchmark/Anno/list_bbox_inshop.txt', '0B7EVK8r0v71pMGpUY0x2aEtvcFE', '0-CcmUc7XVVk0xxOkF2aY_KQ'),
    ('In-shop Clothes Retrieval Benchmark/Anno/list_description_inshop.json', '0B7EVK8r0v71pNF95aUhybzBkSVE', '0-vMF3mbN6-7-KRamL46GkCw'),
    ('In-shop Clothes Retrieval Benchmark/Anno/list_item_inshop.txt', '0B7EVK8r0v71pMjNfR2lZYk5PQVk', '0-MSgHwNZ7a21RVIPYJmKbwg'),
    ('In-shop Clothes Retrieval Benchmark/Anno/list_landmarks_inshop.txt', '0B7EVK8r0v71pU2hWMkVjXy0xTW8', '0-SIS1UfcfNZdtPWLYIc6vqA'),
    ('In-shop Clothes Retrieval Benchmark/Anno/attributes/list_attr_cloth.txt', '0B7EVK8r0v71pcGg5WHVDci1EakE', '0-1NZrpCoxtufWr2-vcNNNmQ'),
    ('In-shop Clothes Retrieval Benchmark/Anno/attributes/list_attr_items.txt', '0B7EVK8r0v71pQmdXaHB3NnVDeDA', '0-5resXApG3MI1v1-9pyY9zw'),
    ('In-shop Clothes Retrieval Benchmark/Anno/attributes/list_color_cloth.txt', '1JV60teUOUUNigtDJW-Xx67J8xVCgPr1v', ''),
    ('In-shop Clothes Retrieval Benchmark/Anno/segmentation/DeepFashion_segmentation_gallery.json', '1MhIexU_Tb7lgnNzj5IcaAOIh2RCgl4RJ', ''),
    ('In-shop Clothes Retrieval Benchmark/Anno/segmentation/DeepFashion_segmentation_query.json', '1lyBDqTseav3ukgZRWVufnTPU2vPTtw_h', ''),
    ('In-shop Clothes Retrieval Benchmark/Anno/segmentation/DeepFashion_segmentation_train.json', '1VoOiyqDkF3i7Z4AMDR6ciBlfY-MBi43E', ''),
    ('In-shop Clothes Retrieval Benchmark/Anno/segmentation/readme.md', '19EUeP8Oa7lpRkD9CC5LARQ_93XopokaB', '')
]

def main():
    print(f"Starting download of {len(METADATA_FILES)} metadata files...")
    success = 0
    failed = []

    for rel_path, fid, rk in METADATA_FILES:
        target_path = os.path.normpath(rel_path)
        if os.path.exists(target_path) and os.path.getsize(target_path) > 0:
            print(f"[SKIP] Already exists: {rel_path}")
            success += 1
            continue

        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        url = f"https://drive.google.com/uc?id={fid}&export=download"
        if rk:
            url += f"&resourcekey={rk}"

        try:
            print(f"[DOWNLOADING] {rel_path} ...")
            gdown.download(url=url, output=target_path, proxy=PROXY, quiet=True)
            if os.path.exists(target_path) and os.path.getsize(target_path) > 0:
                print(f"[OK] {rel_path} ({os.path.getsize(target_path):,} bytes)")
                success += 1
            else:
                print(f"[FAIL] {rel_path} (Empty file)")
                failed.append(rel_path)
        except Exception as e:
            print(f"[ERROR] {rel_path}: {e}")
            failed.append(rel_path)
        time.sleep(0.5)

    print(f"\n--- Summary: {success}/{len(METADATA_FILES)} succeeded. Failed: {len(failed)} ---")
    if failed:
        print("Failed files:", failed)

if __name__ == '__main__':
    main()
