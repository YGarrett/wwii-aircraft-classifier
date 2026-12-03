import os
import shutil
import kagglehub

DATASET_SLUG = "gpiosenka/iconic-wwii-aircraft-imagesclassification"
TARGET_DIR = os.path.join("data", "raw")


def main():
    print(f"Descargando dataset '{DATASET_SLUG}' desde Kaggle...")
    cache_path = kagglehub.dataset_download(DATASET_SLUG)
    print(f"Descargado en caché: {cache_path}")

    os.makedirs(TARGET_DIR, exist_ok=True)
    for item in os.listdir(cache_path):
        src = os.path.join(cache_path, item)
        dst = os.path.join(TARGET_DIR, item)
        if os.path.exists(dst):
            continue
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    print(f"Dataset listo en: {os.path.abspath(TARGET_DIR)}")


if __name__ == "__main__":
    main()