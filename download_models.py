import urllib.request
import os

def download_file(url, filename):
    print(f"Downloading {filename} from {url}...")
    try:
        # Use a User-Agent to avoid potential blocks
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        urllib.request.urlretrieve(url, filename)
        print(f"Successfully downloaded {filename}")
    except Exception as e:
        print(f"Error downloading {filename}: {e}")

# Updated URLs for MobileNetSSD models
PROTO_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
MODEL_URL = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"

TARGET_PROTO = "MobileNetSSD_deploy.prototxt.txt"
TARGET_MODEL = "MobileNetSSD_deploy.caffemodel"

if __name__ == "__main__":
    if not os.path.exists(TARGET_PROTO):
        download_file(PROTO_URL, TARGET_PROTO)
    else:
        print(f"{TARGET_PROTO} already exists.")

    if not os.path.exists(TARGET_MODEL):
        download_file(MODEL_URL, TARGET_MODEL)
    else:
        print(f"{TARGET_MODEL} already exists.")
