import rasterio
import numpy as np
import os
import glob
import matplotlib.pyplot as plt

landsat_root = '/share/project-2/HI/Suwon_urban_tree/landsat'

# -------------------------------
# 🔹 MTL 파일 파싱 함수
# -------------------------------
def parse_mtl(mtl_file):
    params = {}
    with open(mtl_file, 'r') as f:
        for line in f:
            if "=" in line:
                key, value = line.strip().split("=")
                key, value = key.strip(), value.strip()
                try:
                    value = float(value)
                except:
                    pass
                params[key] = value
    return params



# Band 파일 및 MTL 파일 경로 탐색

band10_files = glob.glob(os.path.join(landsat_root, "*L1TP*B10*.TIF")) # lv1
print(f"밴드10 파일 개수: {len(band10_files)}")

for band10_path in band10_files:
    fname = os.path.basename(band10_path)
    parts = fname.split('_')
    temp_date = parts[3] if len(parts) > 3 else fname  # 날짜 추출

    # 같은 폴더에서 날짜와 밴드별 파일 찾기 (B4, B5, MTL)
    band4_files = glob.glob(os.path.join(landsat_root, f"*L2SP*{temp_date}*B4*.TIF"))
    band5_files = glob.glob(os.path.join(landsat_root, f"*L2SP*{temp_date}*B5*.TIF"))
    mtl_files   = glob.glob(os.path.join(landsat_root, f"*L2SP*{temp_date}*MTL.txt"))

    if not band4_files or not band5_files or not mtl_files:
        print(f"[누락] 날짜 {temp_date} 관련 B4/B5/MTL 파일이 부족하여 건너뜁니다.")
        continue

    band4_path = band4_files[0]
    band5_path = band5_files[0]
    mtl_path   = mtl_files[0]

    mtl = parse_mtl(mtl_path)
    ML = float(mtl['RADIANCE_MULT_BAND_10'])
    AL = float(mtl['RADIANCE_ADD_BAND_10'])
    K1 = float(mtl['K1_CONSTANT_BAND_10'])
    K2 = float(mtl['K2_CONSTANT_BAND_10'])

    with rasterio.open(band4_path) as src4, rasterio.open(band5_path) as src5:
        red = src4.read(1).astype(float)
        nir = src5.read(1).astype(float)
        profile = src4.profile

    ndvi = (nir - red) / (nir + red + 1e-10)
    ndvi_min, ndvi_max = ndvi.min(), ndvi.max()
    Pv = ((ndvi - ndvi_min) / (ndvi_max - ndvi_min + 1e-10)) ** 2
    emissivity = 0.004 * Pv + 0.986

    with rasterio.open(band10_path) as src10:
        band10 = src10.read(1).astype(float)

    radiance = ML * band10 + AL
    bt = K2 / np.log((K1 / (radiance + 1e-10)) + 1)
    lst = bt / (1 + (10.895e-6 * bt / 1.438e-2) * np.log(emissivity))
    lst_C = lst - 273.15

    output_dir = os.path.join(landsat_root, "LST_ALL")
    os.makedirs(output_dir, exist_ok=True)
    lst_file = os.path.join(output_dir, f"LST_{temp_date}.tif")
    profile.update(dtype=rasterio.float32, count=1)

    with rasterio.open(lst_file, 'w', **profile) as dst:
        dst.write(lst_C.astype(np.float32), 1)

    print(f"LST 저장 완료: {lst_file}")