import numpy as np

npz_path = "D:\\shiyandata\\features\\DJI_20221204110201_0023.JPG.features.npz"
features_npz = np.load(npz_path)

print("npz文件中包含的npy数组：", features_npz.files)

descriptors = features_npz["descriptors"]
points = features_npz["points"]

print("描述符数组的形状：", descriptors.shape)
print("关键点数组的形状：", points.shape)


import gzip
import pickle

pklgz_path = "D:\\shiyandata\\matches\\DJI_20221204110347_0054.JPG_matches.pkl.gz"

with gzip.open(pklgz_path, "rb") as f:
    matches_data = pickle.load(f)

# 打印匹配信息（具体结构取决于数据的存储格式）
print("匹配信息类型：", type(matches_data))
print("匹配信息内容：", matches_data)


