from pyproj import Transformer

# 创建坐标转换器
transformer = Transformer.from_crs("EPSG:32650", "EPSG:4326", always_xy=True)

# 原始坐标 (EPSG:32651) - 使用完整精度
x = 277912
y = 4105123
z = 0

# 执行坐标转换
lon, lat, alt = transformer.transform(x, y, z)

print(f"经纬度坐标 (WGS84):")
print(f"经度: {lon}")
print(f"纬度: {lat}")
print(f"高程: {alt}")

# 使用repr()函数显示完整精度
print(f"\n完整精度表示:")
print(f"经度: {repr(lon)}")
print(f"纬度: {repr(lat)}")
print(f"高程: {repr(alt)}")

# 或者使用格式化字符串保留所有小数位
print(f"\n格式化输出:")
print(f"经度: {lon:.15f}")
print(f"纬度: {lat:.15f}")
print(f"高程: {alt:.15f}")