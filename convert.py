import pyproj
from pyproj import Transformer
from typing import List, Tuple, Union

def epsg_to_wgs84(
    x: Union[float, List[float]],
    y: Union[float, List[float]],
    src_epsg: int
) -> Union[Tuple[float, float], List[Tuple[float, float]]]:
    """
    将任意EPSG投影坐标系的坐标转换为WGS84经纬度（EPSG:4326）
    :param x: 投影坐标X值（单个值或列表），如UTM的东向距、高斯投影的横坐标
    :param y: 投影坐标Y值（单个值或列表），如UTM的北向距、高斯投影的纵坐标
    :param src_epsg: 源坐标系的EPSG编码（整数），如32650（UTM 50N）、4549（北京54高斯投影）
    :return: 转换后的经纬度，格式为 (经度, 纬度) 或 [(经度1,纬度1), (经度2,纬度2)...]
    :raises ValueError: EPSG编码无效、坐标维度不匹配时抛出
    :raises RuntimeError: 投影转换初始化失败时抛出
    """
    # 定义目标坐标系：WGS84经纬度（EPSG:4326，全球通用）
    dst_crs = pyproj.CRS.from_epsg(4326)
    try:
        # 定义源坐标系（传入的EPSG编码）
        src_crs = pyproj.CRS.from_epsg(src_epsg)
    except pyproj.exceptions.CRSError as e:
        raise ValueError(f"无效的EPSG编码{src_epsg}，错误信息：{str(e)}") from e

    # 创建转换器：always_xy=True 强制输入输出为 (X,Y)/(经度,纬度) 顺序（pyproj核心规范）
    try:
        transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    except RuntimeError as e:
        raise RuntimeError(f"投影转换器初始化失败，源/目标坐标系不兼容：{str(e)}") from e

    # 处理单个坐标转换
    if isinstance(x, float) and isinstance(y, float):
        lon, lat = transformer.transform(x, y)
        return lon, lat  # 保留6位小数（满足大部分场景精度）
    # 处理批量坐标转换
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            raise ValueError("X坐标列表和Y坐标列表长度必须一致")
        lon_list, lat_list = transformer.transform(x, y)
        result = [(lon, lat) for lon, lat in zip(lon_list, lat_list)]
        return result
    else:
        raise ValueError("x和y必须同时为浮点数或同时为浮点数列表")

# ------------------- 测试示例 -------------------
if __name__ == "__main__":
    # 示例1：单个坐标转换（源EPSG:32650，UTM 50N投影，深圳附近坐标）
    single_x, single_y = 326061.5591664414387196, 3235675.6515579815022647
    src_epsg = 32648
    lon_lat = epsg_to_wgs84(single_x, single_y, src_epsg)
    print(f"单个坐标转换结果：经纬度 = {lon_lat}")  # 输出：(113.923xxx, 23.028xxx)

    # # 示例2：批量坐标转换（相同源EPSG:32650）
    # batch_x = [255623.38, 256000.00, 257000.00]
    # batch_y = [2541525.16, 2542000.00, 2543000.00]
    # batch_lon_lat = epsg_to_wgs84(batch_x, batch_y, src_epsg)
    # print(f"批量坐标转换结果：经纬度列表 = {batch_lon_lat}")