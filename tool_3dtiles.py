import os
import math
from typing import List,Dict
from tileset import Asset, BoundingVolume, Content, TileElement, Tileset
import numpy as np
from pathlib import Path
from tool_gltf import TileNode
import json
from pyproj import CRS, Transformer
import json
import numpy as np

class NumpyJSONEncoder(json.JSONEncoder):
    """自定义JSON编码器，处理NumPy类型"""
    def default(self, obj):
        # 处理NumPy数值类型（float32/float64/int32等）
        if isinstance(obj, np.number):
            return obj.item()  # 转换为Python原生类型（如float32→float）
        # 处理NumPy数组
        elif isinstance(obj, np.ndarray):
            return obj.tolist()  # 转换为Python列表
        # 其他类型用默认处理
        return super().default(obj)

def merge_box(box_list: List[List[float]]) -> List[float]:
    """
    合并多个边界框
    :param box_list: 一个包含多个边界框的列表，每个边界框是一个长度为12的列表
    :return: 合并后的边界框，也是一个长度为12的列表
    """
    if not box_list:
        raise ValueError("box_list 不能为空")

    # 提取所有边界框的中心点和半尺寸
    centers = np.array([box[:3] for box in box_list])
    half_sizes = np.array([box[3::4] for box in box_list])

    # 计算所有边界框的最小和最大坐标
    min_coords = np.min(centers - half_sizes, axis=0)
    max_coords = np.max(centers + half_sizes, axis=0)

    # 计算合并后的边界框的中心点和半尺寸
    merged_center = (min_coords + max_coords) / 2
    merged_half_size = (max_coords - min_coords) / 2

    # 构造合并后的边界框
    merged_box = list(merged_center) + [merged_half_size[0], 0, 0, 0, merged_half_size[1], 0, 0, 0, merged_half_size[2]]
    return merged_box

def get_divisions(folder_path):
    # 用于存储找到的 LOD 层级
    lod_levels = []
    # 遍历文件夹中的所有子文件夹
    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        if os.path.isdir(item_path):
            # 检查文件夹名是否以 "LOD-" 开头
            if item.startswith("LOD-"):
                try:
                    # 提取层级数字部分并转换为整数
                    level = int(item.split("-")[1])
                    lod_levels.append(level)
                except (IndexError, ValueError):
                    # 如果文件夹名不符合 "LOD-n" 格式，跳过
                    continue
    # 如果找到了 LOD 层级文件夹
    if lod_levels:
        # divisions 为最大的层级值
        return max(lod_levels)
    else:
        # 如果没有找到符合要求的文件夹，返回默认值（这里设为 0）
        return 0

class GeometricErrorCalculator:
    """几何误差计算器类，提供计算瓦片几何误差和根几何误差的静态方法"""
    
    EARTH_RADIUS = 6378137.0
    PI = math.pi
    
    @staticmethod
    def calculate_tile_geometric_error(Width,Height,Depth):

        # 计算X、Y、Z三个轴方向的尺寸
        max_dimension = max(Width, Height, Depth)
        
        # 取最大尺寸的1/20作为几何误差
        return max_dimension / 20.0
    
    @staticmethod
    def calculate_root_geometric_error(center_latitude, level):

        # 将纬度转换为弧度
        lat_radian = center_latitude * GeometricErrorCalculator.PI / 180.0
        
        # 计算指定纬度处的地球周长投影
        circumference = math.cos(lat_radian) * 2.0 * GeometricErrorCalculator.PI * GeometricErrorCalculator.EARTH_RADIUS
        
        # 基于缩放级别计算2的幂次衰减（等价于2^(level-2)）
        pow2 = 1 << (level - 2)  # 位运算实现高效幂次计算
        
        # 计算根节点几何误差
        return 4.0 * circumference / (256.0 * pow2)
    
def collect_level_files(dest_path: str, divisions: int) -> List[List[str]]:
    level_files = []
    for level in range(divisions + 1):
        # 构建当前层级的目录路径
        output_level_path = os.path.join(dest_path, f"LOD-{level}")
        
        # 检查目录是否存在
        if not os.path.exists(output_level_path):
            level_files.append([])
            continue
            
        # 获取目录中所有.glb文件
        glb_files = []
        for file in os.listdir(output_level_path):
            if file.lower().endswith(".glb"):
                glb_files.append(file)
                
        # 将当前层级的文件名列表添加到结果中
        level_files.append(glb_files)
        
    return level_files

class GpsCoords:
    """
    使用 pyproj 实现的 GPS 坐标类
    提供 WGS84 经纬高 -> ECEF 变换矩阵
    """

    # 旋转矩阵（Y轴向上转Z轴向上）
    ROT = [
        1, 0, 0, 0,
        0, 0, 1, 0,
        0, -1, 0, 0,
        0, 0, 0, 1
    ]

    def __init__(self, latitude: float = 0, longitude: float = 0,
                 altitude: float = 0, scale: float = 1,
                 y_up_to_z_up: bool = False):
        
        self.latitude = latitude
        self.longitude = longitude
        # geoid_model = "egm96_15.gtx"
        # transformer = Transformer.from_pipeline(f"+proj=vgridshift +grids={geoid_model} +multiplier=1")
        # lon_out, lat_out, h_orthometric = transformer.transform(longitude, latitude, 0, radians=False)
        self.altitude = altitude#-h_orthometric
        print(f"调试：self.altitude 的值为：{self.altitude}")
        self.scale = scale
        self.y_up_to_z_up = y_up_to_z_up

        # 定义转换器: WGS84 (经纬度) -> ECEF
        crs_geodetic = CRS.from_epsg(4979)   # WGS84 (lat, lon, h)
        crs_ecef = CRS.from_epsg(4978)       # WGS84 ECEF (X, Y, Z)
        self.transformer = Transformer.from_crs(crs_geodetic, crs_ecef, always_xy=True)

    def to_ecef_transform(self) -> List[float]:
        """
        将GPS坐标转换为ECEF变换矩阵 (列主序)
        """
        # 经纬高 -> ECEF 坐标
        x, y, z = self.transformer.transform(self.longitude, self.latitude, self.altitude)

        # 转换为弧度
        lat = math.radians(self.latitude)
        lon = math.radians(self.longitude)

        # 构造局部坐标系 (East-North-Up ENU)
        xr, yr, zr = -math.sin(lon), math.cos(lon), 0
        xe, ye, ze = -math.cos(lon) * math.sin(lat), -math.sin(lon) * math.sin(lat), math.cos(lat)
        xs, ys, zs = math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)

        # 初始 4x4 变换矩阵（行主序）
        res = [
            xr, xe, xs, x,
            yr, ye, ys, y,
            zr, ze, zs, z,
            0, 0, 0, 1
        ]

        # 缩放矩阵
        s = self.scale
        scale_matrix = [
            s, 0, 0, 0,
            0, s, 0, 0,
            0, 0, s, 0,
            0, 0, 0, 1
        ]

        # 应用 Y-Up → Z-Up
        mult = res
        if self.y_up_to_z_up:
            mult = GpsCoords.multiply_matrix(res, GpsCoords.ROT)

        # 转为列主序并应用缩放
        return GpsCoords.multiply_matrix(
            GpsCoords.convert_to_column_major_order(mult),
            scale_matrix
        )

    @staticmethod
    def convert_to_column_major_order(matrix: List[float]) -> List[float]:
        """行主序 -> 列主序"""
        res = [0.0] * 16
        for i in range(4):
            for j in range(4):
                res[j * 4 + i] = matrix[i * 4 + j]
        return res

    @staticmethod
    def multiply_matrix(m1: List[float], m2: List[float]) -> List[float]:
        """4x4 矩阵乘法（行主序）"""
        res = [0.0] * 16
        for i in range(4):
            for j in range(4):
                res[i * 4 + j] = sum(m1[i * 4 + k] * m2[k * 4 + j] for k in range(4))
        return res

    def __str__(self):
        return f"{self.latitude}, {self.longitude}, {self.altitude}, {self.scale}"

def create_root_tileset(coords):

    # 计算根节点几何误差
    root_geo_error = GeometricErrorCalculator.calculate_root_geometric_error(
        center_latitude=coords.latitude,
        level=14
    )
    
    # 创建根瓦片
    root_tile = TileElement(
        geometric_error=root_geo_error,
        refine="REPLACE",
        transform=coords.to_ecef_transform(),
        children=[]
    )
    
    content_gltf_ext = {
        "extensionsRequired": ["KHR_gaussian_splatting","KHR_gaussian_splatting_compression_spz_2"],
        "extensionsUsed": ["KHR_gaussian_splatting","KHR_gaussian_splatting_compression_spz_2"]
    }
    # 创建完整的tileset
    tileset = Tileset(
        asset=Asset(version="1.1",generatetool="iking-tools"),
        geometric_error=root_geo_error,
        refine="REPLACE",
        extensions={"3DTILES_content_gltf": content_gltf_ext},
        extensions_used=["3DTILES_content_gltf"],
        root=root_tile
    )
    
    return tileset

def extract_ids(file_path):
    # 转换为Path对象便于路径操作
    path = Path(file_path)
    
    # 提取文件名中的ID信息（例如"257-127-128.ply"）
    file_name = path.stem  # 移除扩展名，得到"257-127-128"
    id_parts = list(map(int, file_name.split("-")))
    
    # 解析自身ID和子节点ID
    self_id = id_parts[0]
    child_ids = id_parts[1:] if len(id_parts) > 1 else []
    
    return {
        "self_id": self_id,
        "child_ids": child_ids
    }

def process_children(
    level_files: List[List[str]],
    bounds_mapper:  Dict[int, TileNode],
    parent_tileset: Tileset,
    parent_base_name:str,
    current_level: int,
    children_ids: List[int],
    dest_path: str,
) -> None:
    for file in level_files[current_level]:
        file_with_suffix = os.path.basename(file)
        res=extract_ids(file)
        if res["self_id"] in children_ids:
            file_without_suffix = os.path.splitext(file_with_suffix)[0]
            tilenode=bounds_mapper[res['self_id']]
            half_size=tilenode.bounds[3::4]
            tile_ele = TileElement(
                #geometric_error=GeometricErrorCalculator.calculate_tile_geometric_error(half_size[0],half_size[1],half_size[2]),
                geometric_error=parent_tileset.geometric_error/2.0,
                refine="REPLACE",
                content =  Content(uri=f"../LOD-{current_level}/{file_without_suffix}.json"),
                bounding_volume=BoundingVolume(box=tilenode.bounds)
            )
            parent_tileset.root.children.append(tile_ele)

            # 保存父层级的瓦片集JSON
            parent_level_dir = os.path.join(dest_path, f"LOD-{current_level+1}")
            os.makedirs(parent_level_dir, exist_ok=True)
            parent_save_path = os.path.join(parent_level_dir, f"{parent_base_name}.json")
            
            with open(parent_save_path, "w", encoding="utf-8") as f:
                json.dump(parent_tileset.to_dict(), f, indent=2,cls=NumpyJSONEncoder)

            #构建当前节点的子节点的Tileset
            content_gltf_ext = {
                "extensionsRequired": ["KHR_gaussian_splatting","KHR_gaussian_splatting_compression_spz_2"],
                "extensionsUsed": ["KHR_gaussian_splatting","KHR_gaussian_splatting_compression_spz_2"]
            }
            tileset_ele = Tileset(
                asset=Asset(version="1.1",generatetool="iking-tools"),
                geometric_error=tile_ele.geometric_error,
                refine="REPLACE",
                extensions={"3DTILES_content_gltf": content_gltf_ext},
                extensions_used=["3DTILES_content_gltf"],
                root=TileElement(
                        geometric_error=tile_ele.geometric_error,
                        refine="REPLACE",
                        content =  Content(uri=f"{file_with_suffix}"),
                        bounding_volume=BoundingVolume(box=tilenode.bounds),
                        children=[]
                    )
            ) 

            # 判断是否为最后一层级
            is_last_level = (current_level==0)
            if is_last_level:
                # 保存最后一层的瓦片集
                last_level_dir = os.path.join(dest_path, f"LOD-{current_level}")
                os.makedirs(last_level_dir, exist_ok=True)
                last_save_path = os.path.join(last_level_dir, f"{file_without_suffix}.json")
                
                with open(last_save_path, "w", encoding="utf-8") as f:
                    json.dump(tileset_ele.to_dict(), f, indent=2,cls=NumpyJSONEncoder)
            else:
                # 递归处理下一层级
                process_children(
                    level_files=level_files,
                    bounds_mapper=bounds_mapper,
                    parent_tileset=tileset_ele,
                    parent_base_name=file_without_suffix,
                    current_level=current_level - 1,
                    children_ids=res['child_ids'],
                    dest_path=dest_path,
                )

def main_test(gpsCoords,glb_dir,tile_node_dict,output_dir):
    div=get_divisions(glb_dir)
    lod_files=collect_level_files(glb_dir,div)
    
    #root_tile
    root_tile=create_root_tileset(gpsCoords)

    #set root_tile bounding_volume
    boxes=[]
    for file_idx, file_name in enumerate(lod_files[div]):
        res=extract_ids(file_name)
        tilenode=tile_node_dict[res['self_id']]
        boxes.append(tilenode.bounds)
    root_box=merge_box(boxes)
    root_tile.root.bounding_volume=BoundingVolume(box=root_box)
    
    #LOD0 Prcess
    if div==0:
        for file_idx, file_name in enumerate(lod_files[div]):
            #tile
            file_with_suffix = os.path.basename(file_name)
            file_without_suffix = os.path.splitext(file_with_suffix)[0]

            res=extract_ids(file_name)

            tilenode=tile_node_dict[res['self_id']]

            tile_ele = TileElement(
                geometric_error=GeometricErrorCalculator.calculate_root_geometric_error(
                                    center_latitude=gpsCoords.latitude,
                                    level=14
                                ),
                refine="REPLACE",
                content =  Content(uri=f"LOD-{div}/{file_without_suffix}.json"),
                bounding_volume=BoundingVolume(box=tilenode.bounds)
            )
            root_tile.root.children.append(tile_ele)

            #for everyone file creat tileset
            content_gltf_ext = {
                "extensionsRequired": ["KHR_gaussian_splatting","KHR_gaussian_splatting_compression_spz_2"],
                "extensionsUsed": ["KHR_gaussian_splatting","KHR_gaussian_splatting_compression_spz_2"]
            }
            tileset_ele = Tileset(
                asset=Asset(version="1.1",generatetool="iking-tools"),
                geometric_error=GeometricErrorCalculator.calculate_root_geometric_error(
                                    center_latitude=gpsCoords.latitude,
                                    level=14
                                ),
                refine="REPLACE",
                extensions={"3DTILES_content_gltf": content_gltf_ext},
                extensions_used=["3DTILES_content_gltf"],
                root=TileElement(
                        geometric_error=GeometricErrorCalculator.calculate_root_geometric_error(
                                    center_latitude=gpsCoords.latitude,
                                    level=14
                                ),
                        refine="REPLACE",
                        content =  Content(uri=f"{file_with_suffix}"),
                        bounding_volume=BoundingVolume(box=tilenode.bounds),
                        children=[]
                    )
            )
            last_level_dir = os.path.join(output_dir, f"LOD-{0}")
            os.makedirs(last_level_dir, exist_ok=True)
            last_save_path = os.path.join(last_level_dir, f"{file_without_suffix}.json")
            
            with open(last_save_path, "w", encoding="utf-8") as f:
                    json.dump(tileset_ele.to_dict(), f, indent=2,cls=NumpyJSONEncoder)
    else:
        for file_idx, file_name in enumerate(lod_files[div]):
            #tile
            file_with_suffix = os.path.basename(file_name)
            file_without_suffix = os.path.splitext(file_with_suffix)[0]

            res=extract_ids(file_name)

            tilenode=tile_node_dict[res['self_id']]

            tile_ele = TileElement(
                geometric_error=GeometricErrorCalculator.calculate_root_geometric_error(
                                    center_latitude=gpsCoords.latitude,
                                    level=14
                                ),
                refine="REPLACE",
                content =  Content(uri=f"LOD-{div}/{file_without_suffix}.json"),
                bounding_volume=BoundingVolume(box=tilenode.bounds)
            )
            root_tile.root.children.append(tile_ele)

            #for everyone file creat tileset
            content_gltf_ext = {
                "extensionsRequired": ["KHR_gaussian_splatting","KHR_gaussian_splatting_compression_spz_2"],
                "extensionsUsed": ["KHR_gaussian_splatting","KHR_gaussian_splatting_compression_spz_2"]
            }
            tileset_ele = Tileset(
                asset=Asset(version="1.1",generatetool="iking-tools"),
                geometric_error=GeometricErrorCalculator.calculate_root_geometric_error(
                                    center_latitude=gpsCoords.latitude,
                                    level=14
                                ),
                refine="REPLACE",
                extensions={"3DTILES_content_gltf": content_gltf_ext},
                extensions_used=["3DTILES_content_gltf"],
                root=TileElement(
                        geometric_error=GeometricErrorCalculator.calculate_root_geometric_error(
                                    center_latitude=gpsCoords.latitude,
                                    level=14
                                ),
                        refine="REPLACE",
                        content =  Content(uri=f"{file_with_suffix}"),
                        bounding_volume=BoundingVolume(box=tilenode.bounds),
                        children=[]
                    )
            )
            process_children(lod_files,tile_node_dict,tileset_ele,file_without_suffix,div-1,res['child_ids'],output_dir)
    
    output_file_path = os.path.join(output_dir, "tileset.json")
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump(root_tile.to_dict(), f, indent=2,cls=NumpyJSONEncoder)
    











