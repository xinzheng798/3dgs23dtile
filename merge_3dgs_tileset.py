#!/usr/bin/env python3
# -*- coding=utf-8 -*-
"""
3DGS Tileset Merger - 合并3D Gaussian Splatting tileset的独立脚本
直接运行: python merge_3dgs_tileset.py <root_path> [subfolders...]

示例:
    python merge_3dgs_tileset.py D:\WorkProject\3DGSTiles\data
    python merge_3dgs_tileset.py D:\WorkProject\3DGSTiles\data tile1 tile2 tile3
"""

import json
import os
import glob
import argparse
import numpy as np


class BoundsObject:
    """存储边界框信息的简单对象"""
    def __init__(self, min_x=0, max_x=0, min_y=0, max_y=0, min_z=0, max_z=0):
        self.min_x = min_x
        self.max_x = max_x
        self.min_y = min_y
        self.max_y = max_y
        self.min_z = min_z
        self.max_z = max_z


class TilesetParser:
    """解析3DGS tileset.json文件

    提取有用的元数据，如root.transform矩阵、root.boundingVolume.box和root.geometricError。

    Attributes:
        bounds: BoundsObject，表示全局参考系统中的轴对齐边界框
        geometricError: float，表示tileset的root几何误差
    """

    def __init__(self, tileset_path):
        try:
            with open(tileset_path, mode="r", encoding='utf-8') as tileset:
                self._raw_data = json.load(tileset)
        except FileNotFoundError:
            raise FileNotFoundError('解析中止。未找到文件: {}'.format(tileset_path))

        self._split_raw_data()
        self._parse_raw_data()

    def _load_transform_attribute_from_raw(self):
        """从原始数据加载变换矩阵，如果不存在则默认为单位矩阵"""
        self._raw_transform = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0
        ]
        if "root" in self._raw_data and "transform" in self._raw_data["root"]:
            self._raw_transform = self._raw_data["root"]["transform"]

    def _split_raw_data(self):
        """分割原始数据为各个组件"""
        self._load_transform_attribute_from_raw()
        self._load_boundingVolumeBox_attribute_from_raw()
        self._load_geometricError_attribute_from_raw()

    def _load_geometricError_attribute_from_raw(self):
        """从原始数据加载几何误差"""
        if "geometricError" in self._raw_data["root"]:
            self._raw_geometricError = self._raw_data["root"]["geometricError"]
        elif "geometricError" in self._raw_data:
            self._raw_geometricError = self._raw_data["geometricError"]
        else:
            self._raw_geometricError = 0

    def _load_boundingVolumeBox_attribute_from_raw(self):
        """从原始数据加载边界体积盒"""
        self._raw_boundingVolumeBox = self._raw_data["root"]["boundingVolume"]['box']

    def _extract_rotation_matrix_only(self):
        """仅提取变换矩阵的旋转部分"""
        rot_transform = self._transform.copy()
        rot_transform[:, 3] = 0
        rot_transform[3, 3] = 1
        return rot_transform

    def _parse_raw_data(self):
        """解析所有原始数据为计算属性"""
        self._transform = self._parse_transform_to_numpy_matrix()
        (self._center, self._vx, self._vy, self._vz) = self._parse_boundingVolumeBox_to_numpy_matrix()
        self._geometricError = self._parse_geometricError_to_scalar()

        # 计算旋转矩阵和边界框
        self._rotation_matrix = self._extract_rotation_matrix_only()
        self._bounds = self._compute_bounds_in_global_reference_system()

        # 暴露公共属性
        self._expose_public_attributes()

    def _expose_public_attributes(self):
        """将解析的属性公开为公共属性"""
        self.bounds = self._bounds
        self.geometricError = self._geometricError

    def _parse_geometricError_to_scalar(self):
        """将几何误差解析为标量浮点数"""
        if isinstance(self._raw_geometricError, list):
            if len(self._raw_geometricError) == 1:
                return float(self._raw_geometricError[0])
        return float(self._raw_geometricError)

    def _parse_transform_to_numpy_matrix(self):
        """将扁平列表解析为4x4 numpy矩阵"""
        matrix = [[0 for _ in range(4)] for _ in range(4)]
        for i, value in enumerate(self._raw_transform):
            matrix[i % 4][i // 4] = value
        return np.matrix(matrix)

    def _parse_boundingVolumeBox_to_numpy_matrix(self):
        """将边界体积盒解析为中心和轴向量"""
        center_matrix = [[0] for _ in range(4)]
        vx_matrix = [[0] for _ in range(4)]
        vy_matrix = [[0] for _ in range(4)]
        vz_matrix = [[0] for _ in range(4)]

        # 填充center
        center_matrix[0][0] = self._raw_boundingVolumeBox[0]
        center_matrix[1][0] = self._raw_boundingVolumeBox[1]
        center_matrix[2][0] = self._raw_boundingVolumeBox[2]
        center_matrix[3][0] = 1

        # 填充vx (x轴范围)
        vx_matrix[0][0] = self._raw_boundingVolumeBox[3]
        vx_matrix[1][0] = self._raw_boundingVolumeBox[4]
        vx_matrix[2][0] = self._raw_boundingVolumeBox[5]
        vx_matrix[3][0] = 1

        # 填充vy (y轴范围)
        vy_matrix[0][0] = self._raw_boundingVolumeBox[6]
        vy_matrix[1][0] = self._raw_boundingVolumeBox[7]
        vy_matrix[2][0] = self._raw_boundingVolumeBox[8]
        vy_matrix[3][0] = 1

        # 填充vz (z轴范围)
        vz_matrix[0][0] = self._raw_boundingVolumeBox[9]
        vz_matrix[1][0] = self._raw_boundingVolumeBox[10]
        vz_matrix[2][0] = self._raw_boundingVolumeBox[11]
        vz_matrix[3][0] = 1

        center = np.matrix(center_matrix)
        vx = np.matrix(vx_matrix)
        vy = np.matrix(vy_matrix)
        vz = np.matrix(vz_matrix)
        return center, vx, vy, vz

    def _compute_bounds_in_global_reference_system(self):
        """计算全局参考系统中的轴对齐边界框"""
        # 对中心和轴向量应用变换
        root_tile_center = self._transform * self._center
        root_tile_vx = self._rotation_matrix * self._vx
        root_tile_vy = self._rotation_matrix * self._vy
        root_tile_vz = self._rotation_matrix * self._vz

        # 计算边界框的8个角点
        front_top_left = root_tile_center - root_tile_vx + root_tile_vy - root_tile_vz
        front_top_right = root_tile_center + root_tile_vx + root_tile_vy - root_tile_vz
        front_bottom_left = root_tile_center - root_tile_vx - root_tile_vy - root_tile_vz
        front_bottom_right = root_tile_center + root_tile_vx - root_tile_vy - root_tile_vz
        back_top_left = root_tile_center - root_tile_vx + root_tile_vy + root_tile_vz
        back_top_right = root_tile_center + root_tile_vx + root_tile_vy + root_tile_vz
        back_bottom_left = root_tile_center - root_tile_vx - root_tile_vy + root_tile_vz
        back_bottom_right = root_tile_center + root_tile_vx - root_tile_vy + root_tile_vz

        box = [front_top_left, front_top_right, front_bottom_left, front_bottom_right,
               back_top_left, back_top_right, back_bottom_left, back_bottom_right]

        # 从所有角点检测范围
        bounds = BoundsObject()
        bounds.max_x = max(p.item((0, 0)) for p in box)
        bounds.min_x = min(p.item((0, 0)) for p in box)
        bounds.max_y = max(p.item((1, 0)) for p in box)
        bounds.min_y = min(p.item((1, 0)) for p in box)
        bounds.max_z = max(p.item((2, 0)) for p in box)
        bounds.min_z = min(p.item((2, 0)) for p in box)

        return bounds


class TilesetMerger:
    """用于将多个3DGS tileset合并为单个tileset的合并类"""

    union_bounds = None
    children = []
    geometricError_sum = 0

    def __init__(self):
        pass

    @classmethod
    def reset(cls):
        """重置合并器状态以开始新的合并操作"""
        cls.union_bounds = None
        cls.children = []
        cls.geometricError_sum = 0

    @classmethod
    def append_child(cls, bounds, geometricError, subfolder):
        """追加要合并的子tileset

        Args:
            bounds: BoundsObject，表示子tileset的边界框
            geometricError: float，表示子tileset的几何误差
            subfolder: string，包含子tileset的子文件夹路径
        """
        child = {}
        child['boundingVolume'] = {}
        child['boundingVolume']['box'] = cls.export_bounds_to_3dtiles_volumeBoundBox(bounds)
        child['geometricError'] = geometricError
        child['content'] = {}
        child['content']['uri'] = os.path.normpath(os.path.join(subfolder, "tileset.json")).replace("\\", "/")
        child['children'] = []
        cls.geometricError_sum += geometricError
        cls._union_bound(bounds)
        cls.children.append(child)

    @classmethod
    def _union_bound(cls, bounds):
        """更新并集边界框以包含给定的边界"""
        if cls.union_bounds is None:
            cls.union_bounds = bounds
        if cls.union_bounds.max_x < bounds.max_x:
            cls.union_bounds.max_x = bounds.max_x
        if cls.union_bounds.min_x > bounds.min_x:
            cls.union_bounds.min_x = bounds.min_x
        if cls.union_bounds.max_y < bounds.max_y:
            cls.union_bounds.max_y = bounds.max_y
        if cls.union_bounds.min_y > bounds.min_y:
            cls.union_bounds.min_y = bounds.min_y
        if cls.union_bounds.max_z < bounds.max_z:
            cls.union_bounds.max_z = bounds.max_z
        if cls.union_bounds.min_z > bounds.min_z:
            cls.union_bounds.min_z = bounds.min_z
        return cls.union_bounds

    @classmethod
    def export_bounds_to_3dtiles_volumeBoundBox(cls, bounds):
        """将bounds对象转换为3D Tiles盒格式 [center, vx, vy, vz]"""
        half_length_x_axis = (bounds.max_x - bounds.min_x) / 2
        half_length_y_axis = (bounds.max_y - bounds.min_y) / 2
        half_length_z_axis = (bounds.max_z - bounds.min_z) / 2

        center_x = bounds.min_x + half_length_x_axis
        center_y = bounds.min_y + half_length_y_axis
        center_z = bounds.min_z + half_length_z_axis

        # 返回3D Tiles box格式: [cx, cy, cz, hx, 0, 0, 0, hy, 0, 0, 0, hz]
        return [
            center_x, center_y, center_z,
            half_length_x_axis, 0, 0,
            0, half_length_y_axis, 0,
            0, 0, half_length_z_axis
        ]

    @classmethod
    def export_merged_tileset(cls):
        """将合并的tileset导出为字典"""
        if cls.union_bounds is None:
            raise Exception("并集边界为空。请至少使用{}函数合并一个tileset。".format(
                cls.append_child.__name__))

        output = {
            "asset": {
                "version": "1.1",
                "generatetool": "ikingtec-zhengxin"
            },
            "geometricError": cls.geometricError_sum,
            "root": {
                "boundingVolume": {
                    "box": cls.export_bounds_to_3dtiles_volumeBoundBox(cls.union_bounds)
                },
                "geometricError": cls.geometricError_sum,
                "refine": "REPLACE",
                "children": cls.children
            },
            "extensions": {
                "3DTILES_content_gltf": {
                    "extensionsRequired": [
                        "KHR_gaussian_splatting",
                        "KHR_gaussian_splatting_compression_spz_2"
                    ],
                    "extensionsUsed": [
                        "KHR_gaussian_splatting",
                        "KHR_gaussian_splatting_compression_spz_2"
                    ]
                }
            },
            "extensionsUsed": [
                "3DTILES_content_gltf"
            ]
        }
        return output

    @classmethod
    def save_to(cls, filepath, minified=False):
        """将合并的tileset保存到JSON文件

        Args:
            filepath: string，输出文件路径
            minified: boolean，如果为True输出将在单行
        """
        indent = 4
        if minified:
            indent = 0

        output = cls.export_merged_tileset()
        with open(filepath, mode="w", encoding='utf-8') as tileset:
            json.dump(output, tileset, sort_keys=True, indent=indent)


def main():
    """主入口函数"""
    parser = argparse.ArgumentParser(
        description='合并多个3DGS tileset子文件夹为单个tileset.json'
    )
    parser.add_argument(
        'root_path',
        type=str,
        help='包含tileset子文件夹的根路径'
    )
    parser.add_argument(
        'subfolders',
        nargs='*',
        help='要合并的子文件夹名称。如果未指定，则合并所有子文件夹。'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='count',
        default=0,
        help='增加详细级别'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='tileset.json',
        help='输出文件名 (默认: tileset.json)'
    )

    args = parser.parse_args()
    root_path = args.root_path
    subfolders = args.subfolders
    verbose = args.verbose
    output_file = args.output

    # 如果未指定子文件夹则自动检测
    if not subfolders:
        if verbose > 0:
            print(f"未指定子文件夹。从以下位置自动检测: {root_path}")
        subfolders = [name for name in os.listdir(root_path)
                      if os.path.isdir(os.path.join(root_path, name))]

    if verbose > 0:
        print(f"检测到 {len(subfolders)} 个文件夹")

    if len(subfolders) == 0:
        print("错误: 未找到子文件夹。", file=__import__('sys').stderr)
        __import__('sys').exit(1)

    # 重置合并器状态
    TilesetMerger.reset()

    # 处理每个子文件夹
    for index, subfolder in enumerate(subfolders):
        if verbose > 0:
            print(f"处理 [{index + 1}/{len(subfolders)}]: {subfolder}")

        tileset_path = os.path.normpath(os.path.join(root_path, subfolder, "tileset.json"))

        try:
            tileset_parser = TilesetParser(tileset_path)
        except FileNotFoundError as e:
            if verbose > 0:
                print(f"  警告: {e}")
            continue

        TilesetMerger.append_child(
            tileset_parser.bounds,
            tileset_parser.geometricError,
            subfolder
        )

    # 保存合并后的tileset
    output_path = os.path.join(root_path, output_file)
    TilesetMerger.save_to(output_path)

    print(f"合并完成: {output_path}")
    print(f"  - 已合并 {len(TilesetMerger.children)} 个tileset")
    print(f"  - 合并后的geometricError: {TilesetMerger.geometricError_sum}")


if __name__ == "__main__":
    main()