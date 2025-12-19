import numpy as np
import time
import os
import gc
import threading
import shutil
import re
import concurrent.futures
from typing import List, Dict
import pyproj

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    print("[Warning] 未检测到 open3d 库，可视化功能将被禁用。请运行: pip install open3d")

# 尝试导入 ujson 以提升性能
try:
    import ujson as json_lib
except ImportError:
    import json as json_lib

import xml.etree.ElementTree as ET

def parse_kml_coordinates(file_path: str):
    """读取 KML 中的 <coordinates> 字段，返回 [(lon,lat,alt),...]"""
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
    except Exception as e:
        print(f"[KML] 解析失败: {e}")
        return []

    ns = {'kml': 'http://www.opengis.net/kml/2.2'}
    coords = root.find('.//kml:coordinates', ns)

    if coords is None or not coords.text:
        print("[KML] 未找到 <coordinates>")
        return []

    result = []
    for line in coords.text.strip().split():
        parts = line.split(',')
        if len(parts) >= 2:
            lon = float(parts[0])
            lat = float(parts[1])
            alt = float(parts[2]) if len(parts) >= 3 else 0.0
            result.append((lon, lat, alt))
    return result

def kml_to_enu_list(kml_coords, geo_converter: 'GeoConverter'):
    """将 KML 经纬度序列转为 ENU"""
    enu_list = []
    for lon, lat, alt in kml_coords:
        e, n, u = geo_converter.latlon_to_enu(lat, lon, alt)
        if e is not None:
            enu_list.append([e, n, u])
    return enu_list

from shapely.geometry import Polygon

def aabb_intersects_kml(min_x, min_y, max_x, max_y, kml_polygon):
    rect = Polygon([
        (min_x, min_y),
        (max_x, min_y),
        (max_x, max_y),
        (min_x, max_y)
    ])
    return rect.intersects(kml_polygon)

def filter_blocks_by_kml(blocks, kml_polygon):
    valid = []
    for blk in blocks:
        min_x, min_y = blk['aabb_min'][0], blk['aabb_min'][1]
        max_x, max_y = blk['aabb_max'][0], blk['aabb_max'][1]

        if aabb_intersects_kml(min_x, min_y, max_x, max_y, kml_polygon):
            valid.append(blk)

    return valid

# ================== 辅助类：坐标转换 ==================
class GeoConverter:
    def __init__(self, ref_file_path):
        self.ref_file_path = ref_file_path
        self.zone, self.hemisphere, self.ref_e, self.ref_n, self.ref_h = self._parse_utm_reference()
        
        # 初始化投影
        if self.zone:
            epsg = 32600 + self.zone if self.hemisphere == 'N' else 32700 + self.zone
            self.utm_crs = pyproj.CRS(f"EPSG:{epsg}")
            self.wgs84_crs = pyproj.CRS("EPSG:4326")
            self.transformer_to_utm = pyproj.Transformer.from_crs(self.wgs84_crs, self.utm_crs, always_xy=True)
            self.transformer_to_latlon = pyproj.Transformer.from_crs(self.utm_crs, self.wgs84_crs, always_xy=True)

    def _parse_utm_reference(self):
        if not os.path.exists(self.ref_file_path):
            raise FileNotFoundError(f"参考文件不存在: {self.ref_file_path}")
            
        try:
            with open(self.ref_file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            utm_pattern = r'WGS84\s+UTM\s+(\d+)([NS])'
            utm_match = re.search(utm_pattern, content, re.IGNORECASE)
            if not utm_match: raise ValueError("未找到UTM带信息")
            
            zone = int(utm_match.group(1))
            hemisphere = utm_match.group(2).upper()
            
            coord_pattern = r'(\d+\.?\d*)\s+(\d+\.?\d*)\s*(\d+\.?\d*)?'
            coord_match = re.search(coord_pattern, content)
            if not coord_match: raise ValueError("未找到坐标信息")
            
            return zone, hemisphere, float(coord_match.group(1)), float(coord_match.group(2)), float(coord_match.group(3) or 0.0)
        except Exception as e:
            print(f"[GeoConverter] 参考文件解析错误: {e}")
            raise e

    def latlon_to_enu(self, lat, lon, h):
        """WGS84 -> ENU"""
        if not hasattr(self, 'transformer_to_utm'): return None, None, None
        utm_e, utm_n, _ = self.transformer_to_utm.transform(lon, lat, h)
        return utm_e - self.ref_e, utm_n - self.ref_n, h - self.ref_h

    def process_blocks_batch(self, blocks, project_dir):
        """批量转换坐标并写入磁盘文件"""
        if not blocks: return {}, 0.0
        t_start = time.time()
        
        # 向量化计算
        min_enus = np.array([b['aabb_min'] for b in blocks])
        max_enus = np.array([b['aabb_max'] for b in blocks])
        
        ref_arr = np.array([self.ref_e, self.ref_n, self.ref_h])
        min_utms = min_enus + ref_arr
        max_utms = max_enus + ref_arr
        
        min_lons, min_lats, min_alts = self.transformer_to_latlon.transform(min_utms[:, 0], min_utms[:, 1], min_utms[:, 2])
        max_lons, max_lats, max_alts = self.transformer_to_latlon.transform(max_utms[:, 0], max_utms[:, 1], max_utms[:, 2])
        
        result_dict = {}
        tasks_data = []
        save_dir_base = os.path.join(project_dir, 'opensfm/undistorted/openmvs_tiles')
        
        if not os.path.exists(save_dir_base):
            os.makedirs(save_dir_base, exist_ok=True)

        for i in range(len(blocks)):
            # 结果字典
            result_dict[f"minGps-tile_{i}"] = [float(min_lons[i]), float(min_lats[i]), float(min_alts[i])]
            result_dict[f"maxGps-tile_{i}"] = [float(max_lons[i]), float(max_lats[i]), float(max_alts[i])]
            # IO 任务数据
            tasks_data.append((i, save_dir_base, min_enus[i], max_enus[i]))

        def write_tile_file(args):
            idx, base_dir, min_e, max_e = args
            tile_dir = os.path.join(base_dir, f'Tile_{idx}')
            bbox_path = os.path.join(tile_dir, f'Tile_{idx}_bbox.txt')
            os.makedirs(tile_dir, exist_ok=True)
            line = f"{min_e[0]} {min_e[1]} {min_e[2]} {max_e[0]} {max_e[1]} {max_e[2]}"
            with open(bbox_path, "w", encoding="utf-8") as f:
                f.write(line)

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
            list(executor.map(write_tile_file, tasks_data))

        return result_dict, time.time() - t_start

# ================== 辅助类：缓存项 ==================
class CacheItem:
    def __init__(self, points: np.ndarray):
        self.points = points
        self.last_access = time.time()

    def update_access_time(self):
        self.last_access = time.time()

    def is_expired(self, timeout: int) -> bool:
        return (time.time() - self.last_access) > timeout

# ================== 主逻辑类 ==================
class PointCloudProcessor:
    def __init__(self, cache_timeout: int = 300):
        self.cache: Dict[str, CacheItem] = {}
        self.TIMEOUT_SECONDS = cache_timeout
        self.lock = threading.Lock()
        print(f"[System] PointCloudProcessor 初始化完成")

    def _cleanup_expired_cache(self):
        expired_keys = []
        with self.lock:
            for path, item in self.cache.items():
                if item.is_expired(self.TIMEOUT_SECONDS):
                    expired_keys.append(path)
            
            if expired_keys:
                print(f"[System] 清理 {len(expired_keys)} 个过期任务缓存...")
                for key in expired_keys:
                    del self.cache[key]
        if expired_keys: gc.collect()

    def _load_points(self, json_path: str) -> np.ndarray:
        self._cleanup_expired_cache()
        with self.lock:
            if json_path in self.cache:
                print(f"[Cache] 命中缓存: {os.path.basename(json_path)}")
                self.cache[json_path].update_access_time()
                return self.cache[json_path].points

        print(f"[IO] 开始读取点云文件: {json_path}")
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"文件不存在: {json_path}")

        t_start = time.time()
        with open(json_path, "r") as f:
            data = json_lib.load(f)

        xyz_list = [
            p.get("coordinates")
            for item in data 
            if isinstance(item, dict) and "points" in item
            for p in item["points"].values()
            if p.get("coordinates") and len(p["coordinates"]) == 3
        ]
        
        points_array = np.array(xyz_list, dtype=np.float32)
        print(f"[IO] 读取完成. 点数: {len(points_array)}, 耗时: {time.time() - t_start:.4f}s")

        with self.lock:
            self.cache[json_path] = CacheItem(points_array)
        
        return points_array

    def _filter_roi(self, points: np.ndarray, roi: Dict):
        t_start = time.time()
        min_pt = np.array(roi["min"], dtype=np.float32)
        max_pt = np.array(roi["max"], dtype=np.float32)
        mask = np.all((points >= min_pt) & (points <= max_pt), axis=1)
        return points[mask], time.time() - t_start

    def _split_blocks(self, points: np.ndarray, roi: Dict, max_points: int):
        """
        极速 KD-Tree 分块算法 (基于 argpartition)
        复杂度: O(N) - 比 argsort 快 10-20 倍
        特点: 严格无重叠，毫秒级响应
        """
        t_start = time.time()
        n_total = len(points)
        if n_total == 0:
            return [], 0.0

        # 预分配结果列表，减少 append 开销
        # 估算块数，向上取整
        estimated_blocks = int(n_total / max_points) + 1
        blocks = []
        
        # 暂时关闭 GC 以提升密集循环速度
        gc_enabled = gc.isenabled()
        if gc_enabled: gc.disable()

        try:
            # 使用 list 作为栈 (比 deque 在小数据量下更轻量)
            # 栈中存储: numpy 数组视图/副本
            stack = [points]

            while stack:
                # LIFO 弹出，减少列表调整开销
                current_points = stack.pop()
                n = len(current_points)

                # 1. 如果点数达标，直接保存
                if n <= max_points:
                    # 计算 AABB
                    # min/max 是高度优化的 C 实现，非常快
                    b_min = current_points.min(axis=0)
                    b_max = current_points.max(axis=0)
                    
                    blocks.append({
                        "aabb_min": b_min.tolist(),
                        "aabb_max": b_max.tolist(),
                        "point_count": int(n)
                    })
                    continue

                # 2. 寻找最长轴 (Longest Axis Split)
                # 这一步计算极快
                c_min = current_points.min(axis=0)
                c_max = current_points.max(axis=0)
                # 0=x, 1=y, 2=z
                axis = np.argmax(c_max - c_min)

                # 3. 核心优化: argpartition (Introselect 算法)
                # 不进行全排序，只找出中位数索引，并保证左边小、右边大 (无序)
                mid = n // 2
                
                # 获取第 mid 个位置应有的元素索引
                # 这是一个 O(N) 操作，而 argsort 是 O(N log N)
                partition_idx = np.argpartition(current_points[:, axis], mid)
                
                # 4. 根据索引重排点云 (会产生一次内存拷贝，不可避免但已最小化)
                # 这里的 sorted_points 并不是全序的，只是被 mid 分割好了
                sorted_points = current_points[partition_idx]

                # 5. 切分
                # 由于 argpartition 的特性，[:mid] 的所有点在 axis 轴上都 <= [mid:] 的点
                # 实现了空间上的严格分离（无重叠）
                stack.append(sorted_points[mid:])
                stack.append(sorted_points[:mid])

        finally:
            # 恢复 GC
            if gc_enabled: gc.enable()

        return blocks, time.time() - t_start

    def _visualize_results(self, points, blocks, roi_dict, kml_enu_points=None):
        """
        可视化：
        1. 显示全部点云 (points)
        2. 显示分块结果 (红色包围盒)
        3. 显示 ROI 范围 (绿色包围盒)
        """
        if not HAS_OPEN3D:
            print("[Visual] Open3D 未安装，跳过可视化。")
            return

        print(f"[Visual] 正在准备可视化数据 (总点数: {len(points)}, 分块数: {len(blocks)})...")
        
        geometries = []

        # 1. 创建点云对象 (此时传入的是全量点云)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        # 给点云上色 (Z轴伪彩)
        if len(points) > 0:
            z_vals = points[:, 2]
            # 为了让视觉更清晰，可以用全局的 min/max 归一化，
            # 也可以只针对 ROI 区域的高度进行归一化来突出显示区域
            z_norm = (z_vals - z_vals.min()) / (z_vals.max() - z_vals.min() + 1e-6)
            colors = np.zeros((len(points), 3))
            colors[:, 0] = z_norm       # R
            colors[:, 2] = 1 - z_norm   # B
            colors[:, 1] = 0.2          # G
            pcd.colors = o3d.utility.Vector3dVector(colors)
        
        geometries.append(pcd)

        # 2. 创建分块包围盒 (红色) - Tiles
        for block in blocks:
            bbox = o3d.geometry.AxisAlignedBoundingBox(
                min_bound=np.array(block['aabb_min']),
                max_bound=np.array(block['aabb_max'])
            )
            bbox.color = (1, 1, 0) 
            geometries.append(bbox)

        # 3. 创建 ROI 包围盒 (绿色) - ROI
        # 稍微扩大一点点，防止和 Tile 的边缘完全重合导致闪烁 (Z-fighting)
        roi_min = np.array(roi_dict['min']) - 0.05
        roi_max = np.array(roi_dict['max']) + 0.05
        
        roi_bbox = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=roi_min,
            max_bound=roi_max
        )
        roi_bbox.color = (0, 1, 0) # 绿色，非常显眼
        geometries.append(roi_bbox)

        # 4. 添加坐标轴
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=max(10.0, len(points)**0.3))
        geometries.append(axis)


        if kml_enu_points and len(kml_enu_points) >= 2:
            kml_points_np = np.array(kml_enu_points)

            # Open3D LineSet
            lines = [[i, i+1] for i in range(len(kml_points_np)-1)]
            kml_line = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(kml_points_np),
                lines=o3d.utility.Vector2iVector(lines)
            )
            kml_line.colors = o3d.utility.Vector3dVector(
                [[1, 0.5, 0] for _ in lines]   # 橙黄色
            )
            geometries.append(kml_line)
            print(f"[Visual] 已叠加 KML 折线，点数: {len(kml_points_np)}")
        
        print("[Visual] 启动查看器窗口... (绿色框=ROI, 红色框=分块结果)")
        
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name='All Points & ROI & Tiles Viewer', width=1280, height=720)
        
        for geom in geometries:
            vis.add_geometry(geom)
            
        opt = vis.get_render_option()
        opt.background_color = np.asarray([0, 0, 0]) # 黑色背景
        opt.point_size = 2.0
        opt.show_coordinate_frame = True
        
        vis.run()
        vis.destroy_window()

    def run(self, project_dir: str, memory_peak: int = 32, is_split: int = 1, visualize: bool = False):
        print(f"------ 开始处理项目: {project_dir} ------")
        
        bbox_path = os.path.join(project_dir, 'opensfm/undistorted/ROI.json')
        kml_path = os.path.join(project_dir, 'opensfm/undistorted/ROI.kml')
        ref_path = os.path.join(project_dir, 'odm_georeferencing/odm_georeferencing_model_geo.txt')
        reconstruction_path = os.path.join(project_dir, 'opensfm/reconstruction.json')
        tiles_output_dir = os.path.join(project_dir, 'opensfm/undistorted/openmvs_tiles')

        if not os.path.exists(bbox_path):
            raise ValueError(f"ROI文件不存在: {bbox_path}")
        if not os.path.exists(ref_path):
            raise ValueError(f"参考坐标文件不存在: {ref_path}")

        try:
            if os.path.exists(tiles_output_dir):
                shutil.rmtree(tiles_output_dir)
                print(f"[FS] 已清理旧 Tile 目录")

            converter = GeoConverter(ref_path)

            kml_enu_points = None
            if kml_path and os.path.exists(kml_path):
                kml_coords = parse_kml_coordinates(kml_path)
                kml_enu_points = kml_to_enu_list(kml_coords, converter)
                output_kml_path = os.path.join(tiles_output_dir, "roi.txt")
                os.makedirs(tiles_output_dir, exist_ok=True)
                with open(output_kml_path, 'w', encoding='utf-8') as f:
                    for point in kml_enu_points:
                        x, y = point[0], point[1]
                        f.write(f"{x:.6f} {y:.6f}\n")

            with open(bbox_path, 'r', encoding='utf-8') as f:
                gps_data = json_lib.load(f)
            
            p1 = [float(x) for x in gps_data['minGps']]
            p2 = [float(x) for x in gps_data['maxGps']]
            
            e1, n1, u1 = converter.latlon_to_enu(p1[1], p1[0], p1[2])
            e2, n2, u2 = converter.latlon_to_enu(p2[1], p2[0], p2[2])
            
            if any(x is None for x in [e1, n1, u1]):
                raise ValueError("ROI 坐标转换失败")

            roi_dict = {
                "min": [min(e1, e2), min(n1, n2), min(u1, u2)],
                "max": [max(e1, e2), max(n1, n2), max(u1, u2)]
            }

            # 1. 加载全部点云
            all_points = self._load_points(reconstruction_path)

            # 2. 过滤 ROI 用于分块计算
            roi_points, t_roi = self._filter_roi(all_points, roi_dict)
            print(f"[Process] ROI过滤完成，剩余点数: {len(roi_points)}/{len(all_points)}，耗时: {t_roi:.4f}s")

            # 3. 分块 (对 roi_points 进行操作)
            max_points = max(100, memory_peak * 1000) if is_split == 1 else 0
            
            if max_points == 0:
                blocks = [{
                    "aabb_min": roi_dict["min"], 
                    "aabb_max": roi_dict["max"], 
                    "point_count": len(roi_points)
                }]
            else:
                blocks, t_split = self._split_blocks(roi_points, roi_dict, max_points)
                print(f"[Process] 分块完成: {len(blocks)} 块，耗时: {t_split:.4f}s")
            
            kml_polygon = Polygon(kml_enu_points)
            blocks = filter_blocks_by_kml(blocks, kml_polygon)

            # 4. 导出
            print(f"[FS] 正在生成并写入 Tile 文件...")
            gps_result, t_write = converter.process_blocks_batch(blocks, project_dir)
            print(f"[FS] 写入完成，耗时: {t_write:.4f}s")

            # 5. 可视化
            if visualize:
                # 修改点：传入 all_points 而不是 roi_points，并传入 roi_dict
                self._visualize_results(all_points, blocks, roi_dict, kml_enu_points)

            return {
                "status": "success",
                "n_tile": len(blocks),
                **gps_result
            }

        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"status": "error", "message": str(e)}

# ================== 调用示例 ==================
if __name__ == "__main__":
    processor = PointCloudProcessor(cache_timeout=600)
    
    # 请修改为您实际的路径
    project_path = "D:\\WorkProject\\3DGSTiles\\147"
    
    # 开启 visualize=True 以查看结果
    result = processor.run(
        project_dir=project_path,
        memory_peak=0.5,
        is_split=1,
        visualize=True
    )
    
    print("\n--- 执行结果 ---")
    if result["status"] == "success":
        print(f"分块数量: {result['n_tile']}")
    else:
        print(f"错误: {result['message']}")