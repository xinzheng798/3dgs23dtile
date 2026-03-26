from networkx import center
import numpy as np
import time
import os
import shutil
import pickle
import threading
import concurrent.futures
import re
import sys
from collections import OrderedDict
from shapely.geometry import Polygon
import xml.etree.ElementTree as ET
import pyproj
import copy 
# 增加递归深度，防止深树爆栈
sys.setrecursionlimit(50000)

try:
    import ujson as json_lib
except ImportError:
    import json as json_lib

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False

# 尝试导入 Numba 进行加速
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    # 如果没有 Numba，定义一个伪装饰器
    def njit(cache=True):
        def decorator(func):
            return func
        return decorator

# ================== 0. Numba 加速内核 (核心优化) ==================

@njit(cache=True)
def _numba_fill_freq(indices, obs_flat, obs_ptr, out_freq):
    """
    极速统计：根据点索引，填充频率数组
    """
    for pid in indices:
        # 获取该点对应的所有 Shot ID (CSR 查表)
        start = obs_ptr[pid]
        end = obs_ptr[pid+1]
        for k in range(start, end):
            sid = obs_flat[k]
            # 过滤掉可能的无效值(-1)
            if sid >= 0:
                out_freq[sid] += 1

@njit(cache=True)
def _numba_count_valid(freq_arr, min_points):
    """
    统计有多少张图片的观测数超过了阈值
    """
    count = 0
    # 遍历频率数组
    for i in range(len(freq_arr)):
        if freq_arr[i] > min_points:
            count += 1
    return count

@njit(cache=True)
def _numba_add_arrays(arr_a, arr_b):
    """
    数组极速相加 (替代 np.add 以减少 Python overhead)
    """
    n = len(arr_a)
    res = np.empty(n, dtype=np.int32)
    for i in range(n):
        res[i] = arr_a[i] + arr_b[i]
    return res

# ================== 1. 核心数据结构 ==================
class BinaryNode:
    def __init__(self, bbox_min, bbox_max):
        self.bbox_min = bbox_min
        self.bbox_max = bbox_max
        self.left = None
        self.right = None
        self.is_leaf = True
        self.point_indices = []
        self.img_count = 0
        self.num_points = 0
        self.split_axis = -1

# ================== 2. Pickle 修复工具 ==================
class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'BinaryNode':
            return BinaryNode
        if module.startswith("numpy") or module in ("builtins", "__builtin__"):
            return super().find_class(module, name)
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError:
            if name in globals():
                return globals()[name]
            raise

# ================== 3. 缓存管理 ==================
class GlobalVoxelCache:
    _cache = OrderedDict()
    _lock = threading.Lock()
    _capacity = 5 

    @classmethod
    def get(cls, path):
        with cls._lock:
            if path in cls._cache:
                cls._cache.move_to_end(path)
                return cls._cache[path]
            return None

    @classmethod
    def put(cls, path, data):
        with cls._lock:
            if path in cls._cache:
                cls._cache.move_to_end(path)
            cls._cache[path] = data
            if len(cls._cache) > cls._capacity:
                cls._cache.popitem(last=False)

# ================== 4. 自适应二叉树管理器 (深度优化版) ==================
class AdaptiveTreeManager:
    def __init__(self, voxel_path):
        t0 = time.time()
        self.voxel_path = voxel_path
        
        cached_data = GlobalVoxelCache.get(voxel_path)
        if cached_data is not None:
            print(f"[IO] Cache HIT: {os.path.basename(voxel_path)}")
            data = cached_data
        else:
            print(f"[IO] Loading tree data: {os.path.basename(voxel_path)}")
            with open(voxel_path, 'rb') as f:
                data = CustomUnpickler(f).load()
            GlobalVoxelCache.put(voxel_path, data)

        self.root = copy.deepcopy(data["root"])
        self.points_coords = data["points_coords"] # (N, 3) float32
        self.shot_names = data.get("shots_map", [])
        self.MIN_POINTS_PER_IMG = 2
        
        if "obs_flat" in data and "obs_ptr" in data:
            self.obs_flat = data["obs_flat"]
            self.obs_ptr = data["obs_ptr"]
            self.max_shot_id = data.get("max_shot_id", 0)
            print(f"[Init] Loaded pre-computed CSR. Max ShotID: {self.max_shot_id}")
        else:
            return {"status": "error", "message": "Missing CSR data in voxel file."}
        
        print(f"[IO] Tree loaded in {time.time()-t0:.2f}s.")

    def filter_by_roi_and_update(self, roi_min, roi_max):
        """基于 ROI 过滤并自底向上更新树信息 (优化版)"""
        print(f"[ROI] Filtering and Updating Tree with ROI...")
        t_start = time.time()
        
        # 启动递归，注意：这里不再接收返回的点索引，只接收节点和频率数组
        self.root, _ = self._recursive_filter_update_fast(self.root, roi_min, roi_max)
        
        elapsed = time.time() - t_start
        if self.root:
            print(f"[ROI] Update Complete. Root Images: {self.root.img_count}, Points: {self.root.num_points}. Time: {elapsed:.4f}s")
        else:
            print(f"[ROI] All nodes filtered out. Time: {elapsed:.4f}s")

    def _recursive_filter_update_fast(self, node, roi_min, roi_max):
        """
        递归更新的核心函数。
        Returns:
            node: 更新后的节点对象 (如果是 None 表示被剔除)
            freq_arr: 该节点包含的观测频率数组 (int32 array)
        """
        # 定义一个空的频率数组，用于返回空节点
        empty_freq = np.zeros(self.max_shot_id + 1, dtype=np.int32)

        if node is None:
            return None, empty_freq

        # 1. 快速几何剔除 (AABB Test)
        # 如果完全在外部
        if (np.any(node.bbox_max < roi_min) or np.any(node.bbox_min > roi_max)):
            return None, empty_freq

        # 检查是否完全在内部
        is_fully_inside = (np.all(node.bbox_min >= roi_min) and np.all(node.bbox_max <= roi_max))

        # =================Case 1: 叶子节点处理 =================
        if node.is_leaf:
            # 拿到原始索引
            raw_indices = np.array(node.point_indices, dtype=np.int32)
            if len(raw_indices) == 0:
                return None, empty_freq
            
            final_indices = raw_indices
            
            # 如果不是完全在内部，才需要逐点判断
            if not is_fully_inside:
                pts = self.points_coords[raw_indices]
                # 稍微放宽一点 epsilon 防止浮点误差
                eps = 1e-5
                in_box_mask = np.all(
                    (pts >= roi_min - eps) & 
                    (pts <= roi_max + eps), axis=1
                )
                final_indices = raw_indices[in_box_mask]
            
            if len(final_indices) == 0:
                return None, empty_freq
            
            # 更新叶子节点属性
            node.point_indices = final_indices
            node.num_points = len(final_indices)
            
            # 计算频率数组 (使用 Numba 加速)
            freq_arr = np.zeros(self.max_shot_id + 1, dtype=np.int32)
            _numba_fill_freq(final_indices, self.obs_flat, self.obs_ptr, freq_arr)
            
            # 计算有效图片数
            node.img_count = _numba_count_valid(freq_arr, self.MIN_POINTS_PER_IMG)
            
            # 【修复代码在此处】：强制裁剪叶子节点的包围盒到 ROI 范围内
            # 即使点已经在范围内，包围盒也必须更新，否则后续 Split 拿到的还是老的大框
            node.bbox_min = np.maximum(node.bbox_min, roi_min)
            node.bbox_max = np.minimum(node.bbox_max, roi_max)
            
            return node, freq_arr

        # ================= Case 2: 内部节点处理 =================
        # 裁剪当前节点的包围盒 (逻辑裁剪，辅助后续递归)
        # 这一步你原本写了，所以内部节点如果在这里停止，框是对的
        node.bbox_min = np.maximum(node.bbox_min, roi_min)
        node.bbox_max = np.minimum(node.bbox_max, roi_max)
        
        # 递归调用
        left_node, left_freq = self._recursive_filter_update_fast(node.left, roi_min, roi_max)
        right_node, right_freq = self._recursive_filter_update_fast(node.right, roi_min, roi_max)
        
        node.left = left_node
        node.right = right_node
        
        # 如果左右都没了
        if node.left is None and node.right is None:
            return None, empty_freq
            
        # 合并频率数组
        if HAS_NUMBA:
            current_freq = _numba_add_arrays(left_freq, right_freq)
        else:
            current_freq = left_freq + right_freq
            
        # 更新当前节点统计
        node.img_count = _numba_count_valid(current_freq, self.MIN_POINTS_PER_IMG)
        
        # 更新点数量
        l_num = node.left.num_points if node.left else 0
        r_num = node.right.num_points if node.right else 0
        node.num_points = l_num + r_num
        
        return node, current_freq

    def get_blocks_top_down(self, max_img_limit):
        """
        获取分块信息。
        Returns:
            blocks: 包含包围盒、统计信息的字典列表 (用于生成 txt/json)
            nodes:  对应的 BinaryNode 对象列表 (用于后续提取 PointID)
        """
        blocks = []
        nodes = []
        
        if self.root is None: 
            return blocks, nodes
            
        queue = [self.root]
        while queue:
            node = queue.pop(0)
            
            # 判定是否停止细分 (达到图片数限制 或 是叶子节点)
            if (node.img_count <= max_img_limit) or node.is_leaf:
                blocks.append({
                    "aabb_min": node.bbox_min.tolist(),
                    "aabb_max": node.bbox_max.tolist(),
                    "images_count": int(node.img_count),
                    "point_count": int(node.num_points)
                })
                nodes.append(node) 
                continue
            
            # 继续递归
            if node.left: queue.append(node.left)
            if node.right: queue.append(node.right)
            
        return blocks, nodes

    def get_tile_data(self, node, point_data_map):
        """
        获取节点内数据的核心方法
        :param node: BinaryNode 节点对象
        :param point_data_map: point.npy 加载后的数据 (包含 'pid' 列)
        :return: (image_names_list, point_ids_list)
        """
        # 1. 收集该节点下所有叶子节点的 indices
        all_indices = []
        stack = [node]
        while stack:
            curr = stack.pop()
            if curr.is_leaf:
                if len(curr.point_indices) > 0:
                    all_indices.append(curr.point_indices)
            else:
                if curr.left: stack.append(curr.left)
                if curr.right: stack.append(curr.right)
        
        if not all_indices:
            return [], []

        # 2. 合并整数索引
        concat_indices = np.concatenate(all_indices)
        
        # 3. 获取 Point IDs (直接从 numpy 数组映射，无需遍历)
        # 假设 point_data_map 是 np.load(path) 得到的结构化数组
        if point_data_map is not None:
            # 获取对应的 Point ID 字符串列表
            point_ids = point_data_map['pid'][concat_indices].tolist()
        else:
            point_ids = []

        # 4. 获取 Image IDs (利用 CSR 快速统计)
        freq_arr = np.zeros(self.max_shot_id + 1, dtype=np.int32)
        # 调用之前的 numba 函数
        _numba_fill_freq(concat_indices, self.obs_flat, self.obs_ptr, freq_arr)
        
        # 阈值过滤 (必须 > MIN_POINTS_PER_IMG)
        valid_shot_idxs = np.where(freq_arr > self.MIN_POINTS_PER_IMG)[0]
        
        image_names = []
        for sid in valid_shot_idxs:
            if 0 <= sid < len(self.shot_names):
                image_names.append(self.shot_names[sid])
                
        return image_names, point_ids
# ================== 5. 辅助工具 (GeoConverter 修复版) ==================

def parse_kml_coordinates(file_path: str):
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
        ns = {'kml': 'http://www.opengis.net/kml/2.2'}
        coords = root.find('.//kml:coordinates', ns)
        if coords is None: coords = root.find('.//coordinates')
        if coords is None or not coords.text: return []
        
        result = []
        for line in coords.text.strip().split():
            parts = line.split(',')
            if len(parts) >= 2:
                result.append((float(parts[0]), float(parts[1]), float(parts[2]) if len(parts)>2 else 0.0))
        return result
    except Exception: return []

class GeoConverter:
    """坐标转换工具"""
    def __init__(self, ref_file_path):
        self._init_success = False
        self.ref_e = 0.0
        self.ref_n = 0.0
        self.ref_h = 0.0
        
        try:
            with open(ref_file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            utm_found = False
            origin_found = False
            
            for line in lines:
                line = line.strip()
                if not line or line.startswith('#'): continue
                    
                # 1. 尝试解析 CRS (如 WGS84 UTM 50N)
                if not utm_found:
                    utm_match = re.search(r'WGS84\s+UTM\s+(\d+)([NS])', line, re.IGNORECASE)
                    if utm_match:
                        self.zone = int(utm_match.group(1))
                        self.hemisphere = utm_match.group(2).upper()
                        utm_found = True
                        continue 
                
                # 2. 尝试解析原点坐标
                if not origin_found:
                    parts = line.split()
                    try:
                        # 尝试将第一项转为 float，成功则认为是坐标行
                        v1 = float(parts[0])
                        if len(parts) >= 2:
                            self.ref_e = float(parts[0])
                            self.ref_n = float(parts[1])
                            self.ref_h = float(parts[2]) if len(parts) > 2 else 0.0
                            origin_found = True
                    except ValueError:
                        pass

            if utm_found and origin_found:
                epsg = 32600 + self.zone if self.hemisphere == 'N' else 32700 + self.zone
                self.utm_crs = pyproj.CRS(f"EPSG:{epsg}")
                self.wgs84_crs = pyproj.CRS("EPSG:4326")
                self.transformer_to_utm = pyproj.Transformer.from_crs(self.wgs84_crs, self.utm_crs, always_xy=True)
                self.transformer_to_latlon = pyproj.Transformer.from_crs(self.utm_crs, self.wgs84_crs, always_xy=True)
                self._init_success = True
            else:
                print(f"[Geo] Warning: Geo file incomplete. UTM:{utm_found}, Origin:{origin_found}")
                
        except Exception as e:
            print(f"[Geo] Init error: {e}")

    def latlon_to_enu(self, lat, lon, h):
        if not self._init_success: return 0.0, 0.0, 0.0
        utm_e, utm_n, _ = self.transformer_to_utm.transform(lon, lat, h)
        return utm_e - self.ref_e, utm_n - self.ref_n, h - self.ref_h

# [修改] 替换 GeoConverter 类中的 process_blocks_batch
    def process_blocks_batch(self, blocks, project_dir, tree_manager=None, original_nodes=None, point_data=None, is_export=False):
        if not blocks: return {}, 0.0
        t_start = time.time()
        
        # 1. 坐标转换逻辑 (保持不变)
        min_enus = np.array([b['aabb_min'] for b in blocks])
        max_enus = np.array([b['aabb_max'] for b in blocks])
        ref_arr = np.array([self.ref_e, self.ref_n, self.ref_h])
        
        min_utms = min_enus + ref_arr
        max_utms = max_enus + ref_arr
        
        min_lons, min_lats, min_alts = self.transformer_to_latlon.transform(min_utms[:,0], min_utms[:,1], min_utms[:,2])
        max_lons, max_lats, max_alts = self.transformer_to_latlon.transform(max_utms[:,0], max_utms[:,1], max_utms[:,2])
        
        result_dict = {}

        if is_export:
            save_dir = os.path.join(project_dir, 'opensfm/undistorted/openmvs_tiles')
            if os.path.exists(save_dir): shutil.rmtree(save_dir)
            os.makedirs(save_dir, exist_ok=True)
            
            print(f"[Tile] Extracting PointIDs and ImageIDs for {len(blocks)} tiles...")
            
            #2. 预计算每个 Tile 的数据 (多线程写入前先在主线程提取，避免 Pickling 问题)
            tasks_data = []
            if tree_manager and original_nodes:
                for idx in range(len(blocks)):
                    imgs, pids = tree_manager.get_tile_data(original_nodes[idx], point_data)
                    tasks_data.append({"imgs": imgs, "pids": pids})
            
            # 3. 并行写入磁盘
            def write_task(idx):
                tile_dir = os.path.join(save_dir, f'Tile_{idx}')
                os.makedirs(tile_dir, exist_ok=True)
                
                # (A) 写包围盒
                path_bbox = os.path.join(tile_dir, f'Tile_{idx}_bbox.txt')
                with open(path_bbox, "w") as f:
                    f.write(f"{min_enus[idx][0]:.4f} {min_enus[idx][1]:.4f} {min_enus[idx][2]:.4f} "
                            f"{max_enus[idx][0]:.4f} {max_enus[idx][1]:.4f} {max_enus[idx][2]:.4f}")
                
                # (B) 写 tile_info.pkl
                if idx < len(tasks_data):
                    data = tasks_data[idx]
                    info = {
                        "image_ids": data["imgs"], # List[str]
                        "point_ids": data["pids"]  # List[str]
                    }
                    path_pkl = os.path.join(tile_dir, "tile_info.pkl")
                    with open(path_pkl, "wb") as f:
                        pickle.dump(info, f, protocol=pickle.HIGHEST_PROTOCOL)

            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                list(ex.map(write_task, range(len(blocks))))
            
        for i in range(len(blocks)):
            result_dict[f"minGps-tile_{i}"] = [float(min_lons[i]), float(min_lats[i]), float(min_alts[i])]
            result_dict[f"maxGps-tile_{i}"] = [float(max_lons[i]), float(max_lats[i]), float(max_alts[i])]
            
        return result_dict, time.time() - t_start

def kml_to_enu_list(kml_coords, geo_converter):
    enu_list = []
    for lon, lat, alt in kml_coords:
        e, n, u = geo_converter.latlon_to_enu(lat, lon, alt)
        enu_list.append((e, n))
    return enu_list

def filter_blocks_by_kml(blocks, nodes, kml_polygon):
    valid_blocks = []
    valid_nodes = []
    
    # 确保长度一致
    if len(blocks) != len(nodes):
        print("[Error] Blocks and Nodes length mismatch during KML filter!")
        return blocks, nodes

    for i, blk in enumerate(blocks):
        min_x, min_y = blk['aabb_min'][0], blk['aabb_min'][1]
        max_x, max_y = blk['aabb_max'][0], blk['aabb_max'][1]
        
        # 构建 Block 的底面矩形
        rect = Polygon([(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)])
        
        # 判断相交
        if rect.intersects(kml_polygon):
            valid_blocks.append(blk)
            valid_nodes.append(nodes[i])
            
    return valid_blocks, valid_nodes

# ================== 6. 主流程 ==================
class PointCloudProcessor:
    def __init__(self):
        pass

    def _visualize(self, points_path, blocks, roi_dict, kml_pts):
            if not HAS_OPEN3D: return
            print("[Vis] Visualizing results with Index Labels...")
            
            try:
                # 1. 初始化 Application (显示文字标签必须步骤)
                # 注意：Open3D 版本需要在 0.13 以上
                import open3d.visualization.gui as gui
                app = gui.Application.instance
                app.initialize()
                
                # 2. 创建可视化窗口
                vis = o3d.visualization.O3DVisualizer(f"Result: {len(blocks)} blocks", 1280, 720)
                vis.show_settings = True # 如果不想看右侧菜单，设为 False
                
                # --- 添加 Blocks 和 序号标签 ---
                for i, b in enumerate(blocks):
                    min_bound = np.array(b['aabb_min'])
                    max_bound = np.array(b['aabb_max'])
                    
                    # 1. 创建包围盒
                    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
                    bbox.color = np.random.rand(3)
                    
                    # 2. 添加包围盒到场景 (需要唯一名称)
                    vis.add_geometry(f"Box_{i}", bbox)
                    
                    # 3. 添加文字标签 (直接使用序号 i)
                    top_center = np.array([
                        (min_bound[0] + max_bound[0]) / 2,
                        (min_bound[1] + max_bound[1]) / 2,
                        max_bound[2]
                    ])
                    vis.add_3d_label(top_center, str(i)) 

                if roi_dict:
                    roi_min = np.array(roi_dict['min'])
                    roi_max = np.array(roi_dict['max'])
                    roi_bbox = o3d.geometry.AxisAlignedBoundingBox(roi_min, roi_max)
                    roi_bbox.color = (0, 1, 0) # 绿色
                    
                    vis.add_geometry("ROI", roi_bbox)

                # --- 添加点云 (可选) ---
                if os.path.exists(points_path):
                    points_data = np.load(points_path)
                    # 降采样，防止太卡
                    indices = np.random.choice(len(points_data), min(len(points_data), 50000), replace=False)
                    vis_pts = points_data['coords'][indices]
                    
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(vis_pts)
                    pcd.colors = o3d.utility.Vector3dVector(np.full((len(vis_pts), 3), [0.8, 0.8, 0.8]))
                    
                    vis.add_geometry("PointCloud", pcd)

                # 3. 运行窗口
                app.add_window(vis)
                app.run()
                
            except ImportError:
                print("[Vis] Error: Your Open3D version is too old to support text labels. Please upgrade using 'pip install open3d --upgrade'")
            except Exception as e:
                print(f"[Vis] Error: {e}")

    def run(self, project_dir: str, memory_peak: int = 32, is_split: int = 1, is_export: bool = False, visualize: bool = False):
        try:
            print(f"------ Start Processing: {project_dir} ------")
            paths = {
                "bbox": os.path.join(project_dir, 'opensfm/undistorted/ROI.json'),
                "kml": os.path.join(project_dir, 'opensfm/undistorted/ROI.kml'),
                "ref": os.path.join(project_dir, 'odm_georeferencing/odm_georeferencing_model_geo.txt'),
                "voxel_idx": os.path.join(project_dir, 'opensfm/visualization_dir/voxel_info.pkl'), 
                "npy": os.path.join(project_dir, 'opensfm/visualization_dir/point.npy')
            }

            required_keys = ["bbox", "kml", "ref", "voxel_idx", "npy"]
            missing_files = []
            for key in required_keys:
                if not os.path.exists(paths[key]):
                    missing_files.append(f"{key} ({os.path.basename(paths[key])})")
            
            if missing_files:
                error_msg = f"Missing key files: {', '.join(missing_files)}"
                print(f"[Error] {error_msg}")
                return {"status": "error", "message": error_msg}

            converter = GeoConverter(paths["ref"])
            if not converter._init_success:
                return {"status": "error", "message": "Geo init failed"}

            # 解析 ROI
            with open(paths["bbox"], 'r') as f: gps_roi = json_lib.load(f)
            p1 = [float(x) for x in gps_roi['minGps']]
            p2 = [float(x) for x in gps_roi['maxGps']]
            e1, n1, u1 = converter.latlon_to_enu(p1[1], p1[0], p1[2])
            e2, n2, u2 = converter.latlon_to_enu(p2[1], p2[0], p2[2])
            
            roi_min = np.array([min(e1,e2), min(n1,n2), min(u1,u2)])
            roi_max = np.array([max(e1,e2), max(n1,n2), max(u1,u2)])

            # 加载树并根据 ROI 刷新
            tm = AdaptiveTreeManager(paths["voxel_idx"])
            tm.filter_by_roi_and_update(roi_min, roi_max)
            
            compute_max_img = round(memory_peak * 1024 / 100)
            print(f"[Process] Target Images per Block: {compute_max_img}")
            blocks = []
            block_nodes = []     
            t_process_start = time.time()
            if is_split == 1:
                blocks, block_nodes = tm.get_blocks_top_down(compute_max_img)
            else:
                if tm.root and tm.root.num_points > 0:
                    blocks = [{
                        "aabb_min": tm.root.bbox_min.tolist(),
                        "aabb_max": tm.root.bbox_max.tolist(),
                        "images_count": int(tm.root.img_count),
                        "point_count": int(tm.root.num_points)
                    }]
                    block_nodes = [tm.root]
                else:
                    blocks = []
                    block_nodes = []

            # KML 过滤
            kml_poly_pts = []
            if os.path.exists(paths["kml"]):
                kml_coords = parse_kml_coordinates(paths["kml"])
                if kml_coords:
                    kml_poly_pts = kml_to_enu_list(kml_coords, converter)
                    blocks, block_nodes = filter_blocks_by_kml(blocks, block_nodes, Polygon(kml_poly_pts))

            # 输出结果
            point_data = np.load(paths["npy"])
            gps_res, _ = converter.process_blocks_batch(
                blocks, project_dir, 
                tree_manager=tm, 
                original_nodes=block_nodes,
                point_data=point_data,
                is_export=is_export
            )
            
            if is_export:
                tiles_output_dir = os.path.join(project_dir, 'opensfm/undistorted/openmvs_tiles')
                output_kml_path = os.path.join(tiles_output_dir, "roi.txt")
                with open(output_kml_path, 'w', encoding='utf-8') as f:
                    for point in kml_poly_pts:
                        x, y = point[0], point[1]
                        f.write(f"{x:.6f} {y:.6f}\n")
                print(f"[Output] ROI KML saved to: {output_kml_path}")
            
            for i, item in enumerate(blocks):
                if item['images_count'] >3:
                    #print(f"  > Block {i}: {item['images_count']} images, {item['point_count']} points")
                    pass
                else:
                    print(f"[Error] Block {i} has insufficient images: {item['images_count']}")
                    return {"status": "error", "message": "Insufficient images in some blocks."}

            t_process_end = time.time()
            print(f"[Process] Tiles generated: {len(blocks)}",f"Splitting time: {t_process_end - t_process_start:.4f}s")
            if visualize:
                self._visualize(paths["npy"], blocks, {"min":roi_min, "max":roi_max}, kml_poly_pts)

            return {"status": "success", "n_tile": len(blocks), **gps_res}

        except Exception as e:
            return {"status": "error", "message": str(e)}
        
if __name__ == "__main__":
    processor = PointCloudProcessor()
    # 示例调用
    try:
        result = processor.run("D:\\WorkProject\\3DGSTiles\\520", memory_peak=95, is_split=1, is_export=True, visualize=True)\
        
        # 打印详细结果
        print("\n" + "="*30)
        print(">>> 运行结果报告:")
        print(f"Status: {result.get('status')}")
        if result.get('status') == 'error':
            print(f"Error Message: {result.get('message')}")
        else:
            print(f"Tiles generated: {result.get('n_tile', 0)}")
        print("="*30 + "\n")
    except Exception as e:
        print(f"[Fatal Error] {e}")
    #processor.run("D:\\WorkProject\\3DGSTiles\\305-G9", memory_peak=60, is_split=1, visualize=True)