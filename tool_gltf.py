import base64
from multiprocessing import Pool, cpu_count, Manager
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from pygltflib import GLTF2, Scene, Node, Mesh, Primitive, Buffer, BufferView, Accessor
import plyfile
from collections import defaultdict

class TileNode:
    def __init__(self, tile_id):
        self.tile_id = tile_id  # 瓦片 ID
        self.lod=0
        self.children_ids=list()
        self.bounds = []
        self.children = list()

def read_file_as_bytes(file_path):
    try:
        # Open the file in binary read mode
        with open(file_path, 'rb') as file:
            # Read entire content as bytes object
            file_bytes = file.read()
            return file_bytes
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found")
    except Exception as e:
        print(f"Error reading file: {e}")
    return None

def read_ply_vertex_positions(ply_file_path):

    ply_data = plyfile.PlyData.read(ply_file_path)
    points = ply_data["vertex"]
    
    print(f"Read {points.count} points from {ply_file_path}.")
    
    return points.count

def compute_ply_bounding_box(ply_file_path: str) -> List[float]:
    # 读取PLY文件并获取顶点数据
    ply_data = plyfile.PlyData.read(ply_file_path)
    points = ply_data["vertex"]
    
    # 提取x, y, z坐标并组合成二维数组
    positions = np.column_stack(
        (
            points["x"],
            points["y"],
            points["z"],
        )
    )
    
    # 计算包围盒参数
    min_coords = np.min(positions, axis=0)
    max_coords = np.max(positions, axis=0)
    center = (min_coords + max_coords) / 2
    half_size = (max_coords - min_coords) / 2
    
    # 按照指定格式返回包围盒信息
    return [
        center[0], center[1], center[2],
        half_size[0], 0, 0,
        0, half_size[1], 0,
        0, 0, half_size[2]
    ]

def extract_lod_and_ids(file_path):
    # 转换为Path对象便于路径操作
    path = Path(file_path)
    
    lod_dir = next(dir for dir in path.parents if "LOD-" in dir.name)
    lod_number = int(lod_dir.name.split("-")[-1])
    
    # 提取文件名中的ID信息（例如"257-127-128.ply"）
    file_name = path.stem  # 移除扩展名，得到"257-127-128"
    id_parts = list(map(int, file_name.split("-")))
    
    # 解析自身ID和子节点ID
    self_id = id_parts[0]
    child_ids = id_parts[1:] if len(id_parts) > 1 else []
    
    return {
        "lod": lod_number,
        "self_id": self_id,
        "child_ids": child_ids
    }

def spz_to_gltf_with_gaussian_extension(input_spz_path: str,input_ply_path: str, output_path: str):

    # 创建 GLTF 对象
    gltf = GLTF2()
    gltf.extensionsUsed = ["KHR_gaussian_splatting",
                           "KHR_gaussian_splatting_compression_spz_2",
                           "KHR_materials_unlit"]
    gltf.extensionsRequired=["KHR_gaussian_splatting",
                             "KHR_gaussian_splatting_compression_spz_2"]

    # 创建 Buffer
    buffer = Buffer()
    gltf.buffers.append(buffer)


    # 创建 BufferView 和 Accessor
    def create_buffer_view(data: bytes) -> BufferView:
        return BufferView(buffer=0,byteLength=len(data))

    def create_accessor(component_type: int, count: int, type: str, normalized:bool, max: List[float] = None, min: List[float] = None) -> Accessor:
        if normalized==True:
            return Accessor(componentType=component_type, count=count, type=type, max=max, min=min,normalized=True)
        else:
            return Accessor(componentType=component_type, count=count, type=type, max=max, min=min)

    bytes_data = read_file_as_bytes(input_spz_path)
    buffer_views = [create_buffer_view(bytes_data)]
    
    num_point=read_ply_vertex_positions(input_ply_path)
    accessors = [
        create_accessor(5126, num_point, "VEC3", False ,[1, 1, 1], [-1, -1, -1]),
        create_accessor(5121, num_point, "VEC4",True),
        create_accessor(5126, num_point, "VEC3",False),
        create_accessor(5126, num_point, "VEC4",False),
    ]
    gltf.bufferViews.extend(buffer_views)
    gltf.accessors.extend(accessors)

    material = {
        "extensions": {
            "KHR_materials_unlit": {}
        }
    }
    gltf.materials = [material]

    # 创建 Mesh 和 Primitive
    primitive = Primitive(
        attributes={
            # "KHR_gaussian_splatting:SH_DEGREE_3_COEF_6": 18,
            # "KHR_gaussian_splatting:SH_DEGREE_3_COEF_5": 17,
            # "KHR_gaussian_splatting:SH_DEGREE_3_COEF_4": 16,
            # "KHR_gaussian_splatting:SH_DEGREE_3_COEF_2": 14,
            # "KHR_gaussian_splatting:SH_DEGREE_3_COEF_1": 13,
            "KHR_gaussian_splatting:SCALE": 2,
            # "KHR_gaussian_splatting:SH_DEGREE_2_COEF_1": 8,
            # "KHR_gaussian_splatting:SH_DEGREE_2_COEF_2": 9,
            "POSITION": 0,
            # "KHR_gaussian_splatting:SH_DEGREE_2_COEF_3": 10,
            # "KHR_gaussian_splatting:SH_DEGREE_3_COEF_3": 15,
            "KHR_gaussian_splatting:ROTATION": 3,
            "COLOR_0": 1,
            # "KHR_gaussian_splatting:SH_DEGREE_1_COEF_0": 4,
            # "KHR_gaussian_splatting:SH_DEGREE_1_COEF_1": 5,
            # "KHR_gaussian_splatting:SH_DEGREE_2_COEF_4": 11,
            # "KHR_gaussian_splatting:SH_DEGREE_1_COEF_2": 6,
            # "KHR_gaussian_splatting:SH_DEGREE_2_COEF_0": 7,
            # "KHR_gaussian_splatting:SH_DEGREE_3_COEF_0": 12
        },
        material=0,
        mode=0,
        extensions={
            "KHR_gaussian_splatting": {
                "extensions": {
                    "KHR_gaussian_splatting_compression_spz_2": {
                        "bufferView": 0
                    }
                }
            }
        }
    )
    mesh = Mesh(primitives=[primitive])
    gltf.meshes.append(mesh)

    # 创建 Node 和 Scene
    node = Node(mesh=0)
    #Y-UP->Z-UP
    node.matrix=[1.0,0.0,0.0,0.0,
                0.0,0.0,-1.0,0.0,
                0.0,1.0,0.0,0.0,
                0.0,0.0,0.0,1.0]
    gltf.nodes.append(node)
    scene = Scene(nodes=[0])
    gltf.scenes.append(scene)
    gltf.scene = 0

    # 将二进制数据写入 Buffer
    
    gltf.buffers[0].uri = "data:application/octet-stream;base64," + base64.b64encode(bytes_data).decode("utf-8")
    
    gltf.save(output_path)

def convert_to_gltf(input_spz_path: str, input_ply_path:str , output_file: str, shared_tile_node_dict ,progress_queue) -> None:
  
    res=extract_lod_and_ids(input_ply_path)
    tile_node = TileNode(res['self_id'])
    tile_node.bounds=compute_ply_bounding_box(input_ply_path)
    tile_node.lod=res['lod']
    tile_node.children_ids=res['child_ids']

    shared_tile_node_dict[tile_node.tile_id] = tile_node

    spz_to_gltf_with_gaussian_extension(input_spz_path, input_ply_path, output_file)

    # 通知主进程任务完成
    progress_queue.put(None)  # 使用 None 作为任务完成的信号

def main_convert_to_gltf(tile_node_dict: Dict[int, TileNode],ply_dir: str, spz_dir:str , output_dir: str):

    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    manager = Manager()
    shared_tile_node_dict = manager.dict()

    ply_sub_dirs = [dir for dir in os.listdir(ply_dir)]
    
    for sub_dir in ply_sub_dirs:
        ply_sub_dir = os.path.join(ply_dir, sub_dir)
        spz_sub_dir = os.path.join(spz_dir, sub_dir)
        output_sub_dir = os.path.join(output_dir, sub_dir)
        
        if not os.path.exists(output_sub_dir):
            os.makedirs(output_sub_dir)

        # 读取所有 spz 文件
        spz_files = [f for f in os.listdir(spz_sub_dir) if f.endswith('.spz')]  
        file_num = len(spz_files)

        # 初始化进度队列
        manager = Manager()
        progress_queue = manager.Queue()

        # 初始化进度条
        pbar = tqdm(total=file_num, desc="Convert gltf", position=0)
        pbar.mininterval = 0.01

        # 使用多进程并行处理切块
        with Pool(processes=cpu_count()) as pool:
            tasks = []
            for spz_file in spz_files:
                input_spz_path = os.path.join(spz_sub_dir, spz_file)

                ply_file = spz_file.replace('.spz', '.ply')
                input_ply_path = os.path.join(ply_sub_dir, ply_file)

                gltf_file = spz_file.replace('.spz', '.glb')
                output_file_path = os.path.join(output_sub_dir, gltf_file)
                
                tasks.append(pool.apply_async(convert_to_gltf, (input_spz_path, input_ply_path, output_file_path, shared_tile_node_dict, progress_queue)))

            # 等待所有任务完成
            completed_tasks = 0
            while completed_tasks < file_num:
                progress_update = progress_queue.get()  # 等待子进程通知进度

                if progress_update is None:
                    completed_tasks += 1  # 任务完成信号
                    
                pbar.update(1)  # 更新进度条

            # 等待所有任务完成
            for task in tasks:
                task.get()

        # 关闭进度条
        pbar.close()

    for tile_id, tile_node in shared_tile_node_dict.items():
        tile_node_dict[tile_id]=tile_node

# if __name__ == "__main__":
#     ply_dir = os.path.abspath('D:\\WorkProject\\splat-3dtiles-master\\3dgsModel\\ZhouDaFu\\split')
#     spz_dir = os.path.abspath('D:\\WorkProject\\splat-3dtiles-master\\3dgsModel\\ZhouDaFu\\spz')
#     output_dir = os.path.abspath('D:\\WorkProject\\splat-3dtiles-master\\3dgsModel\\ZhouDaFu\\glb')
#     tile_node_dict: Dict[int, TileNode] = {}
#     main_convert_to_gltf(tile_node_dict,ply_dir,spz_dir, output_dir)
#     print("所有 ply 文件的并行压缩完成！")
