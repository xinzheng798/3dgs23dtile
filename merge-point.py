import json
import os
import sys

def parse_box(box):
    """解析包围盒数据，返回最小和最大坐标"""
    # box格式: [x, y, z, x_half, 0, 0, 0, y_half, 0, 0, 0, z_half]
    x, y, z = box[0], box[1], box[2]
    x_half = box[3]
    y_half = box[7]
    z_half = box[11]
    
    # 计算最小和最大坐标
    min_x = x - x_half
    max_x = x + x_half
    min_y = y - y_half
    max_y = y + y_half
    min_z = z - z_half
    max_z = z + z_half
    
    return (min_x, max_x, min_y, max_y, min_z, max_z)

def merge_boxes(boxes):
    """合并多个包围盒，返回合并后的包围盒数据"""
    if not boxes:
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    
    # 计算所有包围盒的全局最小和最大值
    min_x = min(box[0] for box in boxes)
    max_x = max(box[1] for box in boxes)
    min_y = min(box[2] for box in boxes)
    max_y = max(box[3] for box in boxes)
    min_z = min(box[4] for box in boxes)
    max_z = max(box[5] for box in boxes)
    
    # 计算新的中心点和半边长
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2
    center_z = (min_z + max_z) / 2
    
    half_x = (max_x - min_x) / 2
    half_y = (max_y - min_y) / 2
    half_z = (max_z - min_z) / 2
    
    # 返回合并后的box格式
    return [
        center_x, center_y, center_z,
        half_x, 0, 0,
        0, half_y, 0,
        0, 0, half_z
    ]

def create_transform_removed_file(original_file_path):
    """
    创建移除了transform矩阵的新JSON文件
    :param original_file_path: 原始JSON文件路径
    :return: 新文件的绝对路径（失败返回None）
    """
    # 修复函数返回值：统一返回单个绝对路径（避免元组/单值混淆）
    try:
        # 获取原始文件的目录路径（转为绝对路径）
        original_dir = os.path.dirname(os.path.abspath(original_file_path))
        
        # 新文件固定命名为 tilesetnew.json，保存在原始文件同目录下
        new_file_name = "tilesetnew.json"
        # 生成新文件的绝对路径
        new_file_abs_path = os.path.join(original_dir, new_file_name)
        
        # 读取原始文件（确保使用绝对路径读取）
        with open(os.path.abspath(original_file_path), 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 移除root中的transform字段
        if 'root' in data and 'transform' in data['root']:
            del data['root']['transform']
            print(f"已移除文件 {original_file_path} 的transform矩阵")
        
        # 保存新文件（使用绝对路径保存）
        with open(new_file_abs_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        return new_file_abs_path
    
    except Exception as e:
        print(f"创建移除transform的文件时出错 ({original_file_path}): {str(e)}")
        return None

def merge_json_files(json_file_paths, output_file="tileset.json"):
    """
    合并指定的多个JSON文件（自动计算相对路径）
    :param json_file_paths: 要合并的JSON文件路径列表
    :param output_file: 输出文件路径
    """
    if not json_file_paths:
        print("错误：未提供任何要合并的JSON文件路径")
        return
    
    # 存储所有子项和包围盒
    children = []
    boxes = []
    max_geometric_error = 100
    transform_matrix = None  # 存储第一个文件的transform矩阵
    
    # 获取合并后输出文件的绝对路径（关键：用于计算相对路径）
    output_abs_path = os.path.abspath(output_file)
    output_dir = os.path.dirname(output_abs_path)  # 输出文件所在目录
    
    # 处理每个JSON文件
    for idx, json_file in enumerate(json_file_paths):
        # 检查文件是否存在
        if not os.path.exists(json_file):
            print(f"警告：文件 {json_file} 不存在，跳过处理")
            continue
            
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 提取第一个文件的transform矩阵（仅提取，不修改原文件）
            if idx == 0 and 'root' in data and 'transform' in data['root']:
                transform_matrix = data['root']['transform']
                print(f"已获取第一个文件 {json_file} 的transform矩阵")
            
            # 提取包围盒信息
            if 'root' in data and 'boundingVolume' in data['root'] and 'box' in data['root']['boundingVolume']:
                box = data['root']['boundingVolume']['box']
                parsed_box = parse_box(box)
                boxes.append(parsed_box)
            
            # 提取geometricError并更新最大值
            current_error = data.get('geometricError', 100)
            if current_error > max_geometric_error:
                max_geometric_error = current_error
            
            # 为当前文件创建移除transform的新版本
            new_file_abs_path = create_transform_removed_file(json_file)
            if new_file_abs_path is None:
                # 创建失败则使用原文件
                print(f"警告：无法创建移除transform的文件，将引用原始文件 {json_file}")
                new_file_abs_path = os.path.abspath(json_file)
            
            # 核心：计算合并文件到新文件的相对路径
            # 1. 计算相对路径（Windows格式，带反斜杠）
            rel_path = os.path.relpath(new_file_abs_path, output_dir)
            # 2. 替换为URI标准的正斜杠
            rel_path_uri = rel_path.replace("\\", "/")
            
            print(f"计算相对路径：{output_abs_path} -> {new_file_abs_path} = {rel_path_uri}")
            
            # 创建子项 - 引用移除transform后的新文件（使用相对路径）
            child = {
                "geometricError": current_error,
                "boundingVolume": data['root']['boundingVolume'],
                "refine": data.get('refine', 'REPLACE'),
                "content": {
                    "uri": rel_path_uri  # 写入相对路径
                }
            }
            children.append(child)
            
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {str(e)}")
    
    if not children:
        print("错误：没有成功处理任何JSON文件")
        return
    
    # 合并包围盒
    merged_box = merge_boxes(boxes)
    
    # 如果没有获取到transform矩阵，使用默认值
    if transform_matrix is None:
        print("警告：第一个文件中未找到transform矩阵，使用默认值")
        transform_matrix = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
    
    # 创建合并后的JSON结构（移除冗余的外层refine字段）
    merged_data = {
        "geometricError": max_geometric_error,
        "asset": {
            "version": "1.1",  # 统一为1.1版本，兼容3D Tiles标准
            "generatetool": "iking-tools"
        },
        "root": {
            "geometricError": max_geometric_error,
            "transform": transform_matrix,
            "boundingVolume": {
                "box": merged_box
            },
            "refine": "REPLACE",
            "children": children
        }
        # 移除外层冗余的refine字段，避免解析错误
    }
    
    # 保存合并后的JSON文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n合并完成！")
    print(f"- 成功处理 {len(children)} 个文件")
    print(f"- 移除transform的文件已保存至各自原始文件目录")
    print(f"- 合并结果保存至: {output_file}")

if __name__ == "__main__":
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("用法: python 脚本名.py <json文件1> [json文件2] [json文件3] ... [-o 输出文件名]")
        print("示例: python merge_tileset.py file1.json file2.json -o merged.json")
        sys.exit(1)
    
    # 解析命令行参数
    json_file_paths = []
    output_file = "tileset.json"
    
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "-o" and i + 1 < len(sys.argv):
            output_file = sys.argv[i + 1]
            i += 2
        else:
            json_file_paths.append(sys.argv[i])
            i += 1
    
    # 执行合并
    merge_json_files(json_file_paths, output_file)