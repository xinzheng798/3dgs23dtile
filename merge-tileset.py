import json
import os
import glob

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

def merge_json_files(folder_path, output_file="tileset.json"):
    """合并文件夹中的所有JSON文件"""
    json_files = glob.glob(
        os.path.join(folder_path, "**", "tileset.json"),
        recursive=True
    )
    
    if not json_files:
        print("没有找到JSON文件")
        return
    
    # 存储所有子项和包围盒
    children = []
    boxes = []
    max_geometric_error = 100
    
    # 处理每个JSON文件
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 提取包围盒信息
            if 'root' in data and 'boundingVolume' in data['root'] and 'box' in data['root']['boundingVolume']:
                box = data['root']['boundingVolume']['box']
                parsed_box = parse_box(box)
                boxes.append(parsed_box)
            
            # 提取geometricError并更新最大值
            if 'geometricError' in data:
                current_error = data['geometricError']
                if current_error > max_geometric_error:
                    max_geometric_error = current_error
            
            # 创建子项
            rel_path = os.path.relpath(json_file, folder_path)
            child = {
                "geometricError": data.get('geometricError', max_geometric_error),
                "boundingVolume": data['root']['boundingVolume'],
                "refine": data.get('refine', 'REPLACE'),
                "content": {
                    "uri": "LOD-0/"+rel_path
                }
            }
            children.append(child)
            
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {str(e)}")
    
    # 合并包围盒
    merged_box = merge_boxes(boxes)
    
    # 创建合并后的JSON结构
    merged_data = {
        "geometricError": max_geometric_error,
        "asset": {
            "version": "1.1",
            "generatetool": "iking-tools"
        },
        "root": {
            "geometricError": max_geometric_error,
            "transform":  [
            -0.8689431670902953,
            -0.49491188343692777,
            0.0,
            0.0,
            0.24072931082139618,
            -0.422661279223994,
            0.8737315617260216,
            0.0,
            -0.43242013283211367,
            0.759223070432959,
            0.4864084271924237,
            0.0,
            -2760218.5431158366,
            4846262.785326917,
            3084050.943985503,
            1.0
            ],
            "boundingVolume": {
                "box": merged_box
            },
            "refine": "REPLACE",
            "children": children
        },
        "refine": "REPLACE",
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
    
    # 获取上级目录路径
    parent_dir = os.path.dirname(folder_path)
    # 确保上级目录存在
    os.makedirs(parent_dir, exist_ok=True)
    # 保存合并后的JSON文件到上级目录
    output_path = os.path.join(parent_dir, output_file)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2, ensure_ascii=False)
    
    print(f"合并完成，共处理 {len(json_files)} 个文件，结果保存至 {output_file}")

if __name__ == "__main__":
    # 替换为你的JSON文件所在文件夹路径
    json_folder = "D:\\Project\\3dgsModel\\qiyu"
    merge_json_files(json_folder)
