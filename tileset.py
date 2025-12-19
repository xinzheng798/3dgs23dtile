from dataclasses import dataclass, field
from typing import List, Optional, Union,Dict, Any
import json

@dataclass
class Asset:
    """3D Tiles资产信息类"""
    version: str = "1.1"
    generatetool: Optional[str] = None
    
    def to_dict(self) -> dict:
        result = {"version": self.version}
        if self.generatetool is not None:
            result["generatetool"] = self.generatetool
        return result

@dataclass
class BoundingVolume:
    """边界体积类，定义瓦片的空间边界"""
    box: Optional[List[float]] = None  # 格式: [x, y, z, halfX, halfY, halfZ, ...]
    
    def to_dict(self) -> dict:
        """转换为字典，用于JSON序列化"""
        return {"box": self.box} if self.box else {}

@dataclass
class Content:
    """瓦片内容类，指向实际的几何数据文件"""
    uri: Optional[str] = None  # 指向GLB等文件的路径
    
    def to_dict(self) -> dict:
        """转换为字典，用于JSON序列化"""
        return {"uri": self.uri} if self.uri else {}

@dataclass
class TileElement:
    """瓦片元素类，3D Tiles中的核心组成部分"""
    transform: Optional[List[float]] = None  # 4x4变换矩阵
    bounding_volume: Optional[BoundingVolume] = None
    geometric_error: float = 0.0
    refine: Optional[str] = None  # 可以是"REPLACE"或"ADD"
    content: Optional[Content] = None
    children: Optional[List['TileElement']] = field(
        default=None,
        metadata={"serialize_default": []}
    )
    
    def to_dict(self) -> dict:
        """转换为字典，用于JSON序列化"""
        result = {
            "geometricError": self.geometric_error
        }
        if self.transform is not None:
            result["transform"] = self.transform
        if self.bounding_volume is not None:
            result["boundingVolume"] = self.bounding_volume.to_dict()
        if self.refine is not None:
            result["refine"] = self.refine
        if self.content is not None:
            result["content"] = self.content.to_dict()
        if self.children:
            result["children"] = [child.to_dict() for child in self.children]
        return result

@dataclass
class Tileset:
    """3D Tiles数据集类，包含整个瓦片集的根信息和扩展支持"""
    asset: Optional[Asset] = None
    geometric_error: float = 0.0
    root: Optional[TileElement] = None
    refine: Optional[str] = None
    extensions: Optional[Dict[str, Any]] = None
    extensions_used: List[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """转换为字典，用于JSON序列化"""
        result = {
            "geometricError": self.geometric_error
        }
        
        # 添加资产信息
        if self.asset is not None:
            result["asset"] = self.asset.to_dict()
        
        # 添加根瓦片
        if self.root is not None:
            result["root"] = self.root.to_dict()
        
        # 添加精炼模式
        if self.refine is not None:
            result["refine"] = self.refine
        
        # 添加扩展
        if self.extensions is not None:
            result["extensions"] = self.extensions
        
        # 添加使用的扩展
        if self.extensions_used:
            result["extensionsUsed"] = self.extensions_used
            
        return result
    
    def to_json(self, indent: int = 2) -> str:
        """直接序列化为JSON字符串"""
        return json.dumps(self.to_dict(), indent=indent)
