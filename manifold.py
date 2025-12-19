import pymeshlab as ml
ms = ml.MeshSet()
ms.load_new_mesh("D:\\Download\\temp\\Tile_1.ply")
ms.meshing_repair_non_manifold_vertices()
ms.meshing_repair_non_manifold_edges()
# ms.meshing_repair_non_manifold_edges(method = 1)
ms.save_current_mesh("D:\\Download\\temp\\Tile_1_fix.ply")

