import argparse, time,os
from pathlib import Path
from libraries.classes import GsPly, Cluster
from libraries.utilities import ExLog, setup_torch_and_random
from libraries.cliconfigs import VGBuildConfig

from tool_spz import compress_ply_files
from tool_gltf import main_convert_to_gltf,TileNode
from tool_3dtiles import main_test,GpsCoords
import shutil
from typing import Dict, List

def VgBuild(vg_build_config: VGBuildConfig):
    # load 3DGS asset
    gsply: GsPly = GsPly(vg_build_config=vg_build_config)
    primitives: Cluster = gsply.read()

    # iteratively build all levels of detail
    ExLog(f"Start building LODs...")
    lods = primitives.buildAllLodLayers()
    ExLog(f"Finish building LODs.")

if __name__ == "__main__":
    ExLog("START")
    print()

    setup_torch_and_random()

    parser = argparse.ArgumentParser()
    vg_build_config = VGBuildConfig(parser=parser)
    args = parser.parse_args()
    vg_build_config.extract(args=args)
    vg_build_config.process()

    time_start = time.perf_counter()
    VgBuild(vg_build_config=vg_build_config)

    time_end = time.perf_counter()
    duration_seconds = time_end - time_start  # Duration in seconds
    duration_ms = duration_seconds * 1000     # Convert to milliseconds
    duration = time_end - time_start
    print(f"VgBuild execution completed!")
    print(f"Total time elapsed: {duration_seconds:.4f} seconds ({duration_ms:.2f} milliseconds)")

    splitpath = Path(vg_build_config.LOCAL_OUTPUT_FOLDER)/"split"
    spzpath = Path(vg_build_config.LOCAL_OUTPUT_FOLDER)/"spz"
    compress_ply_files(splitpath,spzpath)
    
    #glb
    #vg_build_config.OUTPUT_FOLDER_PATH
    glbpath = Path(vg_build_config.LOCAL_OUTPUT_FOLDER)/"gstiles"
    tile_node_dict: Dict[int, TileNode] = {}
    main_convert_to_gltf(tile_node_dict,splitpath,spzpath,glbpath)

    gpsCoords=GpsCoords(vg_build_config.LATITUDE,vg_build_config.LONGITUDE,vg_build_config.ALTITUDE)
    #tileset
    main_test(gpsCoords,glbpath,tile_node_dict,glbpath)
    # Clean up temporary folders
    ExLog("Starting cleanup of temporary files...")
    if splitpath.exists():
        shutil.rmtree(splitpath)
        print(f"Deleted temporary folder: {splitpath}")
    if spzpath.exists():
        shutil.rmtree(spzpath)
        print(f"Deleted temporary folder: {spzpath}")
    ExLog("Temporary files cleanup completed!")
    target_path = Path(vg_build_config.MOVE_OUTPUT_TO_MNT)
    shutil.move(str(glbpath), str(target_path))



