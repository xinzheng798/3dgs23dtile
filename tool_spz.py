import os
import subprocess
from multiprocessing import Pool, cpu_count, Manager
from tqdm import tqdm

def compress_ply_file(input_file: str, output_file: str, progress_queue) -> None:

    # 通知主进程任务完成
    progress_queue.put(None)  # 使用 None 作为任务完成的信号
    
    current_directory = os.getcwd()
    command = current_directory + "/bin/spz_tool_3.exe -i " + input_file + " -o " + output_file

    os.system(command)



def collect_ply_files(root_dir: str) -> list:
    ply_files = []
    for subdir, _, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith('.ply'):
                ply_files.append(os.path.join(subdir, file))
    return ply_files

def compress_ply_files(input_dir: str, output_dir: str) -> None:

    ply_files = collect_ply_files(input_dir)

    if not ply_files:
        print("未找到 ply 文件")
        return
    
    file_num = len(ply_files)

    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 初始化进度队列
    manager = Manager()
    progress_queue = manager.Queue()

    # 初始化进度条
    pbar = tqdm(total=file_num, desc="Convert spz", position=0)
    pbar.mininterval = 0.01


    # 使用多进程并行处理切块
    with Pool(processes=cpu_count()) as pool:
        tasks = []
        for input_file in ply_files:
            output_file = str(input_file).replace(str(input_dir), str(output_dir))
            output_file = os.path.splitext(output_file)[0] + '.spz'
            if not os.path.exists(os.path.dirname(output_file)):
                os.makedirs(os.path.dirname(output_file))

            tasks.append(pool.apply_async(compress_ply_file, (input_file, output_file, progress_queue)))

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

if __name__ == "__main__":
    input_dir = os.path.abspath('D:\\Project\\3dgsModel\\FuJian_JiPei-3dgs\\fujian-jipei-11.10-clip\\split')
    output_dir = os.path.abspath('D:\\Project\\3dgsModel\\FuJian_JiPei-3dgs\\fujian-jipei-11.10-clip\\spz')
    compress_ply_files(input_dir, output_dir)
    print("所有 ply 文件的并行压缩完成！")