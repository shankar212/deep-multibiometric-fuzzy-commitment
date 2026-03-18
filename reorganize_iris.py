import os
import shutil

def reorganize_iris_dataset(source_dir, target_dir, start_id=0, end_id=100):
    """
    Copies folders from start_id to end_id from source_dir to target_dir.
    
    Args:
        source_dir (str): Path to the folder containing original person folders (000, 001, etc.).
        target_dir (str): Path to the new base folder for the reorganized dataset.
        start_id (int): First folder ID to copy.
        end_id (int): Last folder ID to copy.
    """
    if not os.path.exists(source_dir):
        print(f"Error: Source directory '{source_dir}' does not exist.")
        return

    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        print(f"Created target directory: {target_dir}")

    folders = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    
    count = 0
    for foldername in folders:
        try:
            folder_id = int(foldername)
            if start_id <= folder_id <= end_id:
                src_path = os.path.join(source_dir, foldername)
                dst_path = os.path.join(target_dir, foldername)
                
                # Check if target folder already exists
                if os.path.exists(dst_path):
                    # shutil.copytree requires the destination to NOT exist if we don't use dirs_exist_ok
                    shutil.rmtree(dst_path)
                
                shutil.copytree(src_path, dst_path)
                count += 1
                if count % 20 == 0:
                    print(f"Copied {count} folders...")
        except ValueError:
            # Skip folders that aren't numeric
            continue
            
    print(f"\nSuccessfully copied {count} folders to {target_dir}")

if __name__ == "__main__":
    SOURCE = r"C:\Users\shank\Downloads\final-project\data\CASIA-Iris-Thousand\CASIA-Iris-Thousand"
    TARGET = r"C:\Users\shank\Downloads\final-project\data\iris_dataset"
    
    reorganize_iris_dataset(SOURCE, TARGET, start_id=101, end_id=599)
