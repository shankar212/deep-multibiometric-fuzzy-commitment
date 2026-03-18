import os
import shutil

def cleanup_dataset(target_dir, keep_limit=100):
    """
    Deletes person folders with ID greater than keep_limit.
    
    Args:
        target_dir (str): Path to the reorganized dataset folder.
        keep_limit (int): The number of people to keep (folders 1 to keep_limit).
    """
    if not os.path.exists(target_dir):
        print(f"Error: Target directory '{target_dir}' does not exist.")
        return

    folders = [d for d in os.listdir(target_dir) if os.path.isdir(os.path.join(target_dir, d))]
    
    deleted_count = 0
    kept_count = 0
    
    for foldername in folders:
        if foldername.startswith("person_"):
            try:
                person_id = int(foldername.split('_')[1])
                if person_id > keep_limit:
                    folder_path = os.path.join(target_dir, foldername)
                    shutil.rmtree(folder_path)
                    deleted_count += 1
                else:
                    kept_count += 1
            except (IndexError, ValueError):
                print(f"Skipping non-standard folder: {foldername}")
        else:
            print(f"Skipping non-person folder: {foldername}")

    print(f"\nCleanup complete.")
    print(f"Folders kept: {kept_count}")
    print(f"Folders deleted: {deleted_count}")

if __name__ == "__main__":
    TARGET = r"C:\Users\shank\Downloads\final-project\data\fingerprint_dataset"
    cleanup_dataset(TARGET, keep_limit=100)
