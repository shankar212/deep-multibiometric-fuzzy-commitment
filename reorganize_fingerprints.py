import os
import shutil

def reorganize_dataset(source_dir, target_dir, mode='copy'):
    """
    Reorganizes the fingerprint dataset from a single folder into person-specific folders.
    
    Args:
        source_dir (str): Path to the folder containing original images.
        target_dir (str): Path to the new base folder for the reorganized dataset.
        mode (str): 'copy' to copy files (safer), 'move' to move files.
    """
    if not os.path.exists(source_dir):
        print(f"Error: Source directory '{source_dir}' does not exist.")
        return

    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        print(f"Created target directory: {target_dir}")

    files = [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]
    image_extensions = ('.bmp', '.BMP', '.jpg', '.jpeg', '.png')
    
    count = 0
    for filename in files:
        if not filename.lower().endswith(image_extensions):
            continue
            
        # The filename format is PersonID_Gender_FingerType.bmp
        # Example: 9_M_Left_index_finger.bmp or 100__M_...
        # Splitting by the first underscore ensures we get the PersonID.
        person_id = filename.split('_')[0]
        
        person_folder_name = f"person_{person_id}"
        person_folder_path = os.path.join(target_dir, person_folder_name)
        
        if not os.path.exists(person_folder_path):
            os.makedirs(person_folder_path)
            
        src_path = os.path.join(source_dir, filename)
        dst_path = os.path.join(person_folder_path, filename)
        
        try:
            if mode == 'move':
                shutil.move(src_path, dst_path)
            else:
                shutil.copy2(src_path, dst_path)
            count += 1
            if count % 500 == 0:
                print(f"Processed {count} files...")
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    print(f"\nSuccessfully {mode}ed {count} files to {target_dir}")

if __name__ == "__main__":
    SOURCE = r"C:\Users\shank\Downloads\final-project\data\fingerprint\SOCOFing\Real"
    TARGET = r"C:\Users\shank\Downloads\final-project\data\fingerprint_dataset"
    
    # Using 'copy' mode by default as per the implementation plan for safety.
    # Change to 'move' if you prefer to move the original files instead of copying.
    reorganize_dataset(SOURCE, TARGET, mode='copy')
