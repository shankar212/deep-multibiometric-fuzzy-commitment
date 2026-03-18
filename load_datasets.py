import os
import glob
from typing import List, Tuple

def load_fingerprint_dataset(path: str) -> List[Tuple[str, str]]:
    """
    Loads fingerprint dataset from the specified path.
    Expected structure: path/person_1/*.bmp, path/person_2/*.bmp, ...
    
    Args:
        path: Path to the fingerprint_dataset directory.
        
    Returns:
        List of tuples containing (image_path, person_id).
    """
    dataset = []
    # Get all person directories and sort them to ensure consistent ordering
    try:
        def get_person_id(d):
            try:
                return int(d.split('_')[-1])
            except ValueError:
                return d
        person_dirs = sorted([d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))], key=get_person_id)
    except FileNotFoundError:
        print(f"Warning: Directory not found at {path}")
        return dataset
        
    unique_persons = set()
    
    # Load all persons
    for person_dir in person_dirs:
        person_id = person_dir.split('_')[-1] # Extract '1' from 'person_1'
        person_path = os.path.join(path, person_dir)
        
        # Find all .bmp images in the person's directory
        image_files = glob.glob(os.path.join(person_path, "*.bmp"))
        if not image_files:
            continue
            
        for img_path in image_files:
            dataset.append((os.path.abspath(img_path), person_id))
        unique_persons.add(person_id)
            
    print(f"Loaded {len(unique_persons)} persons and {len(dataset)} images")
    return dataset

def load_iris_dataset(path: str, max_persons: int = 600) -> List[Tuple[str, str]]:
    """
    Loads iris dataset from the specified path.
    Expected structure: path/person_id/L/*.bmp, path/person_id/R/*.bmp
    
    Args:
        path: Path to the iris_dataset directory.
        max_persons: Maximum number of persons to load.
        
    Returns:
        List of tuples containing (image_path, person_id).
    """
    dataset = []
    try:
        person_dirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    except FileNotFoundError:
        print(f"Warning: Directory not found at {path}")
        return dataset
        
    # Sort subjects numerically
    person_dirs = sorted(person_dirs, key=lambda x: int(x) if x.isdigit() else x)
    
    # Limit to max_persons
    for person_id in person_dirs[:max_persons]:
        person_path = os.path.join(path, person_id)
        
        l_path = os.path.join(person_path, 'L')
        r_path = os.path.join(person_path, 'R')
        
        # Ensure each subject includes both L and R eye images
        if not (os.path.isdir(l_path) and os.path.isdir(r_path)):
            continue
            
        valid_exts = ('.bmp', '.jpg', '.jpeg', '.png', '.tiff')
        l_images = [os.path.abspath(p) for p in glob.glob(os.path.join(l_path, "*.*")) if p.lower().endswith(valid_exts)]
        r_images = [os.path.abspath(p) for p in glob.glob(os.path.join(r_path, "*.*")) if p.lower().endswith(valid_exts)]
        
        if l_images and r_images:
            for img_path in l_images + r_images:
                dataset.append((img_path, person_id))
            
    return dataset

if __name__ == "__main__":
    # Example usage for testing
    fp_path = "data/fingerprint_dataset"
    iris_path = "data/iris_dataset"
    
    if os.path.exists(fp_path):
        fp_data = load_fingerprint_dataset(fp_path)
        print(f"Loaded {len(fp_data)} fingerprint images from {len(set(p for _, p in fp_data))} persons.")
        
    if os.path.exists(iris_path):
        iris_data = load_iris_dataset(iris_path, max_persons=5)
        print(f"Loaded {len(iris_data)} iris images from {len(set(p for _, p in iris_data))} persons.")
