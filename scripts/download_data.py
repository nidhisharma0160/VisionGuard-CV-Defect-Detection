import os
from roboflow import Roboflow

def main():
    # Note: Requires a ROBOFLOW_API_KEY environment variable.
    # The user should replace the API key with their own from Roboflow Universe.
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        print("Please set the ROBOFLOW_API_KEY environment variable.")
        print("You can get a free API key by creating an account on roboflow.com")
        print("Example: export ROBOFLOW_API_KEY='your_api_key'")
        return

    rf = Roboflow(api_key=api_key)
    # Using a sample PCB defect dataset on Universe
    project = rf.workspace("youssef-vnvq0").project("pcb-defects-rbl7n")
    version = project.version(1)
    
    # Download in yolov8 format
    dataset = version.download("yolov8", location="./data/pcb_defects")
    print(f"Dataset downloaded to {dataset.location}")

if __name__ == "__main__":
    main()
