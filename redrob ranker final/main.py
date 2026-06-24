import time
from src.pipeline import execute_pipeline

if __name__ == "__main__":
    start_time = time.time()
    
    data_file = "data/candidates.jsonl"
  
    out_file = "output/submission.csv" 

    execute_pipeline(data_file, out_file)
        
    end_time = time.time()
    total_seconds = end_time - start_time
    

    mins = int(total_seconds // 60)
    secs = int(total_seconds % 60)
    
    print(f"{mins} min and {secs} sec.")