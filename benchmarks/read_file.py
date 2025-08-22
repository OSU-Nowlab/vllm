import json

def read_first_n_rows(file_path, n=10):
    """Read and print the first n rows from a JSONL file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            for i in range(n):
                line = file.readline()
                if not line:
                    print(f"File has only {i} lines")
                    break
                
                print(f"Row {i+1}:")
                print(line.strip())
                print("-" * 80)
                    
    except FileNotFoundError:
        print(f"File not found: {file_path}")
    except Exception as e:
        print(f"Error reading file: {e}")

if __name__ == "__main__":
    file_path = "./aa_gen_16k_1k.jsonl"
    read_first_n_rows(file_path, 10)
