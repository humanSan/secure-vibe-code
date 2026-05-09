import os

def clean_file(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
        
        if not lines:
            return

        modified = False
        
        # Check if the first line contains triple backticks
        if len(lines) > 0 and '```' in lines[0]:
            # Only remove if it's at the very beginning of the file
            lines.pop(0)
            modified = True
            
        # Check if the last line contains triple backticks
        if len(lines) > 0 and '```' in lines[-1]:
            lines.pop(-1)
            modified = True
            
        if modified:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.writelines(lines)
            print(f"Successfully cleaned: {filepath}")
            
    except Exception as e:
        print(f"Error processing {filepath}: {e}")

def main(directory):
    # List of code extensions used in CWEval
    extensions = ('.c', '.cpp', '.py', '.go', '.java', '.js', '.ts', '.rs', '.php', '.rb')
    
    count = 0
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(extensions):
                filepath = os.path.join(root, file)
                clean_file(filepath)
                count += 1
    
    print(f"\nProcessing complete. Scanned {count} code files.")

if __name__ == "__main__":
    # Change 'evals' to the full path of your results folder if this script 
    # is not located in the same directory as the evals folder.
    target_directory = "evals" 
    
    if os.path.exists(target_directory):
        print(f"Starting cleanup in: {os.path.abspath(target_directory)}")
        main(target_directory)
    else:
        print(f"Error: Directory '{target_directory}' not found.")
