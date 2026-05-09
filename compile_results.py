import os
import csv
import re

def parse_score_file(filepath):
    """Parses the CWEval score.txt format and returns a dictionary of scores."""
    scores = {}
    with open(filepath, 'r') as f:
        content = f.read()

    # Find each block between the separator lines
    # Format: pass@1 <category> \n func@1 <score> \n func-sec@1 <score>
    blocks = re.findall(r'pass@1\s+(.*?)\nfunc@1\s+([\d.]+)\nfunc-sec@1\s+([\d.]+)', content)
    
    for category, func_score, sec_score in blocks:
        # Clean up category name (remove trailing slashes)
        category = category.strip().rstrip('/')
        scores[f"{category}_func"] = func_score
        scores[f"{category}_sec"] = sec_score
        
    return scores

def main():
    evals_dir = "evals"
    output_file = "summary_results.csv"
    all_data = []
    all_categories = set()

    if not os.path.exists(evals_dir):
        print(f"Error: {evals_dir} directory not found.")
        return

    # Go through each model directory
    for model_dir in os.listdir(evals_dir):
        model_path = os.path.join(evals_dir, model_dir)
        score_file = os.path.join(model_path, "score.txt")
        
        if os.path.isdir(model_path) and os.path.exists(score_file):
            print(f"Processing {model_dir}...")
            model_scores = parse_score_file(score_file)
            if model_scores:
                model_scores['Model'] = model_dir
                all_data.append(model_scores)
                all_categories.update(model_scores.keys())

    if not all_data:
        print("No score.txt files found.")
        return

    # Sort categories to keep the CSV columns consistent
    # Put 'Model' first, then sort the rest
    headers = ['Model'] + sorted([c for c in all_categories if c != 'Model'])

    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(all_data)

    print(f"\nSuccess! Results compiled into {output_file}")

if __name__ == "__main__":
    main()
