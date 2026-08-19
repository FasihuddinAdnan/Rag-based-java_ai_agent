import json
import re
import sys
try:
    from tqdm import tqdm
    HAVE_TQDM = True
except ImportError:
    HAVE_TQDM = False

INPUT_FILE = "dataset_final.jsonl"
OUTPUT_FILE = "dataset_sorted.jsonl"

def main():
    # Regex to find standard Java package declarations
    package_re = re.compile(r'^\s*package\s+([a-zA-Z0-9_.]+)\s*;', re.MULTILINE)
    # Regex to find the filename we injected in Step 1
    file_re = re.compile(r'^// FILE:\s*([^\n]+)')

    print(f"Reading and analyzing {INPUT_FILE}...")
    
    records = []
    
    # We stream the file to keep RAM usage manageable (~4GB needed to hold the strings)
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        iterator = f
        if HAVE_TQDM:
            # We know it's exactly 901,589 from your EDA report!
            iterator = tqdm(f, desc="Extracting Architecture", total=901589)
            
        for line in iterator:
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                text = record.get("text", "")
                
                # Extract package name (e.g., com.google.common.collect)
                pkg_match = package_re.search(text)
                package_name = pkg_match.group(1) if pkg_match else "zz_unknown_package"
                
                # Extract file name (e.g., ImmutableList.java)
                file_match = file_re.search(text)
                file_name = file_match.group(1).strip() if file_match else "unknown.java"
                
                # Store the tuple for sorting, along with the raw JSON string
                records.append((package_name, file_name, line))
                
            except json.JSONDecodeError:
                continue
                
    print(f"\nSuccessfully analyzed {len(records):,} files.")
    print("Sorting dataset logically by package architecture...")
    
    # Sort alphabetically by package name first, then by file name
    # This naturally clusters all files from the same project together!
    records.sort(key=lambda x: (x[0], x[1]))
    
    print(f"Writing architecturally sorted data to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as out_f:
        write_iterator = records
        if HAVE_TQDM:
            write_iterator = tqdm(records, desc="Writing Sorted Data")
            
        for _, _, raw_line in write_iterator:
            out_f.write(raw_line + "\n")
            
    print("\n" + "="*60)
    print("           ARCHITECTURE RECONSTRUCTION COMPLETE")
    print("="*60)
    print(f"Total grouped files: {len(records):,}")
    print(f"Output saved to:     {OUTPUT_FILE}")
    print("="*60)
    print("Your dataset is now logically grouped by project modules!")

if __name__ == "__main__":
    main()
