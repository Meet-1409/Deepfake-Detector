#!/usr/bin/env python3
"""
Clean up the corrupted feedback data
"""
import os
import shutil

def clean_feedback_data():
    """Remove corrupted feedback entries and create a backup"""
    feedback_file = "feedback_data/feedback.csv"
    
    if not os.path.exists(feedback_file):
        print("No feedback file found")
        return
    
    # Create backup
    backup_file = "feedback_data/feedback_backup.csv"
    shutil.copy2(feedback_file, backup_file)
    print(f"Created backup: {backup_file}")
    
    # Read and filter valid entries
    valid_entries = []
    total_entries = 0
    
    with open(feedback_file, 'r') as f:
        for line in f:
            total_entries += 1
            parts = line.strip().split(',')
            if len(parts) == 2:
                image_path, label = parts
                # Only keep entries with valid file paths (not "None")
                if image_path != "None" and image_path and os.path.exists(image_path):
                    valid_entries.append(line.strip())
    
    print(f"Total entries: {total_entries}")
    print(f"Valid entries: {len(valid_entries)}")
    print(f"Removed entries: {total_entries - len(valid_entries)}")
    
    # Write cleaned data
    with open(feedback_file, 'w') as f:
        for entry in valid_entries:
            f.write(entry + '\n')
    
    print(f"Cleaned feedback file saved with {len(valid_entries)} valid entries")

if __name__ == "__main__":
    clean_feedback_data()
