#!/usr/bin/env python3
"""
Test the inverted prediction fix
"""
import sys
import os
sys.path.append('.')

try:
    from app import predict_image
    print("Successfully imported from app.py")
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)

def quick_test():
    """Quick test of the inverted fix"""
    print("=== Testing Inverted Prediction Fix ===")
    
    test_cases = [
        ("dataset/Real/real_0.jpg", "Real"),
        ("dataset/Real/real_1.jpg", "Real"), 
        ("dataset/Edited/fake_0.jpg", "Edited"),
        ("dataset/Edited/fake_1022.jpg", "Edited"),
        ("dataset/Edited/WhatsApp Image 2021-08-19 at 8.33.58 PM (3).jpeg", "Edited")
    ]
    
    correct = 0
    total = 0
    
    for filepath, expected in test_cases:
        if os.path.exists(filepath):
            try:
                result = predict_image(filepath)
                is_correct = result == expected
                if is_correct:
                    correct += 1
                total += 1
                
                status = "CORRECT" if is_correct else "WRONG"
                print(f"{os.path.basename(filepath)}: {result} (expected {expected}) - {status}")
                
            except Exception as e:
                print(f"Error with {filepath}: {e}")
    
    if total > 0:
        accuracy = correct / total
        print(f"\nQuick test accuracy: {correct}/{total} = {accuracy:.1%}")
        
        if accuracy >= 0.8:
            print("SUCCESS! Inverted fix is working!")
            return True
        elif accuracy >= 0.6:
            print("IMPROVEMENT! Fix is working but needs fine-tuning")
            return True
        else:
            print("Fix didn't work as expected")
            return False
    else:
        print("No test results")
        return False

def comprehensive_retest():
    """Run a comprehensive test with the fix"""
    print("\n=== Comprehensive Retest ===")
    
    # Test real images
    real_dir = "dataset/Real"
    real_correct = 0
    real_total = 0
    
    if os.path.exists(real_dir):
        real_files = [f for f in os.listdir(real_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for filename in real_files[:5]:  # Test first 5 to save time
            filepath = os.path.join(real_dir, filename)
            try:
                result = predict_image(filepath)
                is_correct = result == "Real"
                if is_correct:
                    real_correct += 1
                real_total += 1
                
                status = "CORRECT" if is_correct else "WRONG"
                print(f"Real {filename}: {result} ({status})")
                
            except Exception as e:
                print(f"Error with {filename}: {e}")
    
    # Test fake images
    fake_dir = "dataset/Edited"
    fake_correct = 0
    fake_total = 0
    
    if os.path.exists(fake_dir):
        fake_files = [f for f in os.listdir(fake_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for filename in fake_files[:5]:  # Test first 5 to save time
            filepath = os.path.join(fake_dir, filename)
            try:
                result = predict_image(filepath)
                is_correct = result == "Edited"
                if is_correct:
                    fake_correct += 1
                fake_total += 1
                
                status = "CORRECT" if is_correct else "WRONG"
                print(f"Fake {filename}: {result} ({status})")
                
            except Exception as e:
                print(f"Error with {filename}: {e}")
    
    # Calculate results
    total_correct = real_correct + fake_correct
    total_samples = real_total + fake_total
    
    if total_samples > 0:
        real_accuracy = real_correct / real_total if real_total > 0 else 0
        fake_accuracy = fake_correct / fake_total if fake_total > 0 else 0
        overall_accuracy = total_correct / total_samples
        
        print(f"\n=== RETEST RESULTS ===")
        print(f"Real images: {real_correct}/{real_total} = {real_accuracy:.1%}")
        print(f"Fake images: {fake_correct}/{fake_total} = {fake_accuracy:.1%}")
        print(f"Overall: {total_correct}/{total_samples} = {overall_accuracy:.1%}")
        
        return overall_accuracy
    else:
        print("No test results")
        return 0

def main():
    """Main test function"""
    print("TESTING INVERTED PREDICTION FIX")
    print("=" * 40)
    
    # Quick test first
    if quick_test():
        # If quick test passes, do comprehensive test
        accuracy = comprehensive_retest()
        
        if accuracy >= 0.7:
            print(f"\n*** FIX SUCCESSFUL! ***")
            print(f"Model accuracy improved to {accuracy:.1%}")
            print("Ready for further development!")
        else:
            print(f"\n*** PARTIAL SUCCESS ***")
            print(f"Accuracy: {accuracy:.1%}")
            print("May need threshold fine-tuning")
    else:
        print("\n*** FIX FAILED ***")
        print("Need to try different approach")

if __name__ == "__main__":
    main()
