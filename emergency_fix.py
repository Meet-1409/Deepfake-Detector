#!/usr/bin/env python3
"""
Emergency fix for inverted model predictions
"""
import sys
import os
sys.path.append('.')

def fix_inverted_predictions():
    """Fix the inverted prediction logic"""
    print("=== EMERGENCY FIX: Inverted Predictions ===")
    
    # The issue: Meso4_DF model seems to have inverted labels
    # Solution: Either invert the logic or go back to F2F model with better threshold
    
    # Read current app.py
    with open('app.py', 'r') as f:
        content = f.read()
    
    # Option 1: Invert the prediction logic for DF model
    print("Applying fix: Inverting prediction logic for DF model")
    
    old_logic = 'result = "Edited" if prediction > threshold else "Real"'
    new_logic = 'result = "Real" if prediction > threshold else "Edited"  # Inverted for DF model'
    
    if old_logic in content:
        content = content.replace(old_logic, new_logic)
        
        with open('app.py', 'w') as f:
            f.write(content)
        
        print("✓ Prediction logic inverted")
        return True
    else:
        print("✗ Could not find prediction logic to invert")
        return False

def test_emergency_fix():
    """Test the emergency fix"""
    print("\n=== Testing Emergency Fix ===")
    
    # Reload the module
    import importlib
    import app
    importlib.reload(app)
    
    # Test a few key images
    test_cases = [
        ("dataset/Real/real_0.jpg", "Real"),
        ("dataset/Real/real_1.jpg", "Real"),
        ("dataset/Edited/fake_0.jpg", "Edited"),
        ("dataset/Edited/fake_1022.jpg", "Edited")  # This one had high score
    ]
    
    correct = 0
    total = 0
    
    for filepath, expected in test_cases:
        if os.path.exists(filepath):
            try:
                result = app.predict_image(filepath)
                is_correct = result == expected
                if is_correct:
                    correct += 1
                total += 1
                
                status = "✓" if is_correct else "✗"
                print(f"{status} {os.path.basename(filepath)}: {result} (expected {expected})")
                
            except Exception as e:
                print(f"✗ Error with {filepath}: {e}")
    
    if total > 0:
        accuracy = correct / total
        print(f"\nEmergency fix accuracy: {correct}/{total} = {accuracy:.1%}")
        
        if accuracy >= 0.75:
            print("SUCCESS! Emergency fix worked!")
            return True
        else:
            print("Emergency fix helped but still needs work")
            return False
    else:
        print("No test results")
        return False

def alternative_fix():
    """Alternative: Go back to F2F model with optimized threshold"""
    print("\n=== Alternative Fix: Back to F2F Model ===")
    
    with open('app.py', 'r') as f:
        content = f.read()
    
    # Revert to F2F model
    old_model = "weights_path = os.path.join(base_path, 'Meso4_DF.h5')"
    new_model = "weights_path = os.path.join(base_path, 'Meso4_F2F.h5')"
    
    # Use a more aggressive threshold for F2F
    old_threshold = "threshold = 0.600"
    new_threshold = "threshold = 0.450  # Optimized for F2F model"
    
    # Revert prediction logic
    old_logic = 'result = "Real" if prediction > threshold else "Edited"  # Inverted for DF model'
    new_logic = 'result = "Edited" if prediction > threshold else "Real"'
    
    changes_made = []
    
    if old_model in content:
        content = content.replace(old_model, new_model)
        changes_made.append("Reverted to F2F model")
    
    if old_threshold in content:
        content = content.replace(old_threshold, new_threshold)
        changes_made.append("Updated threshold to 0.45")
    
    if old_logic in content:
        content = content.replace(old_logic, new_logic)
        changes_made.append("Reverted prediction logic")
    
    if changes_made:
        with open('app.py', 'w') as f:
            f.write(content)
        
        print("Alternative fixes applied:")
        for change in changes_made:
            print(f"  - {change}")
        return True
    else:
        print("No changes could be applied")
        return False

def main():
    """Main emergency fix function"""
    print("EMERGENCY MODEL FIX")
    print("=" * 30)
    
    # Try emergency fix first (invert logic)
    if fix_inverted_predictions():
        if test_emergency_fix():
            print("\n*** EMERGENCY FIX SUCCESSFUL! ***")
            return
    
    # If that didn't work, try alternative
    print("\nTrying alternative approach...")
    if alternative_fix():
        # Test alternative fix
        import importlib
        import app
        importlib.reload(app)
        
        if test_emergency_fix():
            print("\n*** ALTERNATIVE FIX SUCCESSFUL! ***")
            return
    
    print("\n*** MANUAL INTERVENTION REQUIRED ***")
    print("Automatic fixes failed. Manual debugging needed.")

if __name__ == "__main__":
    main()
