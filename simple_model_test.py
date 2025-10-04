#!/usr/bin/env python3
"""
Simple test without Unicode characters
"""
import sys
import os
sys.path.append('.')

try:
    from app import MesoNet
    import numpy as np
    print("Successfully imported MesoNet")
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)

def test_model_architecture():
    """Test if the model architecture works"""
    print("=== Testing Model Architecture ===")
    
    try:
        # Create model
        model = MesoNet("Meso4")
        print("[OK] Model created successfully")
        
        # Print model summary to see the actual shapes
        print("\nModel summary:")
        model.summary()
        
        # Test with random input
        test_input = np.random.random((1, 256, 256, 3)).astype('float32')
        output = model.predict(test_input, verbose=0)
        print(f"[OK] Model prediction test: {output[0][0]:.4f}")
        
        # Try loading weights
        weights_path = "pretrained/Meso4_F2F.h5"
        if os.path.exists(weights_path):
            model.load_weights(weights_path, by_name=True)
            print("[OK] Weights loaded successfully")
            
            # Test prediction with weights
            output_with_weights = model.predict(test_input, verbose=0)
            print(f"[OK] Prediction with weights: {output_with_weights[0][0]:.4f}")
            
            return True
        else:
            print("[ERROR] Weight file not found")
            return False
            
    except Exception as e:
        print(f"[ERROR] Model test failed: {e}")
        return False

if __name__ == "__main__":
    test_model_architecture()
