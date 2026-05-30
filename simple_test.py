# Simple test script
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Test 1: Import core module")
try:
    from core.reasoning_api import ReasoningAPI
    print("✅ Successfully imported ReasoningAPI")
except Exception as e:
    print(f"❌ Import failed: {e}")

print("\nTest 2: Import tool module")
try:
    from tools.calculators.safe_calculator import SafeCalculator
    print("✅ Successfully imported SafeCalculator")
except Exception as e:
    print(f"❌ Import failed: {e}")

print("\nTest 3: Check model directory")
models_dir = os.path.join(os.path.dirname(__file__), "models")
if os.path.exists(models_dir):
    print(f"✅ Model directory exists: {models_dir}")
    # Check subdirectories
    for item in os.listdir(models_dir):
        item_path = os.path.join(models_dir, item)
        if os.path.isdir(item_path):
            print(f"  - {item}/")
            # Check for model files
            py_files = [f for f in os.listdir(item_path) if f.endswith('.py')]
            if py_files:
                print(f"    Python files: {', '.join(py_files)}")
else:
    print(f"❌ Model directory does not exist: {models_dir}")

print("\nTest 4: Check inference module")
inference_dir = os.path.join(os.path.dirname(__file__), "inference")
if os.path.exists(inference_dir):
    print(f"✅ Inference directory exists: {inference_dir}")
    py_files = [f for f in os.listdir(inference_dir) if f.endswith('.py')]
    if py_files:
        print(f"  Python files: {', '.join(py_files)}")
else:
    print(f"❌ Inference directory does not exist: {inference_dir}")

print("\nSummary:")
print("If all imports succeeded, next steps:")
print("1. Check if model files exist (may need training or download)")
print("2. Run fix_imports.py to ensure correct import paths")
print("3. Create a simple inference test")
