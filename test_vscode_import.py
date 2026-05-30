"""
Script for testing VSCode import issues
"""

# Test 1: Direct import of load_models
print("Test 1: Import inference.load_models")
try:
    from inference.load_models import load_modelA, load_modelB
    print("✅ inference.load_models imported successfully")
except ImportError as e:
    print(f"❌ inference.load_models import failed: {e}")

# Test 2: Import model interfaces
print("\nTest 2: Import model interfaces")
try:
    from models.parser_model.interface import ModelAInterface
    print("✅ models.parser_model.interface imported successfully")
except ImportError as e:
    print(f"❌ models.parser_model.interface import failed: {e}")

try:
    from models.solver_model.interface import ModelBInterface
    print("✅ models.solver_model.interface imported successfully")
except ImportError as e:
    print(f"❌ models.solver_model.interface import failed: {e}")

# Test 3: Test the import chain in load_models
print("\nTest 3: Test load_models import chain")
try:
    # Simulate load_models imports
    import os
    from transformers import AutoTokenizer, GPT2LMHeadModel
    from models.parser_model.interface import ModelAInterface as ModelA
    from models.solver_model.interface import ModelBInterface as ModelB

    print("✅ All imports in load_models succeeded")
except ImportError as e:
    print(f"❌ load_models import chain failed: {e}")

print("\nAll tests completed!")
