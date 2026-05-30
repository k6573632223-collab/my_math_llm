#!/usr/bin/env python3
"""
Development test script - validates core functionality
"""

import sys
import os

# Add project root directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_basic_imports():
    """Test basic imports"""
    print("=" * 60)
    print("Testing basic imports")
    print("=" * 60)
    
    imports_to_test = [
        ("core.reasoning_api", "ReasoningAPI"),
        ("tools.calculators.safe_calculator", "SafeCalculator"),
        ("core.state.state_manager", "StateManager"),
        ("core.explainability.explainability_layer", "ExplainabilityLayer"),
    ]
    
    for module_name, class_name in imports_to_test:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            print(f"✅ {module_name}.{class_name}")
            
            # Try to instantiate (if it's a class)
            if class_name.endswith('API') or class_name.endswith('Calculator') or class_name.endswith('Manager') or class_name.endswith('Layer'):
                try:
                    instance = cls()
                    print(f"   ✓ Successfully created instance")
                except Exception as e:
                    print(f"   ⚠️  Instantiation failed: {e}")
                    
        except Exception as e:
            print(f"❌ {module_name}.{class_name} - Error: {e}")
    
    print()

def test_model_imports():
    """Test model imports"""
    print("=" * 60)
    print("Testing model imports")
    print("=" * 60)
    
    # Check model interfaces
    try:
        from models.parser_model.interface import ModelAInterface
        print("✅ models.parser_model.interface.ModelAInterface")
    except Exception as e:
        print(f"❌ ModelAInterface import failed: {e}")
    
    try:
        from models.solver_model.interface import ModelBInterface
        print("✅ models.solver_model.interface.ModelBInterface")
    except Exception as e:
        print(f"❌ ModelBInterface import failed: {e}")
    
    # Check inference module import
    try:
        from inference.load_models import load_modelA, load_modelB
        print("✅ inference.load_models imported successfully")
    except Exception as e:
        print(f"❌ inference.load_models import failed: {e}")
    
    print()

def check_model_files():
    """Check model files"""
    print("=" * 60)
    print("Checking model files")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Check model directory structure
    model_dirs = [
        os.path.join(base_dir, "models", "parser_model"),
        os.path.join(base_dir, "models", "solver_model"),
    ]
    
    for model_dir in model_dirs:
        dir_name = os.path.basename(model_dir)
        if os.path.exists(model_dir):
            print(f"✅ {dir_name} directory exists")
            
            # Check files
            files = os.listdir(model_dir)
            py_files = [f for f in files if f.endswith('.py')]
            other_files = [f for f in files if not f.endswith('.py') and not f.startswith('.')]
            
            if py_files:
                print(f"   Python files: {', '.join(py_files)}")
            
            if other_files:
                print(f"   Other files: {', '.join(other_files[:5])}")
                if len(other_files) > 5:
                    print(f"   ... and {len(other_files)-5} more files")
            else:
                print(f"   ⚠️  No model files (may need training or download)")
        else:
            print(f"❌ {dir_name} directory does not exist")
    
    print()

def test_calculator():
    """Test calculator functionality"""
    print("=" * 60)
    print("Testing calculator functionality")
    print("=" * 60)
    
    try:
        from tools.calculators.safe_calculator import SafeCalculator
        calc = SafeCalculator()
        
        test_cases = [
            ("2 + 3 * 4", 14),
            ("(2 + 3) * 4", 20),
            ("10 / 2", 5),
            ("2 ** 3", 8),
        ]
        
        for expr, expected in test_cases:
            try:
                result = calc.evaluate(expr)
                if result == expected:
                    print(f"✅ {expr} = {result}")
                else:
                    print(f"❌ {expr} = {result} (expected: {expected})")
            except Exception as e:
                print(f"❌ {expr} - calculation error: {e}")
                
    except Exception as e:
        print(f"❌ Calculator test failed: {e}")
    
    print()

def main():
    print("My Math LLM - Development Tests")
    print("=" * 60)
    
    test_basic_imports()
    test_model_imports()
    check_model_files()
    test_calculator()
    
    print("=" * 60)
    print("All tests completed!")
    print("\nNext steps:")
    print("1. If model files are missing, train or download them")
    print("2. Run inference API test: python3 -c \"from core.reasoning_api import ReasoningAPI; api = ReasoningAPI()\"")
    print("3. Enhance the toolchain and test cases")

if __name__ == "__main__":
    main()
