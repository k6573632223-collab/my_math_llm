#!/usr/bin/env python3
"""
Quick import test
"""

import sys
import os

# Add project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

print("=" * 60)
print("My Math LLM - Quick Import Test")
print("=" * 60)

# Test basic imports
test_modules = [
    ("core.schema.ir_schema", "IR"),
    ("core.parsers.parser_interface", "parse_text_to_ir"),
    ("core.solver_dispatch", "dispatch_solver"),
    ("core.reasoning.reasoning_chain", "ReasoningChain"),
    ("core.state.state_manager", "StateManager"),
    ("core.explainability.explainability_layer", "ExplainabilityLayer"),
    ("core.reasoning_api", "ReasoningAPI"),
    ("tools.calculators.safe_calculator", "SafeCalculator"),
]

all_passed = True

for module_name, item_name in test_modules:
    try:
        module = __import__(module_name, fromlist=[item_name])
        if hasattr(module, item_name):
            print(f"✅ {module_name}.{item_name}")
        else:
            print(f"❌ {module_name}.{item_name} - attribute does not exist")
            all_passed = False
    except ImportError as e:
        print(f"❌ {module_name} - import failed: {e}")
        all_passed = False
    except Exception as e:
        print(f"❌ {module_name} - error: {e}")
        all_passed = False

print("=" * 60)

# Test model imports
print("\nTesting model imports:")
try:
    from models.parser_model.interface import ModelAInterface
    print("✅ models.parser_model.interface.ModelAInterface")
except ImportError as e:
    print(f"⚠️  models.parser_model.interface - import failed: {e}")
    print("Hint: may need to run fix_imports.py")

try:
    from models.solver_model.interface import ModelBInterface
    print("✅ models.solver_model.interface.ModelBInterface")
except ImportError as e:
    print(f"⚠️  models.solver_model.interface - import failed: {e}")
    print("Hint: may need to run fix_imports.py")

print("=" * 60)

if all_passed:
    print("🎉 All basic import tests passed!")
    print("\nNext step: try creating a ReasoningAPI instance")
    try:
        from core.reasoning_api import ReasoningAPI
        api = ReasoningAPI()
        print("✅ Successfully created ReasoningAPI instance")
        
        # Simple test
        print("\nRunning simple calculation test...")
        from tools.calculators.safe_calculator import SafeCalculator
        calc = SafeCalculator()
        result = calc.evaluate("2 + 3 * 4")
        print(f"Calculator test: 2 + 3 * 4 = {result}")
        
    except Exception as e:
        print(f"⚠️  API test failed: {e}")
else:
    print("⚠️  Some imports failed, needs fixing")
    print("\nSuggestions:")
    print("1. Verify file paths are correct")
    print("2. Run fix_imports.py to fix imports")
    print("3. Check __init__.py files exist")

print("=" * 60)
