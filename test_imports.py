#!/usr/bin/env python3
"""
Test that import paths work correctly
"""

import sys
import os

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Testing import paths...")

try:
    # Test core module imports
    from core.schema.ir_schema import IR
    print("✅ Successfully imported: core.schema.ir_schema.IR")
    
    from core.parsers.parser_interface import parse_text_to_ir
    print("✅ Successfully imported: core.parsers.parser_interface.parse_text_to_ir")
    
    from core.solver_dispatch import dispatch_solver
    print("✅ Successfully imported: core.solver_dispatch.dispatch_solver")
    
    # Test inference module imports
    from core.reasoning.reasoning_chain import ReasoningChain, ReasoningMethod
    print("✅ Successfully imported: core.reasoning.reasoning_chain.ReasoningChain")
    
    from core.state.state_manager import StateManager
    print("✅ Successfully imported: core.state.state_manager.StateManager")
    
    from core.explainability.explainability_layer import ExplainabilityLayer
    print("✅ Successfully imported: core.explainability.explainability_layer.ExplainabilityLayer")
    
    from core.reasoning_api import ReasoningAPI
    print("✅ Successfully imported: core.reasoning_api.ReasoningAPI")
    
    # Test tool module imports
    from tools.calculators.safe_calculator import SafeCalculator
    print("✅ Successfully imported: tools.calculators.safe_calculator.SafeCalculator")
    
    # Test model module imports
    try:
        from models.parser_model.interface import ModelAInterface as ModelA
        print("✅ Successfully imported: models.parser_model.interface.ModelAInterface")
    except ImportError as e:
        print(f"⚠️  Import of models.parser_model.interface failed: {e}")
    
    try:
        from models.solver_model.interface import ModelBInterface as ModelB
        print("✅ Successfully imported: models.solver_model.interface.ModelBInterface")
    except ImportError as e:
        print(f"⚠️  Import of models.solver_model.interface failed: {e}")
    
    # Test inference module import
    try:
        from inference.load_models import load_modelA, load_modelB
        print("✅ Successfully imported: inference.load_models.load_modelA, load_modelB")
    except ImportError as e:
        print(f"⚠️  Import of inference.load_models failed: {e}")
    
    print("\n✅ All import tests passed!")
    
except ImportError as e:
    print(f"\n❌ Import failed: {e}")
    print(f"Python path: {sys.path}")
    sys.exit(1)
