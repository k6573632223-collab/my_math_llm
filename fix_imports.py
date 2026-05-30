#!/usr/bin/env python3
"""
Fix import path issues
"""

import os

def fix_model_interface_imports():
    """Fix model interface imports"""
    files_to_fix = [
        ("inference/load_models.py", 
         "from models.parser_model.interface import ModelA\nfrom models.solver_model.interface import ModelB",
         "from models.parser_model.interface import ModelAInterface as ModelA\nfrom models.solver_model.interface import ModelBInterface as ModelB"),
    ]
    
    for filepath, old_text, new_text in files_to_fix:
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if old_text in content:
                content = content.replace(old_text, new_text)
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"✅ Fixed {filepath}")
            else:
                print(f"⚠️  Text to fix not found in {filepath}")
        else:
            print(f"❌ File not found: {filepath}")

def update_model_paths_in_cli():
    """Update model paths in CLI"""
    cli_file = "inference/cli.py"
    
    if os.path.exists(cli_file):
        with open(cli_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Check if paths need updating
        if 'modelA = load_modelA("modelA/' in content:
            # Comment out old paths and add notes
            content = content.replace(
                '    modelA = load_modelA("modelA/modelA_parse_yaml/checkpoint-1400")',
                '    # Note: adjust the model path as needed\n    # modelA = load_modelA("modelA/modelA_parse_yaml/checkpoint-1400")'
            )
            content = content.replace(
                '    modelB = load_modelB("modelB/checkpoints_gpt2")',
                '    # modelB = load_modelB("modelB/checkpoints_gpt2")'
            )
            
            with open(cli_file, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✅ Updated model path notes in {cli_file}")
    else:
        print(f"❌ File not found: {cli_file}")

def main():
    print("Fixing import path issues...")
    print("-" * 50)
    
    fix_model_interface_imports()
    print("-" * 50)
    
    update_model_paths_in_cli()
    print("-" * 50)
    
    print("Fixes completed!")
    print("\nNotes:")
    print("1. Model paths need to be adjusted based on actual file locations")
    print("2. If model files are missing, train the models first")
    print("3. You can use the new ReasoningAPI for testing")

if __name__ == "__main__":
    main()
