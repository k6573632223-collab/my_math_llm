#!/usr/bin/env python3
"""
Script to update import paths
"""

import os
import re

def update_imports_in_file(filepath):
    """Update import paths in a single file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Update core-related imports
    old_to_new = {
        'from core.ir_schema': 'from core.schema.ir_schema',
        'import core.ir_schema': 'import core.schema.ir_schema',
        'from core.parser_interface': 'from core.parsers.parser_interface',
        'import core.parser_interface': 'import core.parsers.parser_interface',
        'from core.solvers': 'from core.solvers',
        'import core.solvers': 'import core.solvers',
    }
    
    updated = content
    for old, new in old_to_new.items():
        updated = updated.replace(old, new)
    
    if updated != content:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(updated)
        print(f"Updated: {filepath}")
        return True
    return False

def main():
    # Files to update
    files_to_update = [
        'core/parsers/parser_interface.py',
        'core/solver_dispatch.py',
        'inference/pipeline.py',
        'scripts/test_modelA_parse_yaml.py',
    ]
    
    updated_count = 0
    for filepath in files_to_update:
        if os.path.exists(filepath):
            if update_imports_in_file(filepath):
                updated_count += 1
    
    print(f"\nUpdated {updated_count} files")

if __name__ == '__main__':
    main()
