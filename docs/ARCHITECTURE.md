# My Math LLM Architecture Documentation

## Overview

My Math LLM is a four-layer mathematical reasoning system designed to solve math problems with explainable reasoning.

## Four-Layer Architecture

### 1. Infrastructure Layer
- **File system**: OpenClaw workspace integration
- **Local execution environment**: ACPX, Node, Terminal
- **Tool layer**: Safe calculator, Python executor, document parser, etc.

### 2. Model Layer
- **Parser model (ModelA)**: Converts natural language problems into structured representations
- **Solver model (ModelB)**: Generates natural language solutions
- **Transformer architecture**: Supports long-chain reasoning and step-by-step decomposition

### 3. Reasoning Layer (Core)
- **Input parsing**: Identifies problem types and determines if tools are needed
- **Reasoning chain**: Supports CoT/ToT/SoT reasoning methods
- **Tool invocation**: Safe calculator, Python executor, etc.
- **State management**: Preserves intermediate steps, ensures consistency
- **Explanation layer**: Generates explanations and visualizations of the reasoning process

### 4. Application Layer
- **Math problem solving**: Arithmetic, equations, geometry, word problems, etc.
- **Proof generation**: Mathematical proofs and derivations
- **Code explanation**: Code logic explanation
- **Teaching mode**: Step-by-step instruction and explanation

## Core Modules

### 1. Data Structures (`core/schema/`)
- `ir_schema.py`: Unified Intermediate Representation (IR)
- Supports multiple math types: arithmetic, equation, system_equations, geometry, word_problem

### 2. Parser (`core/parsers/`)
- `parser_interface.py`: Converts model output to IR
- Supports YAML-format parse block extraction

### 3. Solvers (`core/solvers/`)
- `arithmetic_solver.py`: Arithmetic expression solving
- `linear_solver.py`: Linear equation solving
- `polynomial_solver.py`: Polynomial solving
- `nonlinear_solver.py`: Nonlinear equation solving
- `geometry_solver.py`: Geometry problem solving
- `word_problem_solver.py`: Word problem solving

### 4. Reasoning System (`core/reasoning/`)
- `reasoning_chain.py`: Reasoning chain system (CoT/ToT/SoT)
- Supports multiple reasoning methods and step types

### 5. State Management (`core/state/`)
- `state_manager.py`: State management and consistency checking
- Supports state snapshots, rollback, diff comparison

### 6. Explanation Layer (`core/explainability/`)
- `explainability_layer.py`: Generates explanations of the reasoning process
- Supports multiple explanation levels and visualization

### 7. Unified API (`core/reasoning_api.py`)
- Provides a complete reasoning pipeline interface
- Integrates all core components

## Tool Layer (`tools/`)

### 1. Calculator (`tools/calculators/`)
- `safe_calculator.py`: Safe mathematical expression evaluation
- Avoids eval security risks, supports custom functions

### 2. Executor (`tools/executors/`)
- Python code executor (pending implementation)
- Shell command executor (pending implementation)

### 3. Parsing Tools (`tools/parsers/`)
- Document parser (pending implementation)
- Web scraper (pending implementation)

### 4. Utilities (`tools/utils/`)
- General utility functions

## Model Layer (`models/`)

### 1. Parser Model (`models/parser_model/`)
- `interface.py`: Model interface
- `prompt_template.txt`: Prompt template

### 2. Solver Model (`models/solver_model/`)
- `interface.py`: Model interface
- `prompt_template.txt`: Prompt template
- `checkpoints_gpt2/`: Model checkpoints

## Inference Pipeline (`inference/`)

### 1. Main Pipeline (`pipeline.py`)
- End-to-end inference flow
- Integrates ModelA -> IR -> Solver -> ModelB

### 2. Model Loading (`load_models.py`)
- Model loading and initialization

### 3. CLI Interface (`cli.py`)
- Command-line interface

### 4. Test (`test_pipeline.py`)
- Pipeline testing

## Training System (`training/`)

### 1. Model Training
- `train_model_a_parse.py`: ModelA training
- `train_modelB.py`: ModelB training

### 2. Utilities (`utils.py`)
- Training helper functions

## Data Generation (`data_generation/`)

### 1. Data Generation
- `generate_math_data.py`: Math data generation
- `generate_modelB_data.py`: ModelB training data generation
- `generate_yaml_ir.py`: YAML IR data generation
- `rewrite_to_yaml.py`: Data rewriting to YAML format

## Data (`data/`)

### 1. Training Data
- `modelA_train.txt`: ModelA training data
- `modelA_train_clean.txt`: Cleaned data
- `modelA_train_yaml.txt`: YAML format data
- `modelB_train.txt`: ModelB training data

## Tests (`tests/`)

### 1. Unit Tests (`tests/unit/`)
- `test_reasoning_api.py`: Reasoning API tests

### 2. Integration Tests (`tests/integration/`)
- Component integration tests (pending implementation)

### 3. End-to-End Tests (`tests/e2e/`)
- Full pipeline tests (pending implementation)

## Scripts (`scripts/`)

### 1. Utility Scripts
- `clean_data.py`: Data cleaning
- `save_tokenizer.py`: Tokenizer saving
- `test_modelA_parse_yaml.py`: ModelA parse testing
- `update_imports.py`: Import path updates

## Usage Examples

### 1. Basic usage
```python
from core.reasoning_api import ReasoningAPI

# Create API instance
api = ReasoningAPI()

# Solve a problem
result = api.solve("2 + 3 * 4")
print(result["solution"])
print(result["explanation"])
```

### 2. Using custom models
```python
from core.reasoning_api import ReasoningAPI
from models.parser_model.interface import ModelA
from models.solver_model.interface import ModelB

# Load models
modelA = ModelA.load("path/to/modelA")
modelB = ModelB.load("path/to/modelB")

# Create API instance
api = ReasoningAPI(modelA=modelA, modelB=modelB)

# Solve a problem
result = api.solve("Solve: x^2 - 5x + 6 = 0")
```

### 3. Using different reasoning methods
```python
from core.reasoning_api import ReasoningAPI
from core.reasoning.reasoning_chain import ReasoningMethod

api = ReasoningAPI()

# Use Chain-of-Thought
result_cot = api.solve("problem", ReasoningMethod.CHAIN_OF_THOUGHT)

# Use Tree-of-Thought
result_tot = api.solve("problem", ReasoningMethod.TREE_OF_THOUGHT)
```

## Development Guide

### 1. Adding a new solver
1. Create a new solver file in `core/solvers/`
2. Implement the solver function
3. Register the solver in `core/solver_dispatch.py`
4. Add unit tests

### 2. Adding a new tool
1. Create a tool file in the appropriate `tools/` directory
2. Implement the tool interface
3. Integrate the tool in `core/reasoning_api.py`
4. Add unit tests

### 3. Extending the IR schema
1. Extend the IR class in `core/schema/ir_schema.py`
2. Update the parser to support new IR fields
3. Update solvers to handle new IR types
4. Update data generators to produce new data formats

## Performance Optimization

### 1. Caching Strategy
- Implement result caching
- Implement model output caching

### 2. Parallel Processing
- Support multi-problem parallel solving
- Support parallel tool invocation

### 3. Memory Management
- Implement state memory limits
- Implement history cleanup

## Deployment Guide

### 1. Requirements
- Python 3.8+
- Dependencies: see `requirements.txt`
- Model files: download or train to obtain

### 2. Configuration
- Model path configuration
- Tool permission configuration
- Log level configuration

### 3. Monitoring and Logging
- Integrated logging system
- Performance monitoring
- Error tracking

## Future Extensions

### 1. Multi-agent Collaboration
- Implement multi-specialist agent collaboration
- Support inter-agent communication and coordination

### 2. Visual Interface
- Web interface
- Reasoning process visualization
- Interactive debugging

### 3. Domain Expansion
- Physics problem solving
- Chemistry computation
- Engineering problems

## Contributing Guide

1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Push to the branch
5. Create a Pull Request

## License

[Add license information]
