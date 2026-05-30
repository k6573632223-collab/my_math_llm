# My Math LLM

A four-layer mathematical reasoning system designed to solve math problems with explainable reasoning.

## Features

- **Four-layer architecture**: Infrastructure Layer -> Model Layer -> Reasoning Layer -> Application Layer
- **Explainable reasoning**: Supports Chain-of-Thought, Tree-of-Thought, and other reasoning methods
- **Tool-enhanced**: Integrated safe calculator, Python executor, and other tools
- **State management**: Full reasoning state tracking and consistency checking
- **Explanation generation**: Automatically generates detailed explanations of the reasoning process
- **Local execution**: Runs on local environment

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

### Basic usage

```python
from core.reasoning_api import ReasoningAPI

# Create API instance
api = ReasoningAPI()

# Solve a math problem
result = api.solve("2 + 3 * 4")

print(f"Problem: {result['problem']}")
print(f"Solution: {result['solution']}")
print(f"Explanation: {result['explanation']['sections']['Problem Understanding']}")
```

### Using custom models

```python
from core.reasoning_api import ReasoningAPI
from models.parser_model.interface import ModelA
from models.solver_model.interface import ModelB

# Load models
modelA = ModelA.load("path/to/modelA")
modelB = ModelB.load("path/to/modelB")

# Create API instance
api = ReasoningAPI(modelA=modelA, modelB=modelB)

# Solve complex problems
result = api.solve("Solve the system: x + y = 10, x - y = 2")
```

## Project structure

```
my_math_llm/
├── core/                    # Reasoning layer core
│   ├── schema/             # Data structures
│   ├── reasoning/          # Reasoning chain system
│   ├── state/              # State management
│   ├── explainability/     # Explanation layer
│   ├── parsers/            # Input parsing
│   └── solvers/            # Solvers
├── models/                 # Model layer
│   ├── parser_model/       # ModelA
│   └── solver_model/       # ModelB
├── tools/                  # Tool layer
│   ├── calculators/        # Calculator
│   ├── executors/          # Executors
│   ├── parsers/            # Parsing tools
│   └── utils/              # Utility utilities
├── inference/              # Inference pipeline
├── training/               # Training
├── data/                   # Data
├── data_generation/        # Data generation
├── tests/                  # Tests
├── docs/                   # Documentation
├── logs/                   # Logs
└── scripts/                # Scripts
```

## Supported math types

1. **Arithmetic**: basic operations, exponentiation, square roots, etc.
2. **Equation solving**: linear, quadratic, polynomial equations
3. **Systems of equations**: linear and nonlinear systems
4. **Geometry problems**: area, volume, distance, angle calculations
5. **Word problems**: real-world problems described in text

## Reasoning methods

- **Chain-of-Thought (CoT)**: Chain-based reasoning
- **Tree-of-Thought (ToT)**: Tree-based reasoning
- **State-of-Thought (SoT)**: State-based reasoning
- **Step-by-Step**: Sequential reasoning

## Tool integration

### Safe Calculator
```python
from tools.calculators.safe_calculator import SafeCalculator

calculator = SafeCalculator()
result = calculator.evaluate("2 + 3 * sin(pi/2)")
```

### State Manager
```python
from core.state.state_manager import StateManager

manager = StateManager()
state_id = manager.create_state({"x": 10, "y": 20}, "Initial state")
```

### Explanation Generator
```python
from core.explainability.explainability_layer import ExplainabilityLayer

explainer = ExplainabilityLayer()
explanation = explainer.generate_explanation(reasoning_chain, solver_result)
```

## Tests

Run unit tests:

```bash
python -m unittest discover tests/unit/
```

Run integration tests:

```bash
python -m pytest tests/integration/
```

## Documentation

Architecture docs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Development guide

### Adding a new solver

1. Create a new solver file in `core/solvers/`
2. Implement the solver function
3. Register the solver in `core/solver_dispatch.py`
4. Add unit tests

### Adding a new tool

1. Create a tool file in the appropriate `tools/` directory
2. Implement the tool interface
3. Integrate the tool in `core/reasoning_api.py`
4. Add unit tests

## Performance optimization

- **Caching strategy**: Implement result caching and model output caching
- **Parallel processing**: Support multi-problem parallel solving
- **Memory management**: Implement state memory limits and history cleanup

## Deployment

### Requirements
- Python 3.8+
- Dependencies: see `requirements.txt`
- Model files: download or train to obtain

### Configuration
- Model path configuration
- Tool permission configuration
- Log level configuration

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Push to the branch
5. Create a Pull Request

## License

[Add license information]

## Contact

[Add contact information]

## Acknowledgements

[Add acknowledgements]
