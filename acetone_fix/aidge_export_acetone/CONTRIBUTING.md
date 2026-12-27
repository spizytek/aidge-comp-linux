## Installation

- Python 3.10 required

- Create virtual environment

- Installation:
  ```shell
  pip install -v -e .[test,dev]
  ```

Proxy settings (if needed by your network managing)
- `pip` honors the `http_proxy` and `https_proxy` environement variables 
- Set the proxy for git, e.g.: `git config --global http.proxy http://proxy.onera:80`
- Unset the proxy for git, e.g.: `git config --global --unset http.proxy`

Trouble with Windows means that a WSL/Linux installation should be favoured.


## Organisation

- `aidge_export_acetone/`: Python module (Python source files)
- `include/aidge/`: C++ headers
- `src/`: C++ source files
- `python_binding/`: Python bindings for C++ functions (C++ source files)
- `unit_tests/`: C++ test files

## FAQ

### How do I update the AIDGE packages dependencies?

Some dependencies to the AIDGE core and modules are fixed to specific revisions 
on the *development* branch. While this guarantees a uniform environment across
all installations of this module, it might be useful to update the dependencies
to benefit from the latest AIDGE developments (or move to a stable version).

Updating the AIDGE modules dependencies can be done by modifying the 
`pyproject.toml` at the root of the module.
Dependencies are defined using the [PEP 440](https://peps.python.org/pep-0440/) format:
- `aidge_core` is a mandatory dependency, in the `project.dependencies` section.
- `aidge_onnx` is an optional dependency, used for testing, in the `project.optional-dependencies.test` section.
- `aidge_backend_cpu` is an optional dependency, used for testing, in the `project.optional-dependencies.test` section.


### How do I add an operator to the exporter ?

- Locate the AIDGE reference, which captures the semantics of the operator and available parameters. 
  See https://eclipse.dev/aidge/source/API/Core/operator.html
- Locate the ACETONE template.
  See https://github.com/onera/acetone/tree/main/src/acetone_nnet/templates/layers
  See https://github.com/onera/acetone/tree/main/src/acetone_nnet/generator/layers
- Create a `.jinja` template. 
  Available variables names in: https://eclipse.dev/aidge/source/API/Core/export.html#aidge_core.export_utils.ExportNode
- Register a `ExportNodeCpp`.
  See example for other operator.
  See declaration from CPP exporter for example: https://gitlab.eclipse.org/eclipse/aidge/aidge_export_cpp/-/blob/011d5d3531d8592a3627fdd09d5be57c485f5738/aidge_export_cpp/operators.py
  See https://eclipse.dev/aidge/source/API/Core/export.html#aidge_core.export_utils.ExportNodeCpp
- Add test



