# Aidge Export ACETONE

The aim of this module is to provide an export tool from Aidge to pure C source code, with properties favoring the certification of the code.

This work is primarily based on ACETONE, developed by Iryna de Albuquerque Silva, as the result of her PhD thesis at ONERA, The French Aerospace Lab.
ACETONE is an open source tool, developed with support of ANITI, for code generation of sequential feedforward neural networks trained offline. 
The code generation focuses on semantic preservation and is compatible with the analysis of worst-case inference time.

This module is an adaption of the original program to conform with Aidge standards, in order to become an export module within Aidge, and is developed by Benjamin Lesage, at ONERA.

The generation of certifiable code is one of the contributions of ONERA in the context of the DeepGreen project, aiming to make Aidge a certification-friendly ML tool for embeded aeronautical critical systems.

A reference to ACETONE concept can be found in the ECRTS'22 paper  ["ACETONE: Predictable programming framework for ML applications in safety-critical systems"](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ECRTS.2022.3).

The original package repository is [acetone-nnet](https://pypi.org/project/acetone-nnet/). 

## Requirements

Minimally `aidge_core` and `aidge_backend_cpu`.
  
## Install

To install `aidge_export_acetone` module, the recommended way is from the gitlab sources:

```
pip install "git+https://gitlab.eclipse.org/eclipse/aidge/aidge_export_acetone.git"
```

Or to contribute to the project, clone the repository and perform a developement install:
```
pip install -e .[dev,test]
```

Consider generating stubs to help your IDE auto-complete Aidge module types:
```
pip install pybind11-stubgen
pybind11-stubgen  aidge_core.aidge_core

```

## Usage

To use `aidge_export_acetone` module, you have to import the module in python and call the aidge export function. 
This function takes as argument the name of the export folder and the reference to the Aidge *graphview* of your model.

```
import aidge_core
import aidge_backend_cpu
import aidge_onnx
import aidge_export_acetone

my_model = aidge_onnx.load_onnx("my_model.onnx")
my_model.compile(
    backend=aidge_export_acetone.ExportLibAcetone._name,
    datatype=aidge_core.dtype.float32,
    dims=[my_input_shape],
)
my_scheduler = aidge_core.SequentialScheduler(my_model)
my_scheduler.generate_scheduling()

aidge_export_acetone.export.scheduler_export(
    my_scheduler,
    "my_export_folder_name",
    aidge_export_acetone.ExportLibAcetone,
    memory_manager=aidge_core.mem_info.generate_optimized_memory_info,
    memory_manager_args={"wrapping": False},
)

aidge_export_acetone.export.generate_main_display_output(
    "my_export_folder_name",
    my_model,
    [my_input_tensor],
)

``` 
The export provides a Makefile for compiling.


## Status

The Exporter does support a number of operators to various degrees of maturity.
The following table provides an overview of operator support,
and the results of testing against the Aidge CPU backend (the reference),
and the Aidge CPP exporter (a sanity check).
Each comparison test uses the strategy defined for the operator to generate 
appropriate tests.
Note that your actual mileage may vary based on inputs values, shapes, and parameters used for the operators.

| Operator               | Match Aidge <br> CPU Backend | Match Aidge <br> CPP Export |
|------------------------|------------------------------|-----------------------------|
| Abs                    | ✅                            | ❌$^{(1)}$                   |
| Add                    | ✅                            | ✅                           |
| Cast                   | ✅                            | ✅                           |
| Clip                   | ✅                            | ❌$^{(2)}$                   |
| Concat                 | ✅                            | ❌$^{(3)}$                   | 
| Conv2D                 | ✅                            | ❌$^{(3)}$                   |
| Div                    | ✅                            | ❌$^{(3)}$                   |
| Exp                    | ✅                            | ❌$^{(2)}$                   | 
| FC                     | ❌$^{(0)}$                    | ❌                           |
| Flatten                | ❌$^{}$                       | ❌                           |
| Global Average Pooling | ❌                            | ❌                           |
| LeakyReLU              | ✅                            | ✅                           |
| Ln                     | ❌                            | ❌                           |
| MatMul                 | ✅                            | ❌$^{(4)}$                   |
| Max                    | ✅                            | ✅                           |
| Max Pooling            | ✅                            | ❌$^{(0)}$                   |
| Min                    | ✅                            | ✅                           |
| Mul                    | ✅                            | ✅                           |
| Neg                    | ✅                            | ❌                           |
| Pad                    | ✅                            | ❌                           |
| Pow                    | ✅                            | ✅                           |
| Reduce Mean            | (✅)                          | ✅                           |
| Reduce Sum             | (✅)                          | ✅                           |
| ReLU                   | ✅                            | ✅                           |
| Reshape                | ✅                            | ✅                           |
| Resize                 | ✅                            | ❌                           | 
| Shape                  | ✅                            | ❌                           |
| Sigmoid                | ✅                            | ✅                           |
| Slice                  | ✅                            | ✅                           |
| SoftMax                | ✅                            | ❌                           |
| SoftPlus               | ✅                            | ❌                           |
| Split                  | ❌                            | ❌                           |
| Sqrt                   | ✅                            | ✅                           |
| Squeeze                | ✅                            | ❌                           |
| Sub                    | ✅                            | ✅                           |
| Tanh                   | ✅                            | ✅                           | 
| TopK                   | ✅                            | ❌                           |
| Transpose              | ✅                            | ❌                           |
| Unsqueeze              | ✅                            | ❌                           |
| Where                  | ✅                            | ❌                           |


Legend:
- ✅ : OK
- (✅): OK with expanded numerical tolerance
- ❌ : Not OK
- $^{(0)}$: value mismatch
- $^{(1)}$: timeout
- $^{(2)}$: compilation error
- $^{(3)}$: output shape mismatch
- $^{(4)}$: segfault
