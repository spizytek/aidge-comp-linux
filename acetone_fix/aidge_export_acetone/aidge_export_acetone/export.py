"""Code generation routines for supporting source files."""

import math
import os

from collections import namedtuple
from collections.abc import Callable
from pathlib import Path
from typing import Any

import aidge_core as ai
import aidge_core.export_utils as au
import numpy as np


def export_literal(value: Any, dtype: np.dtype | ai.dtype):
    match dtype:
        case np.float32 | ai.dtype.float32:
            if math.isnan(value):
                return "NAN"
            elif math.isinf(value):
                return "-INFINITY" if value < 0 else "INFINITY"
            return float.hex(float(value)).replace("0000000p", "p")
        case np.bool | ai.dtype.boolean:
            if value:
                return "true"
            else:
                return "false"
        case (
            np.int64
            | np.int32
            | np.int16
            | np.int8
            | np.uint32
            | np.uint16
            | np.uint8
            | np.uint64
            | ai.dtype.int64
            | ai.dtype.int32
            | ai.dtype.int16
            | ai.dtype.int8
            | ai.dtype.uint64
            | ai.dtype.uint32
            | ai.dtype.uint16
            | ai.dtype.uint8
        ):
            return f"{value}"
        case _:
            raise ValueError(
                f"Unsupported value dtype '{dtype}' in conversion of '{value}' to C literal"
            )


def _get_data_bytesize(dtype: ai.dtype) -> int:
    match dtype:
        case ai.dtype.float64 | ai.dtype.int64 | ai.dtype.uint64:
            return 8
        case ai.dtype.float32 | ai.dtype.int32 | ai.dtype.uint32:
            return 4
        case ai.dtype.float16 | ai.dtype.int16 | ai.dtype.uint16:
            return 2
        case ai.dtype.int8 | ai.dtype.uint8 | ai.dtype.boolean:
            return 1
        case _:
            msg = f"Unsupported dtype {dtype}"
            raise RuntimeError(msg)


def _mem_info_to_bytes(peak_mem: int | list[int], mem_info: dict) -> int:
    """Convert peak_mem and mem_info offsets to bytes.

    generate_optimized_memory_info already works in bytes, but
    compute_default_mem_info counts elements.
    """
    if isinstance(peak_mem, list):
        peak_mem = max(peak_mem)

    # Producers are exported as parameters, not in mem
    buffers = []
    for node, infos in mem_info.items():
        if node.type() == "Producer":
            continue
        for i, info in enumerate(infos):
            t = node.get_operator().get_output(i)
            datasize = _get_data_bytesize(t.dtype)
            buffers.append((node, info, math.prod(t.dims) * datasize, datasize))

    # Sizes in elements: use the largest datatype for every element
    if any(info["size"] < nbytes for _, info, nbytes, _ in buffers):
        peak_datasize = max(datasize for *_, datasize in buffers)
        peak_mem *= peak_datasize
        for _, info, _, _ in buffers:
            info["offset"] *= peak_datasize
            info["size"] *= peak_datasize

    for node, info, nbytes, _ in buffers:
        if info["offset"] + nbytes > peak_mem:
            msg = f"Output of {node.name()} does not fit in mem ({peak_mem} bytes)"
            raise RuntimeError(msg)
    return peak_mem


def generate_main_inference_time(
    export_folder: str | Path,
    graph_view: ai.GraphView,
    nb_iterations,
    nb_warmup,
    inputs_tensor: list[ai.Tensor] | None = None,
) -> None:
    """Generate a C++ file to manage the forward pass of a model using the given graph structure.

    This function extracts details from the :py:class:`aidge_core.graph_view` object, including input and output node names, data types,
    and tensor sizes. It uses this data to populate a C++ file template (`main.jinja`), creating a file (`main.c`)
    that call the `model_forward` function, which handles data flow and processing for the exported model.

    This function also generate files containing input tensor if they have been set.

    :param export_folder: Path to the folder where the generated C++ file (`main.c`) will be saved.
    :type export_folder: str
    :param graph_view: An instance of :py:class:`aidge_core.graph_view`, providing access to nodes and
                       ordered input/output data within the computational graph.
    :type graph_view: aidge_core.graph_view
    :param inputs_tensor: **For future** argument to provide tensor to use in the main function, not implemented yet!
    :type inputs_tensor: None
    :raises RuntimeError: If there is an inconsistency in the output arguments (names, data types, sizes),
                          indicating an internal bug in the graph representation.
    """
    raise NotImplementedError(
        "Direct copy from aidge_core, needs adaptation and template"
    )
    export_folder = Path(export_folder)
    outputs_name: list[str] = []
    outputs_dtype: list[str] = []
    outputs_size: list[int] = []
    inputs_name: list[str] = []
    gv_inputs: list[tuple[ai.Node, int]] = graph_view.get_ordered_inputs()
    gv_outputs: list[tuple[ai.Node, int]] = graph_view.get_ordered_outputs()

    inputs_tensor_id = 0

    # Generate input file(s)
    for in_node, in_idx in gv_inputs:
        in_node_input, in_node_input_idx = in_node.input(in_idx)
        in_name = (
            f"{in_node.name()}_input_{in_idx}"
            if in_node_input is None
            else f"{in_node_input.name()}_output_{in_node_input_idx}"
        )

        # Ignore optional inputs
        if (
            in_node.get_operator().is_optional_input(in_idx)
            and in_node.get_operator().get_input(in_idx) == None
        ):
            continue

        # If inputs_tensor is not defined, take the inputs of the graph
        if inputs_tensor is None:
            input_tensor = in_node.get_operator().get_input(in_idx)

        else:
            input_tensor = inputs_tensor[inputs_tensor_id]
            inputs_tensor_id += 1

        # Generate the input
        ## For the forward call in the main file
        inputs_name.append(in_name)

        ## Generate the input file
        generate_input_file(
            export_folder=str(export_folder / "data"),
            array_name=in_name,
            tensor=input_tensor,
        )

    for out_node, out_id in gv_outputs:
        outputs_name.append(f"{out_node.name()}_output_{out_id}")
        out_tensor = out_node.get_operator().get_output(out_id)
        outputs_dtype.append(au.data_conversion.aidge2c(out_tensor.dtype))
        outputs_size.append(out_tensor.size)

    if len(outputs_name) != len(outputs_dtype) or len(outputs_name) != len(
        outputs_size
    ):
        raise RuntimeError(
            "FATAL: Output args list does not have the same length this is an internal bug."
        )

    ROOT = Path(__file__).resolve().parent
    au.generate_file(
        str(export_folder / "main.c"),
        str(ROOT / "templates" / "main_benchmark_inference_time.jinja"),
        func_name="model_forward",
        inputs_name=inputs_name,
        outputs_name=outputs_name,
        outputs_dtype=outputs_dtype,
        outputs_size=outputs_size,
        nb_iterations=nb_iterations,
        nb_warmup=nb_warmup,
    )


def generate_main_display_output(
    export_folder: str | Path,
    graph_view: ai.GraphView,
    inputs_tensor: list[ai.Tensor] | None = None,
) -> None:
    """
    Generate a C++ file to manage the forward pass of a model using the given graph structure.

    This function extracts details from the :py:class:`aidge_core.graph_view` object, including input and output node names, data types,
    and tensor sizes. It uses this data to populate a C++ file template (`main.jinja`), creating a file (`main.c`)
    that call the `model_forward` function, which handles data flow and processing for the exported model.

    This function also generate files containing input tensor if they have been set.

    :param export_folder: Path to the folder where the generated C++ file (`main.c`) will be saved.
    :type export_folder: str
    :param graph_view: An instance of :py:class:`aidge_core.graph_view`, providing access to nodes and
                       ordered input/output data within the computational graph.
    :type graph_view: aidge_core.graph_view
    :param inputs_tensor: **For future** argument to provide tensor to use in the main function, not implemented yet!
    :type inputs_tensor: None
    :raises RuntimeError: If there is an inconsistency in the output arguments (names, data types, sizes),
                          indicating an internal bug in the graph representation.
    """
    export_folder = Path(export_folder)
    outputs_name: list[str] = []
    outputs_dtype: list[str] = []
    outputs_size: list[int] = []
    inputs_name: list[str] = []
    inputs_dtype: list[str] = []
    gv_inputs: list[tuple[ai.Node, int]] = graph_view.get_ordered_inputs()
    gv_outputs: list[tuple[ai.Node, int]] = graph_view.get_ordered_outputs()

    inputs_tensor_id = 0

    # Generate input file(s)
    for in_node, in_idx in gv_inputs:
        in_node_input, in_node_input_idx = in_node.input(in_idx)
        in_name = (
            f"{in_node.name()}_input_{in_idx}"
            if in_node_input is None
            else f"{in_node_input.name()}_output_{in_node_input_idx}"
        )

        # Ignore optional inputs
        if (
            in_node.get_operator().is_optional_input(in_idx)
            and in_node.get_operator().get_input(in_idx) == None
        ):
            continue

        # If inputs_tensor is not defined, take the inputs of the graph
        if inputs_tensor is None:
            input_tensor = in_node.get_operator().get_input(in_idx)

        else:
            input_tensor = inputs_tensor[inputs_tensor_id]
            inputs_tensor_id += 1

        # Generate the input
        ## For the forward call in the main file
        inputs_name.append(in_name)
        inputs_dtype.append(au.data_conversion.aidge2c(input_tensor.dtype))

        ## Generate the input file
        generate_input_file(
            export_folder=str(export_folder / "data"),
            array_name=in_name,
            tensor=input_tensor,
        )

    for out_node, out_id in gv_outputs:
        outputs_name.append(f"{out_node.name()}_output_{out_id}")
        out_tensor = out_node.get_operator().get_output(out_id)
        outputs_dtype.append(au.data_conversion.aidge2c(out_tensor.dtype))
        outputs_size.append(out_tensor.size)

    if len(outputs_name) != len(outputs_dtype) or len(outputs_name) != len(
        outputs_size
    ):
        raise RuntimeError(
            "FATAL: Output args list does not have the same length this is an internal bug."
        )

    ROOT = Path(__file__).resolve().parent
    au.generate_file(
        str(export_folder / "src" / "libdnn.c"),
        str(ROOT / "templates" / "libdnn.c.jinja"),
        func_name="model_forward",
        inputs_name=inputs_name,
        inputs_dtype=inputs_dtype,
        outputs_name=outputs_name,
        outputs_dtype=outputs_dtype,
        outputs_size=outputs_size,
    )
    au.generate_file(
        str(export_folder / "include" / "libdnn.h"),
        str(ROOT / "templates" / "libdnn.h.jinja"),
        func_name="model_forward",
        inputs_name=inputs_name,
        inputs_dtype=inputs_dtype,
        outputs_name=outputs_name,
        outputs_dtype=outputs_dtype,
        outputs_size=outputs_size,
    )


    ROOT = Path(__file__).resolve().parent
    au.generate_file(
        str(export_folder / "main.c"),
        str(ROOT / "templates" / "main_display_output.jinja"),
        func_name="model_forward",
        inputs_name=inputs_name,
        outputs_name=outputs_name,
        outputs_dtype=outputs_dtype,
        outputs_size=outputs_size,
    )



def generate_input_file(
    export_folder: str,
    array_name: str,
    tensor: ai.Tensor,
    template_path: str = None,
):

    # If directory doesn't exist, create it
    if not os.path.exists(export_folder):
        os.makedirs(export_folder)
    print(f"gen : {export_folder}/{array_name}.h")
    ROOT = Path(__file__).resolve().parent

    if tensor.impl:
        fallback_tensor = ai.Tensor()
        tensor_host = tensor.ref_from(fallback_tensor, "cpu")
        au.generate_file(
            file_path=f"{export_folder}/{array_name}.h",
            template_path=(
                str(ROOT / "templates" / "c_data.jinja")
                if template_path is None
                else template_path
            ),
            dims=tensor.dims,
            size=tensor.size,
            data_t=au.aidge2c(tensor.dtype),
            name=array_name,
            values=zip(
                range(tensor.size),
                map(lambda v: export_literal(v, tensor.dtype), tensor_host),
            ),
        )
    else:
        au.generate_file(
            file_path=f"{export_folder}/{array_name}.h",
            template_path=(
                str(ROOT / "templates" / "c_data.jinja")
                if template_path is None
                else template_path
            ),
            dims=tensor.dims,
            data_t=au.aidge2c(tensor.dtype),
            name=array_name,
            values=[],
        )


def generate_libdnn(
    export_folder: str | Path,
    outputs_name:  list[str] = None,
    outputs_dtype: list[str] = None,
    inputs_name:   list[str] = None,
    inputs_dtype:  list[str] = None,
    model_forward_func_name : str = "model_forward"
) -> None:
    """
    Generate a C++ file wrapper to export, in a dynamic library (.so / .dll) the forward pass of a model using the given graph structure.

    This function extracts details from the :py:class:`aidge_core.graph_view` object, including input and output node names, data types,
    and tensor sizes. It uses this data to populate a C++ file template (`libdnn.jinja`), creating files (`libdnn.c`, `libdnn.h`)
    that call the `model_forward` function, which handles data flow and processing for the exported model.

    :param export_folder: Path to the folder where `src/libdnn.c` and `include/libdnn.h` will be saved.
    :type export_folder: str
    """
    
    export_folder = Path(export_folder)

    ROOT = Path(__file__).resolve().parent
    au.generate_file(
        str(export_folder / "dnn" / "src" / "libdnn.c"),
        str(ROOT / "templates" / "libdnn.c.jinja"),
        func_name=model_forward_func_name,
        inputs_name=inputs_name,
        outputs_name=outputs_name,
        inputs_dtype=outputs_dtype,
        outputs_dtype=outputs_dtype
    )
    au.generate_file(
        str(export_folder / "dnn" / "include" / "libdnn.h"),
        str(ROOT / "templates" / "libdnn.h.jinja"),
        func_name=model_forward_func_name,
        inputs_name=inputs_name,
        outputs_name=outputs_name,
        inputs_dtype=outputs_dtype,
        outputs_dtype=outputs_dtype
    )


_NodeForwardInfo = namedtuple(
    "_NodeForwardInfo",
    [
        "op",
        "configs",
        "actions",
    ],
)


def _export_node_forward(
    node: ai.Node,
    mem_info: list[dict],  # FIXME What is the type of a mem_info
    dnn_folder: Path,
    export_lib: au.ExportLib | None = None,
) -> _NodeForwardInfo:
    if export_lib is not None and node.get_operator().backend() == "":
        ai.Log.debug(
            f"Setting backend {export_lib._name} to {node.name()}[{node.type()}]."
        )
        node.get_operator().set_backend(export_lib._name)

    op_impl = node.get_operator().get_impl()
    if op_impl is None:
        raise RuntimeError(
            f"Operator {node.name()}[{node.type()}] doesn't have an implementation."
        )
    if not isinstance(op_impl, au.ExportLib):
        raise RuntimeError(
            f"Operator {node.name()}[{node.type()}] doesn't have an exportable backend ({op_impl}): {op_impl.backend()}."
        )

    # Get operator current specs
    required_specs = op_impl.get_required_spec()
    # Get specs of the implementation that match current specs
    specs = op_impl.get_best_match(required_specs)
    # Retrieve said implementation
    export_node = op_impl.get_export_node(specs)

    if export_node is None:
        raise RuntimeError(
            f"Could not find export node for {node.name()}[{node.type()}] with specs {required_specs}.\n\nAvailable specs are: {op_impl.get_available_impl_specs()}"
        )
    # Instanciate ExportNode
    op = export_node(node, mem_info)

    return _NodeForwardInfo(
        op=op,
        configs=op.export(dnn_folder),
        actions=op.forward(),
    )


def scheduler_export(
    scheduler: ai.Scheduler,
    export_folder_path: str | Path,
    export_lib: au.ExportLib | None = None,
    memory_manager: Callable | None = None,
    memory_manager_args: dict[str, Any] | None = None,
    *,
    dev_mode: bool = False,
) -> None:
    """Generate C forward function for scheduler.

    This function generates files for a given computation graph, including forward-pass functions,
    configuration headers, and the main API entry point for the exported model.
    It requires a memory manager to allocate resources, and optionally an `ExportLib` instance to handle backend configurations for node operators.


    1. **Export Preparation**:
        - Initializes export and DNN folders, checking that required memory management functions are defined.
        - Retrieves peak memory usage and memory details for each node using the `memory_manager`.

    2. **Configuration Generation**:
        - Iterates over nodes scheduled by `scheduler`, configuring backends if `export_lib` is specified.
        - Exports configuration headers and forward-pass actions for each node by invoking `op.export()` and `op.forward()`, appending these to `list_configs` and `list_actions`, respectively.
        - Collects information on input and output nodes, including their names, data types, and sizes.

    3. **Code Generation**:
        - Defines the forward-pass function, `model_forward`, with inputs and outputs based on node attributes.
        - Generates the following files:

            - **forward.cpp**: Implements the model forward pass using templates, applying configurations and actions for each node.

            - **forward.hpp**: Exports the forward API, defining inputs and outputs.

            - **main.cpp**: Main entry file, serving as the model's forward-pass interface.

    4. **Static File Export (Optional)**:
        - If `export_lib` is specified, static files are copied to the export folder based on `export_lib` specifications.


    :param scheduler: Scheduler instance managing the computation graph. Uses `graph_view` and `get_sequential_static_scheduling` methods to retrieve the computation graph layout and ordered nodes.
    :type scheduler: aidge_core.Scheduler
    :param export_folder_path: Path to the folder where the generated export files will be saved. Creates this folder, along with subdirectories for model and source files.
    :type export_folder_path: str
    :param export_lib: Library providing the backend implementation for node operators. Defaults to None. If provided, each node's backend is set to the library's name.
    :type export_lib: ExportLib, optional
    :param memory_manager: Function for managing memory allocation. It should take `scheduler` and optional `memory_manager_args` as parameters, returning `peak_mem` (peak memory usage) and `mem_info` (memory details for each node). Defaults to `aidge_core.mem_info.generate_optimized_memory_info`.
    :type memory_manager: callable, optional
    :param memory_manager_args: Additional arguments passed to `memory_manager`. Defaults to an empty dictionary.
    :type memory_manager_args: dict, optional
    :param dev_mode: Wether or not the developer mode is enabled. If enabled, the export files
                     will be symlinks from the aidge export module. Therefore, modifying
                     a file within the export will change the module as well.
                     The dev_mode flag is also passed to the forward jinja templates to allow export
                     customization (ie. Adding a debug mode for instance).
    :type dev_mode: bool, optional
    """
    export_folder = Path(export_folder_path).absolute()
    export_folder.mkdir(parents=True, exist_ok=True)

    dnn_folder = export_folder / "dnn"
    dnn_folder.mkdir(parents=True, exist_ok=True)

    if memory_manager_args is None:
        memory_manager_args = {}

    if memory_manager is None:
        memory_manager = ai.mem_info.generate_optimized_memory_info
        memory_manager_args.setdefault("wrapping", False)
    peak_mem, mem_info = memory_manager(scheduler, **memory_manager_args)
    peak_mem = _mem_info_to_bytes(peak_mem, mem_info)

    # List of function call for forward.cpp
    list_actions: list[str] = []
    # List of headers for forward.cpp
    list_configs: list[str] = []
    # List of headers for forward.hpp
    list_libraries: list[str] = []

    # List of aidge_core.Node ordered by scheduler
    list_forward_nodes: list[ai.Node] = scheduler.get_sequential_static_scheduling()
    export_nodes: dict[ai.Node, ai.ExportNode] = {}

    # Identify and collect exporter per node
    for n, node in enumerate(list_forward_nodes):
        i = _export_node_forward(
            node,
            mem_info[node],
            dnn_folder,
            export_lib,
        )
        export_nodes[node] = i.op
        list_configs += i.configs
        list_actions += i.actions
        # Generate code to display intermediate tensors
        if dev_mode:
            # Add required imports
            ROOT = Path(__file__).resolve().parent
            if "<stdio.h>" not in list_configs:
                list_configs.extend(["<stdio.h>", "<stdint.h>"])
            t: ai.Tensor
            for t in range(node.get_operator().nb_outputs()):
                # FIXME Find better way to get tensor info for template
                if hasattr(i.op, "get_tensor_fragment"):
                    y = i.op.get_tensor_fragment(t, is_input=False)
                    action = au.code_generation.generate_str(
                        ROOT / "templates" / "debug_display_tensor.jinja",
                        index=n,
                        node=node.name(),
                        Y=y,
                        format=y.cformat,
                    )
                    list_actions.append(action)

    gv_inputs: list[tuple[ai.Node, int]] = scheduler.graph_view().get_ordered_inputs()
    gv_outputs: list[tuple[ai.Node, int]] = scheduler.graph_view().get_ordered_outputs()

    inputs_name: list[str] = []
    inputs_dtype: list[str] = []
    outputs_name: list[str] = []
    outputs_dtype: list[str] = []

    cstdint_types = [
        ai.dtype.int64,
        ai.dtype.int32,
        ai.dtype.int16,
        ai.dtype.int8,
        ai.dtype.uint64,
        ai.dtype.uint32,
        ai.dtype.uint16,
        ai.dtype.uint8,
    ]

    cbool_types = [
        ai.dtype.boolean,
    ]

    for in_node, in_idx in gv_inputs:
        if in_node.get_operator().get_input(in_idx) is not None:
            op = export_nodes[in_node]
            inputs_name.append(op.attributes["in_name"][in_idx])
            inputs_dtype.append(op.attributes["in_cdtype"][in_idx])
            if op.attributes["in_dtype"][in_idx] in cstdint_types:
                list_libraries += ["<stdint.h>"]
            elif op.attributes["in_dtype"][in_idx] in cbool_types:
                list_libraries += ["<stdbool.h>"]
            elif op.attributes["in_dtype"][in_idx] != ai.get_underlying_type(
                op.attributes["in_dtype"][in_idx]
            ):
                list_libraries += ["utils/cpp/typedefs.hpp"]

    for out_node, out_idx in gv_outputs:
        op = export_nodes[out_node]
        outputs_name.append(op.attributes["out_name"][out_idx])
        outputs_dtype.append(op.attributes["out_cdtype"][out_idx])
        if op.attributes["out_dtype"][out_idx] in cstdint_types:
            list_libraries += ["<stdint.h>"]
        elif op.attributes["out_dtype"][out_idx] in cbool_types:
            list_libraries += ["<stdbool.h>"]
        elif op.attributes["out_dtype"][out_idx] != ai.get_underlying_type(
            op.attributes["out_dtype"][out_idx]
        ):
            list_libraries += ["utils/cpp/typedefs.hpp"]

    func_name = "model_forward"
    ROOT = Path(__file__).resolve().parent

    forward_template = str(ROOT / "templates" / "forward.jinja")
    if export_lib.forward_template != None:
        forward_template = export_lib.forward_template

    list_node_names = []
    for node in list_forward_nodes:
        if node.type() != "Producer":
            list_node_names.append(node.name())

    # Convert Path to str
    header_set = {str(header) for header in list_configs}

    au.generate_file(
        str(dnn_folder / "src" / "forward.c"),
        forward_template,
        func_name=func_name,
        headers=header_set,
        actions=list_actions,
        mem_section=export_lib.mem_section,
        peak_mem=peak_mem,
        inputs_name=inputs_name,
        inputs_dtype=inputs_dtype,
        outputs_name=outputs_name,
        outputs_dtype=outputs_dtype,
        dev_mode=dev_mode,
        list_node_names=list_node_names,
    )

    forward_header_template = str(ROOT / "templates" / "forward_header.jinja")
    if export_lib.forward_header_template is not None:
        forward_header_template = export_lib.forward_header_template

    # Generate dnn API
    au.generate_file(
        str(dnn_folder / "include" / "forward.h"),
        forward_header_template,
        libraries=set(list_libraries),
        func_name=func_name,
        inputs_name=inputs_name,
        inputs_dtype=inputs_dtype,
        outputs_name=outputs_name,
        outputs_dtype=outputs_dtype,
        dev_mode=dev_mode,
    )

    if export_lib is not None:
        # Copy all static files in the export
        for source, destination in export_lib.static_files.items():
            au.copy_file(source, str((export_folder / destination).resolve()), dev_mode)

        # Copy all static folders in the export
        for source, destination in export_lib.static_folders.items():
            au.copy_folder(
                source, str((export_folder / destination).resolve()), dev_mode
            )
