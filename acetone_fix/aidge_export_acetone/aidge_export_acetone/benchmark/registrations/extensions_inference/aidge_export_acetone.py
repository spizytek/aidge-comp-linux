"""
Copyright (c) 2023 CEA-List

This program and the accompanying materials are made available under the
terms of the Eclipse Public License 2.0 which is available at
http://www.eclipse.org/legal/epl-2.0.

SPDX-License-Identifier: EPL-2.0
"""

import contextlib
from pathlib import Path
import os
from shutil import rmtree
from subprocess import run
from typing import TYPE_CHECKING

import numpy as np

import aidge_core
import aidge_backend_cpu
import aidge_export_acetone
from aidge_export_acetone.export import (
    generate_main_display_output,
    scheduler_export,
    generate_main_inference_time,
)
import aidge_onnx
import aidge_export_cpp

if TYPE_CHECKING:
    from aidge_benchmark import NamedTensor


def _prepare_model_scheduler_inputs(
    model: aidge_core.GraphView,
    inputs: list["NamedTensor"],
) -> tuple[
    aidge_core.GraphView,
    aidge_core.SequentialScheduler,
    list[aidge_core.Tensor],
]:
    # load and set up the model
    model_prepared = model.clone()

    model_prepared.set_backend("cpu")

    # create input Tensor list for the GraphView
    ordered_inputs: list[aidge_core.Tensor | None] = [
        aidge_core.Tensor(i.array) if i.array is not None else None for i in inputs
    ]
    for t in ordered_inputs:
        if t is not None:
            t.set_backend("cpu")

    # set inputs for the export
    for i, inp in enumerate(model_prepared.get_ordered_inputs()):
        if i >= len(ordered_inputs):
            break
        # if a non-optional input is None, raise an error
        if ordered_inputs[i] is None:
            if inp[0].get_operator().is_optional_input(inp[1]):
                continue
            raise AssertionError("Required input is None")
        inp[0].get_operator().associate_input(i, ordered_inputs[i])

    # check model format
    input_node, _ = model_prepared.get_ordered_inputs()[0]
    model_format = input_node.get_operator().get_output(0).dformat
    if model_format != aidge_core.dformat.nchw:
        # model not in the right format
        # propagate dimensions to switch format later (for Pad, Reshape op)
        for i, inp in enumerate(model_prepared.get_ordered_inputs()):
            # Skip extraneous/optional inputs
            if i >= len(ordered_inputs):
                break
            if ordered_inputs[i] is None:
                continue
            # we suppose the input was given in the same format as the model
            input_node.get_operator().get_input(i).to_dformat(model_format)
        model_prepared.forward_dims(allow_data_dependency=True)

    if model_format != aidge_core.dformat.nchw:
        model_prepared.set_dataformat(aidge_core.dformat.nchw)
        # now, we can set NCHW format
        for i, inp in enumerate(model_prepared.get_ordered_inputs()):
            # Skip extraneous/optional inputs
            if i >= len(ordered_inputs):
                break
            if ordered_inputs[i] is None:
                continue
            # we suppose the input was given in the same format as the model
            input_node.get_operator().get_input(i).to_dformat(aidge_core.dformat.nchw)

    model_prepared.set_backend(aidge_export_acetone.ExportLibAcetone._name)
    # FIXME Restore once the issue with the Split is sorted.
    # aidge_core.adapt_to_backend(model_prepared)
    # FIXME Remove this line when adapt_fc_params_format fixes its format issue
    # aidge_core.adapt_fc_params_format(model_prepared)
    model_prepared.forward_dims(
        allow_data_dependency=True,
        dims=[t.dims if t is not None else [] for t in ordered_inputs],
    )

    scheduler = aidge_core.SequentialScheduler(model_prepared)
    scheduler.generate_scheduling()
    # aidge_export_cpp.export_utils.set_nodes_names(scheduler)

    return model_prepared, scheduler, ordered_inputs


def measure_inference_time(
    model: aidge_core.GraphView,
    inputs: list["NamedTensor"],
    *,
    nb_warmup: int = 10,
    nb_iterations: int = 50,
    **kwargs,
) -> list[float]:
    model_prepared, scheduler, _ = _prepare_model_scheduler_inputs(model, inputs)

    # for ordered_input in ordered_inputs:
    # ordered_input.set_backend("cpu")
    operator_type: str = (
        model_prepared.get_ordered_outputs()[0][0].get_operator().type()
    )

    output_dir = Path(f"{operator_type.lower()}_test_export_cpp")
    with open("/dev/null", "w") as f, contextlib.redirect_stdout(f):
        scheduler_export(
            scheduler,
            output_dir,
            aidge_export_acetone.ExportLibAcetone,
            memory_manager=aidge_core.mem_info.generate_optimized_memory_info,
            memory_manager_args={"wrapping": False},
        )
        generate_main_inference_time(
            output_dir, model_prepared, nb_iterations, nb_warmup
        )

    with open("/dev/null", "w") as f, contextlib.redirect_stdout(f):
        run(["make"], cwd=output_dir, stdout=f)

    timings_str = run(f"./{output_dir}/bin/run_export", capture_output=True, text=True)

    # rmtree(output_dir)

    timings = [float(t) for t in timings_str.stdout.split(" ") if t.strip()]
    return timings


def compute_output(
    model: aidge_core.GraphView, inputs: list["NamedTensor"]
) -> list[np.ndarray]:
    model_prepared, scheduler, _ = _prepare_model_scheduler_inputs(model, inputs)

    operator_type: str = (
        model_prepared.get_ordered_outputs()[0][0].get_operator().type()
    )

    output_dir = Path(f"{operator_type.lower()}_test_export_cpp")
    with open("/dev/null", "w") as f, contextlib.redirect_stdout(f):
        scheduler_export(
            scheduler,
            output_dir,
            aidge_export_acetone.ExportLibAcetone,
            memory_manager=aidge_core.mem_info.generate_optimized_memory_info,
            memory_manager_args={"wrapping": False},
        )
        generate_main_display_output(output_dir, model_prepared)

    with open("/dev/null", "w") as f, contextlib.redirect_stdout(f):
        run(["make"], cwd=output_dir, stdout=f)

    output_str: str = run(
        f"./{output_dir}/bin/run_export", capture_output=True, text=True
    )

    # rmtree(output_dir)

    outputs_str: list[str] = output_str.stdout.strip().split("\n")
    outputs = [
        np.array([float(val) for val in single_output_str.split(" ") if val.strip()])
        for i, single_output_str in enumerate(outputs_str)
    ]
    output_tensors = []
    outputs_dims = [
        pair[0].get_operator().get_output(pair[1]).dims
        for pair in model_prepared.get_ordered_outputs()
    ]
    for out_idx, arr in enumerate(outputs):
        t = aidge_core.Tensor(arr.reshape(outputs_dims[out_idx]))
        output_tensors.append(np.array(t))

    return output_tensors
