from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import aidge_core as ai
from aidge_core import Log
from aidge_core.export_utils import ExportLib, ExportNode, code_generation

from aidge_export_acetone.acetone.generator import TensorCodeFragment
from aidge_export_acetone.utils import ROOT


class ExportNodeAcetone(ExportNode):
    """Base node exporter class for the ACETONE backend."""

    include_list: ClassVar[list[str]]
    forward_template: str | Path

    def __init__(self, *args, **kwargs) -> None:
        """Initialise node attributes for export."""
        super().__init__(*args, **kwargs)

    def export(self, _: str) -> list[str]:
        """Define how to export the node implementation.

        Create required files for the forward implementation of the node in C. This may
        include supporting computation kernels, functions, or data allocation.

        Returns a list of includes required to define the node inference.
        """
        return self.include_list if self.include_list is not None else []

    def forward(self) -> list[str]:
        """Generate a string with the forward implementation in C for the node.

        The implementation must read from the allocated variable for each input.
        The implementation must write to the allocated variable for each output.
        All intermediate variables are named as to reduce the likelihood of
        conflicts.
        The generated code must be properly scoped.

        See aidge_core.export_utils.scheduler_export for more information on the
        generated execution code context.

        See aidge_core.export_utils.node_export.ExportNode for more information on
        available attributes on the node and input/output tensors.
        """
        if self.forward_template is None:
            msg = "forward_template have not been defined"
            raise ValueError(msg)
        forward_call: str = code_generation.generate_str(
            self.forward_template,
            **self.attributes,
        )
        return [forward_call]

    def get_tensor_fragment(
        self, index: int, *, is_input: bool
    ) -> TensorCodeFragment | None:
        """Collate tensor code information for input or output tensor."""
        name_index = (
            self.attributes["in_name"] if is_input else self.attributes["out_name"]
        )
        ctype_index = (
            self.attributes["in_cdtype"] if is_input else self.attributes["out_cdtype"]
        )
        dtype_index = (
            self.attributes["in_dtype"] if is_input else self.attributes["out_dtype"]
        )
        dims_index = (
            self.attributes["in_dims"] if is_input else self.attributes["out_dims"]
        )
        # No info for optional tensor
        if name_index[index] is None:
            return None
        # FIXME Enforce dimensions for scalar tensors
        if len(dims_index[index]) == 0:
            if is_input:
                tensor = self.operator.get_input(index)
            else:
                tensor = self.operator.get_output(index)
            if tensor.size == 1:
                dims_index[index] = (1,)
        #
        return TensorCodeFragment(
            name_index[index],
            name_index[index] + "_v",
            # ctype_index[index],
            tuple(dims_index[index]),
            dtype_index[index], #ai.dtype.float32,  # Placeholder
            None,  # Placeholder
        )

    def register_tensors(self, tensors: dict[str, TensorCodeFragment | None]) -> None:
        for name, tensor in tensors.items():
            if name not in self.attributes:
                self.attributes[name] = tensor
            else:
                msg = f"Attribute {name} already defined."
                raise KeyError(msg)
        self.attributes["tensors"] = SimpleNamespace(**tensors)


class ExportLibAcetone(ExportLib):
    """ACETONE Export backend."""

    _name = "export_acetone"
    static_files = {
        str(ROOT / "static" / "Makefile"): "",
    }

    @classmethod
    def check_coverage(cls, graph: ai.GraphView):
        """Check coverage of operators supported by the exporter in the graph."""
        if len(graph.get_nodes()) == 0:
            Log.warn("GraphView is empty, could not get a coverage report!")
            return

        supported_node_types = defaultdict(int)
        unsupported_node_types = defaultdict(int)

        for node in graph.get_nodes():
            if not node.type() in cls._export_node_registry:
                unsupported_node_types[node.type()] += 1
            else:
                supported_node_types[node.type()] += 1

        nb_native_nodes = sum(supported_node_types.values())
        nb_generic_nodes = sum(unsupported_node_types.values())

        print(
            f"Supported operators: {nb_native_nodes} ({len(supported_node_types)} types)"
        )
        for op, nb in sorted(supported_node_types.items()):
            print(f"- {op}: {nb}")
        print(
            f"Unsupported operators: {nb_generic_nodes} ({len(unsupported_node_types)} types)"
        )

        for op, nb in sorted(unsupported_node_types.items()):
            print(f"- {op}: {nb}")
        print(
            f"Supported types coverage: {100 * len(supported_node_types) / (len(supported_node_types) + len(unsupported_node_types)):.1f}% ({len(supported_node_types)}/{len(supported_node_types) + len(unsupported_node_types)})"
        )

        return (supported_node_types, unsupported_node_types)

    @classmethod
    def check_implementation_coverage(cls, graph: ai.GraphView) -> None:

        def print_impl(ispec: ai.ImplSpec, *, depth=0) -> None:
            spec: ai.IOSpec
            for i, spec in enumerate(ispec.inputs):
                print("\t" * depth, end="")
                print(
                    f"- Input  {i}: (type: {spec.type}, dims: {spec.dims}, format: {spec.format}) "
                )
            for i, spec in enumerate(ispec.outputs):
                print("\t" * depth, end="")
                print(
                    f"- Output {i}: (type: {spec.type}, dims: {spec.dims}, format: {spec.format}) "
                )

        for node in graph.get_nodes():
            op_impl = node.get_operator().get_impl()
            if op_impl is None:
                raise RuntimeError(
                    f"Operator {node.name()}[{node.type()}] doesn't have an implementation."
                )
            if not isinstance(op_impl, ExportLib):
                raise RuntimeError(
                    f"Operator {node.name()}[{node.type()}] doesn't have an exportable backend ({op_impl}): {op_impl.backend()}."
                )

            # Get operator current specs
            required_specs: ai.ImplSpec = op_impl.get_required_spec()
            # Get specs of the implementation that match current specs
            specs = op_impl.get_best_match(required_specs)
            # Retrieve said implementation
            export_node = op_impl.get_export_node(specs)

            if export_node is None:

                print(f"Could not find export node for {node.name()}[{node.type()}]")
                print_impl(required_specs, depth=1)
                print(f"\tBest match:")
                print_impl(specs, depth=1)
                print(f"\tCandidates are:")
                for candidate in op_impl.get_available_impl_specs():
                    print(f"\t- Candidate:")
                    print_impl(candidate, depth=2)
