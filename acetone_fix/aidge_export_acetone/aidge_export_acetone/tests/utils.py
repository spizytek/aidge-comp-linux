import tempfile
from contextlib import chdir
from pathlib import Path

import aidge_core as ai
import aidge_benchmark as ab
import aidge_benchmark.utils as bu
import numpy as np

# TODO Use bu.compare_tensors


# TODO Add support for error specification (absolute or relative) for the moment add 1e-6 tolerance instead 1e-7 for numeric error
def run_exporter_comparison(
    model: ai.GraphView,
    tensors: tuple[ab.NamedTensor, ...],
    *,
    reference: str = "aidge_backend_cpu",
    exporter: str = "aidge_export_acetone",
    output_directory: Path | str | None = None,
) -> None:
    """Generate code and run comparison with reference."""
    # Set output directory
    d: Path | tempfile.TemporaryDirectory
    if output_directory is None:
        d = tempfile.TemporaryDirectory()
        with d as actual_dir, chdir(actual_dir):
            reference_output = ab.compute_output(reference, model, tensors)
            exporter_output = ab.compute_output(exporter, model, tensors)
    else:
        d: Path = Path(output_directory)
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)
        with chdir(d):
            reference_output = ab.compute_output(reference, model, tensors)
            exporter_output = ab.compute_output(exporter, model, tensors)
    # Run exporters
    # Compare outputs
    for r, e in zip(reference_output, exporter_output, strict=True):
        np.testing.assert_allclose(e, r, rtol=1e-6, atol=1e-6)