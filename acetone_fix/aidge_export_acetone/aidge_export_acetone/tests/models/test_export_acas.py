from pathlib import Path
from contextlib import chdir

import aidge_core
import aidge_core.static_analysis
import aidge_onnx
import numpy as np

import aidge_benchmark as ab

import aidge_export_acetone.tests.fixtures as sfx
from aidge_export_acetone.tests.utils import run_exporter_comparison
from aidge_export_acetone import ExportLibAcetone


# TODO Load the model from the ACETONE test fixtures
# TODO Implement as strategy with random inputs (fix shape, and input range)
def test_export_acas() -> None:
    """Test ACAS export to C."""
    shape = [5]
    # Load and configure ACAS model from ONNX file
    model = aidge_onnx.load_onnx(sfx.models["ACAS_COC_ONNX"])
    model.compile(
        backend="cpu",
        datatype=aidge_core.dtype.float32,
        dims=(shape,),
    )

    # Prepare the model for the backend
    model.set_backend(ExportLibAcetone._name)
    aidge_core.adapt_to_backend(model)
    aidge_core.adapt_fc_params_format(model)
    model.forward_dims(allow_data_dependency=True)

    # Generate random inputs
    n = np.random.default_rng(0).random(shape, dtype=np.float32)
    t = ab.NamedTensor(name="t", array=n)

    # Generate and run ACAS code
    output_path = Path("acas_test")
    output_path.mkdir(parents=True, exist_ok=True)
    with chdir(output_path):
        reference_output = ab.compute_output(
            "aidge_export_acetone",
            model,
            [
                t,
            ],
        )

    # Run comparison test
    # run_exporter_comparison(model, (t,), output_directory="acas_test")


if __name__ == "__main__":
    test_export_acas()
