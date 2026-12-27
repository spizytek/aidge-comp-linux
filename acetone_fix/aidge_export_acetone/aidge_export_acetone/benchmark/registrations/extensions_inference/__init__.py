"""
Copyright (c) 2023 CEA-List

This program and the accompanying materials are made available under the
terms of the Eclipse Public License 2.0 which is available at
http://www.eclipse.org/legal/epl-2.0.

SPDX-License-Identifier: EPL-2.0
"""

try:
    from .aidge_export_acetone import compute_output, measure_inference_time
    from aidge_benchmark.registrations import (
        register_backend_inference,
        register_backend_time,
    )

    register_backend_inference(
        "AidgeExport (Acetone)",
        compute_output,
    )
    register_backend_inference(
        "aidge_export_acetone",
        compute_output,
    )
    register_backend_time(
        "AidgeExport (Acetone)",
        measure_inference_time,
    )
    register_backend_time(
        "aidge_export_acetone",
        measure_inference_time,
    )
except ImportError:
    # Optional: fail silently if running in isolation
    pass
