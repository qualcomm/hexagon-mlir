import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from mlir_test_utils import run_mlir_kernel_test


def test_byte_backed_i1_transfer_write_round_trip():
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    run_mlir_kernel_test(
        kernel_name="byte_backed_i1_transfer_write",
        current_file_dir=current_file_dir,
        options_overrides={"enableVectorization": True},
        validate_result=True,
    )
