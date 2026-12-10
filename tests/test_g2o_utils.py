import numpy as np
import os
from robotdataprocess.utils.g2o_utils import std_dev_to_information_matrix, std_dev_to_information_matrix_str
import unittest

# Information string for translation std 0.5 (1/0.25 = 4) and rotation std 0.25 (1/0.0625 = 16)
INFO_4_16: str = "4.0 0.0 0.0 0.0 0.0 0.0 \t4.0 0.0 0.0 0.0 0.0 \t4.0 0.0 0.0 0.0 \t16.0 0.0 0.0 \t16.0 0.0 \t16.0 \t"


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestInformationMatrixStr(unittest.TestCase):
    """std_dev_to_information_matrix(_str): values, upper-triangle order and argument assertions."""

    def test_matrix_from_std_devs(self) -> None:
        np.testing.assert_array_equal(std_dev_to_information_matrix(0.5, 0.25), np.diag([4.0, 4.0, 4.0, 16.0, 16.0, 16.0]))

    def test_str_from_std_devs(self) -> None:
        self.assertEqual(std_dev_to_information_matrix_str(0.5, 0.25), INFO_4_16)

    def test_str_from_matrix_is_row_major_upper_triangle(self) -> None:
        info: np.ndarray = np.arange(36.0).reshape(6, 6)
        expected: str = ("0.0 1.0 2.0 3.0 4.0 5.0 \t7.0 8.0 9.0 10.0 11.0 \t14.0 15.0 16.0 17.0 \t"
                         "21.0 22.0 23.0 \t28.0 29.0 \t35.0 \t")
        self.assertEqual(std_dev_to_information_matrix_str(information_matrix=info), expected)

    def test_str_row_separator(self) -> None:
        # Each of the six rows ends with the separator, including the last
        info: np.ndarray = np.arange(36.0).reshape(6, 6)
        expected: str = ("0.0 1.0 2.0 3.0 4.0 5.0 \t\t7.0 8.0 9.0 10.0 11.0 \t\t14.0 15.0 16.0 17.0 \t\t"
                         "21.0 22.0 23.0 \t\t28.0 29.0 \t\t35.0 \t\t")
        self.assertEqual(std_dev_to_information_matrix_str(information_matrix=info, row_separator="\t\t"), expected)
        self.assertEqual(std_dev_to_information_matrix_str(0.5, 0.25, row_separator="|"),
                         INFO_4_16.replace("\t", "|"))

    def test_argument_assertions(self) -> None:
        missing: str = "^Provide either standard deviations or information matrix.$"
        both: str = "^Provide either standard deviations or information matrix, not both.$"
        with self.assertRaisesRegex(AssertionError, missing):
            std_dev_to_information_matrix_str()
        with self.assertRaisesRegex(AssertionError, missing):
            std_dev_to_information_matrix_str(translation_std_dev=0.5)
        with self.assertRaisesRegex(AssertionError, both):
            std_dev_to_information_matrix_str(0.5, 0.25, np.eye(6))
        with self.assertRaisesRegex(AssertionError, both):
            std_dev_to_information_matrix_str(rotation_std_dev=0.25, information_matrix=np.eye(6))


if __name__ == "__main__":
    unittest.main()
