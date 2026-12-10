import numpy as np
from typing import Optional

def std_dev_to_information_matrix(
    translation_std_dev: float,
    rotation_std_dev: float,
) -> np.ndarray:
    """Create information matrix from standard deviations.

    Args:
        translation_std_dev (float): translation standard deviation
        rotation_std_dev (float): rotation standard deviation

    Returns:
        np.ndarray: information matrix
    """

    I_t = 1 / (translation_std_dev**2)
    I_r = 1 / (rotation_std_dev**2)
    information_matrix = np.diag([I_t, I_t, I_t, I_r, I_r, I_r])
    return information_matrix


def std_dev_to_information_matrix_str(
    translation_std_dev: Optional[float] = None,
    rotation_std_dev: Optional[float] = None,
    information_matrix: Optional[np.ndarray] = None,
    row_separator: str = "\t"
) -> str:
    """
    Creates g2o information matrix string from standard deviations or information matrix: the row-major upper
    triangle, each value followed by a space and each of the six rows followed by ``row_separator``.

    Args:
        translation_std_dev (float): tranlsation part standard deviation. Provide with rotation_std_dev.
        rotation_std_dev (float): rotation part standard deviation. Provide with translation_std_dev.
        information_matrix (np.ndarray): information matrix.
        row_separator (str): Text written after each row. Defaults to a tab.

    Returns:
        str: g2o information matrix string
    """

    assert (translation_std_dev is not None and rotation_std_dev is not None) or \
        information_matrix is not None, "Provide either standard deviations or information matrix."
    assert (translation_std_dev is None and rotation_std_dev is None) or \
        information_matrix is None, "Provide either standard deviations or information matrix, not both."

    if information_matrix is None:
        information_matrix = std_dev_to_information_matrix(translation_std_dev, rotation_std_dev)

    ret = ""
    for i in range(6):
        for j in range(6):
            if j < i:
                continue
            ret += f"{information_matrix[i, j]} "
        ret += row_separator
    return ret
