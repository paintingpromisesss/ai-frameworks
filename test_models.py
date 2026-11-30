import numpy as np
from sklearn.linear_model import Ridge

from models.linear import LeastSquares, Logistic


def test_linear():
    reg = LeastSquares().fit([[0], [1], [2]], [3, 5, 7])
    np.testing.assert_allclose(reg.predict([[4]]), [11])
    x, y = [[0], [1], [2]], [3, 5, 7]
    ridge = LeastSquares(alpha=2).fit(x, y)
    np.testing.assert_allclose(ridge.predict([[0], [4]]), Ridge(alpha=2).fit(x, y).predict([[0], [4]]))
    x = [[-2], [-1], [1], [2]]
    cls = Logistic().fit(x, [1, 1, 2, 2])
    np.testing.assert_array_equal(cls.predict(x), [1, 1, 2, 2])


if __name__ == "__main__":
    test_linear()
