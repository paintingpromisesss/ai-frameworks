import numpy as np

from models.knn import KNN


def test_knn():
    x = [[0], [0], [4]]
    reg = KNN('regression', n_neighbors=3, weights='distance').fit(x, [2, 6, 30])
    np.testing.assert_allclose(reg.predict([[0]]), [4])
    cls = KNN('classification', n_neighbors=2).fit([[0], [2]], [2, 1])
    np.testing.assert_array_equal(cls.predict([[1]]), [1])
    tied = KNN('regression', n_neighbors=1).fit([[0], [2]], [6, 9])
    np.testing.assert_array_equal(tied.predict([[1]]), [6])
    for model in (KNN('typo'), KNN('regression', weights='typo')):
        with np.testing.assert_raises(ValueError):
            model.fit([[0], [2], [4], [6], [8]], [1, 2, 3, 4, 5])
    x, y = [[0, 0], [9, 9]], [0, 1]
    model = KNN('classification', n_neighbors=np.int64(1), p=np.inf).fit(x, y)
    np.testing.assert_array_equal(model.predict([[8, 8]]), [1])
    for params in ({'n_neighbors': 1.5}, {'n_neighbors': True},
                   {'p': 0}, {'p': np.nan}, {'p': -np.inf}):
        with np.testing.assert_raises(ValueError):
            KNN('classification', **params).fit([[0], [1], [2], [3], [4]], [0, 0, 1, 1, 1])


if __name__ == "__main__":
    test_knn()
