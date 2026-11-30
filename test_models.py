import numpy as np

from models.tree import Tree


def test_tree():
    x = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [1, 2, 2, 1]
    cls = Tree('classification', max_depth=2).fit(x, y)
    np.testing.assert_array_equal(cls.predict(x), y)
    reg = Tree('regression', min_samples_leaf=2).fit([[0], [1], [2], [3]], [1, 3, 9, 11])
    np.testing.assert_allclose(reg.predict([[0.8], [2.2]]), [2, 10])
    lower = np.nextafter(1., np.inf)
    wide = np.finfo(float).max
    for x in ([[lower], [np.nextafter(lower, np.inf)]], [[-wide], [wide]]):
        tree = Tree('regression').fit(x, [0, 1])
        np.testing.assert_array_equal(tree.predict(x), [0, 1])


def test_max_features():
    x = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [0, 1, 0, 1]
    for limit, expected in [(1, 0), (np.int64(1), 0), (0.5, 0), (2, 1), (None, 1)]:
        tree = Tree('classification', max_depth=1, max_features=limit, random_state=0).fit(x, y)
        assert tree.nodes_[0].feature == expected
    for limit in (0, -1, 0.0, 1.5, True, 'typo'):
        with np.testing.assert_raises(ValueError):
            Tree('classification', max_features=limit).fit(x, y)


if __name__ == "__main__":
    test_tree()
    test_max_features()
