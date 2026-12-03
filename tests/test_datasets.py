import pickle
import unittest

from my_digitizer.datasets import DatasetManager


class DatasetManagerTests(unittest.TestCase):
    def setUp(self):
        self.manager = DatasetManager()

    def test_create_datasets_with_names_and_distinguishable_colours(self):
        first = self.manager.create()
        second = self.manager.create("Experiment B")

        self.assertEqual(first.name, "Dataset 1")
        self.assertEqual(second.name, "Experiment B")
        self.assertNotEqual(first.color, second.color)
        self.assertEqual(self.manager.active_id, second.id)

    def test_switching_preserves_independent_points(self):
        first = self.manager.create()
        first.points.append((10, 20))
        second = self.manager.create()
        second.points.append((30, 40))

        self.manager.switch(first.id)

        self.assertEqual(self.manager.active.points, [(10, 20)])
        self.assertEqual(self.manager.get(second.id).points, [(30, 40)])

    def test_rename_trims_name_and_rejects_empty_replacement(self):
        dataset = self.manager.create()
        dataset.points.append((12, 34))
        original_id = dataset.id
        original_color = dataset.color

        self.assertEqual(self.manager.rename(dataset.id, "  Baseline  "), "Baseline")
        self.assertEqual(self.manager.rename(dataset.id, "  "), "Baseline")
        self.assertEqual(dataset.id, original_id)
        self.assertEqual(dataset.color, original_color)
        self.assertEqual(dataset.points, [(12, 34)])
        self.assertEqual(self.manager.active_id, original_id)

    def test_dataset_colour_can_be_customized(self):
        dataset = self.manager.create()

        self.manager.set_color(dataset.id, "#123abc")

        self.assertEqual(dataset.color, "#123abc")

    def test_remove_point_targets_only_requested_dataset(self):
        first = self.manager.create()
        first.points.extend([(1, 2), (3, 4)])
        second = self.manager.create()
        second.points.append((5, 6))

        removed = self.manager.remove_point(first.id, 0)

        self.assertEqual(removed, (1, 2))
        self.assertEqual(first.points, [(3, 4)])
        self.assertEqual(second.points, [(5, 6)])

    def test_clear_only_clears_requested_dataset(self):
        first = self.manager.create()
        first.points.append((1, 2))
        second = self.manager.create()
        second.points.append((3, 4))

        self.manager.clear(first.id)

        self.assertEqual(first.points, [])
        self.assertEqual(second.points, [(3, 4)])

    def test_delete_selects_another_dataset_or_none(self):
        first = self.manager.create()
        second = self.manager.create()

        self.manager.delete(second.id)
        self.assertEqual(self.manager.active_id, first.id)

        self.manager.delete(first.id)
        self.assertEqual(self.manager.datasets, [])
        self.assertIsNone(self.manager.active_id)
        self.assertIsNone(self.manager.active)

    def test_manager_state_survives_serialization(self):
        dataset = self.manager.create("Persisted")
        dataset.points.append((12, 34))
        restored = pickle.loads(pickle.dumps(self.manager))

        self.assertEqual(restored.active_id, dataset.id)
        self.assertEqual(restored.active.name, "Persisted")
        self.assertEqual(restored.active.points, [(12, 34)])


if __name__ == "__main__":
    unittest.main()
