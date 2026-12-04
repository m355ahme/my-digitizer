import hashlib
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from my_digitizer.calibration import build_calibration
from my_digitizer.datasets import DatasetManager


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
ACTIVE_DATASET_STATE_KEY = "plottrace_active_dataset"
DATASET_SELECTOR_STATE_KEY = "plottrace_dataset_selector"


class AppDatasetStateTests(unittest.TestCase):
    def create_app_with_datasets(self, dataset_count=1):
        image_buffer = BytesIO()
        Image.new("RGB", (40, 30), "white").save(image_buffer, format="PNG")
        image_bytes = image_buffer.getvalue()

        app = AppTest.from_file(str(APP_PATH)).run()
        app.file_uploader[0].set_value(
            ("graph.png", image_bytes, "image/png")
        )
        app.run()

        manager = DatasetManager()
        datasets = [manager.create() for _ in range(dataset_count)]
        app.session_state["plottrace_datasets"] = manager
        app.session_state[ACTIVE_DATASET_STATE_KEY] = manager.active_id
        app.session_state[DATASET_SELECTOR_STATE_KEY] = manager.active_id
        app.session_state["plottrace_calibration"] = build_calibration(
            (2, 2), (30, 2), (2, 24), (0, 0), 10, 10
        )
        app.session_state["plottrace_calibration_points"] = [
            (2, 2),
            (30, 2),
            (2, 24),
        ]
        app.run()
        self.assertFalse(app.exception)
        return app, manager, datasets, image_bytes

    def test_renaming_active_dataset_then_graph_rerun_keeps_selection_and_data(self):
        app, manager, (dataset,), image_bytes = self.create_app_with_datasets()
        dataset.points.append((18, 12))
        original_color = dataset.color
        name_key = f"plottrace_dataset_name_{dataset.id}"

        app.get_by_key(name_key).set_value("Renamed curve").run()

        self.assertEqual(manager.active_id, dataset.id)
        self.assertEqual(dataset.name, "Renamed curve")
        self.assertEqual(dataset.color, original_color)
        self.assertEqual(dataset.points, [(18, 12)])
        self.assertEqual(
            app.session_state[DATASET_SELECTOR_STATE_KEY], dataset.id
        )

        # Deliver a graph click under the active component key after rename.
        digest = hashlib.sha256(image_bytes).hexdigest()
        click_key = (
            f"plottrace_clickable_{digest}_digitize_"
            f"{app.session_state['plottrace_interaction_generation']}"
        )
        app.session_state[click_key] = {
            "unix_time": 123,
            "x": 22,
            "y": 14,
            "width": 40,
            "height": 30,
        }
        app.run()

        self.assertFalse(app.exception)
        self.assertEqual(manager.active_id, dataset.id)
        self.assertEqual(app.session_state[ACTIVE_DATASET_STATE_KEY], dataset.id)
        self.assertEqual(app.session_state[DATASET_SELECTOR_STATE_KEY], dataset.id)
        self.assertEqual(dataset.name, "Renamed curve")
        self.assertEqual(dataset.color, original_color)
        self.assertEqual(dataset.points, [(18, 12), (22, 14)])

    def test_changing_color_before_digitizing_updates_active_dataset(self):
        app, manager, (dataset,), _ = self.create_app_with_datasets()
        color = "#123456"
        color_key = f"plottrace_dataset_color_{dataset.id}"

        app.get_by_key(color_key).set_value(color).run()

        self.assertFalse(app.exception)
        self.assertEqual(manager.get(dataset.id).color, color)
        self.assertEqual(dataset.points, [])
        self.assertEqual(app.session_state[color_key], color)
        self.assertEqual(manager.active_id, dataset.id)

    def test_changing_color_after_digitizing_preserves_existing_markers(self):
        app, manager, (dataset,), _ = self.create_app_with_datasets()
        dataset.points.extend([(8, 9), (24, 18)])
        points = list(dataset.points)
        color = "#654321"
        color_key = f"plottrace_dataset_color_{dataset.id}"

        app.get_by_key(color_key).set_value(color).run()

        self.assertFalse(app.exception)
        self.assertEqual(manager.get(dataset.id).color, color)
        self.assertEqual(dataset.points, points)
        self.assertEqual(app.session_state[color_key], color)

    def test_changing_color_after_renaming_keeps_dataset_identity_and_points(self):
        app, manager, (dataset,), _ = self.create_app_with_datasets()
        dataset.points.append((18, 12))
        color = "#abcdef"
        color_key = f"plottrace_dataset_color_{dataset.id}"

        app.get_by_key(
            f"plottrace_dataset_name_{dataset.id}"
        ).set_value("Renamed curve").run()
        app.get_by_key(color_key).set_value(color).run()

        self.assertFalse(app.exception)
        self.assertEqual(manager.active_id, dataset.id)
        self.assertEqual(dataset.name, "Renamed curve")
        self.assertEqual(manager.get(dataset.id).color, color)
        self.assertEqual(dataset.points, [(18, 12)])

    def test_changing_color_after_switching_targets_the_selected_dataset(self):
        app, manager, (first, second), _ = self.create_app_with_datasets(2)
        first.points.append((8, 9))
        second.points.append((24, 18))
        first_color = first.color
        second_color = "#fedcba"

        app.get_by_key(DATASET_SELECTOR_STATE_KEY).select(second.id).run()
        color_key = f"plottrace_dataset_color_{second.id}"
        app.get_by_key(color_key).set_value(second_color).run()

        self.assertFalse(app.exception)
        self.assertEqual(manager.active_id, second.id)
        self.assertEqual(app.session_state[ACTIVE_DATASET_STATE_KEY], second.id)
        self.assertEqual(app.session_state[DATASET_SELECTOR_STATE_KEY], second.id)
        self.assertEqual(first.color, first_color)
        self.assertEqual(second.color, second_color)
        self.assertEqual(first.points, [(8, 9)])
        self.assertEqual(second.points, [(24, 18)])

        app.get_by_key(DATASET_SELECTOR_STATE_KEY).select(first.id).run()
        self.assertFalse(app.exception)
        self.assertEqual(
            app.session_state[f"plottrace_dataset_color_{first.id}"], first_color
        )
        self.assertEqual(first.points, [(8, 9)])
        self.assertEqual(second.points, [(24, 18)])

    def test_switch_create_and_delete_keep_widget_and_manager_synchronized(self):
        app, manager, (first, second), _ = self.create_app_with_datasets(2)
        first.points.append((5, 6))
        second.points.append((7, 8))

        app.get_by_key(DATASET_SELECTOR_STATE_KEY).select(second.id).run()
        self.assertEqual(manager.active_id, second.id)
        self.assertEqual(app.session_state[ACTIVE_DATASET_STATE_KEY], second.id)

        app.get_by_key("plottrace_create_dataset").click().run()
        created_id = manager.active_id
        self.assertNotIn(created_id, (first.id, second.id))
        self.assertEqual(app.session_state[DATASET_SELECTOR_STATE_KEY], created_id)

        app.get_by_key(f"plottrace_request_delete_{created_id}").click().run()
        app.get_by_key(f"plottrace_confirm_delete_{created_id}").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(manager.active_id, first.id)
        self.assertEqual(app.session_state[ACTIVE_DATASET_STATE_KEY], first.id)
        self.assertEqual(app.session_state[DATASET_SELECTOR_STATE_KEY], first.id)
        self.assertEqual(first.points, [(5, 6)])
        self.assertEqual(second.points, [(7, 8)])

    def test_editing_axis_labels_keeps_calibration_and_digitized_points(self):
        app, manager, (dataset,), _ = self.create_app_with_datasets()
        dataset.points.append((18, 12))
        calibration = app.session_state["plottrace_calibration"]

        app.get_by_key("plottrace_x_axis_label").set_value("Time (s)")
        app.get_by_key("plottrace_y_axis_label").set_value("Force, N").run()

        self.assertFalse(app.exception)
        self.assertIs(app.session_state["plottrace_calibration"], calibration)
        self.assertEqual(dataset.points, [(18, 12)])
        self.assertEqual(app.session_state["plottrace_x_axis_label"], "Time (s)")
        self.assertEqual(app.session_state["plottrace_y_axis_label"], "Force, N")
        self.assertIn("Time (s)", app.code[0].value)
        self.assertIn("Force, N", app.code[0].value)

    def test_csv_export_appears_only_after_points_exist(self):
        app, _, (dataset,), _ = self.create_app_with_datasets()

        self.assertEqual(app.get("download_button"), [])

        dataset.points.append((18, 12))
        app.run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("download_button")), 1)
        self.assertFalse(app.get("download_button")[0].disabled)

    def test_active_coordinate_table_and_csv_follow_point_edits(self):
        app, manager, (first, second), _ = self.create_app_with_datasets(2)
        first.points.append((10, 10))
        second.points.append((25, 15))
        app.get_by_key(DATASET_SELECTOR_STATE_KEY).select(first.id).run()

        calibration = app.session_state["plottrace_calibration"]
        editor = app.get("data_editor")[0]
        self.assertEqual(list(editor.value.columns), ["Point", "X", "Y"])
        self.assertEqual(len(editor.value), 1)
        self.assertEqual(
            editor.value.iloc[0]["X"], calibration.pixel_to_data((10, 10))[0]
        )
        self.assertTrue(
            any("Edit X or Y directly" in caption.value for caption in app.caption)
        )

        manager.update_point_from_data(first.id, 0, (8.5, 6.25), calibration)
        app.run()

        self.assertFalse(app.exception)
        self.assertEqual(first.points, [calibration.data_to_pixel((8.5, 6.25))])
        self.assertEqual(second.points, [(25, 15)])
        self.assertAlmostEqual(app.get("data_editor")[0].value.iloc[0]["X"], 8.5)
        self.assertIn("8.5", app.code[0].value)
        self.assertIn("6.25", app.code[0].value)

    def test_zoom_reset_preserves_data_and_new_upload_resets_view(self):
        app, manager, (dataset,), image_bytes = self.create_app_with_datasets()
        dataset.points.append((18, 12))
        calibration = app.session_state["plottrace_calibration"]
        old_generation = app.session_state["plottrace_interaction_generation"]

        app.get_by_key("plottrace_image_zoom").set_value(2.0).run()
        stale_click_key = (
            f"plottrace_clickable_{hashlib.sha256(image_bytes).hexdigest()}_"
            f"digitize_{old_generation}"
        )
        app.session_state[stale_click_key] = {
            "unix_time": 456,
            "x": 20,
            "y": 15,
            "width": 40,
            "height": 30,
        }
        app.run()
        app.get_by_key("plottrace_image_horizontal_position").set_value(100).run()
        app.get_by_key("plottrace_image_vertical_position").set_value(0).run()

        self.assertFalse(app.exception)
        self.assertEqual(dataset.points, [(18, 12)])
        self.assertIs(app.session_state["plottrace_calibration"], calibration)
        self.assertEqual(app.session_state["plottrace_image_zoom"], 2.0)

        app.get_by_key("plottrace_reset_image_view").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["plottrace_image_zoom"], 1.0)
        self.assertEqual(app.session_state["plottrace_image_horizontal_position"], 50)
        self.assertEqual(app.session_state["plottrace_image_vertical_position"], 50)
        self.assertEqual(dataset.points, [(18, 12)])
        self.assertIs(app.session_state["plottrace_calibration"], calibration)

        replacement = BytesIO()
        Image.new("RGB", (50, 35), "white").save(replacement, format="PNG")
        app.file_uploader[0].set_value(
            ("replacement.png", replacement.getvalue(), "image/png")
        ).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["plottrace_image_zoom"], 1.0)
        self.assertEqual(app.session_state["plottrace_image_horizontal_position"], 50)
        self.assertEqual(app.session_state["plottrace_image_vertical_position"], 50)
        self.assertEqual(app.session_state["plottrace_datasets"].point_count, 0)
        self.assertIsNone(app.session_state["plottrace_calibration"])

if __name__ == "__main__":
    unittest.main()
