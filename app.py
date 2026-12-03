"""PlotTrace: an upload-first plot digitizer."""

import hashlib
from html import escape
from io import BytesIO

from PIL import Image, ImageDraw, UnidentifiedImageError
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from my_digitizer.calibration import (
    AffineCalibration,
    CalibrationError,
    build_calibration,
)
from my_digitizer.datasets import Dataset, DatasetManager
from my_digitizer.export import coordinates_csv, encode_csv_for_download
from my_digitizer.image_coordinates import map_click_to_image


SUPPORTED_FORMATS = {"GIF", "JPEG", "PNG", "TIFF"}
SUPPORTED_EXTENSIONS = ["png", "jpg", "jpeg", "gif", "tif", "tiff"]
CALIBRATION_VALUE_DEFAULTS = {
    "plottrace_x_scale": "linear",
    "plottrace_y_scale": "linear",
    "plottrace_origin_x": 0.0,
    "plottrace_origin_y": 0.0,
    "plottrace_x_reference": 1.0,
    "plottrace_y_reference": 1.0,
}
AXIS_LABEL_DEFAULTS = {
    "plottrace_x_axis_label": "X",
    "plottrace_y_axis_label": "Y",
}
ACTIVE_DATASET_STATE_KEY = "plottrace_active_dataset"
DATASET_SELECTOR_STATE_KEY = "plottrace_dataset_selector"


def read_first_frame(image_bytes: bytes) -> tuple[Image.Image, str, int]:
    """Decode a supported image and return its first frame, format and frame count."""
    with Image.open(BytesIO(image_bytes)) as source:
        image_format = source.format
        if image_format not in SUPPORTED_FORMATS:
            raise ValueError("This file is not a supported image format.")

        frame_count = getattr(source, "n_frames", 1)
        source.seek(0)
        image = source.copy()
        image.load()

    return image, image_format, frame_count


def image_with_markers(
    image: Image.Image,
    calibration_points: list[tuple[int, int]],
    datasets: list[Dataset],
) -> Image.Image:
    """Draw labelled calibration references and coloured dataset markers."""
    marked_image = image.convert("RGB")
    draw = ImageDraw.Draw(marked_image)
    radius = max(6, round(max(image.size) * 0.008))
    calibration_labels = [
        ("O", "Origin", "#f0a202"),
        ("X", "X ref", "#2878b5"),
        ("Y", "Y ref", "#16806b"),
    ]

    for (x, y), (label, name, color) in zip(
        calibration_points, calibration_labels
    ):
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=color,
            outline="white",
            width=max(2, radius // 4),
        )
        text = f"{label}: {name}"
        text_box = draw.textbbox((x + radius + 3, y - radius), text)
        draw.rectangle(text_box, fill=color)
        draw.text((x + radius + 3, y - radius), text, fill="white")

    for dataset in datasets:
        for x, y in dataset.points:
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=dataset.color,
                outline="white",
                width=max(2, radius // 4),
            )

    return marked_image


def clear_graph_state(image_digest: str | None) -> None:
    """Clear calibration and dataset data for a new or removed image."""
    state = st.session_state
    state["plottrace_image_digest"] = image_digest
    state["plottrace_datasets"] = DatasetManager()
    state[ACTIVE_DATASET_STATE_KEY] = None
    state[DATASET_SELECTOR_STATE_KEY] = None
    state["plottrace_pending_dataset_delete"] = None
    for key in list(state):
        if key.startswith(
            (
                "plottrace_dataset_name_",
                "plottrace_dataset_color_",
                "plottrace_remove_point_",
            )
        ):
            del state[key]
    state["plottrace_calibration_points"] = []
    state["plottrace_calibration"] = None
    state["plottrace_pending_recalibration"] = False
    state["plottrace_last_click"] = None
    state["plottrace_interaction_mode"] = "inactive"
    state["plottrace_interaction_generation"] += 1
    for key, value in CALIBRATION_VALUE_DEFAULTS.items():
        state[key] = value


def invalidate_click_target() -> None:
    """Ensure a previously rendered graph click cannot affect edited state."""
    state = st.session_state
    state["plottrace_interaction_generation"] += 1
    state["plottrace_last_click"] = None


def sync_dataset_selection() -> None:
    """Keep the internal active ID and selector widget value aligned."""
    state = st.session_state
    manager = state["plottrace_datasets"]
    dataset_ids = [dataset.id for dataset in manager.datasets]
    if manager.active_id not in dataset_ids:
        manager.active_id = dataset_ids[0] if dataset_ids else None
    state[ACTIVE_DATASET_STATE_KEY] = manager.active_id
    state[DATASET_SELECTOR_STATE_KEY] = manager.active_id


def create_dataset() -> None:
    dataset = st.session_state["plottrace_datasets"].create()
    st.session_state[ACTIVE_DATASET_STATE_KEY] = dataset.id
    st.session_state[DATASET_SELECTOR_STATE_KEY] = dataset.id
    invalidate_click_target()


def select_dataset() -> None:
    manager = st.session_state["plottrace_datasets"]
    dataset_id = st.session_state[DATASET_SELECTOR_STATE_KEY]
    if any(dataset.id == dataset_id for dataset in manager.datasets):
        manager.switch(dataset_id)
    sync_dataset_selection()
    invalidate_click_target()


def rename_dataset(dataset_id: str) -> None:
    manager = st.session_state["plottrace_datasets"]
    key = f"plottrace_dataset_name_{dataset_id}"
    manager.rename(dataset_id, st.session_state[key])
    sync_dataset_selection()
    invalidate_click_target()


def recolor_dataset(dataset_id: str) -> None:
    manager = st.session_state["plottrace_datasets"]
    key = f"plottrace_dataset_color_{dataset_id}"
    manager.set_color(dataset_id, st.session_state[key])
    invalidate_click_target()


def undo_active_point() -> None:
    active = st.session_state["plottrace_datasets"].active
    if active and active.points:
        active.points.pop()
        st.session_state[f"plottrace_remove_point_{active.id}"] = 0
    invalidate_click_target()


def clear_active_dataset() -> None:
    active = st.session_state["plottrace_datasets"].active
    if active:
        st.session_state["plottrace_datasets"].clear(active.id)
        st.session_state[f"plottrace_remove_point_{active.id}"] = 0
    invalidate_click_target()


def select_point_for_removal() -> None:
    invalidate_click_target()


def remove_selected_point(dataset_id: str) -> None:
    key = f"plottrace_remove_point_{dataset_id}"
    st.session_state["plottrace_datasets"].remove_point(
        dataset_id, st.session_state[key]
    )
    st.session_state[key] = 0
    invalidate_click_target()


def request_dataset_deletion(dataset_id: str) -> None:
    st.session_state["plottrace_pending_dataset_delete"] = dataset_id
    invalidate_click_target()


def delete_dataset(dataset_id: str) -> None:
    manager = st.session_state["plottrace_datasets"]
    manager.delete(dataset_id)
    st.session_state["plottrace_pending_dataset_delete"] = None
    sync_dataset_selection()
    invalidate_click_target()


def cancel_dataset_deletion() -> None:
    st.session_state["plottrace_pending_dataset_delete"] = None
    invalidate_click_target()


def set_interaction_mode(mode: str) -> None:
    """Give each interaction phase a fresh component key and click history."""
    state = st.session_state
    if state["plottrace_interaction_mode"] != mode:
        state["plottrace_interaction_mode"] = mode
        state["plottrace_interaction_generation"] += 1
        state["plottrace_last_click"] = None


st.set_page_config(
    page_title="PlotTrace | Plot Digitizer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

for key, value in {
    "plottrace_image_digest": None,
    "plottrace_datasets": DatasetManager(),
    ACTIVE_DATASET_STATE_KEY: None,
    DATASET_SELECTOR_STATE_KEY: None,
    "plottrace_pending_dataset_delete": None,
    "plottrace_calibration_points": [],
    "plottrace_calibration": None,
    "plottrace_pending_recalibration": False,
    "plottrace_last_click": None,
    "plottrace_interaction_mode": "inactive",
    "plottrace_interaction_generation": 0,
    **CALIBRATION_VALUE_DEFAULTS,
    **AXIS_LABEL_DEFAULTS,
}.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
    .plottrace-kicker {
        color: #16806b; font-size: 0.78rem; font-weight: 700;
        letter-spacing: 0.12em; text-transform: uppercase;
    }
    .plottrace-subtitle { color: #536273; font-size: 1.08rem; margin-top: -0.5rem; }
    .stage-card {
        border: 1px solid #dfe7e5; border-radius: 12px; padding: 0.85rem 1rem;
        background: #ffffff; min-height: 82px;
    }
    .stage-card.active { border-color: #16806b; background: #eff8f5; }
    .stage-number { color: #718078; font-size: 0.75rem; font-weight: 700; }
    .stage-name { color: #192b36; font-size: 1rem; font-weight: 700; margin-top: 0.2rem; }
    .stage-status { color: #63716d; font-size: 0.78rem; margin-top: 0.15rem; }
    [data-testid="stFileUploader"] { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="plottrace-kicker">Scientific plotting toolkit</div>',
    unsafe_allow_html=True,
)
st.title("PlotTrace")
st.markdown(
    '<p class="plottrace-subtitle">Turn plotted curves and charts into usable data. '
    "Upload a graph, calibrate its axes, then click plotted points to collect "
    "numerical coordinates.</p>",
    unsafe_allow_html=True,
)

st.markdown("### 1. Upload a graph")
st.write(
    "Choose a PNG, JPG, JPEG, GIF, TIF or TIFF image. Colour and greyscale images "
    "are both supported."
)
uploaded_file = st.file_uploader(
    "Select an image file",
    type=SUPPORTED_EXTENSIONS,
    key="plottrace_image_uploader",
    help="For best results, use a clear image with visible axes and labels.",
)

if uploaded_file is None:
    if st.session_state["plottrace_image_digest"] is not None:
        clear_graph_state(None)
    image = None
    image_format = None
    frame_count = 1
    image_digest = None
    set_interaction_mode("inactive")
    st.info("Upload a graph to begin calibration.")
else:
    image_bytes = uploaded_file.getvalue()
    image_digest = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state["plottrace_image_digest"] != image_digest:
        clear_graph_state(image_digest)
    try:
        image, image_format, frame_count = read_first_frame(image_bytes)
    except (
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as error:
        image = None
        image_format = None
        frame_count = 1
        st.error(
            "This image could not be opened. Please choose a valid PNG, JPG, JPEG, "
            f"GIF, TIF or TIFF file. Details: {error}"
        )

if image is not None:
    if st.session_state["plottrace_pending_recalibration"]:
        interaction_mode = "inactive"
    elif st.session_state["plottrace_calibration"] is None:
        interaction_mode = "calibrate"
    else:
        interaction_mode = "digitize"
    set_interaction_mode(interaction_mode)

calibrated = st.session_state["plottrace_calibration"] is not None
has_image = image is not None
if not has_image:
    active_stage = "Upload"
elif not calibrated:
    active_stage = "Calibrate"
else:
    active_stage = "Digitize"

st.markdown("### Workflow")
workflow_columns = st.columns(4)
dataset_manager = st.session_state["plottrace_datasets"]
workflow = [
    ("01", "Upload", "Complete" if has_image else "Current stage"),
    (
        "02",
        "Calibrate",
        "Complete" if calibrated else ("Current stage" if has_image else "Not started"),
    ),
    (
        "03",
        "Digitize",
        f"{dataset_manager.point_count} points · {len(dataset_manager.datasets)} datasets"
        if calibrated and dataset_manager.point_count
        else ("Current stage" if calibrated else "Not started"),
    ),
    (
        "04",
        "Export",
        "Ready" if dataset_manager.point_count else "Not started",
    ),
]
for column, (number, name, status) in zip(workflow_columns, workflow):
    css_class = "stage-card active" if name == active_stage else "stage-card"
    column.markdown(
        f'<div class="{css_class}"><div class="stage-number">STEP {number}</div>'
        f'<div class="stage-name">{name}</div><div class="stage-status">{status}</div></div>',
        unsafe_allow_html=True,
    )

st.divider()
left_column, right_column = st.columns([1, 1.45], gap="large")
calibration_candidate: AffineCalibration | None = None
calibration_error: str | None = None

with left_column:
    if has_image:
        st.markdown("### 2. Calibrate axes")
        calibration = st.session_state["plottrace_calibration"]
        if calibration is None:
            st.write(
                "Select the axis intersection, then a known point on the X-axis and "
                "a known point on the Y-axis. Enter the graph values for those locations."
            )
            scale_x, scale_y = st.columns(2)
            scale_x.selectbox(
                "X-axis scale",
                ["linear", "log"],
                format_func=lambda value: "Linear" if value == "linear" else "Logarithmic",
                key="plottrace_x_scale",
            )
            scale_y.selectbox(
                "Y-axis scale",
                ["linear", "log"],
                format_func=lambda value: "Linear" if value == "linear" else "Logarithmic",
                key="plottrace_y_scale",
            )

            origin_x, origin_y = st.columns(2)
            origin_x.number_input(
                "Origin X value",
                key="plottrace_origin_x",
                help="The numerical X coordinate at the axis intersection.",
            )
            origin_y.number_input(
                "Origin Y value",
                key="plottrace_origin_y",
                help="The numerical Y coordinate at the axis intersection.",
            )
            x_known, y_known = st.columns(2)
            x_known.number_input(
                "X reference value",
                key="plottrace_x_reference",
                help="The X coordinate at the selected point on the X-axis.",
            )
            y_known.number_input(
                "Y reference value",
                key="plottrace_y_reference",
                help="The Y coordinate at the selected point on the Y-axis.",
            )

            selected_references = st.session_state["plottrace_calibration_points"]
            if len(selected_references) == 3:
                try:
                    calibration_candidate = build_calibration(
                        selected_references[0],
                        selected_references[1],
                        selected_references[2],
                        (
                            st.session_state["plottrace_origin_x"],
                            st.session_state["plottrace_origin_y"],
                        ),
                        st.session_state["plottrace_x_reference"],
                        st.session_state["plottrace_y_reference"],
                        st.session_state["plottrace_x_scale"],
                        st.session_state["plottrace_y_scale"],
                    )
                except CalibrationError as error:
                    calibration_error = str(error)
                    st.error(calibration_error)
                else:
                    st.success("The reference points define a valid calibration.")

            undo_column, reset_column, confirm_column = st.columns(3)
            if undo_column.button(
                "Undo Last Reference",
                disabled=not selected_references,
                use_container_width=True,
            ):
                selected_references.pop()
                invalidate_click_target()
                st.rerun()
            if reset_column.button(
                "Reset reference points",
                disabled=not selected_references,
                use_container_width=True,
            ):
                st.session_state["plottrace_calibration_points"] = []
                invalidate_click_target()
                st.rerun()
            if confirm_column.button(
                "Confirm calibration",
                disabled=calibration_candidate is None,
                use_container_width=True,
            ):
                st.session_state["plottrace_calibration"] = calibration_candidate
                if not dataset_manager.datasets:
                    dataset_manager.create()
                    st.session_state["plottrace_active_dataset"] = (
                        dataset_manager.active_id
                    )
                st.rerun()
        elif st.session_state["plottrace_pending_recalibration"]:
            dataset_count = len(dataset_manager.datasets)
            point_count = dataset_manager.point_count
            st.warning(
                "Recalibrating will clear the current calibration and "
                f"{dataset_count} dataset(s) containing {point_count} point(s)."
            )
            reset_column, keep_column = st.columns(2)
            if reset_column.button(
                "Confirm reset and recalibrate",
                type="primary",
                use_container_width=True,
            ):
                clear_graph_state(image_digest)
                st.rerun()
            if keep_column.button("Keep current calibration", use_container_width=True):
                st.session_state["plottrace_pending_recalibration"] = False
                st.rerun()
        else:
            st.success(
                f"Calibration confirmed · X {calibration.x_scale}, "
                f"Y {calibration.y_scale}."
            )
            if st.button(
                "Reset calibration"
                if not dataset_manager.datasets
                else "Recalibrate axes",
                use_container_width=True,
            ):
                if dataset_manager.datasets:
                    st.session_state["plottrace_pending_recalibration"] = True
                else:
                    st.session_state["plottrace_calibration"] = None
                    st.session_state["plottrace_calibration_points"] = []
                    invalidate_click_target()
                st.rerun()

        with st.container(border=True):
            st.markdown("**First time here?**")
            st.markdown(
                "1. Click the axis intersection (origin).\n"
                "2. Click a known location along the X-axis.\n"
                "3. Click a known location along the Y-axis.\n"
                "4. Enter their numerical values and confirm calibration."
            )
            st.caption(
                "The origin values are entered independently; the axis intersection "
                "does not have to be (0, 0)."
            )
    else:
        st.markdown("### 2. Calibrate axes")
        st.info("Upload a valid graph image before calibrating its axes.")

with right_column:
    if image is None:
        st.markdown("### 3. Digitize")
        st.info("Your graph preview will appear here after you upload an image.")
    else:
        width, height = image.size
        st.markdown(f"**{uploaded_file.name}** · {width} × {height} px · {image_format}")

        calibration_points = st.session_state["plottrace_calibration_points"]
        dataset_manager = st.session_state["plottrace_datasets"]
        active_dataset = dataset_manager.active

        if calibrated:
            label_x_column, label_y_column = st.columns(2)
            label_x_column.text_input(
                "X-axis label",
                key="plottrace_x_axis_label",
                help="Shown in coordinate tables and CSV exports.",
            )
            label_y_column.text_input(
                "Y-axis label",
                key="plottrace_y_axis_label",
                help="Shown in coordinate tables and CSV exports.",
            )
            st.markdown("#### Datasets")
            selection_column, create_column = st.columns([3, 1])
            if dataset_manager.datasets:
                dataset_ids = [dataset.id for dataset in dataset_manager.datasets]
                sync_dataset_selection()
                selection_column.selectbox(
                    "Active dataset",
                    dataset_ids,
                    format_func=lambda dataset_id: dataset_manager.get(
                        dataset_id
                    ).name,
                    key=DATASET_SELECTOR_STATE_KEY,
                    on_change=select_dataset,
                    label_visibility="collapsed",
                )
                active_dataset = dataset_manager.active
            else:
                selection_column.info("No datasets yet.")
            create_column.button(
                "＋ Dataset",
                key="plottrace_create_dataset",
                on_click=create_dataset,
                use_container_width=True,
                help="Create and select a new dataset.",
            )

            for dataset in dataset_manager.datasets:
                st.markdown(
                    f'<span style="display:inline-block;width:0.75em;height:0.75em;'
                    f'background:{dataset.color};border:1px solid #536273;'
                    f'margin-right:0.45em"></span><strong>{escape(dataset.name)}</strong>'
                    f' · {len(dataset.points)} point(s)',
                    unsafe_allow_html=True,
                )

            if active_dataset is not None:
                name_column, color_column = st.columns([3, 1])
                name_key = f"plottrace_dataset_name_{active_dataset.id}"
                color_key = f"plottrace_dataset_color_{active_dataset.id}"
                if name_key not in st.session_state:
                    st.session_state[name_key] = active_dataset.name
                if color_key not in st.session_state:
                    st.session_state[color_key] = active_dataset.color
                name_column.text_input(
                    "Dataset name",
                    key=name_key,
                    on_change=rename_dataset,
                    args=(active_dataset.id,),
                )
                color_column.color_picker(
                    "Marker colour",
                    key=color_key,
                    on_change=recolor_dataset,
                )

                undo_column, clear_column, delete_column = st.columns(3)
                undo_column.button(
                    "Undo last",
                    key=f"plottrace_undo_{active_dataset.id}",
                    on_click=undo_active_point,
                    disabled=not active_dataset.points,
                    use_container_width=True,
                )
                clear_column.button(
                    "Clear points",
                    key=f"plottrace_clear_{active_dataset.id}",
                    on_click=clear_active_dataset,
                    disabled=not active_dataset.points,
                    use_container_width=True,
                )
                delete_column.button(
                    "Delete dataset",
                    key=f"plottrace_request_delete_{active_dataset.id}",
                    on_click=request_dataset_deletion,
                    args=(active_dataset.id,),
                    use_container_width=True,
                )

            pending_delete = st.session_state["plottrace_pending_dataset_delete"]
            if pending_delete is not None:
                pending_dataset = dataset_manager.get(pending_delete)
                st.warning(
                    f"Delete “{pending_dataset.name}” and its "
                    f"{len(pending_dataset.points)} point(s)? This cannot be undone."
                )
                confirm_column, cancel_column = st.columns(2)
                confirm_column.button(
                    "Confirm delete",
                    key=f"plottrace_confirm_delete_{pending_delete}",
                    type="primary",
                    on_click=delete_dataset,
                    args=(pending_delete,),
                    use_container_width=True,
                )
                cancel_column.button(
                    "Cancel",
                    key="plottrace_cancel_dataset_delete",
                    on_click=cancel_dataset_deletion,
                    use_container_width=True,
                )

            if active_dataset is not None and active_dataset.points:
                point_key = f"plottrace_remove_point_{active_dataset.id}"
                if point_key not in st.session_state:
                    st.session_state[point_key] = 0
                remove_column, remove_button_column = st.columns([3, 1])
                remove_column.selectbox(
                    "Point to remove",
                    range(len(active_dataset.points)),
                    format_func=lambda index: f"Point {index + 1}",
                    key=point_key,
                    on_change=select_point_for_removal,
                )
                remove_button_column.button(
                    "Remove",
                    key=f"plottrace_remove_button_{active_dataset.id}",
                    on_click=remove_selected_point,
                    args=(active_dataset.id,),
                    use_container_width=True,
                )

        active_dataset = dataset_manager.active
        marked_image = image_with_markers(
            image, calibration_points, dataset_manager.datasets
        )
        click_enabled = (
            st.session_state["plottrace_interaction_mode"] == "calibrate"
            or (
                st.session_state["plottrace_interaction_mode"] == "digitize"
                and active_dataset is not None
            )
        )

        if (
            st.session_state["plottrace_pending_recalibration"]
            or st.session_state["plottrace_pending_dataset_delete"] is not None
            or not click_enabled
        ):
            st.markdown("### 3. Digitize")
            st.image(marked_image, width="stretch")
            if calibrated and active_dataset is None:
                st.info("Create a dataset to begin digitizing points.")
        else:
            click = streamlit_image_coordinates(
                marked_image,
                width="stretch",
                key=(
                    f"plottrace_clickable_{image_digest}_"
                    f"{st.session_state['plottrace_interaction_mode']}_"
                    f"{st.session_state['plottrace_interaction_generation']}"
                ),
                cursor="crosshair",
            )
            if click is not None:
                event_id = (click["unix_time"], click["x"], click["y"])
                if event_id != st.session_state["plottrace_last_click"]:
                    pixel = map_click_to_image(click, image.size)
                    if st.session_state["plottrace_interaction_mode"] == "calibrate":
                        if len(calibration_points) < 3:
                            calibration_points.append(pixel)
                    elif st.session_state["plottrace_interaction_mode"] == "digitize":
                        active_dataset = st.session_state[
                            "plottrace_datasets"
                        ].active
                        if active_dataset is not None:
                            active_dataset.points.append(pixel)
                    st.session_state["plottrace_last_click"] = event_id
                    st.rerun()

        if st.session_state["plottrace_interaction_mode"] == "calibrate":
            reference_names = [
                "axis intersection (origin)",
                "known X-axis point",
                "known Y-axis point",
            ]
            selected_count = len(calibration_points)
            if selected_count < 3:
                st.info(
                    f"Click the {reference_names[selected_count]} "
                    f"({selected_count + 1} of 3)."
                )
            else:
                st.caption(
                    "All three references are selected. Adjust or reset them if needed, "
                    "then confirm calibration."
                )
            st.caption(
                "Markers O, X and Y are calibration references. They are separate "
                "from coloured dataset markers."
            )
        elif not st.session_state["plottrace_pending_recalibration"]:
            st.markdown("### 3. Digitize")
            if active_dataset is not None:
                st.caption(
                    f"Click the graph to add points to **{active_dataset.name}**. "
                    "Calibration references remain separately labelled."
                )
                st.metric("Points in active dataset", len(active_dataset.points))
            if active_dataset and active_dataset.points:
                coordinate_rows = []
                for index, pixel in enumerate(active_dataset.points, start=1):
                    try:
                        x_value, y_value = st.session_state[
                            "plottrace_calibration"
                        ].pixel_to_data(pixel)
                    except CalibrationError as error:
                        st.error(f"Could not convert point {index}: {error}")
                        continue
                    coordinate_rows.append(
                        {
                            "Point": index,
                            "X": x_value,
                            "Y": y_value,
                        }
                    )
                st.dataframe(
                    coordinate_rows,
                    column_config={
                        "X": st.column_config.NumberColumn(
                            label=st.session_state["plottrace_x_axis_label"]
                        ),
                        "Y": st.column_config.NumberColumn(
                            label=st.session_state["plottrace_y_axis_label"]
                        ),
                    },
                    hide_index=True,
                    width="stretch",
                )
            elif active_dataset is not None:
                st.caption("No data points in this dataset yet.")

        if frame_count > 1:
            st.info(
                f"This image contains {frame_count} frames. PlotTrace is displaying "
                "the first frame."
            )

st.divider()
st.markdown("### 4. Export CSV")
st.write(
    "Preview and download calibrated coordinates for all datasets. "
    "Datasets are arranged side by side."
)
datasets = st.session_state["plottrace_datasets"].datasets
calibration = st.session_state["plottrace_calibration"]
export_csv = ""
export_error = None
if calibration is not None:
    try:
        export_csv = coordinates_csv(
            datasets,
            calibration,
            st.session_state["plottrace_x_axis_label"],
            st.session_state["plottrace_y_axis_label"],
        )
    except CalibrationError as error:
        export_error = str(error)
if calibration is not None:
    if export_error is None:
        st.code(export_csv, language="csv")
    else:
        st.error(f"Could not prepare the CSV export: {export_error}")
else:
    st.info("Calibrate the graph to preview and export coordinates.")
st.download_button(
    "Download CSV",
    data=encode_csv_for_download(export_csv),
    file_name="plottrace_coordinates.csv",
    mime="text/csv",
    disabled=(
        calibration is None
        or not dataset_manager.point_count
        or export_error is not None
    ),
)
