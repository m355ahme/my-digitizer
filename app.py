"""Locus: an upload-first plot digitizer."""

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
from my_digitizer.image_coordinates import (
    calculate_image_viewport,
    map_click_to_image,
)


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
IMAGE_ZOOM_CHOICES = (1.0, 1.5, 2.0, 3.0, 4.0)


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
                "plottrace_coordinate_editor_",
                "plottrace_coordinate_edit_error_",
            )
        ):
            del state[key]
    state["plottrace_calibration_points"] = []
    state["plottrace_calibration"] = None
    state["plottrace_pending_recalibration"] = False
    state["plottrace_last_click"] = None
    state["plottrace_interaction_mode"] = "inactive"
    state["plottrace_interaction_generation"] += 1
    state["plottrace_image_zoom"] = 1.0
    state["plottrace_image_horizontal_position"] = 50
    state["plottrace_image_vertical_position"] = 50
    for key, value in CALIBRATION_VALUE_DEFAULTS.items():
        state[key] = value


def reset_image_view() -> None:
    """Return to the full image and invalidate any click from the prior view."""
    state = st.session_state
    state["plottrace_image_zoom"] = 1.0
    state["plottrace_image_horizontal_position"] = 50
    state["plottrace_image_vertical_position"] = 50
    invalidate_click_target()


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


def apply_coordinate_edits(dataset_id: str, point_indices: list[int]) -> None:
    """Apply data-editor deltas to the current dataset and discard the stale delta."""
    state = st.session_state
    manager = state["plottrace_datasets"]
    editor_key = f"plottrace_coordinate_editor_{dataset_id}"
    error_key = f"plottrace_coordinate_edit_error_{dataset_id}"
    editor_state = state.get(editor_key, {})
    errors = []

    if manager.active_id == dataset_id:
        dataset = manager.get(dataset_id)
        calibration = state["plottrace_calibration"]
        for row_index, changes in editor_state.get("edited_rows", {}).items():
            point_number = str(row_index)
            try:
                index = point_indices[int(row_index)]
                point_number = str(index + 1)
                if not 0 <= index < len(dataset.points):
                    raise IndexError("The selected point no longer exists.")
                current = calibration.pixel_to_data(dataset.points[index])
                coordinates = (
                    changes.get("X", current[0]),
                    changes.get("Y", current[1]),
                )
                manager.update_point_from_data(
                    dataset_id, index, coordinates, calibration
                )
            except (CalibrationError, IndexError, TypeError, ValueError) as error:
                errors.append(f"Point {point_number}: {error}")

    if errors:
        state[error_key] = " ".join(errors)
    else:
        state.pop(error_key, None)
    state.pop(editor_key, None)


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
        st.session_state.pop(f"plottrace_coordinate_editor_{active.id}", None)
        active.points.pop()
        st.session_state[f"plottrace_remove_point_{active.id}"] = 0
    invalidate_click_target()


def clear_active_dataset() -> None:
    active = st.session_state["plottrace_datasets"].active
    if active:
        st.session_state.pop(f"plottrace_coordinate_editor_{active.id}", None)
        st.session_state["plottrace_datasets"].clear(active.id)
        st.session_state[f"plottrace_remove_point_{active.id}"] = 0
    invalidate_click_target()


def select_point_for_removal() -> None:
    invalidate_click_target()


def remove_selected_point(dataset_id: str) -> None:
    key = f"plottrace_remove_point_{dataset_id}"
    st.session_state.pop(f"plottrace_coordinate_editor_{dataset_id}", None)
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
    st.session_state.pop(f"plottrace_coordinate_editor_{dataset_id}", None)
    st.session_state.pop(f"plottrace_coordinate_edit_error_{dataset_id}", None)
    st.session_state["plottrace_pending_dataset_delete"] = None
    sync_dataset_selection()
    invalidate_click_target()


def cancel_dataset_deletion() -> None:
    st.session_state["plottrace_pending_dataset_delete"] = None
    invalidate_click_target()


def undo_calibration_reference() -> None:
    references = st.session_state["plottrace_calibration_points"]
    if references:
        references.pop()
    invalidate_click_target()


def reset_calibration_references() -> None:
    st.session_state["plottrace_calibration_points"] = []
    invalidate_click_target()


def set_interaction_mode(mode: str) -> None:
    """Give each interaction phase a fresh component key and click history."""
    state = st.session_state
    if state["plottrace_interaction_mode"] != mode:
        state["plottrace_interaction_mode"] = mode
        state["plottrace_interaction_generation"] += 1
        state["plottrace_last_click"] = None


st.set_page_config(
    page_title="Locus | Plot Digitizer",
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
    "plottrace_image_zoom": 1.0,
    "plottrace_image_horizontal_position": 50,
    "plottrace_image_vertical_position": 50,
    **CALIBRATION_VALUE_DEFAULTS,
    **AXIS_LABEL_DEFAULTS,
}.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.markdown(
    """
    <style>
    .block-container { max-width: 1280px; padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .locus-header {
        display: flex; align-items: center; gap: 1.15rem;
        margin: 0.25rem 0 1rem; padding: 1.15rem 1.4rem;
        border: 1px solid #dfe7e5; border-radius: 16px;
        background: linear-gradient(115deg, #f2faf7 0%, #ffffff 68%);
    }
    .locus-mark { flex: 0 0 76px; width: 76px; height: 76px; }
    .locus-wordmark {
        color: #192b36; font-size: 2.45rem; line-height: 1;
        font-weight: 750; letter-spacing: -0.055em;
    }
    .locus-subtitle { color: #536273; font-size: 1rem; margin: 0.3rem 0 0; }
    .locus-description {
        color: #64748B; font-size: 0.875rem; line-height: 1.4;
        margin: 0.35rem 0 0;
    }
    .workflow {
        display: flex; align-items: center; gap: 0.55rem;
        margin: 0 0 1rem; padding: 0.7rem 0.9rem;
        border: 1px solid #dfe7e5; border-radius: 12px;
        background: #ffffff; overflow-x: auto;
    }
    .workflow-step {
        display: flex; align-items: center; gap: 0.45rem;
        color: #64748B; font-size: 0.82rem; white-space: nowrap;
    }
    .workflow-step strong { color: #142B40; font-weight: 650; }
    .workflow-step.active strong { color: #0F766E; }
    .workflow-step.done strong { color: #0F766E; }
    .workflow-dot {
        display: inline-flex; align-items: center; justify-content: center;
        width: 1.45rem; height: 1.45rem; border-radius: 50%;
        border: 1px solid #cbd5e1; color: #64748B; font-size: 0.7rem;
        font-weight: 700;
    }
    .workflow-step.active .workflow-dot,
    .workflow-step.done .workflow-dot {
        color: white; border-color: #0F766E; background: #0F766E;
    }
    .workflow-separator { color: #cbd5e1; }
    [data-testid="stFileUploader"] { border-radius: 12px; }
    [data-testid="stFileUploaderDropzone"] {
        background: #ffffff; border-color: #cbd5e1;
    }
    .stButton > button, .stDownloadButton > button { border-radius: 8px; }
    @media (max-width: 640px) {
        .locus-header { gap: 0.8rem; padding: 1rem; }
        .locus-mark { flex-basis: 58px; width: 58px; height: 58px; }
        .locus-wordmark { font-size: 2rem; }
        .workflow { gap: 0.4rem; padding: 0.6rem; }
        .workflow-step { gap: 0.3rem; font-size: 0.75rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <header class="locus-header">
      <svg class="locus-mark" viewBox="0 0 80 80" role="img" aria-label="Locus logo">
        <path d="M15 12v53h54" fill="none" stroke="#192b36" stroke-width="2.5"
              stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M23 52c8-1 11-21 21-19s11 18 18 12 7-16 13-21"
              fill="none" stroke="#16806b" stroke-width="3.5"
              stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="23" cy="52" r="3.4" fill="#192b36"/>
        <circle cx="44" cy="33" r="3.4" fill="#16806b" stroke="#fff" stroke-width="1.5"/>
        <circle cx="62" cy="45" r="3.4" fill="#16806b" stroke="#fff" stroke-width="1.5"/>
        <circle cx="75" cy="24" r="3.4" fill="#192b36"/>
      </svg>
      <div>
        <div class="locus-wordmark">locus.</div>
        <p class="locus-subtitle">Plot Digitizer</p>
        <p class="locus-description">Transform plot images into accurate, exportable data.</p>
      </div>
    </header>
    """,
    unsafe_allow_html=True,
)

workflow_placeholder = st.empty()

st.markdown("### Upload a graph")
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

dataset_manager = st.session_state["plottrace_datasets"]
calibrated = st.session_state["plottrace_calibration"] is not None
has_points = dataset_manager.point_count > 0
if image is None:
    active_stage = "Upload"
elif not calibrated:
    active_stage = "Calibrate"
elif not has_points:
    active_stage = "Digitize"
else:
    active_stage = "Export"
workflow_steps = [
    ("Upload", image is not None),
    ("Calibrate", calibrated),
    ("Digitize", has_points),
    ("Export", has_points),
]
workflow_html = ['<nav class="workflow" aria-label="Digitizing workflow">']
for index, (name, complete) in enumerate(workflow_steps, start=1):
    status_class = "active" if name == active_stage else ("done" if complete else "")
    workflow_html.append(
        f'<div class="workflow-step {status_class}">'
        f'<span class="workflow-dot">{index:02d}</span>'
        f'<strong>{name}</strong></div>'
    )
    if index < len(workflow_steps):
        workflow_html.append('<span class="workflow-separator">›</span>')
workflow_html.append("</nav>")
workflow_placeholder.markdown("".join(workflow_html), unsafe_allow_html=True)

if image is not None:
    st.caption(
        f"{uploaded_file.name} · {image.size[0]} × {image.size[1]} px · "
        f"{image_format}{f' · {frame_count} frames' if frame_count > 1 else ''}"
    )
    graph_column, controls_column = st.columns([1.55, 1], gap="large")
    calibration_candidate: AffineCalibration | None = None
    calibration_error: str | None = None
    calibration = st.session_state["plottrace_calibration"]
    calibration_points = st.session_state["plottrace_calibration_points"]
    dataset_manager = st.session_state["plottrace_datasets"]

    with controls_column:
        st.markdown("### Calibrate axes")
        calibration = st.session_state["plottrace_calibration"]
        if calibration is None:
            st.caption(
                "Click the origin, then known X- and Y-axis points on the graph. "
                "Enter the values for those references here."
            )
            scale_x, scale_y = st.columns(2)
            scale_x.selectbox(
                "X scale", ["linear", "log"],
                format_func=lambda value: "Linear" if value == "linear" else "Logarithmic",
                key="plottrace_x_scale",
            )
            scale_y.selectbox(
                "Y scale", ["linear", "log"],
                format_func=lambda value: "Linear" if value == "linear" else "Logarithmic",
                key="plottrace_y_scale",
            )
            origin_x, origin_y = st.columns(2)
            origin_x.number_input("Origin X", key="plottrace_origin_x")
            origin_y.number_input("Origin Y", key="plottrace_origin_y")
            x_known, y_known = st.columns(2)
            x_known.number_input("X reference", key="plottrace_x_reference")
            y_known.number_input("Y reference", key="plottrace_y_reference")

            selected_references = calibration_points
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
                    st.success("Valid calibration. Confirm to start digitizing.")

            undo_column, reset_column = st.columns(2)
            confirm_column = st.container()
            undo_column.button(
                "Undo last reference",
                key="plottrace_undo_reference",
                disabled=not selected_references,
                use_container_width=True,
                on_click=undo_calibration_reference,
            )
            reset_column.button(
                "Reset references",
                key="plottrace_reset_references",
                disabled=not selected_references,
                use_container_width=True,
                on_click=reset_calibration_references,
            )
            with confirm_column:
                if st.button(
                    "Confirm calibration",
                    type="primary",
                    disabled=calibration_candidate is None,
                    use_container_width=True,
                ):
                    st.session_state["plottrace_calibration"] = calibration_candidate
                    if not dataset_manager.datasets:
                        dataset_manager.create()
                        st.session_state[ACTIVE_DATASET_STATE_KEY] = (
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
                "Recalibrate axes" if dataset_manager.datasets else "Reset calibration",
                use_container_width=True,
            ):
                if dataset_manager.datasets:
                    st.session_state["plottrace_pending_recalibration"] = True
                    invalidate_click_target()
                else:
                    st.session_state["plottrace_calibration"] = None
                    st.session_state["plottrace_calibration_points"] = []
                    invalidate_click_target()
                st.rerun()

        if calibration is not None and not st.session_state["plottrace_pending_recalibration"]:
            st.divider()
            st.markdown("### Digitize")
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

            dataset_summary = " · ".join(
                f"{escape(dataset.name)} ({len(dataset.points)})"
                for dataset in dataset_manager.datasets
            )
            if dataset_summary:
                st.caption(f"All datasets: {dataset_summary}")

            active_dataset = dataset_manager.active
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
                    args=(active_dataset.id,),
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

    with graph_column:
        marked_image = image_with_markers(
            image, calibration_points, dataset_manager.datasets
        )
        zoom = st.session_state["plottrace_image_zoom"]
        viewport = calculate_image_viewport(
            image.size,
            zoom,
            st.session_state["plottrace_image_horizontal_position"] / 100,
            st.session_state["plottrace_image_vertical_position"] / 100,
        )
        visible_image = marked_image.crop(viewport)
        active_dataset = dataset_manager.active
        click_enabled = (
            st.session_state["plottrace_interaction_mode"] == "calibrate"
            or (
                st.session_state["plottrace_interaction_mode"] == "digitize"
                and active_dataset is not None
            )
        )
        st.markdown("### Graph")
        zoom_column, horizontal_column, vertical_column, reset_column = st.columns(
            [0.8, 1.15, 1.15, 0.75], gap="small"
        )
        zoom_column.selectbox(
            "Zoom",
            IMAGE_ZOOM_CHOICES,
            format_func=lambda value: f"{int(value * 100)}%",
            key="plottrace_image_zoom",
            on_change=invalidate_click_target,
        )
        horizontal_column.slider(
            "Horizontal",
            min_value=0,
            max_value=100,
            key="plottrace_image_horizontal_position",
            disabled=zoom == 1.0,
            on_change=invalidate_click_target,
        )
        vertical_column.slider(
            "Vertical",
            min_value=0,
            max_value=100,
            key="plottrace_image_vertical_position",
            disabled=zoom == 1.0,
            on_change=invalidate_click_target,
        )
        reset_column.button(
            "Reset view",
            key="plottrace_reset_image_view",
            on_click=reset_image_view,
            use_container_width=True,
        )
        if (
            st.session_state["plottrace_pending_recalibration"]
            or st.session_state["plottrace_pending_dataset_delete"] is not None
            or not click_enabled
        ):
            st.image(visible_image, width="stretch")
        else:
            click = streamlit_image_coordinates(
                visible_image,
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
                    pixel = map_click_to_image(click, image.size, viewport)
                    if st.session_state["plottrace_interaction_mode"] == "calibrate":
                        if len(calibration_points) < 3:
                            calibration_points.append(pixel)
                    elif st.session_state["plottrace_interaction_mode"] == "digitize":
                        active_dataset = st.session_state[
                            "plottrace_datasets"
                        ].active
                        if active_dataset is not None:
                            st.session_state.pop(
                                f"plottrace_coordinate_editor_{active_dataset.id}",
                                None,
                            )
                            st.session_state["plottrace_datasets"].add_point(
                                active_dataset.id, pixel
                            )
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
                "Markers O, X and Y are calibration references; coloured markers are datasets."
            )
        elif not st.session_state["plottrace_pending_recalibration"]:
            if active_dataset is not None:
                st.caption(f"Click the graph to add points to **{active_dataset.name}**.")
                st.metric("Points in active dataset", len(active_dataset.points))
            if active_dataset and active_dataset.points:
                coordinate_rows = []
                coordinate_point_indices = []
                for index, pixel in enumerate(active_dataset.points, start=1):
                    try:
                        x_value, y_value = calibration.pixel_to_data(pixel)
                    except CalibrationError as error:
                        st.error(f"Could not convert point {index}: {error}")
                        continue
                    coordinate_rows.append({"Point": index, "X": x_value, "Y": y_value})
                    coordinate_point_indices.append(index - 1)
                st.caption("Edit X or Y directly to reposition a marker on the graph.")
                st.data_editor(
                    coordinate_rows,
                    column_config={
                        "Point": st.column_config.NumberColumn(
                            "Point", disabled=True
                        ),
                        "X": st.column_config.NumberColumn(
                            label=st.session_state["plottrace_x_axis_label"],
                            format="%.17g",
                        ),
                        "Y": st.column_config.NumberColumn(
                            label=st.session_state["plottrace_y_axis_label"],
                            format="%.17g",
                        ),
                    },
                    hide_index=True,
                    num_rows="fixed",
                    width="stretch",
                    height=min(300, max(100, 38 + 35 * len(coordinate_rows))),
                    key=f"plottrace_coordinate_editor_{active_dataset.id}",
                    on_change=apply_coordinate_edits,
                    args=(active_dataset.id, coordinate_point_indices),
                )
                edit_error = st.session_state.get(
                    f"plottrace_coordinate_edit_error_{active_dataset.id}"
                )
                if edit_error:
                    st.error(f"Could not update coordinates: {edit_error}")
            elif active_dataset is not None:
                st.caption("No data points in this dataset yet.")
            elif calibrated:
                st.info("Create a dataset to begin digitizing points.")

if image is not None and dataset_manager.point_count:
    st.divider()
    st.markdown("### Export")
    st.caption("Preview and download calibrated coordinates for all datasets.")
    datasets = dataset_manager.datasets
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
    if export_error is None:
        st.code(export_csv, language="csv")
    else:
        st.error(f"Could not prepare the CSV export: {export_error}")
    st.download_button(
        "Download CSV",
        data=encode_csv_for_download(export_csv),
        file_name="locus_data.csv",
        mime="text/csv",
        disabled=calibration is None or export_error is not None,
        type="primary",
    )
