"""Dataset state and editing operations for PlotTrace."""

from __future__ import annotations

from colorsys import hls_to_rgb
from dataclasses import dataclass, field


@dataclass
class Dataset:
    """A named, coloured collection of digitized image points."""

    id: str
    name: str
    color: str
    points: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class DatasetManager:
    """Manage datasets while keeping their identifiers stable across reruns."""

    datasets: list[Dataset] = field(default_factory=list)
    active_id: str | None = None
    next_id: int = 1

    @property
    def active(self) -> Dataset | None:
        """Return the active dataset, if one is selected."""
        return next(
            (dataset for dataset in self.datasets if dataset.id == self.active_id),
            None,
        )

    @property
    def point_count(self) -> int:
        """Return the total number of points across all datasets."""
        return sum(len(dataset.points) for dataset in self.datasets)

    def create(self, name: str | None = None) -> Dataset:
        """Create and activate a dataset with a colour distinct from recent ones."""
        dataset_id = f"dataset-{self.next_id}"
        default_name = f"Dataset {self.next_id}"
        color = dataset_color(self.next_id - 1)
        dataset = Dataset(dataset_id, (name or default_name).strip() or default_name, color)
        self.datasets.append(dataset)
        self.active_id = dataset.id
        self.next_id += 1
        return dataset

    def switch(self, dataset_id: str) -> Dataset:
        """Select an existing dataset and return it."""
        dataset = self.get(dataset_id)
        self.active_id = dataset.id
        return dataset

    def get(self, dataset_id: str) -> Dataset:
        """Return a dataset by ID or raise KeyError."""
        for dataset in self.datasets:
            if dataset.id == dataset_id:
                return dataset
        raise KeyError(f"Unknown dataset: {dataset_id}")

    def rename(self, dataset_id: str, name: str) -> str:
        """Set a non-empty dataset name and return the resulting name."""
        dataset = self.get(dataset_id)
        cleaned_name = name.strip()
        if cleaned_name:
            dataset.name = cleaned_name
        return dataset.name

    def set_color(self, dataset_id: str, color: str) -> None:
        """Set the dataset marker colour."""
        if len(color) != 7 or not color.startswith("#"):
            raise ValueError("Dataset colours must use #RRGGBB format.")
        int(color[1:], 16)
        self.get(dataset_id).color = color

    def remove_point(self, dataset_id: str, index: int) -> tuple[int, int]:
        """Remove and return a point by its zero-based position."""
        return self.get(dataset_id).points.pop(index)

    def clear(self, dataset_id: str) -> None:
        """Remove all points from one dataset."""
        self.get(dataset_id).points.clear()

    def delete(self, dataset_id: str) -> None:
        """Delete a dataset and select another one if necessary."""
        self.get(dataset_id)
        self.datasets = [
            dataset for dataset in self.datasets if dataset.id != dataset_id
        ]
        if self.active_id == dataset_id:
            self.active_id = self.datasets[0].id if self.datasets else None


def dataset_color(index: int) -> str:
    """Return a repeatably distributed marker colour for a dataset index."""
    hue = (index * 0.618033988749895) % 1
    red, green, blue = hls_to_rgb(hue, 0.46, 0.72)
    return f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}"
