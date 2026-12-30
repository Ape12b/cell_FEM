"""A small, runnable baseline implementation of the Dynamic Cellular FEM.

The model follows the *mechanical* workflow described for DyCelFEM (PMC5414907):
each cell is a deformable polygon filled with constant-strain triangular elements.
It is deliberately a compact research/teaching baseline, rather than a calibrated
replacement for the full published model.  In particular, adhesions are represented
by a drag/anchoring force and cell--cell exclusion by a short-range penalty force.

Run ``python dycelfem.py`` to save a wound-closure animation snapshot.  SciPy,
NumPy, and Matplotlib are the only dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as PolygonPatch
from scipy.spatial import Delaunay


EPS = 1.0e-10


def polygon_area(points: np.ndarray) -> float:
    """Return the unsigned area of an ordered planar polygon."""
    return float(abs(np.dot(points[:, 0], np.roll(points[:, 1], -1)) -
                     np.dot(points[:, 1], np.roll(points[:, 0], -1))) / 2.0)


def points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting test used to reject Delaunay triangles outside a cell."""
    x, y = points[:, 0], points[:, 1]
    a, b = polygon, np.roll(polygon, -1, axis=0)
    crosses = ((a[:, 1] > y[:, None]) != (b[:, 1] > y[:, None]))
    x_cross = (b[:, 0] - a[:, 0]) * (y[:, None] - a[:, 1]) / (b[:, 1] - a[:, 1] + EPS) + a[:, 0]
    return np.logical_xor.reduce(crosses & (x[:, None] < x_cross), axis=1)


def clip_polygon_half_plane(polygon: np.ndarray, normal: np.ndarray, offset: float,
                            keep_positive: bool) -> np.ndarray:
    """Clip an ordered polygon against ``normal . x = offset`` (Sutherland--Hodgman)."""
    result: list[np.ndarray] = []
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        ds, de = np.dot(normal, start) - offset, np.dot(normal, end) - offset
        inside_s = ds >= -EPS if keep_positive else ds <= EPS
        inside_e = de >= -EPS if keep_positive else de <= EPS
        if inside_s:
            result.append(start)
        if inside_s != inside_e:
            # The denominator cannot be zero here, because the endpoints differ in side.
            result.append(start + (end - start) * ds / (ds - de))
    return np.asarray(result, dtype=float)


@dataclass
class Cell:
    """A single cell as an oriented boundary polygon and a triangular FEM mesh.

    ``young_modulus`` maps to the elastic stiffness of the cytoplasm, while
    ``poisson_ratio`` gives a plane-stress material. ``adhesion`` is a substrate
    anchoring/viscous drag coefficient. ``growth_rate`` is fractional target-area
    increase per unit simulation time; a mismatch between target and current element
    area produces an outward growth force.  Forces have arbitrary but consistent
    simulation units, so these parameters are intended to be fitted experimentally.
    """

    identifier: int
    boundary: np.ndarray
    migration_direction: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))
    migrating: bool = True
    growing: bool = True
    young_modulus: float = 25.0
    poisson_ratio: float = 0.35
    adhesion: float = 2.0
    protrusion_strength: float = 1.5
    contraction_strength: float = 0.8
    growth_rate: float = 0.08
    division_multiplier: float = 1.85
    mesh_spacing: float = 0.35
    vertices: np.ndarray = field(init=False)
    triangles: np.ndarray = field(init=False)
    boundary_count: int = field(init=False)
    rest_triangle_areas: np.ndarray = field(init=False)
    target_area: float = field(init=False)
    reference_vertices: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.boundary = np.asarray(self.boundary, dtype=float)
        if len(self.boundary) < 3 or polygon_area(self.boundary) < EPS:
            raise ValueError("A cell boundary needs at least three non-collinear vertices.")
        self.migration_direction = np.asarray(self.migration_direction, dtype=float)
        self.migration_direction /= np.linalg.norm(self.migration_direction) + EPS
        self.remesh(reset_target=True)

    @property
    def area(self) -> float:
        """Current polygonal cell area, used for volume/area growth and division."""
        return polygon_area(self.boundary)

    @property
    def centroid(self) -> np.ndarray:
        return self.boundary.mean(axis=0)

    def remesh(self, reset_target: bool = False) -> None:
        """Triangulate boundary plus a regular grid of internal material vertices."""
        self.boundary_count = len(self.boundary)
        low, high = self.boundary.min(axis=0), self.boundary.max(axis=0)
        xs = np.arange(low[0] + self.mesh_spacing / 2, high[0], self.mesh_spacing)
        ys = np.arange(low[1] + self.mesh_spacing / 2, high[1], self.mesh_spacing)
        grid = np.array(np.meshgrid(xs, ys)).reshape(2, -1).T if len(xs) and len(ys) else np.empty((0, 2))
        interior = grid[points_in_polygon(grid, self.boundary)] if len(grid) else grid
        self.vertices = np.vstack((self.boundary, interior))
        simplices = Delaunay(self.vertices).simplices
        centres = self.vertices[simplices].mean(axis=1)
        self.triangles = simplices[points_in_polygon(centres, self.boundary)]
        if not len(self.triangles):
            raise ValueError("Could not construct an interior triangular mesh.")
        self.reference_vertices = self.vertices.copy()
        self.rest_triangle_areas = self.triangle_areas()
        if reset_target:
            self.target_area = self.area

    def triangle_areas(self) -> np.ndarray:
        p = self.vertices[self.triangles]
        return abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) -
                   (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])) / 2

    def stiffness_matrix(self) -> np.ndarray:
        """Assemble the dense plane-stress constant-strain-triangle stiffness matrix."""
        n = len(self.vertices)
        matrix = np.zeros((2 * n, 2 * n))
        e, nu = self.young_modulus, self.poisson_ratio
        material = e / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
        for tri in self.triangles:
            p = self.reference_vertices[tri]
            edge_a, edge_b = p[1] - p[0], p[2] - p[0]
            twice_area = edge_a[0] * edge_b[1] - edge_a[1] * edge_b[0]
            if abs(twice_area) < EPS:
                continue
            b = np.array([p[1, 1] - p[2, 1], p[2, 1] - p[0, 1], p[0, 1] - p[1, 1]]) / twice_area
            c = np.array([p[2, 0] - p[1, 0], p[0, 0] - p[2, 0], p[1, 0] - p[0, 0]]) / twice_area
            strain = np.zeros((3, 6))
            strain[0, 0::2], strain[1, 1::2] = b, c
            strain[2, 0::2], strain[2, 1::2] = c, b
            local = abs(twice_area) / 2 * strain.T @ material @ strain
            dofs = np.array([[2 * i, 2 * i + 1] for i in tri]).ravel()
            matrix[np.ix_(dofs, dofs)] += local
        return matrix

    def biological_forces(self, dt: float) -> np.ndarray:
        """Compute protrusion, contraction, adhesion, and target-area growth forces."""
        forces = -self.adhesion * (self.vertices - self.reference_vertices)
        direction = self.migration_direction
        if self.migrating:
            boundary = self.vertices[:self.boundary_count]
            leading = (boundary - self.centroid) @ direction > 0
            forces[:self.boundary_count][leading] += self.protrusion_strength * direction
            # Distributed rearward actomyosin tension counterbalances the leading edge.
            forces[:self.boundary_count][~leading] -= self.contraction_strength * direction
        if self.growing:
            self.target_area *= 1.0 + self.growth_rate * dt
            # f_g is a pressure-like penalty for Jacobian/area target mismatch.
            jacobian_ratio = self.target_area / (self.area + EPS)
            growth_strength = self.young_modulus * max(0.0, jacobian_ratio - 1.0)
            radial = self.vertices - self.centroid
            forces += growth_strength * radial / (np.linalg.norm(radial, axis=1, keepdims=True) + EPS)
        return forces

    def solve_displacement(self, forces: np.ndarray, dt: float) -> None:
        """Solve ``K Δv = F`` with small drag regularization for rigid-body singularities."""
        k = self.stiffness_matrix()
        n = len(self.vertices)
        rhs = forces.ravel()
        # Drag/time acts as a backward-Euler viscosity and removes null rigid modes.
        system = k + np.eye(2 * n) * (self.adhesion / max(dt, EPS) + 1e-7)
        try:
            displacement = np.linalg.solve(system, rhs).reshape(n, 2)
        except np.linalg.LinAlgError:
            displacement = np.linalg.lstsq(system, rhs, rcond=1e-9)[0].reshape(n, 2)
        # A conservative cap makes malformed/near-degenerate meshes fail gracefully.
        displacement *= min(1.0, 0.2 / (np.max(np.linalg.norm(displacement, axis=1)) + EPS))
        self.vertices += displacement
        self.boundary = self.vertices[:self.boundary_count].copy()

    def divide(self, first_id: int, second_id: int) -> tuple["Cell", "Cell"]:
        """Split through the centroid along the polygon's shortest principal axis, then remesh."""
        centred = self.boundary - self.centroid
        _, _, vectors = np.linalg.svd(centred, full_matrices=False)
        short_axis = vectors[1]
        positive = clip_polygon_half_plane(self.boundary, short_axis, np.dot(short_axis, self.centroid), True)
        negative = clip_polygon_half_plane(self.boundary, short_axis, np.dot(short_axis, self.centroid), False)
        kwargs = dict(migration_direction=self.migration_direction, migrating=self.migrating,
                      growing=self.growing, young_modulus=self.young_modulus,
                      poisson_ratio=self.poisson_ratio, adhesion=self.adhesion,
                      protrusion_strength=self.protrusion_strength, contraction_strength=self.contraction_strength,
                      growth_rate=self.growth_rate, division_multiplier=self.division_multiplier,
                      mesh_spacing=self.mesh_spacing)
        return Cell(first_id, positive, **kwargs), Cell(second_id, negative, **kwargs)


class TissueSimulation:
    """Global DyCelFEM engine coordinating cell mechanics, contacts, and division."""

    def __init__(self, cells: Iterable[Cell], contact_distance: float = 0.18,
                 contact_stiffness: float = 20.0) -> None:
        self.cells = list(cells)
        self.contact_distance = contact_distance
        self.contact_stiffness = contact_stiffness
        self.time = 0.0
        self._next_id = max((cell.identifier for cell in self.cells), default=-1) + 1

    def contact_forces(self) -> list[np.ndarray]:
        """Return pairwise boundary-node repulsion (a localized volume-exclusion force)."""
        result = [np.zeros_like(cell.vertices) for cell in self.cells]
        for (i, first), (j, second) in combinations(enumerate(self.cells), 2):
            a, b = first.vertices[:first.boundary_count], second.vertices[:second.boundary_count]
            delta = a[:, None, :] - b[None, :, :]
            distance = np.linalg.norm(delta, axis=2)
            close = (distance < self.contact_distance) & (distance > EPS)
            unit = delta / (distance[..., None] + EPS)
            pair_force = self.contact_stiffness * np.maximum(0, self.contact_distance - distance)[..., None] * unit
            # Each row/column receives the sum of its local node--node contacts.
            result[i][:first.boundary_count] += (pair_force * close[..., None]).sum(axis=1)
            result[j][:second.boundary_count] -= (pair_force * close[..., None]).sum(axis=0)
        return result

    def step(self, dt: float) -> None:
        """Evaluate cues, assemble forces, solve mechanics, then apply growth/division rules."""
        contacts = self.contact_forces()
        for cell, contact in zip(self.cells, contacts):
            cell.solve_displacement(cell.biological_forces(dt) + contact, dt)
        daughters: list[Cell] = []
        survivors: list[Cell] = []
        for cell in self.cells:
            if cell.area >= cell.division_multiplier * cell.target_area:
                daughters.extend(cell.divide(self._next_id, self._next_id + 1))
                self._next_id += 2
            else:
                survivors.append(cell)
        self.cells = survivors + daughters
        self.time += dt

    def plot(self, ax: plt.Axes) -> None:
        """Render cell boundaries and their current sub-cellular triangular meshes."""
        ax.clear()
        colors = plt.cm.viridis(np.linspace(0.15, 0.85, max(1, len(self.cells))))
        for cell, color in zip(self.cells, colors):
            ax.add_patch(PolygonPatch(cell.boundary, closed=True, facecolor=color, alpha=0.28, edgecolor=color, lw=2))
            ax.triplot(cell.vertices[:, 0], cell.vertices[:, 1], cell.triangles, color=color, lw=0.55)
            ax.text(*cell.centroid, str(cell.identifier), ha="center", va="center")
        ax.set(title=f"DyCelFEM toy wound closure, t = {self.time:.2f}", aspect="equal", xlabel="x", ylabel="y")


def make_toy_wound_closure() -> TissueSimulation:
    """Create two cohorts that migrate into an initially cell-free central wound."""
    cells = []
    for identifier, (x, y, direction) in enumerate([(-1.3, -.55, (1, 0)), (-1.3, .55, (1, 0)),
                                                       (1.3, -.55, (-1, 0)), (1.3, .55, (-1, 0))]):
        angle = np.linspace(0, 2 * np.pi, 9)[:-1]
        boundary = np.c_[x + .48 * np.cos(angle), y + .42 * np.sin(angle)]
        cells.append(Cell(identifier, boundary, migration_direction=np.array(direction)))
    return TissueSimulation(cells)


if __name__ == "__main__":
    simulation = make_toy_wound_closure()
    for _ in range(45):
        simulation.step(0.05)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    simulation.plot(axis)
    figure.tight_layout()
    figure.savefig("dycelfem_wound_closure.png", dpi=160)
    print("Saved dycelfem_wound_closure.png")
