"""NotationItem: a notation as a polymorphic ProjectItem.

Selecting one (from the sidebar's notation list, for instance) delegates to
``viewport.show_notation(self)`` - the ViewportArea finds/creates the splat
tab, opens the notation sidebar on this notation and flies the camera to
it. No isinstance checks anywhere along that path: ImageItem, PlyItem,
SceneItem, SegmentItem and NotationItem all just implement select()."""

from abstractors.projectitem import ProjectItem, ItemType


class NotationItem(ProjectItem):

    def __init__(self, notation, splat, parent=None):
        super().__init__(notation.label, ItemType.notation, parent=parent)
        self.notation = notation
        self.splat = splat
        position = notation.position
        self.setToolTip(
            0,
            f"Gaussian #{notation.gaussianIndex}\n"
            f"({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f})\n"
            f"{notation.text}",
        )

    def select(self, viewport=None):
        if viewport is None:
            return
        showNotation = getattr(viewport, "show_notation", None)
        if callable(showNotation):
            showNotation(self)
        elif hasattr(viewport, "show_splat") and self.splat is not None:
            # Minimal duck-typed fallback for a bare viewport area without
            # notation support: at least open the scene.
            viewport.show_splat(self.splat, "Gaussian Splat")
