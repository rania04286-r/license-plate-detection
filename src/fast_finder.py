
from copy import copy
import plate_finder as pf


class FastFinder:
    """Adaptive plate finder using early exit."""

    def __init__(self, first, second, scorer, threshold):

        self.first = pf.PlateFinder(first, scorer)
        self.second = pf.PlateFinder(second, scorer)

        self.threshold = threshold
        self.used_1280 = []

    def __call__(self, image):

        # Step 1: Run the first stage
        initial = self.first(image)

        # Step 2: Check confidence
        fallback = (
            not initial or
            max(box[4] for box in initial) < self.threshold
        )

        # Record whether 1280 was required
        self.used_1280.append(fallback)

        # Step 3: Early exit
        if not fallback:
            return initial

        # Step 4: Run higher-resolution cascades
        additional = self.second(image)

        # Step 5: Return all scored candidates
        return initial + additional


def stages(finder):
    """Separate the original finder into two stages."""

    # Get candidate sources
    sources = finder.candidates.sources
    cascades = sources["cascade"]

    # Verify working sizes
    if tuple(cascades.sides) != (640, 1280):
        raise ValueError("Expected 640 and 1280")

    # Copy the original cascade configuration
    small = copy(cascades)
    large = copy(cascades)

    # First stage: 640
    small.sides = (640,)
    small.cascades = cascades.cascades[:1]

    # Second stage: 1280
    large.sides = (1280,)
    large.cascades = cascades.cascades[1:]

    # Combine 640 cascades with red areas
    first = pf.CombinedCandidates({
        "cascade": small,
        "red": sources["red"]
    })

    second = large

    return first, second
