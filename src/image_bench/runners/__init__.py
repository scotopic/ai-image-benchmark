from .flux2_klein import Flux2KleinRunner
from .flux_schnell import FluxSchnellRunner
from .sd35_turbo import SD35TurboRunner
from .z_image import ZImageRunner

REGISTRY = {
    cls.config.name: cls
    for cls in (
        FluxSchnellRunner,
        Flux2KleinRunner,
        SD35TurboRunner,
        ZImageRunner,
    )
}
