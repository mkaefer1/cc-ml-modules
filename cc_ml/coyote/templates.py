"""Files generated per module from templates/ (placeholders {{key}}): the HLS top, Coyote's build files and
module_config.hpp. The same files are generated for g++ builds (check-hls, sim, dataset) and by deploy."""
from pathlib import Path

from cc_ml.module import Module

TEMPLATES: Path = Path(__file__).resolve().parent / "templates"


def values(module: Module) -> dict[str, str]:
    return {
        "name": module.name,
        "coyote": module.coyote,
        "id": str(module.id),
        "description": module.description,
        "top": module.top_name,
        "features": module.features,
        "action_min": repr(module.action_min),
        "action_max": repr(module.action_max),
    }


def render(template: str, module: Module) -> str:
    text = (TEMPLATES / template).read_text()
    for key, value in values(module).items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise ValueError(f"{template}: unknown placeholder near '{text[text.index('{{'):][:30]}'")
    return text


def write_generated_sources(module: Module, folder: Path) -> None:
    """The module's generated C++: module_config.hpp and the HLS top <top>.cpp."""
    (folder / "module_config.hpp").write_text(render("module_config.hpp.in", module))
    (folder / f"{module.top_name}.cpp").write_text(render("top.cpp.in", module))


def write_build_files(module: Module, folder: Path) -> None:
    """Coyote's build files of the module: CMakeLists.txt and make.tcl.in."""
    (folder / "CMakeLists.txt").write_text(render("CMakeLists.txt.in", module))
    (folder / "make.tcl.in").write_text(render("make.tcl.in", module))
