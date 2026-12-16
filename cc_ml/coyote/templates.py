"""Files generated per module from templates/ (placeholders {{key}}): the HLS top, Coyote's build files and
module_config.hpp. The same files are generated for g++ builds (check-hls, sim, dataset) and by deploy."""
from pathlib import Path

from cc_ml.module import Module


# ------------------------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------------------------
# The templates (cc_ml/coyote/templates/*.in): text with placeholders {{key}}, filled in by render.
TEMPLATES: Path = Path(__file__).resolve().parent / "templates"


# ------------------------------------------------------------------------------------------------------------------
# Writing the generated files
# ------------------------------------------------------------------------------------------------------------------
def write_generated_sources(module: Module, folder: Path) -> None:
    """Writes the module's generated C++ into a folder: module_config.hpp and the HLS top <top>.cpp.

    module_config.hpp gives the module's C++ its module ID (CC_MOD_ID_<coyote> of Coyote's cc_types.hpp) and its
    action range. The HLS top <top>_top() is the IP that Coyote's RoCE stack instantiates: it reads the CC events
    (s_axis_cc_init, s_axis_cc_event), keeps every QP's state in a static table and calls the module's step(), and
    writes rate updates (m_axis_cc_rate). Used for every build of the module: g++ (check-hls, sim, dataset,
    check-model) and deploy.

    Args:
        module: the module.
        folder: where to write; must exist.

    Raises:
        ValueError: see render.
    """
    (folder / "module_config.hpp").write_text(render("module_config.hpp.in", module))
    (folder / f"{module.top_name}.cpp").write_text(render("top.cpp.in", module))


def write_build_files(module: Module, folder: Path) -> None:
    """Writes Coyote's build files of the module into a folder: CMakeLists.txt and make.tcl.in.

    They make the deployed module an HLS project of Coyote's network-stack build (synthesized and exported as an IP
    when the shell is built with it in CC_EXT_MODULES). Used by deploy only.

    Args:
        module: the module.
        folder: where to write; must exist.

    Raises:
        ValueError: see render.
    """
    (folder / "CMakeLists.txt").write_text(render("CMakeLists.txt.in", module))
    (folder / "make.tcl.in").write_text(render("make.tcl.in", module))


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def render(template: str, module: Module) -> str:
    """Fills a template with the module's values.

    Every placeholder {{key}} is replaced by the value of key (see values). A placeholder left over is an error, so a
    template and this code cannot silently drift apart.

    Args:
        template: the template's file name in templates/, e.g. "top.cpp.in".
        module: the module.

    Returns:
        The filled-in text.

    Raises:
        ValueError: if the template contains a placeholder values() does not provide.
    """
    text = (TEMPLATES / template).read_text()
    for key, value in values(module).items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise ValueError(f"{template}: unknown placeholder near '{text[text.index('{{'):][:30]}'")
    return text


def values(module: Module) -> dict[str, str]:
    """The values that templates can use, by placeholder name.

    name, coyote, id and description are module.toml's; top is the HLS top's name (Module.top_name); features the
    feature set; action_min and action_max the action range, written as Python floats (also valid C++ literals).

    Args:
        module: the module.

    Returns:
        Placeholder name -> text to insert.
    """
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
