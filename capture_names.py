"""capture_names: read the names of captures that follow the naming standard.

    sw2_tpg21_cvbs_x50-combOn-tbcOff_orig.mov
    <content>_<played by>_<cable>_<device>[-<setting>...]..._[take<N>_]<version>

Everything before the version is the recording. All versions of one
capture share it, so it is the key of a capture in reports and in the
names of the files written for it.

The standard and its words are kept by one tool in another repository
(analog-video-explained, tools/source_names.py). It is loaded from there
rather than copied, so a device or a setting added to it is understood
here at once. It is looked for at the path in the SOURCE_NAMES
environment variable, then in ../av_blog/new_fable202612/tools/ beside
this repository. Without it nothing fails: a name that follows the
standard is then treated like any other file name.
"""

import importlib.util
import os
import sys
from typing import Any, Dict, Optional

_BESIDE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "av_blog", "new_fable202612", "tools", "source_names.py")
_TOOLS: Dict[str, Any] = {}


def tool():
    """The naming tool as a module, or None where it is not installed."""
    path = os.environ.get("SOURCE_NAMES") or _BESIDE
    if path not in _TOOLS:
        _TOOLS[path] = None
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("source_names", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module         # its dataclasses look themselves up
            spec.loader.exec_module(module)
            _TOOLS[path] = module
    return _TOOLS[path]


def _read(stem: str):
    """The parsed name; raises the tool's BadName. `stem` has no extension."""
    return tool().parse(stem + ".mov")


def parse(stem: str):
    """The parsed name (the tool's Name) of a file name without its
    extension, or None when it does not follow the standard."""
    if tool() is None:
        return None
    try:
        return _read(stem)
    except tool().BadName:
        return None


def problem(stem: str) -> Optional[str]:
    """What is wrong with a name by the standard; None when nothing is,
    or when the tool is not installed."""
    if tool() is None:
        return None
    try:
        _read(stem)
    except tool().BadName as e:
        # the tool quotes the name with the extension it was handed
        return str(e).replace(f"{stem}.mov", stem)
    return None


def recording(stem: str) -> str:
    """The recording a file belongs to, or the whole stem for a name that
    does not follow the standard."""
    name = parse(stem)
    return name.recording if name else stem


def without_content(recording_name: str) -> str:
    """A recording without its first word, the content: what two
    recordings of different material made the same way have in common.
    A name that does not follow the standard is returned as it is."""
    name = parse(recording_name + "_orig")
    return recording_name[len(name.content) + 1:] if name else recording_name


def device_in_words(device: str) -> str:
    """The maker and model behind a device's word."""
    known = tool()
    return known.PROCESSORS.get(device, device) if known else device


def controls(settings) -> Dict[str, str]:
    """{control: state} of a device's settings: ("frameCombOn", "nrOff")
    gives {"frameComb": "On", "nr": "Off"}."""
    out = {}
    for setting in settings:
        state = next((s for s in ("On", "Off") if setting.endswith(s)), None)
        control = setting[:-len(state)] if state else tool()._control(setting)
        out[control] = setting[len(control):]
    return out


def _cable(word: str) -> str:
    return "cable not noted" if word == "unk" else tool().LINKS[word]


def fields(stem: str) -> Optional[Dict[str, Any]]:
    """What the chart report shows of a name: the same fields as
    tp_compare.parse_capture_name gives for the older names, and the
    recording. None when the name does not follow the standard or gives
    no path.

    The processor is the first device after the player. An analog cable
    from it into the capture card is its output; any other device after
    it is listed with the settings, as is a take number."""
    name = parse(stem)
    if name is None or not name.legs:
        return None
    first, *rest = name.legs
    settings = list(first.settings)
    output = _cable(first.link) if first.device == "decklink" else "sdi"
    if rest and rest[-1].device == "decklink":
        output = _cable(rest[-1].link)
        if not rest[-1].settings:
            rest = rest[:-1]
    settings += [f"then {_cable(leg.link)} to {'-'.join((leg.device, *leg.settings))}"
                 for leg in rest]
    if name.take > 1:
        settings.append(f"take {name.take}")
    if name.part:
        settings.append(f"part {name.part}")
    player = tool().SOURCES[name.source]
    return {"source": ", ".join((player, *name.settings)), "link": _cable(first.link),
            "processor": first.device, "settings": settings, "output": output,
            "recording": name.recording}


def in_sources_folder(directory: str) -> bool:
    """True for the shared folder of captures and any folder in it, which
    its record of the files' history marks. Nothing is written there."""
    here = os.path.abspath(directory)
    while not os.path.isfile(os.path.join(here, "source-history.csv")):
        above = os.path.dirname(here)
        if above == here:
            return False
        here = above
    return True


def check_output(parser, directory: str, option: str) -> None:
    """End with a usage error when output would go into the captures' folder."""
    if in_sources_folder(directory):
        parser.error(f"{directory} is the shared folder of captures, where nothing is "
                     f"written: give another folder with {option}")
