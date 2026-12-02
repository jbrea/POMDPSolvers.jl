"""A platform wheel when ``tools/prepare_bundle.py`` put the library into the package."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        bundle = Path(self.root) / "src" / "pomdp_solvers" / "_bundle"
        if self.target_name != "wheel" or not (bundle / "platform_tag.txt").is_file():
            return  # pure Python: the library comes from $POMDP_SOLVERS_LIB or a source checkout
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{(bundle / 'platform_tag.txt').read_text().strip()}"
        build_data["force_include"][str(bundle)] = "pomdp_solvers/_bundle"
