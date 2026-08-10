__version__ = "2.0.0"

from .py.takuya_h3 import Takuya_H3

NODE_CLASS_MAPPINGS = {
    "Takuya_H3": Takuya_H3,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Takuya_H3": "Takuya H3",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

print(
    f"\033[34m[Takuya H3]\033[0m v\033[93m{__version__}\033[0m | "
    f"\033[93m{len(NODE_CLASS_MAPPINGS)} node\033[0m \033[92mLoaded\033[0m"
)
