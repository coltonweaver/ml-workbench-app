"""``torch.cuda``: there's no GPU behind this package."""


def is_available() -> bool:
    return False


def device_count() -> int:
    return 0
